"""Frame-synchronous output with asynchronous visual measurements."""

from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, replace
from math import ceil, floor, sqrt
from threading import Condition, Thread
from time import monotonic
from typing import Protocol

import numpy as np

from . import edge_config as cfg
from .camera_motion import CameraMotion, CameraPose, map_box
from .edge_process import InferenceProcess
from .tracker import NanoTracker
from .types import BoundingBox


class TrackerBackend(Protocol):
    def init(self, image: np.ndarray, bbox: BoundingBox) -> None: ...

    def update(self, image: np.ndarray, *, search_box: BoundingBox | None = None) -> tuple[BoundingBox, float]: ...

    def appearance_similarity(self, image: np.ndarray, box: BoundingBox) -> float: ...


@dataclass(frozen=True)
class Detection:
    box: BoundingBox
    class_id: int
    score: float


@dataclass(frozen=True)
class TrackingResult:
    frame_id: int
    capture_time: float
    target_id: int
    box: BoundingBox | None
    status: str
    measurement_frame: int | None
    measurement_age: float | None
    position_std: tuple[float, float] | None


@dataclass(frozen=True)
class InferenceOutcome:
    frame_id: int
    target_id: int
    job_id: int
    engine: str
    accepted: bool
    reason: str
    score: float | None
    tracker_box: tuple[float | None, float | None, float | None, float | None] | None = None
    yolo_search_crop: tuple[int, int, int, int] | None = None
    yolo_search_velocity: tuple[float, float] | None = None
    handoff_box: tuple[float, float, float, float] | None = None
    handoff_count: int = 0
    handoff_complete: bool = False


@dataclass(frozen=True)
class _Frame:
    id: int
    time: float
    pixels: np.ndarray | None
    pose: CameraPose | None = None


def _box_state(box):
    x, y, w, h = box
    return np.array([x + w / 2, y + h / 2, w * h, w / h])


@dataclass(frozen=True)
class _State:
    time: float
    mean: np.ndarray
    covariance: np.ndarray
    size_scale: tuple[float, float]

    @property
    def measurement_noise(self):
        scale = np.r_[1., 1., self.size_scale]
        return np.diag(cfg.KALMAN_MEASUREMENT_VARIANCE_DIAGONAL * scale**2)

    def predict(self, time):
        dt = time - self.time
        links = np.eye(4, 3)
        transition = np.eye(7)
        transition[:4, 4:] = dt * links
        area_rate = self.mean[6]
        if area_rate < 0 and self.mean[2] + dt * area_rate <= 0:
            # A shrinking target cannot cross zero area.
            transition[:, 6] = 0
        area_scale, ratio_scale = self.size_scale
        acceleration = np.diag(cfg.KALMAN_PROCESS_ACCELERATION_DIAGONAL * np.array([1., 1., area_scale**2]))
        cross = (dt**2 / 2) * links @ acceleration
        noise = np.block([[(dt**3 / 3) * links @ acceleration @ links.T, cross],
                          [cross.T, dt * acceleration]])
        noise[3, 3] = dt * cfg.KALMAN_RATIO_PROCESS_VARIANCE * ratio_scale**2
        return _State(time, transition @ self.mean, transition @ self.covariance @ transition.T + noise,
                      self.size_scale)

    @property
    def box(self):
        x, y, area, ratio = self.mean[:4]
        w, h = sqrt(area) * sqrt(ratio), sqrt(area) / sqrt(ratio)
        return BoundingBox(float(x - w / 2), float(y - h / 2), w, h)

    @property
    def position_std(self):
        return tuple(map(float, np.sqrt(np.maximum(0, np.diag(self.covariance)[:2]))))

    def in_frame(self, pose):
        if pose is None:
            return self
        rotation = pose.matrix[:2, :2]
        transform = np.eye(7)
        transform[:2, :2] = transform[4:6, 4:6] = rotation
        mean = transform @ self.mean
        mean[:2] += pose.matrix[:2, 2]
        return replace(self, mean=mean, covariance=transform @ self.covariance @ transform.T)

    def correct(self, box):
        noise = self.measurement_noise
        gain = np.linalg.solve(self.covariance[:4, :4] + noise, self.covariance[:4, :]).T
        residual = _box_state(box) - self.mean[:4]
        transform = np.eye(7)
        transform[:, :4] -= gain
        return _State(self.time, self.mean + gain @ residual,
                      transform @ self.covariance @ transform.T + gain @ noise @ gain.T,
                      self.size_scale)


class _History:
    def __init__(self, frame, box, seconds):
        measurement = _box_state(map_box(box, frame.pose, inverse=True))
        area, ratio = map(float, measurement[2:])
        scale = np.array([1., 1., area, ratio, 1., 1., area])
        self.base = _State(frame.time, np.r_[measurement, np.zeros(3)],
                           np.diag(cfg.KALMAN_INITIAL_COVARIANCE_DIAGONAL * scale**2), (area, ratio))
        self.seconds = seconds
        self.events = []
        self.latest = self.base

    def add(self, frame, box):
        if (frame.time <= self.base.time or frame.time < self.latest.time - self.seconds
                or any(event.id == frame.id for event, _ in self.events)):
            return
        # Keep metadata only. Inference frames are owned by the scheduler.
        event = replace(frame, pixels=None, pose=None)
        self.events.append((event, map_box(box, frame.pose, inverse=True)))
        self.events.sort(key=lambda item: item[0].time)
        cutoff = self.events[-1][0].time - self.seconds
        while self.events and self.events[0][0].time < cutoff:
            old, measurement = self.events.pop(0)
            self.base = self.base.predict(old.time).correct(measurement)
        self.latest = self.base
        for item, measurement in self.events:
            self.latest = self.latest.predict(item.time).correct(measurement)


@dataclass(frozen=True)
class _Snapshot:
    state: _State
    frame_id: int
    rejections: int = 0
    recovering: bool = False
    confirmations: int = 0


class EdgeTracker:
    """Submit ordered BGR frames from one producer and consume results immediately.

    Give the worker exclusive use of the tracker and detector until close().
    The detector receives a recovery crop and returns boxes in crop coordinates.
    Capture timestamps are monotonic seconds in a single clock domain.
    Enable camera_compensation to estimate background motion on a separate worker.
    """

    def __init__(self, tracker: TrackerBackend | None = None,
                 detector: Callable[[np.ndarray], Iterable[Detection]] | None = None,
                 *, freshness_seconds: float = cfg.MEASUREMENT_FRESHNESS_SECONDS,
                 history_seconds: float = cfg.MEASUREMENT_HISTORY_SECONDS, inference_factory=None,
                 log=None, camera_compensation: bool = False, tracker_name: str = "nanotracker"):
        if not 0 < freshness_seconds <= history_seconds < float("inf"):
            raise ValueError("Expected 0 < freshness_seconds <= history_seconds")
        if inference_factory is not None:
            if tracker is not None or detector is not None:
                raise ValueError("Supply an inference factory or a tracker and detector")
            self._process = InferenceProcess(inference_factory)
            tracker, detector = self._process, self._process.detect
        else:
            if tracker is None or detector is None:
                raise ValueError("Supply a tracker and detector or an inference factory")
            self._process = None
        self._tracker, self._detector = tracker, detector
        self._tracker_name = tracker_name
        self._freshness, self._history_seconds = freshness_seconds, history_seconds
        self._log = log
        self._condition = Condition()
        self._pending = self._selection = self._snapshot = None
        self._generation = 0
        self._last_id = None
        self._last_time = -float("inf")
        self._closed = False
        self._last_error = None
        self._last_outcome = None
        self._inference = None
        self._job_id = 0
        self._stalled = False
        self._stall_to_publish = False
        self._published_state = None
        self._camera_motion = CameraMotion(self.log_event) if camera_compensation else None
        self.log_event("pipeline_started", freshness_seconds=freshness_seconds, history_seconds=history_seconds,
                       camera_compensation=camera_compensation)
        self._thread = Thread(target=self._work, name="edge-tracker")
        self._thread.start()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        """Stop scheduling and wait for the in-flight inference call to return."""
        with self._condition:
            self._closed = True
            self._condition.notify()
        self._thread.join()
        if self._camera_motion is not None:
            self._camera_motion.close()
        if self._process is not None:
            self._process.close()

    def log_event(self, event, **fields):
        if self._log is not None:
            self._log.emit(event, **fields)

    @property
    def last_outcome(self) -> InferenceOutcome | None:
        with self._condition:
            self._check_stall()
            return self._last_outcome

    @property
    def idle(self) -> bool:
        with self._condition:
            self._check_stall()
            return self._inference is None and self._selection is None and (
                self._pending is None or self._snapshot is None
            )

    def discard_pending(self) -> None:
        """Drop only queued inference work, preserving any active job or seed."""
        with self._condition:
            if self._pending is not None:
                if self._selection is None or self._pending is not self._selection[0]:
                    self.log_event("pending_frame_dropped", frame_id=self._pending.id,
                                   target_id=self._generation, reason="paused")
                self._pending = None

    def _check_stall(self):
        if self._inference is not None and not self._stalled:
            started, context, engine = self._inference
            if monotonic() - started >= cfg.INFERENCE_STALL_SECONDS:
                self._stalled = True
                self._stall_to_publish = True
                self.log_event("worker_stalled", engine=engine, **context)

    @property
    def last_error(self) -> Exception | None:
        with self._condition:
            return self._last_error

    def reset_selection(self) -> None:
        """Start a new acquisition and invalidate any in-flight result."""
        with self._condition:
            self._generation += 1
            if self._camera_motion is not None:
                self._camera_motion.reset(self._generation)
            self._snapshot = self._selection = self._pending = None
            self.log_event("selection_reset", target_id=self._generation)
            self._condition.notify()

    def submit(self, frame_id: int, capture_time: float, pixels: np.ndarray,
               *, seed: Detection | None = None) -> TrackingResult:
        """Submit one frame. A seed explicitly selects an object on this frame."""
        NanoTracker._validate_image(pixels)
        if seed is not None and not _valid_box(seed.box):
            raise ValueError("Seed must have a finite positive box")
        frame = _Frame(frame_id, capture_time, pixels.copy())
        with self._condition:
            if self._closed:
                raise RuntimeError("Tracker is closed")
            if (self._last_id is not None and frame_id <= self._last_id
                    or not np.isfinite(capture_time) or capture_time <= self._last_time):
                raise ValueError("Frame IDs and capture timestamps must increase")
            self._last_id, self._last_time = frame_id, capture_time
            self._check_stall()
            # The worker consumes only the newest waiting frame while publication stays synchronous.
            if self._pending is not None and (self._selection is None
                                              or self._pending is not self._selection[0]):
                self.log_event("pending_frame_replaced", frame_id=self._pending.id,
                               replacement_frame_id=frame_id, target_id=self._generation)
            if seed is not None:
                self._generation += 1
                self._snapshot = None
                if self._camera_motion is not None:
                    self._camera_motion.reset(self._generation)
                self._selection = frame, seed
            elif self._camera_motion is not None:
                frame = replace(frame, pose=self._camera_motion.pose())
            self._pending = frame
            snapshot, target = self._snapshot, self._generation
            stalled = self._stalled or self._stall_to_publish
            self._stall_to_publish = False
            status = ("stalled" if stalled else "acquiring" if snapshot is None
                      else self._status(snapshot, capture_time))
            state_key = (target, status)
            if state_key != self._published_state:
                previous = self._published_state
                self.log_event("tracking_transition", frame_id=frame_id, target_id=target,
                               status=status, previous_status=previous[1] if previous else None)
                self._published_state = state_key
            self._condition.notify()
        if snapshot is None:
            result = TrackingResult(frame_id, capture_time, target, None, status, None, None, None)
        else:
            state = snapshot.state.predict(capture_time).in_frame(frame.pose)
            result = TrackingResult(frame_id, capture_time, target, state.box, status, snapshot.frame_id,
                                    capture_time - snapshot.state.time, state.position_std)
        if self._camera_motion is not None and (seed is not None or snapshot is not None):
            self._camera_motion.offer(frame, target, seed.box if seed is not None else result.box)
        if self._log is not None:
            self.log_event("result_published", **asdict(result), **self._pose_log(frame))
        return result

    def _pose_log(self, frame):
        if self._camera_motion is None:
            return {}
        pose = frame.pose
        return dict(camera_pose_frame=pose.frame_id if pose else None,
                    camera_pose_age=frame.time - pose.time if pose else None)

    def _status(self, snapshot, time):
        if (snapshot.recovering or snapshot.rejections >= cfg.MAX_CONSECUTIVE_REJECTIONS
                or time - snapshot.state.time > self._freshness):
            return "lost"
        return "coasting" if snapshot.rejections else "tracking"

    def _work(self):
        generation = -1
        history = selected = snapshot = None
        use_detector = True
        recovery_hint = None
        reference_size = None
        frozen_crop_size = None
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._closed or self._selection is not None
                                         or (self._pending is not None and self._snapshot is not None))
                if self._closed:
                    return
                if generation != self._generation:
                    generation = self._generation
                    history = selected = snapshot = None
                    use_detector = True
                    recovery_hint = None
                    reference_size = None
                    frozen_crop_size = None
                selection, self._selection = self._selection, None
                frame = selection[0] if selection else self._pending
                if self._pending is not None and self._pending.id <= frame.id:
                    self._pending = None
                lost = not selection and self._status(snapshot, frame.time) == "lost"
                engine = ("seed" if selection else "yolo"
                          if lost and use_detector and snapshot.confirmations == 0 else self._tracker_name)
                started = monotonic()
                self._job_id += 1
                context = dict(frame_id=frame.id, target_id=generation, job_id=self._job_id)
                self._inference = started, context, engine
            self.log_event("inference_started", engine=engine, capture_time=frame.time, **context)
            error = measurement = score = None
            reason = "accepted"
            details = {}
            handoff_count = snapshot.confirmations if snapshot is not None else 0
            handoff_complete = False
            tracker_box = None
            try:
                if self._process is not None:
                    self._process.start_job(started)
                if selection:
                    _, selected = selection
                    self._tracker.init(frame.pixels, selected.box)
                    history = _History(frame, selected.box, self._history_seconds)
                    reference_size = selected.box[2:]
                    snapshot = _Snapshot(history.latest, frame.id)
                else:
                    predicted = history.latest.predict(frame.time).in_frame(frame.pose)
                    predicted_box = predicted.box
                    details.update(predicted_box=predicted_box, position_std=predicted.position_std,
                                   motion_threshold=cfg.MOTION_GATE_MAX_SQUARED_DISTANCE)
                    if engine == "yolo":
                        use_detector = False
                        hint_box = None
                        if recovery_hint is not None and frame.time - recovery_hint[0] <= self._freshness:
                            hint_box = map_box(recovery_hint[1], frame.pose)
                        measurement = self._recover(frame.pixels, selected.class_id, predicted, details, hint_box,
                                                    reference_size=reference_size,
                                                    frozen_crop_size=frozen_crop_size)
                        primary_details = details.get("primary_search", details)
                        multiple_detections = primary_details.get("valid_detection_count", 0) > 1
                        freeze_activated = frozen_crop_size is None and multiple_detections
                        if freeze_activated:
                            crop = primary_details["search_crop"]
                            frozen_crop_size = (crop[2], crop[3])
                        details["search_crop_freeze_activated"] = freeze_activated
                        reason = details.pop("reason")
                        score = details.pop("score", None)
                    else:
                        use_detector = True
                        box, raw_score = self._tracker.update(frame.pixels, search_box=predicted_box)
                        tracker_box = (tuple(float(value) if np.isfinite(value) else None for value in box)
                                       if box is not None else None)
                        score = float(raw_score) if np.isfinite(raw_score) else None
                        details.update(score_threshold=cfg.TRACKER_MIN_SCORE)
                        if score is None or score < cfg.TRACKER_MIN_SCORE:
                            reason = "low_tracker_score"
                        elif not _valid_box(box):
                            reason = "invalid_box"
                        else:
                            if not lost:
                                overlap = _box_iou(predicted_box, box)
                                details.update(tracker_prediction_iou=overlap,
                                               tracker_prediction_iou_threshold=cfg.TRACKER_MIN_PREDICTION_IOU)
                                if overlap < cfg.TRACKER_MIN_PREDICTION_IOU:
                                    reason = "tracker_prediction_iou_low"
                            if reason == "accepted" and not _motion_gate(predicted, box):
                                reason = "motion_gate_failed"
                                if not lost:
                                    recovery_hint = (frame.time, map_box(box, frame.pose, inverse=True))
                            elif reason == "accepted" and lost:
                                appearance = float(self._tracker.appearance_similarity(frame.pixels, box))
                                details.update(appearance_score=appearance if np.isfinite(appearance) else None,
                                               appearance_threshold=cfg.RECOVERY_MIN_APPEARANCE)
                                if not np.isfinite(appearance) or appearance < cfg.RECOVERY_MIN_APPEARANCE:
                                    reason = "appearance_gate_failed"
                        if reason == "accepted":
                            measurement = box

                    with self._condition:
                        age = self._last_time - frame.time
                    details.update(measurement_age=age)
                    iou_loss = reason == "tracker_prediction_iou_low"
                    stale_disagreement = iou_loss and age > self._history_seconds
                    if stale_disagreement:
                        reason = "measurement_too_old"
                    elif iou_loss:
                        recovery_hint = None
                    if measurement is not None and age > self._history_seconds:
                        measurement = None
                        reason = "measurement_too_old"
                    if measurement is not None:
                        recovery_hint = None
                        if (engine == "yolo" and
                                details.get("appearance_score", 0) >= cfg.RECOVERY_MIN_APPEARANCE):
                            # Reset the primary tracker's template to the verified recovery match.
                            self._tracker.init(frame.pixels, measurement)
                            details[f"{self._tracker_name}_reinitialized"] = True
                        # Apply delayed measurements at their capture time, then rebuild the latest state.
                        if details.get("search_velocity_source") == "tracker_hint":
                            # The old motion sent the crop away from this verified match.
                            history = _History(frame, measurement, self._history_seconds)
                        else:
                            history.add(frame, measurement)
                        if engine == self._tracker_name and not lost:
                            reference_size = measurement[2:]
                        confirmations = snapshot.confirmations
                        if lost:
                            confirmations = (confirmations + 1 if engine == self._tracker_name
                                             and age <= self._freshness else 0)
                        confirmed = confirmations >= cfg.RECOVERY_NANO_CONFIRMATIONS
                        handoff_count = confirmations if lost else 0
                        handoff_complete = bool(lost and confirmed)
                        if handoff_complete:
                            frozen_crop_size = None
                        # YOLO relocates the search. NanoTracker must confirm before tracking resumes.
                        snapshot = _Snapshot(history.latest, frame.id,
                                             recovering=bool(lost and not confirmed),
                                             confirmations=confirmations if lost and not confirmed else 0)
                        if lost and not confirmed:
                            reason = (f"awaiting_{self._tracker_name}_confirmation" if engine == "yolo"
                                      else "confirmation_too_old" if age > self._freshness
                                      else "awaiting_more_confirmations")
                    elif not stale_disagreement:
                        snapshot = replace(snapshot, rejections=snapshot.rejections + 1,
                                           recovering=bool(lost or iou_loss), confirmations=0)
            except Exception as exc:
                error = exc
                reason = "inference_error"
                if snapshot is not None:
                    snapshot = replace(snapshot, rejections=snapshot.rejections + 1,
                                       recovering=bool(lost), confirmations=0)
            with self._condition:
                self._check_stall()
                timed_out = self._stalled or isinstance(error, TimeoutError) and self._process is not None
                disconnected = isinstance(error, (EOFError, BrokenPipeError, ConnectionResetError))
                restart = timed_out or disconnected and self._process is not None
                if timed_out and not self._stalled:
                    self._stalled = True
                    self._stall_to_publish = True
                    self.log_event("worker_stalled", engine=engine, **context)
                current = generation == self._generation and not self._closed
                if restart:
                    reason = "inference_stalled" if timed_out else "worker_disconnected"
                elif not current:
                    reason = "selection_changed"
                else:
                    self._snapshot = snapshot
                accepted = current and not restart and (selection is not None and error is None
                                                       or measurement is not None and error is None)
                outcome = InferenceOutcome(**context, engine=engine, accepted=accepted,
                                           reason=reason, score=score,
                                           tracker_box=tracker_box,
                                           yolo_search_crop=tuple(details["search_crop"])
                                           if engine == "yolo" and "search_crop" in details else None,
                                           yolo_search_velocity=tuple(details["search_velocity"])
                                           if engine == "yolo" and details.get("search_velocity_source") == "kalman"
                                           else None,
                                           handoff_box=tuple(measurement) if measurement is not None and lost else None,
                                           handoff_count=handoff_count,
                                           handoff_complete=handoff_complete)
                if self._log is not None:
                    self.log_event("measurement_decision", **asdict(outcome), **details, **self._pose_log(frame))
                    self.log_event("inference_finished", engine=engine, duration_ms=(monotonic() - started) * 1000,
                                   error=str(error) if error is not None else None, **context)
                if not restart:
                    self._inference = None
                    self._last_outcome = outcome
                if current and error is not None:
                    self._last_error = error
            if restart:
                # A killed process cannot preserve native model state, so require a fresh seed.
                if self._process is not None:
                    self._process.close()
                with self._condition:
                    if generation == self._generation:
                        self._generation += 1
                        self._snapshot = self._selection = self._pending = None
                        if self._camera_motion is not None:
                            self._camera_motion.reset(self._generation)
                    self._inference = None
                    self._stalled = False
                    self._last_outcome = outcome
                    self.log_event("worker_restarted", previous_target_id=generation,
                                   target_id=self._generation, requires_seed=self._selection is None)

    def _recover(self, pixels, class_id, predicted, details=None, hint_box=None, *, reference_size=None,
                 frozen_crop_size=None):
        if details is None:
            details = {}
        if reference_size is None:
            reference_size = predicted.box[2:]
        match = self._recover_crop(pixels, class_id, predicted, details, reference_size,
                                   frozen_crop_size=frozen_crop_size)
        if hint_box is not None and details["reason"] in ("no_eligible_yolo_match", "empty_yolo_crop"):
            primary = details.copy()
            details.clear()
            match = self._recover_crop(pixels, class_id, predicted, details, reference_size, hint_box)
            details["primary_search"] = primary
        return match

    def _recover_crop(self, pixels, class_id, predicted, details, reference_size, hint_box=None,
                      frozen_crop_size=None):
        height, width = pixels.shape[:2]
        target = predicted.box if hint_box is None else hint_box
        velocity = predicted.mean[4:6] if hint_box is None else np.zeros(2)
        target_size = np.array([target.width, target.height])
        frame_size = np.array([width, height])
        crop_limit = np.maximum(1, np.floor(frame_size * cfg.RECOVERY_CROP_MAX_FRAME_FRACTION))
        base_size = np.minimum(target_size, crop_limit)
        room = crop_limit - base_size
        if hint_box is None:
            minimum = np.minimum(np.asarray(reference_size) * cfg.RECOVERY_CROP_MIN_REFERENCE_SCALE, crop_limit)
            uncertainty = np.minimum(cfg.RECOVERY_CROP_SIGMA * np.asarray(predicted.position_std), room / 2)
            motion = np.maximum(np.abs(velocity) * cfg.RECOVERY_CROP_LEAD_SECONDS, target_size)
            motion = np.minimum(motion, np.minimum(target_size * cfg.RECOVERY_CROP_MAX_LEAD_TARGETS,
                                                   room - 2 * uncertainty))
            padding = np.maximum(0, minimum - base_size - 2 * uncertainty - motion) / 2
        else:
            minimum, uncertainty, motion = np.zeros((3, 2))
            padding = np.minimum(target_size * (cfg.RECOVERY_HINT_CROP_SCALE - 1), room) / 2
        trail = motion * cfg.RECOVERY_CROP_BACKWARD_FRACTION
        forward = motion - trail
        before = uncertainty + padding + np.where(velocity < 0, forward, np.where(velocity > 0, trail, motion / 2))
        crop_size = base_size + 2 * (uncertainty + padding) + motion
        center = np.array([target.x, target.y]) + target_size / 2
        if hint_box is None and frozen_crop_size is not None:
            crop_size = np.minimum(np.asarray(frozen_crop_size), crop_limit)
            start = center - crop_size / 2
            left, top = (max(0, floor(value)) for value in start)
            right = min(width, left + int(crop_size[0]), left + int(crop_limit[0]))
            bottom = min(height, top + int(crop_size[1]), top + int(crop_limit[1]))
        else:
            start = center - base_size / 2 - before
            left, top = (max(0, floor(value)) for value in start)
            right = min(width, ceil(start[0] + crop_size[0]), left + int(crop_limit[0]))
            bottom = min(height, ceil(start[1] + crop_size[1]), top + int(crop_limit[1]))
        details.update(search_crop=(left, top, max(0, right - left), max(0, bottom - top)),
                       search_minimum_size=minimum.tolist() if hint_box is None else None,
                       search_uncertainty_margin=uncertainty.tolist(),
                       recovery_reference_size=tuple(map(float, reference_size)),
                       search_velocity=tuple(map(float, velocity)),
                       search_lead=tuple(map(float, np.where(velocity != 0, forward, 0))),
                       search_trail=tuple(map(float, np.where(velocity != 0, trail, 0))),
                       search_velocity_source="kalman" if hint_box is None else "tracker_hint",
                       search_crop_frozen=hint_box is None and frozen_crop_size is not None,
                       search_crop_frozen_size=frozen_crop_size if hint_box is None else None,
                       appearance_threshold=cfg.RECOVERY_MIN_APPEARANCE,
                       appearance_gap_threshold=cfg.RECOVERY_MIN_APPEARANCE_GAP)
        if left >= right or top >= bottom:
            details["reason"] = "empty_yolo_crop"
            return None

        candidates = []
        detector_candidates = []
        logged_candidates = []
        rejected = {}
        valid_detection_count = 0
        max_ratio = cfg.RECOVERY_MAX_DIMENSION_RATIO
        reference_width, reference_height = reference_size
        for detection in self._detector(pixels[top:bottom, left:right]):
            if detection.class_id != class_id:
                reason = "class_mismatch"
                logged_candidates.append(dict(box=detection.box, class_id=detection.class_id,
                                              detector_score=float(detection.score), accepted=False,
                                              reason=reason))
            elif not _valid_box(detection.box):
                reason = "invalid_box"
                logged_candidates.append(dict(box=detection.box, class_id=detection.class_id,
                                              detector_score=float(detection.score), accepted=False,
                                              reason=reason))
            else:
                local = detection.box
                box = BoundingBox(left + local.x, top + local.y, local.width, local.height)
                size_ratio = (box.width / reference_width, box.height / reference_height)
                area_ratio = size_ratio[0] * size_ratio[1]
                if (area_ratio < cfg.RECOVERY_MIN_REFERENCE_AREA_RATIO
                        or any(ratio < 1 / max_ratio or ratio > max_ratio for ratio in size_ratio)):
                    reason = "size_gate_failed"
                    rejected[reason] = rejected.get(reason, 0) + 1
                    logged_candidates.append(dict(box=box, class_id=detection.class_id,
                                                  detector_score=float(detection.score), accepted=False,
                                                  reason=reason, size_ratio=size_ratio, area_ratio=area_ratio))
                    continue
                valid_detection_count += 1
                motion_passed = _motion_gate(predicted, box)
                appearance = float(self._tracker.appearance_similarity(pixels, box))
                detector_score = float(detection.score)
                candidate = (appearance if np.isfinite(appearance) else 0.0, box, detector_score)
                if motion_passed:
                    detector_candidates.append(candidate)
                if candidate[0] >= cfg.RECOVERY_MIN_APPEARANCE:
                    candidates.append(candidate)
                    reason = "appearance_gate_passed" if motion_passed else "appearance_overrode_motion_gate"
                    logged_candidates.append(dict(box=box, class_id=detection.class_id,
                                                  detector_score=detector_score,
                                                  appearance_score=candidate[0], accepted=True,
                                                  reason=reason))
                    continue
                reason = ("motion_gate_failed" if not motion_passed else
                          "appearance_gate_failed_high_detector_score"
                          if detector_score >= cfg.RECOVERY_MIN_DETECTOR_SCORE else "appearance_gate_failed")
                logged_candidates.append(dict(box=box, class_id=detection.class_id,
                                              detector_score=detector_score,
                                              appearance_score=candidate[0], accepted=False,
                                              reason=reason))
            rejected[reason] = rejected.get(reason, 0) + 1
        candidates.sort(key=lambda candidate: candidate[0], reverse=True)
        details.update(rejected_candidates=rejected, candidate_count=len(candidates),
                       valid_detection_count=valid_detection_count,
                       detections=logged_candidates)
        if not candidates:
            high_confidence = [item for item in detector_candidates
                               if item[2] >= cfg.RECOVERY_MIN_DETECTOR_SCORE]
            if hint_box is None and len(detector_candidates) == 1 and len(high_confidence) == 1:
                details.update(appearance_score=high_confidence[0][0], score=high_confidence[0][2],
                               reason="accepted_unique_high_confidence_detection")
                return high_confidence[0][1]
            details["reason"] = "no_eligible_yolo_match"
            return None
        appearance, box, score = candidates[0]
        details.update(appearance_score=appearance, score=float(score) if np.isfinite(score) else None)
        if len(candidates) > 1:
            gap = appearance - candidates[1][0]
            details["appearance_gap"] = gap
            if gap < cfg.RECOVERY_MIN_APPEARANCE_GAP:
                details["reason"] = "ambiguous_yolo_match"
                return None
        elif (len(detector_candidates) == 1 and score >= cfg.RECOVERY_MIN_DETECTOR_SCORE):
            details["reason"] = "accepted_unique_high_confidence_detection"
            return box
        details["reason"] = "accepted"
        return box


def _valid_box(box):
    return np.isfinite(box).all() and min(box[2:]) > 0


def _box_iou(a, b):
    x, y, w, h = a
    bx, by, bw, bh = b
    overlap_w = max(0., min(x + w, bx + bw) - max(x, bx))
    overlap_h = max(0., min(y + h, by + bh) - max(y, by))
    intersection = overlap_w * overlap_h
    return intersection / (w * h + bw * bh - intersection)


def _motion_gate(predicted, box):
    residual = _box_state(box) - predicted.mean[:4]
    covariance = predicted.covariance[:4, :4] + predicted.measurement_noise
    return float(residual @ np.linalg.solve(covariance, residual)) <= cfg.MOTION_GATE_MAX_SQUARED_DISTANCE
