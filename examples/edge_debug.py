"""Replay recorded video through the edge pipeline with Pause, Step, and Continue."""

import argparse
import csv
from collections import deque
from datetime import datetime
from functools import partial
from math import hypot, isfinite
from pathlib import Path
from time import monotonic

import cv2

from nanotracker import BoundingBox, Engine, NanoTracker
from nanotracker import edge_config as cfg
from nanotracker.edge import Detection, EdgeTracker
from nanotracker.edge_diagnostics import EdgeLog
from nanotracker.yolo import VisDroneYOLO


WINDOW = "Edge tracking debug"
UI_POLL_MS = 10
SEED_SCORE = 1.0
FPS_SAMPLE_COUNT = 8


def load_models(engine, model_path, weights):
    from ultralytics import YOLO

    # The tested ONNX detector uses CPU while NanoTracker may use CUDA or RK3566.
    return NanoTracker(engine, model_path), VisDroneYOLO(
        YOLO(weights), imgsz=cfg.YOLO_INPUT_SIZE, conf=cfg.YOLO_MIN_CONFIDENCE,
        device="cpu",
    )


def default_log_path():
    directory = Path("build")
    directory.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    return directory / f"edge-debug-{timestamp}.jsonl"


def load_initial_box(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        first = next(csv.DictReader(stream), None)
    if first is None or first.get("frame") != "0":
        raise ValueError("Annotations must start with frame 0")
    try:
        box = BoundingBox(*(float(first[key]) for key in ("x", "y", "width", "height")))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Frame 0 must contain numeric x, y, width, and height") from exc
    if not all(map(isfinite, box)) or min(box[:2]) < 0 or min(box[2:]) <= 0:
        raise ValueError("Frame 0 must contain a valid bounding box")
    return box


class Replay:
    def __init__(self, capture, edge, class_id, tracker_name="nanotracker", tracker_label="Nano"):
        self.capture, self.edge, self.class_id = capture, edge, class_id
        self.tracker_name, self.tracker_label = tracker_name, tracker_label
        fps = capture.get(cv2.CAP_PROP_FPS)
        self.interval = 1 / (fps if isfinite(fps) and fps > 0 else cfg.TARGET_CAPTURE_FPS)
        self.frame_id = -1
        self.capture_time = -self.interval
        self.result = self.frame = None
        self.annotation_box = None
        self.paused = self.finished = False
        self.pause_on_loss = True
        self.step_frame = None
        self.last_restart_job = None
        self.next_due = monotonic()
        self.playback_times = deque(maxlen=FPS_SAMPLE_COUNT)
        self.message = ""
        self.last_reported_job = None
        self.drawn = None

    def pause(self, reason="manual"):
        self.paused = True
        self.playback_times.clear()
        # Preserve the frame being processed and the next unread video frame.
        self.edge.discard_pending()
        self.edge.log_event("debug_paused", frame_id=self.frame_id, reason=reason)

    def resume(self):
        if self.step_frame is None and self.edge.idle:
            self.paused = False
            self.next_due = monotonic()
            self.message = ""
            self.edge.log_event("debug_resumed", frame_id=self.frame_id)

    def tick(self, now):
        outcome = self.edge.last_outcome
        if outcome is not None and outcome.reason in ("inference_stalled", "worker_disconnected"):
            if outcome.job_id != self.last_restart_job:
                self.last_restart_job = outcome.job_id
                self.pause(outcome.reason)
                self.message = "Worker restarted. Press R to select the target on the next frame."
        if outcome is not None and outcome.frame_id == self.frame_id:
            if self.step_frame == outcome.frame_id:
                # A debug step ends after its visual measurement decision, not after publication.
                self.step_frame = None
        if (outcome is not None and outcome.job_id != self.last_reported_job
                and (self.result is None or outcome.target_id == self.result.target_id)):
            self.last_reported_job = outcome.job_id
            if outcome.engine == "seed" and outcome.reason == "inference_error":
                self.message = f"Worker could not initialize. Press R to retry. {self.edge.last_error}"
            elif outcome.reason not in ("inference_stalled", "worker_disconnected"):
                score = "" if outcome.score is None else f" | score {outcome.score:.3f}"
                self.message = f"Last decision: {outcome.engine} frame {outcome.frame_id} | {outcome.reason}{score}"
        if not self.paused and not self.finished and now >= self.next_due:
            self.advance()
            if not self.paused:
                self.playback_times.append(now)
            self.next_due = max(self.next_due + self.interval, now)

    @property
    def playback_fps(self):
        if len(self.playback_times) < 2:
            return 0
        elapsed = self.playback_times[-1] - self.playback_times[0]
        return round((len(self.playback_times) - 1) / elapsed) if elapsed > 0 else 0

    def advance(self, *, step=False, seed_next=False, seed_box=None):
        if self.finished or (step and (not self.paused or self.step_frame is not None or not self.edge.idle)):
            return
        if step and self.message.startswith("Worker") and not seed_next:
            return
        ok, frame = self.capture.read()
        if not ok:
            self.finished = True
            self.pause("end_of_video")
            self.message = "End of video"
            return
        self.frame_id += 1
        timestamp = self.capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
        self.capture_time = (timestamp if isfinite(timestamp) and timestamp > self.capture_time
                             else self.capture_time + self.interval)
        seed = None
        self.annotation_box = None
        if seed_next:
            box = seed_box
            if box is None:
                box = BoundingBox(*cv2.selectROI(WINDOW, frame, showCrosshair=True, fromCenter=False))
            if min(box[2:]) <= 0:
                self.frame, self.result = frame, None
                self.edge.log_event("debug_seed_cancelled", frame_id=self.frame_id)
                self.message = "Worker needs a target seed. Press R to try again."
                return
            seed = Detection(box, self.class_id, SEED_SCORE)
            self.annotation_box = seed_box
            self.pause_on_loss = True
            self.message = ""
        if step:
            self.edge.log_event("debug_step", frame_id=self.frame_id)
            self.step_frame = self.frame_id
        self.frame = frame
        self.result = self.edge.submit(self.frame_id, self.capture_time, frame, seed=seed)
        if self.result.status == "tracking":
            self.pause_on_loss = True
        if self.result.status == "lost" and self.pause_on_loss:
            self.pause_on_loss = False
            if not self.paused:
                self.pause("target_lost")
            self.message = "TARGET LOST: press N to step or Space to continue into recovery"

    def display(self):
        if self.frame is None:
            return
        waiting = self.paused and not self.edge.idle
        outcome = self.edge.last_outcome
        search_crop = (outcome.yolo_search_crop if outcome is not None and outcome.engine == "yolo"
                       and outcome.frame_id == self.frame_id else None)
        handoff = (outcome if outcome is not None and outcome.frame_id == self.frame_id
                   and (outcome.engine == "yolo" or outcome.handoff_count or outcome.handoff_complete)
                   else None)
        tracker_outcome = (outcome if outcome is not None and self.result is not None
                           and outcome.target_id == self.result.target_id and outcome.engine == self.tracker_name
                           and outcome.tracker_box is not None else None)
        view = (self.frame_id, self.paused, self.message, waiting, search_crop,
                outcome.yolo_search_velocity if search_crop is not None else None,
                handoff.handoff_box if handoff else None,
                handoff.handoff_count if handoff else 0,
                handoff.handoff_complete if handoff else False,
                (tracker_outcome.frame_id, tracker_outcome.tracker_box,
                 tracker_outcome.score, tracker_outcome.reason) if tracker_outcome else None)
        if view == self.drawn:
            return
        self.drawn = view
        frame = self.frame.copy()
        if search_crop is not None:
            left, top, width, height = search_crop
            cv2.rectangle(frame, (left, top), (left + width, top + height), (255, 0, 255), 2)
            label = "YOLO search area" if outcome.yolo_search_velocity is not None else "YOLO fallback crop"
            cv2.putText(frame, label, (left, max(20, top - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 0, 255), 2)
            vx, vy = outcome.yolo_search_velocity or (0.0, 0.0)
            speed = hypot(vx, vy)
            if speed:
                cx, cy = left + width // 2, top + height // 2
                end = (round(cx + 36 * vx / speed), round(cy + 36 * vy / speed))
                cv2.arrowedLine(frame, (cx, cy), end, (255, 0, 255), 2, tipLength=.35)
        if handoff is not None and handoff.engine == "yolo" and handoff.handoff_box is not None:
            x, y, width, height = handoff.handoff_box
            color, label = (0, 255, 255), f"YOLO MATCH → {self.tracker_label.upper()}"
            cv2.rectangle(frame, (round(x), round(y)),
                          (round(x + width), round(y + height)), color, 2)
            cv2.putText(frame, label, (round(x), max(20, round(y) - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, .6, color, 2)
        if self.result is not None and self.result.box is not None:
            x, y, width, height = self.result.box
            cv2.rectangle(frame, (round(x), round(y)), (round(x + width), round(y + height)), (0, 0, 255), 2)
        if self.annotation_box is not None:
            x, y, width, height = self.annotation_box
            cv2.rectangle(frame, (round(x), round(y)), (round(x + width), round(y + height)), (255, 0, 0), 2)
            cv2.putText(frame, "Frame 0 annotation", (round(x), max(20, round(y) - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 0, 0), 2)
        if tracker_outcome is not None:
            if None not in tracker_outcome.tracker_box:
                x, y, width, height = tracker_outcome.tracker_box
                color = ((0, 255, 0) if tracker_outcome.handoff_complete else
                         (255, 255, 0) if tracker_outcome.handoff_count else (0, 165, 255))
                label = ("HANDOFF COMPLETE" if tracker_outcome.handoff_complete else
                         f"{self.tracker_label.upper()} CONFIRM {tracker_outcome.handoff_count}/{cfg.RECOVERY_NANO_CONFIRMATIONS}"
                         if tracker_outcome.handoff_count else
                         f"{self.tracker_label.upper()} MEASUREMENT F{tracker_outcome.frame_id}")
                cv2.rectangle(frame, (round(x), round(y)),
                              (round(x + width), round(y + height)), color, 2)
                cv2.putText(frame, label, (round(x), max(20, round(y) - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, .6, color, 2)
        state = "paused" if self.paused else "playing"
        status = self.result.status if self.result else "acquiring"
        status_label = {"tracking": "TRACKING", "coasting": "COASTING", "lost": "LOST / RECOVERY",
                        "stalled": "STALLED", "acquiring": "ACQUIRING"}.get(status, status.upper())
        text = (f"Frame {self.frame_id} | {status_label} | {state} | FPS {self.playback_fps:03d}"
                " | Space Pause/Continue   N Step   R Reseed   Q Quit")
        if search_crop is not None:
            text += " | YOLO search area: magenta"
        if waiting:
            text += " | waiting for inference"
        for row, line in enumerate((text, self.message), start=1):
            cv2.putText(frame, line, (12, 24 * row), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 2)
        cv2.putText(frame, f"Red: Kalman  Orange: {self.tracker_label}  Magenta: YOLO crop + motion arrow  Yellow: match  Cyan: confirm  Green: resumed",
                    (12, 72), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 2)
        loss_help = (f"LOST when: {cfg.MAX_CONSECUTIVE_REJECTIONS} rejected updates, accepted-measurement age > "
                     f"{cfg.MEASUREMENT_FRESHNESS_SECONDS:.2f}s, or score >= {cfg.TRACKER_MIN_SCORE:.2f} "
                     f"with a recent valid box and tracker/Kalman IoU < {cfg.TRACKER_MIN_PREDICTION_IOU:.2f}")
        cv2.putText(frame, loss_help,
                    (12, 96), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 2)
        cv2.imshow(WINDOW, frame)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--weights", type=Path, default=cfg.YOLO_WEIGHTS_PATH)
    parser.add_argument("--class-id", type=int, required=True, help="target class ID in the deployed detector")
    parser.add_argument("--log", type=Path, help="new JSONL path, defaults to build/edge-debug-<time>.jsonl")
    parser.add_argument("--engine", choices=[Engine.ONNX.value, Engine.ONNX_CUDA.value, Engine.RK3566.value],
                        default=Engine.ONNX.value)
    parser.add_argument("--models", type=Path, help="override the NanoTracker model directory")
    parser.add_argument("--camera-compensation", action="store_true", help="estimate background translation and rotation")
    parser.add_argument("--fullscreen", action="store_true", help="open the debug window in full screen")
    parser.add_argument("--annotations", type=Path, help="CSV whose first row contains the frame 0 box")
    args = parser.parse_args()
    log_path = args.log or default_log_path()
    if args.weights is None or not args.weights.is_file():
        parser.error("Supply local VisDrone model weights with --weights")
    try:
        initial_box = load_initial_box(args.annotations) if args.annotations else None
    except (OSError, UnicodeError, csv.Error, ValueError) as exc:
        parser.error(f"{args.annotations}: {exc}")
    capture = cv2.VideoCapture(str(args.input))
    if not capture.isOpened():
        parser.error(f"Cannot open {args.input}")
    engine = Engine(args.engine)
    factory = partial(load_models, engine, args.models, str(args.weights))
    models = dict(nanotracker=str(args.models) if args.models else "engine default",
                  yolo=str(args.weights))
    try:
        with EdgeLog(log_path, backend=engine.value, models=models) as log, EdgeTracker(
            inference_factory=factory, log=log, camera_compensation=args.camera_compensation,
        ) as edge:
            replay = Replay(capture, edge, args.class_id)
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
            replay.pause("start")
            replay.advance(step=True, seed_next=True, seed_box=initial_box)
            if args.fullscreen and replay.frame is not None:
                # Let Qt show the first frame before requesting fullscreen.
                replay.display()
                cv2.waitKey(1)
                cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
            while True:
                replay.tick(monotonic())
                replay.display()
                key = cv2.waitKey(UI_POLL_MS) & 0xFF
                if key in (27, ord("q")) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if key == ord(" "):
                    if replay.paused and not replay.message.startswith("Worker"):
                        replay.resume()
                    elif not replay.paused:
                        replay.pause()
                elif key == ord("n"):
                    replay.advance(step=True)
                elif key == ord("r") and replay.paused:
                    replay.advance(step=True, seed_next=True)
    finally:
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
