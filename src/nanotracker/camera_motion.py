"""Estimate and accumulate rigid background motion outside the capture thread."""

from dataclasses import dataclass
from math import atan2, degrees
from threading import Condition, Thread

import cv2
import numpy as np

from . import edge_config as cfg


def _mask(shape, box):
    mask = np.full(shape, 255, dtype=np.uint8)
    if box is not None:
        x, y, w, h = box
        cv2.rectangle(mask, (int(x - w / 2), int(y - h / 2)),
                      (int(x + 1.5 * w), int(y + 1.5 * h)), 0, -1)
    return mask


def estimate_motion(previous, current, previous_box, current_box, max_points):
    """Return a rigid previous-to-current matrix, support, and decision."""
    points = cv2.goodFeaturesToTrack(previous, max_points, .01, 8, mask=_mask(previous.shape, previous_box))
    minimum = cfg.CAMERA_MOTION_MIN_INLIERS
    if points is None or len(points) < minimum:
        return None, 0, "low_texture"
    matched, status, _ = cv2.calcOpticalFlowPyrLK(previous, current, points, None)
    if matched is None or status is None:
        return None, 0, "flow_failed"
    valid = status.ravel().astype(bool) & np.isfinite(matched).all(axis=(1, 2))
    points, matched = points[valid], matched[valid]
    if len(points) < minimum:
        return None, 0, "too_few_tracks"
    target_mask = _mask(current.shape, current_box)
    height, width = current.shape
    x, y = np.rint(matched[:, 0]).astype(int).T
    inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    keep = inside & (target_mask[y.clip(0, height - 1), x.clip(0, width - 1)] != 0)
    points, matched = points[keep], matched[keep]
    if len(points) < minimum:
        return None, 0, "target_mask"
    back, status, _ = cv2.calcOpticalFlowPyrLK(current, previous, matched, None)
    if back is None or status is None:
        return None, 0, "reverse_flow_failed"
    valid = status.ravel().astype(bool) & (np.linalg.norm(back - points, axis=2).ravel() <= 1.5)
    source, target = points[valid, 0], matched[valid, 0]
    if len(source) < minimum:
        return None, 0, "too_few_consistent_tracks"
    _, inliers = cv2.estimateAffinePartial2D(source, target, method=cv2.RANSAC, ransacReprojThreshold=3)
    if inliers is None or inliers.sum() < minimum:
        return None, 0, "too_few_inliers"
    keep = inliers.ravel().astype(bool)
    a, b = source[keep], target[keep]
    a_mean, b_mean = a.mean(axis=0), b.mean(axis=0)
    u, _, vt = np.linalg.svd((b - b_mean).T @ (a - a_mean))
    u[:, -1] *= np.sign(np.linalg.det(u @ vt))
    rotation = u @ vt
    translation = b_mean - rotation @ a_mean
    residual = np.linalg.norm(source @ rotation.T + translation - target, axis=1)
    count = int((residual <= 3).sum())
    if count < max(minimum, cfg.CAMERA_MOTION_MIN_SUPPORT * len(source)):
        return None, count, "low_rigid_support"
    transform = np.eye(3)
    transform[:2, :2], transform[:2, 2] = rotation, translation
    return transform, count, "accepted"


def background_motion(previous, current, center, size):
    """Estimate camera motion for the standalone GUI."""
    box = (*(center - size / 2), *size)
    transform, _, _ = estimate_motion(previous, current, box, None, cfg.CAMERA_MOTION_GUI_POINTS)
    return transform


def map_box(box, pose, *, inverse=False):
    """Move the center between stabilized coordinates and frame pixels."""
    if pose is None:
        return box
    x, y, w, h = box
    center = np.array([x + w / 2, y + h / 2])
    rotation, translation = pose.matrix[:2, :2], pose.matrix[:2, 2]
    if inverse:
        center = rotation.T @ (center - translation)
    else:
        center = rotation @ center + translation
    return box._replace(x=float(center[0] - w / 2), y=float(center[1] - h / 2))


@dataclass(frozen=True)
class CameraPose:
    frame_id: int
    time: float
    matrix: np.ndarray


class CameraMotion:
    """Consume the latest offered frame. Readers never wait for motion estimation."""

    def __init__(self, log):
        self._condition = Condition()
        self._generation = None
        self._pending = self._pose = None
        self._closed = False
        self._log = log
        self._thread = Thread(target=self._work, name="edge-camera-motion")
        self._thread.start()

    def reset(self, generation):
        with self._condition:
            self._generation = generation
            self._pending = self._pose = None

    def pose(self):
        with self._condition:
            return self._pose

    def offer(self, frame, generation, box):
        with self._condition:
            if not self._closed and generation == self._generation:
                self._pending = (frame, generation, box)
                self._condition.notify()

    def close(self):
        with self._condition:
            self._closed = True
            self._condition.notify()
        self._thread.join()

    def _work(self):
        generation = None
        previous = None
        matrix = np.eye(3)
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._closed or self._pending is not None)
                if self._closed:
                    return
                frame, current_generation, box = self._pending
                self._pending = None
            if generation != current_generation:
                generation = current_generation
                previous = None
                matrix = np.eye(3)
            if previous is not None and frame.time - previous[1] < 1 / cfg.CAMERA_MOTION_MAX_HZ:
                continue
            scale = min(1., cfg.CAMERA_MOTION_MAX_WIDTH / frame.pixels.shape[1])
            small = frame.pixels if scale == 1 else cv2.resize(
                frame.pixels, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            mask_box = tuple(v * scale for v in box) if box is not None else None
            delta, inliers, reason = None, 0, "anchor"
            previous_id = previous[0] if previous is not None else None
            if previous is not None:
                if previous[2].shape != gray.shape or previous[4] != frame.pixels.shape:
                    reason = "frame_size_changed"
                elif frame.time - previous[1] > cfg.CAMERA_MOTION_MAX_PAIR_SECONDS:
                    reason = "stale_pair"
                else:
                    try:
                        delta, inliers, reason = estimate_motion(
                            previous[2], gray, previous[3], mask_box, cfg.CAMERA_MOTION_MAX_POINTS)
                    except (cv2.error, np.linalg.LinAlgError):
                        reason = "fit_error"
            previous = (frame.id, frame.time, gray, mask_box, frame.pixels.shape)
            with self._condition:
                if self._closed or generation != self._generation:
                    continue
                if delta is not None:
                    delta[:2, 2] /= scale
                    matrix = delta @ matrix
                    self._pose = CameraPose(frame.id, frame.time, matrix)
            self._log("camera_motion", frame_id=frame.id, previous_frame=previous_id, target_id=generation,
                      reason=reason, inliers=inliers, translation=matrix[:2, 2].tolist(),
                      rotation_degrees=degrees(atan2(matrix[1, 0], matrix[0, 0])))
