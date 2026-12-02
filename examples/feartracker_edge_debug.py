"""Debug FEARTracker with Kalman estimates and YOLO recovery handoff."""

import argparse
import csv
from functools import partial
from pathlib import Path
from time import monotonic

import cv2

from feartracker_video import load_tracker
from edge_debug import Replay, default_log_path, load_initial_box
from nanotracker import BoundingBox
from nanotracker import edge_config as cfg
from nanotracker.edge import EdgeTracker
from nanotracker.edge_diagnostics import EdgeLog
from nanotracker.yolo import VisDroneYOLO


class FEARAdapter:
    """Expose FEAR's RGB API and confidence through the edge tracker interface."""

    engine_name = "feartracker"

    def __init__(self, tracker):
        self.tracker = tracker
        self.last_score = 0.0
        self._appearance = None
        original_track = tracker.track

        def capture_score(search_crop):
            box, self.last_score = original_track(search_crop)
            return box, self.last_score

        tracker.track = capture_score

    @staticmethod
    def _rgb(frame):
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    @staticmethod
    def _histogram(frame, box):
        x, y, width, height = map(float, box)
        left, top = max(0, int(x)), max(0, int(y))
        right, bottom = min(frame.shape[1], int(x + width)), min(frame.shape[0], int(y + height))
        if right <= left or bottom <= top:
            return None
        hsv = cv2.cvtColor(frame[top:bottom, left:right], cv2.COLOR_BGR2HSV)
        histogram = cv2.calcHist([hsv], [0, 1], None, cfg.RECOVERY_APPEARANCE_HISTOGRAM_BINS,
                                 [0, 180, 0, 256])
        cv2.normalize(histogram, histogram, alpha=1, norm_type=cv2.NORM_L1)
        return histogram

    def init(self, frame, box):
        self.tracker.initialize(self._rgb(frame), box)
        self._appearance = self._histogram(frame, box)

    def update(self, frame, *, search_box=None):
        if search_box is not None:
            self.tracker.tracking_state.bbox = list(map(float, search_box))
        result = self.tracker.update(self._rgb(frame))
        return BoundingBox(*(float(value) for value in result["bbox"])), float(self.last_score)

    def appearance_similarity(self, frame, box):
        candidate = self._histogram(frame, box)
        if candidate is None or self._appearance is None:
            return 0.0
        distance = cv2.compareHist(self._appearance, candidate, cv2.HISTCMP_BHATTACHARYYA)
        return max(0.0, min(1.0, 1.0 - float(distance)))


def load_models(fear_root, checkpoint, onnx_model, device, weights):
    from ultralytics import YOLO

    tracker = FEARAdapter(load_tracker(fear_root, checkpoint, device, onnx_model))
    detector = VisDroneYOLO(YOLO(weights), imgsz=cfg.YOLO_INPUT_SIZE,
                            conf=cfg.YOLO_MIN_CONFIDENCE, device="cpu")
    return tracker, detector


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/car1.mp4"))
    parser.add_argument("--weights", type=Path, default=Path("models/visdrone/yolo11s-visdrone.onnx"))
    parser.add_argument("--class-id", type=int, default=3)
    parser.add_argument("--fear-root", type=Path, default=Path("third_party/FEARTracker"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--onnx-model", type=Path, default=Path("models/feartracker/FEAR-XS-NoEmbs.onnx"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--log", type=Path)
    parser.add_argument("--camera-compensation", action="store_true")
    parser.add_argument("--fullscreen", action="store_true")
    parser.add_argument("--annotations", type=Path)
    args = parser.parse_args()

    if not args.input.is_file():
        parser.error(f"Video not found: {args.input}")
    if not args.weights.is_file():
        parser.error(f"VisDrone YOLO model not found: {args.weights}")
    fear_root = args.fear_root.expanduser().resolve()
    if not (fear_root / "model_training/config/fear_tracker.yaml").is_file():
        parser.error(f"FEARTracker checkout not found at {fear_root}")
    onnx_model = args.onnx_model.expanduser().resolve() if args.onnx_model and not args.checkpoint else None
    checkpoint = args.checkpoint.expanduser().resolve() if args.checkpoint else None
    if onnx_model and not onnx_model.is_file():
        parser.error(f"FEAR ONNX model not found: {onnx_model}")
    if not onnx_model and (checkpoint is None or not checkpoint.is_file()):
        parser.error("Supply --onnx-model or an existing --checkpoint")
    try:
        initial_box = load_initial_box(args.annotations) if args.annotations else None
    except (OSError, UnicodeError, csv.Error, ValueError) as exc:
        parser.error(f"{args.annotations}: {exc}")

    capture = cv2.VideoCapture(str(args.input))
    if not capture.isOpened():
        parser.error(f"Cannot open {args.input}")
    factory = partial(load_models, fear_root, checkpoint, onnx_model, args.device, str(args.weights))
    log_path = args.log or default_log_path()
    models = {"feartracker": str(onnx_model or checkpoint), "yolo": str(args.weights)}
    try:
        with EdgeLog(log_path, backend=f"fear-{args.device}", models=models) as log, EdgeTracker(
            inference_factory=factory, log=log, camera_compensation=args.camera_compensation,
            tracker_name=FEARAdapter.engine_name,
        ) as edge:
            replay = Replay(capture, edge, args.class_id, tracker_name="feartracker", tracker_label="FEAR")
            cv2.namedWindow("Edge tracking debug", cv2.WINDOW_NORMAL)
            replay.pause("start")
            replay.advance(step=True, seed_next=True, seed_box=initial_box)
            if args.fullscreen and replay.frame is not None:
                replay.display()
                cv2.waitKey(1)
                cv2.setWindowProperty("Edge tracking debug", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
            while True:
                replay.tick(monotonic())
                replay.display()
                key = cv2.waitKey(10) & 0xFF
                if key in (27, ord("q")) or cv2.getWindowProperty("Edge tracking debug", cv2.WND_PROP_VISIBLE) < 1:
                    break
                if key == ord(" "):
                    replay.resume() if replay.paused and not replay.message.startswith("Worker") else replay.pause()
                elif key == ord("n"):
                    replay.advance(step=True)
                elif key == ord("r") and replay.paused:
                    replay.advance(step=True, seed_next=True)
    finally:
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
