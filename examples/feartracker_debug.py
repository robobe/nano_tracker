"""Pause, step, and inspect FEARTracker on a local video."""

import argparse
import csv
from collections import deque
from math import isfinite
from pathlib import Path
from time import monotonic

import cv2
import numpy as np

from feartracker_video import load_tracker


WINDOW = "FEARTracker debug"


def load_boxes(path):
    if path is None:
        return {}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"frame", "x", "y", "width", "height"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError("annotations need frame,x,y,width,height columns")
        return {int(row["frame"]): np.array([float(row[k]) for k in ("x", "y", "width", "height")])
                for row in reader}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fear-root", type=Path, default=Path("third_party/FEARTracker"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--onnx-model", type=Path, default=Path("models/feartracker/FEAR-XS-NoEmbs.onnx"))
    parser.add_argument("--video", type=Path, default=Path("data/car1.mp4"))
    parser.add_argument("--annotations", type=Path, help="optional CSV for ground-truth overlay and initial box")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--fullscreen", action="store_true")
    args = parser.parse_args()

    try:
        boxes = load_boxes(args.annotations)
    except (OSError, csv.Error, ValueError, KeyError) as exc:
        parser.error(str(exc))
    capture = cv2.VideoCapture(str(args.video))
    if not capture.isOpened():
        parser.error(f"Cannot open {args.video}")
    ok, frame = capture.read()
    if not ok:
        capture.release()
        parser.error(f"Cannot read the first frame from {args.video}")

    fear_root = args.fear_root.expanduser().resolve()
    model = args.onnx_model.expanduser().resolve() if args.onnx_model else None
    checkpoint = args.checkpoint.expanduser().resolve() if args.checkpoint else None
    try:
        tracker = load_tracker(fear_root, checkpoint, args.device, model)
    except (ImportError, RuntimeError, KeyError, OSError, ValueError) as exc:
        capture.release()
        parser.error(str(exc))

    initial = boxes.get(0)
    if initial is None:
        initial = cv2.selectROI(WINDOW, frame, showCrosshair=True, fromCenter=False)
    if min(initial[2:]) <= 0:
        capture.release()
        cv2.destroyAllWindows()
        return

    import torch

    def seed(image, box):
        tracker.initialize(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), np.asarray(box))

    with torch.no_grad():
        seed(frame, initial)
        frame_id = 0
        fps = capture.get(cv2.CAP_PROP_FPS)
        interval = 1 / (fps if isfinite(fps) and fps > 0 else 30)
        times = deque(maxlen=8)
        paused = True
        message = "Paused | Space play, N step, R reseed, Q quit"
        next_due = monotonic()
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        if args.fullscreen:
            cv2.setWindowProperty(WINDOW, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

        while True:
            now = monotonic()
            step = False
            if not paused and now >= next_due:
                step = True
                next_due = max(next_due + interval, now)
            if step:
                ok, next_frame = capture.read()
                if not ok:
                    paused = True
                    message = "End of video"
                else:
                    frame = next_frame
                    frame_id += 1
                    tracker.update(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    times.append(now)
                    message = "Playing"

            box = np.asarray(tracker.tracking_state.bbox).astype(int)
            view = frame.copy()
            x, y, width, height = box
            cv2.rectangle(view, (x, y), (x + width, y + height), (0, 255, 0), 2)
            cv2.putText(view, "FEAR result", (x, max(20, y - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                        .6, (0, 255, 0), 2)
            if frame_id in boxes:
                x, y, width, height = boxes[frame_id].astype(int)
                cv2.rectangle(view, (x, y), (x + width, y + height), (255, 0, 0), 2)
                cv2.putText(view, "Ground truth", (x, max(20, y - 8)), cv2.FONT_HERSHEY_SIMPLEX,
                            .6, (255, 0, 0), 2)
            measured_fps = round((len(times) - 1) / (times[-1] - times[0])) if len(times) > 1 and times[-1] > times[0] else 0
            state = "playing" if not paused else "paused"
            cv2.putText(view, f"Frame {frame_id} | {state} | FPS {measured_fps:03d} | Space Play/Pause  N Step  R Reseed  Q Quit",
                        (12, 26), cv2.FONT_HERSHEY_SIMPLEX, .58, (255, 255, 255), 2)
            cv2.putText(view, message, (12, 52), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 2)
            cv2.imshow(WINDOW, view)
            key = cv2.waitKey(10) & 0xFF
            if key in (27, ord("q")) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key == ord(" "):
                paused = not paused
                times.clear()
                next_due = monotonic()
                message = "Playing" if not paused else "Paused"
            elif key == ord("n") and paused:
                step = True
                ok, next_frame = capture.read()
                if ok:
                    frame = next_frame
                    frame_id += 1
                    tracker.update(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    message = "Stepped one frame"
                else:
                    message = "End of video"
            elif key == ord("r") and paused:
                roi = cv2.selectROI(WINDOW, frame, showCrosshair=True, fromCenter=False)
                if min(roi[2:]) > 0:
                    seed(frame, roi)
                    message = "Tracker reseeded on current frame"

    capture.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
