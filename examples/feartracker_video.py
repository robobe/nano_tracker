"""Run the official FEARTracker on a video and display its bounding box."""

import argparse
import collections
from collections.abc import Mapping
import os
import sys
from pathlib import Path

import cv2
import numpy as np


def load_tracker(fear_root, checkpoint, device, onnx_model=None):
    sys.path.insert(0, str(fear_root))
    os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
    if not hasattr(collections, "Mapping"):
        # The pinned Mobile Vision source still refers to this Python 3.7 alias.
        collections.Mapping = Mapping
    if device == "cpu":
        # FEAR's device helper selects CUDA whenever it is visible.
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    try:
        import torch
        from hydra import compose, initialize_config_dir
        from hydra.utils import instantiate
    except ImportError as exc:
        raise RuntimeError(
            "FEARTracker dependencies are missing. See its requirements and setup in "
            "https://github.com/PinataFarms/FEARTracker"
        ) from exc

    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but PyTorch CUDA is unavailable")

    config_dir = fear_root / "model_training" / "config"
    with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        config = compose("fear_tracker", overrides=["model.pretrained=false"])

    if onnx_model is None:
        model = instantiate(config.model).to(device).eval()
        checkpoint_data = torch.load(checkpoint, map_location=device)
        weights = {
            key[len("model."):]: value
            for key, value in checkpoint_data["state_dict"].items()
            if key.startswith("model.")
        }
        if not weights:
            raise RuntimeError(f"No model weights found in checkpoint: {checkpoint}")
        model.load_state_dict(weights, strict=True)
    else:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError("ONNX Runtime is required for --onnx-model") from exc
        available = ort.get_available_providers()
        if device == "cuda" and "CUDAExecutionProvider" not in available:
            raise RuntimeError("ONNX Runtime CUDA provider is unavailable")
        providers = (["CUDAExecutionProvider", "CPUExecutionProvider"] if device == "cuda"
                     else ["CPUExecutionProvider"])
        session = ort.InferenceSession(str(onnx_model), providers=providers)
        from model_training.utils.constants import (
            TARGET_CLASSIFICATION_KEY,
            TARGET_REGRESSION_LABEL_KEY,
        )

        class ONNXModel:
            def __init__(self):
                self.template = None

            def get_features(self, template):
                self.template = template.detach().cpu().numpy()
                return None

            def track(self, search, _template_features):
                regression, classification = session.run(
                    ["regression_map", "classification_map"],
                    {"template": self.template, "search": search.detach().cpu().numpy()},
                )
                return {
                    TARGET_REGRESSION_LABEL_KEY: torch.as_tensor(regression, device=device),
                    TARGET_CLASSIFICATION_KEY: torch.as_tensor(classification, device=device),
                }

        model = ONNXModel()

    cuda_id = 0 if device == "cuda" else "cpu"
    return instantiate(config.tracker, model=model, cuda_id=cuda_id)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fear-root", type=Path, required=True,
                        help="Path to a checkout of PinataFarms/FEARTracker")
    parser.add_argument("--checkpoint", type=Path,
                        help="FEAR checkpoint (defaults to FEAR-XS-NoEmbs.ckpt in the checkout)")
    parser.add_argument("--onnx-model", type=Path,
                        help="Use an exported FEAR ONNX model instead of PyTorch")
    parser.add_argument("--video", type=Path, default=Path("data/car1.mp4"))
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()

    fear_root = args.fear_root.expanduser().resolve()
    checkpoint = (args.checkpoint or fear_root / "evaluate/checkpoints/FEAR-XS-NoEmbs.ckpt")
    checkpoint = checkpoint.expanduser().resolve()
    onnx_model = args.onnx_model.expanduser().resolve() if args.onnx_model else None
    if not (fear_root / "model_training/config/fear_tracker.yaml").is_file():
        parser.error(f"FEARTracker checkout not found at {fear_root}")
    if onnx_model is None and not checkpoint.is_file():
        parser.error(f"Checkpoint not found: {checkpoint}")
    if not args.video.is_file():
        parser.error(f"Video not found: {args.video}")
    if onnx_model is not None and not onnx_model.is_file():
        parser.error(f"ONNX model not found: {onnx_model}")

    try:
        tracker = load_tracker(fear_root, checkpoint, args.device, onnx_model)
    except (ImportError, RuntimeError, KeyError, OSError, ValueError) as exc:
        parser.error(str(exc))

    capture = cv2.VideoCapture(str(args.video))
    ok, frame = capture.read()
    if not ok:
        capture.release()
        parser.error(f"Cannot read the first frame from {args.video}")

    bbox = cv2.selectROI("FEARTracker: select target", frame, showCrosshair=True)
    cv2.destroyWindow("FEARTracker: select target")
    if bbox[2] <= 0 or bbox[3] <= 0:
        capture.release()
        cv2.destroyAllWindows()
        return

    import torch

    with torch.no_grad():
        tracker.initialize(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), np.asarray(bbox))
        frame_id = 0
        while True:
            view = frame.copy()
            x, y, width, height = map(int, tracker.tracking_state.bbox)
            cv2.rectangle(view, (x, y), (x + width, y + height), (0, 255, 0), 2)
            runtime = "ONNX" if onnx_model else "PyTorch"
            cv2.putText(view, f"FEARTracker {runtime} | {args.device.upper()} | Frame {frame_id} | Q: quit",
                        (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            cv2.imshow("FEARTracker", view)
            if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                break
            ok, frame = capture.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            tracker.update(rgb)
            frame_id += 1

    capture.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
