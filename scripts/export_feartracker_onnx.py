"""Export FEAR-XS to a fixed-shape ONNX graph and verify CPU parity."""

import argparse
import inspect
import os
import sys
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fear-root", type=Path, default=Path("third_party/FEARTracker"))
    parser.add_argument("--checkpoint", type=Path,
                        default=Path("models/feartracker/FEAR-XS-NoEmbs.ckpt"))
    parser.add_argument("--output", type=Path,
                        default=Path("models/feartracker/FEAR-XS-NoEmbs.onnx"))
    args = parser.parse_args()

    fear_root = args.fear_root.expanduser().resolve()
    checkpoint = args.checkpoint.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if not (fear_root / "model_training/config/fear_tracker.yaml").is_file():
        parser.error(f"FEARTracker checkout not found: {fear_root}")
    if not checkpoint.is_file():
        parser.error(f"FEAR checkpoint not found: {checkpoint}")

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
    try:
        import onnx
        import onnxruntime as ort
        import torch
        from torch import nn
        from feartracker_video import load_tracker
    except ImportError as exc:
        parser.error(f"Missing ONNX export dependency: {exc}. Install ONNX and ONNX Runtime in .venv.")

    tracker = load_tracker(fear_root, checkpoint, "cpu")
    from model_training.utils.constants import (
        TARGET_CLASSIFICATION_KEY,
        TARGET_REGRESSION_LABEL_KEY,
    )

    class TrackingGraph(nn.Module):
        def __init__(self, network):
            super().__init__()
            self.network = network

        def forward(self, template, search):
            outputs = self.network((template, search))
            return outputs[TARGET_REGRESSION_LABEL_KEY], outputs[TARGET_CLASSIFICATION_KEY]

    graph = TrackingGraph(tracker.net.cpu().eval())
    torch.manual_seed(7)
    template = torch.randn(1, 3, 128, 128)
    search = torch.randn(1, 3, 256, 256)
    temporary = output.with_suffix(output.suffix + ".part")
    export_options = dict(
        input_names=["template", "search"],
        output_names=["regression_map", "classification_map"],
        opset_version=17,
        do_constant_folding=True,
    )
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_options["dynamo"] = False

    try:
        with torch.no_grad():
            expected = graph(template, search)
        output.parent.mkdir(parents=True, exist_ok=True)
        torch.onnx.export(graph, (template, search), str(temporary), **export_options)
        onnx.checker.check_model(str(temporary))
        session = ort.InferenceSession(str(temporary), providers=["CPUExecutionProvider"])
        actual = session.run(None, {"template": template.numpy(), "search": search.numpy()})
        for torch_output, onnx_output in zip(expected, actual):
            np.testing.assert_allclose(torch_output.cpu().numpy(), onnx_output, rtol=1e-4, atol=1e-5)
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)

    print(f"Exported and verified FEAR-XS ONNX at {output}")


if __name__ == "__main__":
    main()
