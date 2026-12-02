# FEARTracker ONNX export plan

Export the FEAR-XS checkpoint with the official FEARTracker model definition as a fixed-shape ONNX graph. Inputs are normalized RGB template and search crops at 128×128 and 256×256, respectively. Outputs are the network's regression and classification maps; FEARTracker's crop generation, confidence/box decoding, and state update remain in Python.

Save the graph under ignored `models/feartracker/`. Validate the exported graph with ONNX checker and compare both outputs against the same PyTorch model on deterministic sample inputs before replacing the output file. Document the input/output contract and command. Run export with the project's existing `uv` environment.
