# FEARTracker ONNX task plan

Extend the FEAR video example with an ONNX Runtime adapter that supplies the exported model's regression and classification maps to FEARTracker's existing Python postprocessing. Keep crop creation, normalization, confidence processing, box decoding, and tracking state in the official FEAR code. Change the Car1 VS Code task to pass `models/feartracker/FEAR-XS-NoEmbs.onnx` and label it as the ONNX run.

Validate the task JSON and run a CPU initialization/update smoke check using the exported graph and the current `uv` environment.
