# FEARTracker debug demo plan

Add `examples/feartracker_debug.py`, a frame-by-frame GUI modeled on `edge_debug.py` but using the standalone FEARTracker adapter. It should play at the video's frame rate, pause and step one frame at a time, reseed with an ROI, show the FEAR box and frame/FPS state, and optionally start from the frame 0 annotation CSV. Use the existing FEAR ONNX model by default and allow CPU/CUDA selection. Add a VS Code Car1 task and document its controls. Validate CLI help, task JSON, syntax, and a brief CPU tracking run.
