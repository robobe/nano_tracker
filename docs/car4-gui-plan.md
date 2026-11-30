# Car4 GUI plan

- Add a Car4 preset to the existing annotation GUI. Open the bundled video and seed the tracker from the CSV entry for frame 0.
- Start playback after ONNX Runtime warms up and reuse the tracking and ground-truth overlays. Refresh the displayed frame when the ground-truth checkbox changes.
- Add a VS Code task with a play icon and document how to launch it.
- Verify the frame 0 seed, playback and the ground-truth checkbox using the bundled video.
