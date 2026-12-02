# FEARTracker simple video example plan

Create `examples/feartracker_video.py` as a small, interactive single-object tracking demo built on the official FEARTracker checkout and checkpoint. Stream `data/car1.mp4` frame by frame, select the target ROI in frame 0, convert OpenCV BGR frames to the RGB arrays expected by FEAR, and show the resulting bounding box in a live OpenCV window. Let the user choose CPU or CUDA, with CPU as the default for a simple setup. Keep FEAR/Mobile Vision source external and download its checkpoint to the ignored `models/feartracker/` directory.

Add a VS Code task to run the Car1 CPU example with `uv run --no-sync` and the current workspace `.venv`. Document source checkouts, the downloaded checkpoint, the `requirements-fear.txt` dependencies, and GUI OpenCV restoration in the README. Validate the task JSON, checkpoint checksum, and CPU inference in the current environment.
