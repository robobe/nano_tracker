# Car1 30 FPS video conversion plan

Convert `data/car1.mp4` from 10 FPS to a new 30 FPS video at the same resolution and duration. Duplicate each source frame three times so playback and frame timestamps run at 30 Hz without inventing intermediate motion. Save the result as `data/car1_30fps.mp4`, preserve the original, then verify output frame rate, frame count, and duration with `ffprobe`. Add a VS Code task that runs the existing full-screen CUDA NanoTracker/YOLO debug pipeline on this converted video, using the Car1 frame 0 annotation for initialization.
