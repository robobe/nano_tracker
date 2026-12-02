# Car1 directional recovery plan

- Select the initial box visually on frame 0 and save it separately. Replay every variant with video and that seed. Open the annotation CSV only after recording every variant's boxes.
- Compare tracker-led search, current Kalman recovery, two-rejection recovery at normal crop size, and two-rejection recovery with expansion coefficients of two and four.
- Show the Kalman prediction on the first rejection. Give NanoTracker one more attempt in its own search area. After two consecutive rejections, search around the incoming frame's prediction.
- Add the selected coefficient times the larger position standard deviation to the normal recovery side, up to twice the normal side. When speed exceeds twice its directional standard deviation, shift the crop forward by half the added side along the velocity. Retain the confidence and two-reference appearance checks.
- Score all annotated frames after initialization. Require IoU of at least 0.50 on every annotated frame through frame 876. Report the first miss, longest miss, final IoU and processing FPS. Review both annotation gaps visually.
- Apply the simplest passing variant to Car1. If none passes, retain the current recovery behavior and report the measured failures. Car1's GUI must start from a manual frame-0 selection.
