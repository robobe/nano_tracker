# Car4 Kalman recovery plan

- Compare the foreground peak gap around the first Car4 failure with the appearance gate.
- Check appearance every third frame during normal tracking and on score-qualified recovery frames. Let Kalman predict between approved measurements.
- After a gate rejection, use Kalman's next predicted box to recenter NanoTracker's search without replacing its initial template. Verify appearance before leaving recovery.
- Compare recovery frame, box IoU, appearance checks and processing FPS on the same CUDA replay.
