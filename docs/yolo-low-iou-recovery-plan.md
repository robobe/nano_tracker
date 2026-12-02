# Enter YOLO recovery on low tracker–Kalman IoU

Compare each valid NanoTracker box with the Kalman prediction for its own inference frame while tracking or coasting. For a tracker score of at least 0.90, IoU strictly below 0.50 rejects the box and sends the next eligible job to YOLO. Keep the last accepted Kalman state and clear the suspect tracker hint. Expired results cannot trigger this transition.

Keep the ordinary score and motion gates, the camera-compensated prediction, and the existing lost-state recovery rules. Log the IoU and threshold with the decision. Verify the exact threshold, staleness, and the two NanoTracker confirmations after YOLO. Replay Car4 near the overhead sign and Car1 near the known low-overlap turns to measure the tradeoff.

## Replay results

The headless CUDA NanoTracker / CPU YOLO replays used camera compensation, the frame-zero annotation as seed, 10 FPS source timestamps, and one completed inference job per submitted frame. Later annotations were used only to measure overlap. The reviewed captures ended at frame 150 for Car4 and 475 for Car1.

| Clip | Low-IoU result | Next YOLO decision | What followed |
| --- | --- | --- | --- |
| Car4 | Frame 134, IoU 0.388, tracker box had zero overlap with the car | Frame 135, no eligible match | NanoTracker confirmed two wrong boxes and reported tracking again at 138. The prediction already drifted by frame 133. The comparison run without the IoU trigger also ran YOLO at 135. |
| Car1 | Frame 132, IoU 0.429, tracker box overlapped car at 0.93 IoU | Frame 133, no eligible match | NanoTracker reacquired the car at 134–135 and reported tracking at 136. |
| Car1 | Frame 350, IoU 0.395, tracker box overlapped car at 0.86 IoU | Frame 351, no eligible match | NanoTracker reacquired the car at 352–353 and reported tracking at 354. |
| Car1 | Frame 456, IoU 0.275, tracker box overlapped car at 0.78 IoU | Frame 457, accepted a box with 0.26 IoU against the car | Recovery confirmed a poor match and the trigger fired again at 460 and 465. |

The trigger rejects discrepancies and starts recovery as designed. It can reject good measurements and can miss early drift while the two boxes still overlap. It does not establish that the recovered box belongs to the car. Local traces are under `build/iou-recovery-*.jsonl`.
