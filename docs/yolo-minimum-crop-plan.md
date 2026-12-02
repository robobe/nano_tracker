# Minimum YOLO search size and uncertainty growth

Use twice the latest reliably accepted NanoTracker width and height as the minimum primary crop size. Initialize from the seed and freeze the reference throughout recovery. Keep the frame cap at 35% per axis and clip the crop to the image.

Allocate three position standard deviations on both sides of the predicted box, then use remaining room for the existing 70/30 directional margin. If needed, pad evenly to the minimum. The hint retry keeps its existing symmetric geometry. Check all YOLO candidates against the frozen reference before appearance scoring. Require each dimension to be between 0.25 and 4 times the reference and area to be at least 15% of it.

Verify geometry, reference updates, and candidate gating in unit tests. Replay Car1 near frames 344 and 790–844 and Car4 near the overhead sign. Compare crop coverage and handoff accuracy against annotations used only for evaluation.

## Validation results

All 29 unit tests passed. I reapplied the crop logic to the recorded Kalman states so the comparison uses the same position, uncertainty, velocity, and last accepted tracking measurements. I also ran the actual detector on the new crops with the recorded working template.

| Car1 frame | Old crop | New crop | Annotated car coverage, old to new | Result with new crop |
| --- | --- | --- | --- | --- |
| 793 | 92 × 67 | 448 × 178 | 0% to 95% | YOLO returned a candidate that failed the appearance check |
| 803 | 86 × 63 | 448 × 193 | 2% to 100% | Accepted the car at 0.919 IoU |
| 820 | 79 × 68 | 282 × 188 | 0% to 100% | Accepted the car at 0.967 IoU |
| 844 | 26 × 25 | 251 × 177 | 0% to 0% | Prediction had drifted too far right |

Feeding the original frame 820 tiny detection through the new gate rejected it before appearance scoring. Its area was 4.6% of the frozen reference. A separate recorded-state probe at frame 344 accepted the partly visible car with 0.887 IoU.

End-to-end replay used the recorded inference frame IDs and timestamps, with one completed inference job per submitted frame, CUDA NanoTracker, CPU YOLO, and camera compensation. The scheduler and camera worker could run at different wall-clock times from the original run, and changed decisions also changed later predictions. Car1 stayed in tracking at frame 344, but still drifted in the late interval. On its actual YOLO turn at frame 797, 66% of the car was inside the crop and YOLO returned no eligible match. Car4 lost the car around the sign and searched at frame 135 with 77% crop coverage. YOLO returned no eligible match, and the later NanoTracker confirmations did not overlap the car. These runs do not establish end-to-end recovery at the difficult passages.

Replay traces are in `build/yolo-minimum-crop-car1-1796196146323517225.jsonl` and `build/yolo-minimum-crop-car4-1796196171725682279.jsonl`. No edge hardware performance benchmark was run.
