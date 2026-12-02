# Car1 frame 344 recovery report

## What the screenshot shows

The red box is the published Kalman prediction. The magenta rectangle is the crop actually sent to YOLO and the arrow shows the image velocity that extended it. At frame 344 the filter still predicted motion to the right and slightly up, about (+27.5, −7.8) pixels per second. The car had turned left and up around the roundabout. NanoTracker's boxes at frames 341 and 342 were already moving left, but both failed the motion gate and could not correct the filter.

The original crop was (969, 355, 125, 192) in video pixels, in x, y, width, height order. The annotated car was (931, 427, 33, 31). Its right edge was x=964, five pixels outside the crop. YOLO returned no detections from this crop.

## Implemented fix

1. Run the bounded forward crop first. If it is empty or returns no eligible match, try one crop centered on the latest valid NanoTracker box that exceeded the score threshold but failed the motion gate before loss. The hint expires on the configured freshness interval, 0.4 seconds by default, and never updates Kalman directly.
2. Pad the hint crop to 1.5 times the candidate box dimensions and apply the same 35% frame limit per axis. Require the existing appearance check and ambiguity check. Keep an ambiguous primary decision as a rejection.
3. After an appearance match on the fallback crop, reinitialize NanoTracker and restart Kalman from the detector box with zero velocity. Keep publishing the lost state until two fresh NanoTracker confirmations. The debugger labels this crop **YOLO fallback crop** and the JSONL decision retains the original attempt under `primary_search`.

## Replay results

I reconstructed the exact frame 344 Kalman state and NanoTracker template from the screenshot run, then ran the real VisDrone ONNX detector on the original frame. The original crop again returned no match. The fallback searched (924, 419, 88, 142) and returned (930.1, 425.2, 33.4, 31.8), with detector confidence 0.759, appearance score 0.620, and 0.875 intersection over union (IoU) against the annotated car.

I also replayed the inference frame schedule from the screenshot trace up to frame 344, including its initial box, and stepped every frame from 344 through 380. NanoTracker ran on CUDA and YOLO on CPU. I used annotations only to score the results.

| Variant | Frame 344 | First published `tracking` after 344 | Mean red box IoU, frames 344–380 |
| --- | --- | --- | --- |
| Forward crop only | No match | 363, on a box with no overlap with the target | 0.000 |
| Fallback crop with the old Kalman motion | Correct match, frame 345 confirmation rejected | 349 | 0.037 |
| Fallback crop with Kalman reinitialized | Correct match, confirmations at 345 and 346 | 347 | 0.074 |

The final variant resolves the screenshot's recovery miss. It still drifts later. At frame 351 NanoTracker proposed x=912 near the annotated x=913 with a score of 0.9995, and the motion gate rejected it. At frame 352 the gate accepted a proposal at x=876 while the annotated car was at x=919. The reported status was back to `tracking` at frame 353, but by frame 360 the red box had no overlap with the target. The status reports accepted measurements, so it cannot establish object identity.

For the next experiment, compare appearance on a high score motion rejection and the next proposed box before accepting either. Use the frame 351 and 352 pair to check whether the rule accepts the turn and catches the wrong follow-up. Keep the same annotations for evaluation and repeat on other turns before tuning the gate globally.

Frame 344 took about 64 ms with the primary crop alone and 166 ms with the final fallback and reseed in this local replay. These are individual timings. The extra YOLO call runs in the inference worker. I ran 17 unit tests and all passed. This replay ended at frame 380 and did not measure 30 Hz performance on the edge device.

Local traces are in `build/car1-frame344-baseline.jsonl`, `build/car1-frame344-fixed.jsonl` (fallback only), and `build/car1-frame344-reset.jsonl`.
