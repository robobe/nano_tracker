# NanoTracker search area

| Bounding box | GUI color | OpenCV BGR | What it shows |
| --- | --- | --- | --- |
| Final result | Red | `(0, 0, 255)` | Drawn above the other boxes. Uses NanoTracker’s result during normal tracking and the Kalman prediction when recovery starts or a measurement is rejected by the disagreement check. |
| Tracker result | Green | `(0, 255, 0)` | NanoTracker’s predicted target box on the current frame. On frame 0, this is the initial target box. |
| Ground truth | Blue | `(255, 0, 0)` | The annotation for the current frame from the CSV.  |
| Search area | Orange | `(0, 165, 255)` | The square crop NanoTracker used to look for the target on the current frame. The first search runs on frame 1. |
| Kalman-guided search area | Cyan | `(255, 255, 0)` | The crop used when searching from the Kalman prediction during recovery. |
| Original search area | Magenta | `(255, 0, 255)` | Where the search crop would have been before drone-motion compensation. Shown when compensation moves the crop. |
| Kalman estimate | Yellow | `(0, 255, 255)` | The filtered box after incorporating the current tracker result, or the prediction if the result is rejected or it fails the tracker-score or appearance gate. |

The **Bounding box overlays** legend has a checkbox for each color. Changes apply to the displayed frame immediately, including while paused.

The Kalman filter tracks the box center, square root of its area, and width-to-height ratio, plus a per-frame velocity for each. It reconstructs the width as `size × sqrt(ratio)` and the height as `size / sqrt(ratio)`.

## How NanoTracker sizes and positions the crop

The tracker keeps a target center `(cx, cy)` and target size `(w, h)` in source-video pixels. For an initial annotation `(x, y, w, h)`, it sets the center to `(x + (w − 1) / 2, y + (h − 1) / 2)`. On each subsequent frame it uses the center and size it holds **before** running inference on that frame.

```text
context = 0.5 × (w + h)
template_side = sqrt((w + context) × (h + context))
search_side = round(template_side × 255 / 127)
left = floor(cx − search_side / 2)
top  = floor(cy − search_side / 2)
search_box = (left, top, search_side, search_side)
```

The context term adds surrounding image area. The ratio `255 / 127` expands the template footprint to the search footprint, using the model’s search and template input sizes. The resulting crop is axis-aligned. If it extends outside the frame, the missing pixels are filled with the mean color calculated from the initialization frame. The crop is resized to `255 × 255` before inference.

NanoTracker scores candidate target boxes inside this crop, then updates its center and size for the next frame. The orange overlay uses the crop coordinates saved before that update, so it can be offset from the green result.

## Car4 example

Frame 0 in [car4.csv](../data/car4.csv) provides the initial box `(795, 489, 25, 45)`. The center is `(807, 511)`, the context is `35`, and the template side is `sqrt(60 × 80) ≈ 69.28` pixels. The first search side rounds to `139` pixels. With compensation off, the orange box on frame 1 is **`(737, 441, 139, 139)`** in source-video pixels.

## Drone-motion compensation

Drone-motion compensation starts off in Car4. Use **Compensate drone motion** to enable it. The GUI estimates how background points moved from the previous frame to the current frame. It excludes the tracked object and its immediate surroundings, filters optical-flow matches, and fits a rigid 2D transform from the inliers.

In homogeneous coordinates the mapping is `[x′, y′, 1] = H × [x, y, 1]`, with column vectors:

```text
H = [ cos θ  −sin θ  tx ]
    [ sin θ   cos θ  ty ]
    [ 0       0      1  ]
```

For example, a 90° rotation about the origin followed by translation `(100, 20)` maps a center at `(30, 40)` to `(60, 50)`. A 60-pixel search crop would move from top-left `(0, 10)` to `(30, 20)` geometrically. That shift exceeds half the crop side, so the GUI would reject it and keep the original position. Smaller accepted shifts move the orange crop without resizing or rotating it.

Weak fits, projections outside the frame, and shifts greater than half the search side fall back to the original center. The estimate represents apparent background motion in image pixels. Drone translation can cause parallax, and zoom can leave residual motion. Kalman correction is disabled while compensation is enabled.

## Tracker score

For each candidate in the search crop, the model head outputs two logits, one for background and one for the target. NanoTracker applies a two-class softmax to get the target score:

```text
target_score = exp(target_logit) / (exp(background_logit) + exp(target_logit))
```

The implementation computes this in log space for numerical stability. For example, background and target logits of `0` and `2` give a target score of about `0.881`.

To choose a candidate, NanoTracker penalizes large changes in box scale or aspect ratio, then blends that result with a cosine window that favors candidates near the search center:

```text
penalty = exp(-0.138 × (scale_penalty × ratio_penalty − 1))
ranking_score = 0.545 × penalty × target_score + 0.455 × window_value
```

The scale and aspect-ratio penalties are each 1 when the respective quantity matches the previous box and increase as the candidate departs from it in either direction. The candidate with the highest ranking score wins. The frame displays that candidate’s original softmax score as **Tracker score**, rounded to three decimals. Ground-truth IoU is calculated separately from the predicted box and CSV annotation.

### Kalman appearance gate

Kalman accepts a measurement only when the tracker score is at least `0.90` and the appearance similarity passes either reference cutoff, subject to the existing disagreement check. The tracker extracts backbone features from a template-sized crop around the reported box and computes cosine similarity between the flattened features and two appearance references. The original reference passes at `0.65` and the recent reference passes at `0.75`. Updating the recent reference requires a tracker score of at least `0.95`, center normalized innovation squared (NIS) at most `50`, and similarity of at least `0.75` to the original or `0.80` to the recent reference. Each update blends in 20% of the candidate features. NanoTracker's template used for search stays fixed. When a measurement fails a gate, the yellow box continues on Kalman's prediction.

During normal tracking, appearance is checked every third frame. Kalman predicts on the intervening frames and incorporates only verified boxes. A tracker score below `0.90` or a failed appearance check starts recovery. Starting on the next frame, NanoTracker takes both the search center and the width and height used in the search-size formula from the current Kalman prediction, subject to the tracker’s frame bounds. It keeps the original appearance template. The orange box on the loss frame shows the crop that was used before the rejection. Each score-qualified recovery candidate gets an appearance check. The HUD shows **reacquiring** until a candidate passes both gates. The Kalman-guided search takes precedence over drone-motion compensation during recovery.

These cutoffs were evaluated on Car1 and Car4. They have not been validated on other clips.

See the [GUI implementation](../examples/nanotracker_gui.py) for the crop, scoring, and overlay code.

The GUI pauses on the first rejected frame of each loss episode and reports the reason. **Step frame** advances once while staying paused. **Play** continues through recovery. The cyan crop shows where NanoTracker searched using the yellow Kalman prediction.
