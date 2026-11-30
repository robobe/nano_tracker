# NanoTracker search area

| Bounding box | GUI color | OpenCV BGR | What it shows |
| --- | --- | --- | --- |
| Tracker result | Green | `(0, 255, 0)` | NanoTracker’s predicted target box on the current frame. On frame 0, this is the initial target box. |
| Ground truth | Blue | `(255, 0, 0)` | The annotation for the current frame from the CSV. The **Show ground truth** checkbox controls this overlay. |
| Search area | Orange | `(0, 165, 255)` | The square crop NanoTracker used to look for the target on the current frame. The first search runs on frame 1. |

The optional Kalman estimate uses yellow `(0, 255, 255)` and is hidden by default in Car4 mode.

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

Frame 0 in [car4.csv](../data/car4.csv) provides the initial box `(795, 489, 25, 45)`. The center is `(807, 511)`, the context is `35`, and the template side is `sqrt(60 × 80) ≈ 69.28` pixels. The first search side rounds to `139` pixels. On frame 1, the orange box is **`(737, 441, 139, 139)`** in source-video pixels.

See the [GUI implementation](../examples/nanotracker_gui.py) for the crop and overlay code.
