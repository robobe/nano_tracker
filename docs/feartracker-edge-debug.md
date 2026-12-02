# FEARTracker edge debug example

`examples/feartracker_edge_debug.py` runs FEARTracker as the primary visual tracker inside this project's edge pipeline. It combines a Kalman box estimator, VisDrone YOLO recovery, camera-motion compensation, and a frame-by-frame OpenCV debugger. Use it to inspect why tracking is accepted, rejected, lost, and handed back from YOLO to FEAR.

The example reuses the edge pipeline's scheduling and recovery code. FEAR supplies the visual measurements. Kalman predicts the box between measurements and decides where YOLO should search after loss. YOLO only runs in recovery mode.

## Frame flow

```mermaid
flowchart TD
    A[Read video frame] --> B[Attach latest camera motion estimate]
    B --> C[Kalman predicts target box and uncertainty]
    C --> D[Publish current estimate]
    B --> E{Tracking state}
    E -->|Tracking or coasting| F[FEAR searches around Kalman box]
    E -->|Lost| G[YOLO searches a bounded crop around Kalman prediction]
    F --> H{Validate FEAR box and confidence}
    G --> I{Validate target detection}
    H -->|Accepted| J[Correct Kalman at measurement frame]
    H -->|Rejected| K[Count rejection or mark lost]
    I -->|Accepted| L[Use YOLO match to guide FEAR]
    I -->|Rejected| M[Keep Kalman prediction and try recovery again]
    L --> N[FEAR confirmation updates]
    N -->|Two fresh confirmations| O[Return to tracking]
    N -->|Rejected or stale| G
    J --> C
    K --> C
```

Each incoming frame gets a frame ID and capture timestamp. The application immediately publishes a Kalman estimate for that frame while a worker processes the newest available frame. The worker keeps one pending frame, replacing it with newer frames if inference falls behind. This lets output continue at the video input cadence while FEAR and YOLO run asynchronously.

### Tracking and loss

During normal tracking, FEAR receives the Kalman-predicted box as the center for its next search. Its classification confidence and box are checked before the estimator accepts the measurement. An accepted measurement corrects the Kalman state at the measurement frame's timestamp. A rejected measurement leaves the estimator to predict forward.

The pipeline reports `LOST / RECOVERY` when any configured loss condition is reached:

- Two consecutive rejected tracking updates.
- The newest accepted measurement is older than `MEASUREMENT_FRESHNESS_SECONDS` (currently 0.40 seconds).
- FEAR returns a recent, valid box with score at least `TRACKER_MIN_SCORE` (0.90) but tracker-to-Kalman IoU below `TRACKER_MIN_PREDICTION_IOU` (0.50).

One ordinary rejection reports `COASTING`; a second consecutive rejection reports `LOST`. A low-IoU disagreement can enter loss immediately. These values are defined in `nanotracker.edge_config`.

The debugger pauses when loss is first reported, so the next recovery frame is submitted when you press **N** or resume with **Space**. This makes it possible to inspect the transition one frame at a time.

### YOLO recovery and FEAR handoff

After loss, YOLO runs only on a crop centered around the Kalman prediction. The crop includes room for position uncertainty and expands toward the estimated direction of motion, while retaining margin behind the target. Its width and height are bounded relative to the frame. The magenta rectangle shows the crop; the arrow shows the estimated motion direction.

The detector's results are checked for the selected class and plausible box size. Candidate appearance is compared with the selected target using a small HSV color histogram. This is an inexpensive color cue, not a learned identity embedding, so visually similar vehicles can still be ambiguous. An accepted detector match corrects Kalman; when the appearance gate passes, it also reinitializes FEAR's template. The YOLO match does not by itself end the lost state.

FEAR must then produce two fresh accepted measurements to complete the handoff. A failed or stale confirmation sends the pipeline back to YOLO recovery. Once confirmed, the state returns to `TRACKING` and FEAR continues as the primary tracker.

## What the window shows

| Overlay | Meaning |
| --- | --- |
| Red | Current Kalman estimate for the displayed frame. |
| Orange | Most recent raw FEAR measurement. Its label includes the source frame because asynchronous inference can finish after later video frames are displayed. |
| Magenta | YOLO search crop and motion arrow. |
| Yellow | YOLO detection selected as a recovery candidate. |
| Cyan | FEAR measurement counted toward recovery confirmation. |
| Green | Completed FEAR handoff after confirmation. |
| Blue | Frame 0 annotation used to seed the selection, when an annotation CSV is supplied. |

The header reports the current frame, tracking state, playback state, and playback FPS. The decision line reports the latest inference engine, source frame, reason, and score. The bottom line summarizes the active loss conditions. `LOST / RECOVERY` means the estimator no longer trusts normal FEAR tracking; it does not necessarily mean the car is absent from the image.

## Controls

- **Space**: continue playback or pause it.
- **N**: submit one next frame while paused and wait for its inference outcome.
- **R**: choose a new target on the next frame while paused.
- **Q** or **Escape**: quit.

The Car1 and Car4 tasks open full screen, start on the first annotated frame, and start paused. They use `data/car1.mp4` with `data/car1.csv` or `data/car4.mp4` with `data/car4.csv`.

## Run

In VS Code, open **Tasks: Run Task** and choose one of:

- **Debug FEAR + Kalman + YOLO Car1 (CPU)**
- **Debug FEAR + Kalman + YOLO Car4 (CPU)**

Both tasks use FEAR-XS and the VisDrone YOLO ONNX model on CPU. The FEAR source checkout, dependencies, model, and VisDrone model must be prepared first. See [FEARTracker setup](feartracker-example.md) and [edge pipeline requirements](edge-video-tracking-pipeline-plan.md#requirements).

To run directly from the repository root:

```bash
uv run --no-sync python examples/feartracker_edge_debug.py \
  --fear-root third_party/FEARTracker \
  --onnx-model models/feartracker/FEAR-XS-NoEmbs.onnx \
  --input data/car1.mp4 \
  --weights models/visdrone/yolo11s-visdrone.onnx \
  --class-id 3 --annotations data/car1.csv --device cpu \
  --camera-compensation --fullscreen
```

Replace both `car1` paths with `car4` to run Car4. Omit `--annotations` to select the initial box interactively. Use `--checkpoint PATH` to run FEAR with its PyTorch checkpoint instead of the default ONNX model.

## Logs and limitations

Every run writes a timestamped JSON Lines log under `build/` by default. It records tracker/YOLO decisions, candidate rejection reasons, FEAR confidence, estimator comparison, recovery crop, and handoff count. Pass `--log PATH` to choose a different log file.

The preview does not save an output video. YOLO appearance validation uses color histograms and may confuse same-colored objects. The FEAR and detector thresholds are inherited from the shared edge-pipeline configuration; tune and validate them on the target device and footage before treating the debug results as operational performance.
