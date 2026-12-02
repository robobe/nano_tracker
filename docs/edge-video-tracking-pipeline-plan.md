# 30 Hz edge video tracking pipeline

The pipeline implements NanoTracker confirmation, a restartable inference worker, and recorded-video debugging. The verification section records earlier prototype measurements.

## Pipeline at a glance

- **Capture and select.** Submit each frame with its ID and capture timestamp. To start tracking, supply the selected object’s box and class on the matching frame.
- **Publish at camera rate.** Each submission returns one result. During acquisition the box is empty. Once initialized, Kalman predicts the box at each frame’s capture time, so a steady 30 FPS input gives 30 results per second even when inference takes longer than 33 ms.
- **Track the latest frame.** A single worker finishes its current job, then takes the newest pending frame. NanoTracker searches around the Kalman prediction. A valid box with a score of at least 0.90 must also pass the motion check to update the filter.
- **Recognize loss.** Kalman keeps predicting after a rejected measurement. A valid high score tracker result with tracker–prediction IoU below 0.50 can mark the target lost immediately. Otherwise two consecutive rejections or an accepted measurement older than the configured freshness limit mark the target lost.
- **Recover the target.** While lost, the worker alternates VisDrone YOLO and NanoTracker. YOLO searches a bounded crop around the predicted box, with 70% of the extra room along Kalman velocity and 30% behind it.
- **Confirm recovery.** An accepted YOLO box corrects Kalman at the source frame’s capture time and guides NanoTracker’s next search. The output stays `lost` until NanoTracker accepts a fresh measurement that also passes the recovery appearance check.
- **Detect stalled inference.** After 10 seconds of unfinished inference, publish `stalled` while the application restarts the inference worker. Frame results continue at the input cadence.

## Pipeline blocks and data flow

```mermaid
flowchart LR
    Camera --> Ingress["Timestamp and frame ID"]
    Seed["User-selected box or explicit seed"] --> Worker
    Ingress -.-> MotionSlot["Latest frame for camera motion"]
    MotionSlot --> Motion["Background translation and rotation worker"]
    Motion --> Pose["Latest completed camera pose"]
    Pose -.->|"Attach to frame without waiting"| Ingress
    Ingress --> Publish["Predict to capture time and project center into frame"]
    Ingress --> Latest["Latest pending frame"]
    Latest --> Worker["Single inference worker"]
    Worker -->|"Frame and predicted search box"| Nano["NanoTracker"]
    Worker -->|"YOLO recovery turn while lost"| Crop["Crop frame K around its Kalman prediction"]
    Crop -->|"Minimum size, uncertainty, and directional margin"| YOLO["VisDrone YOLO"]
    Nano --> Disagreement{"While tracking or coasting, is a valid high score box below 0.50 IoU?"}
    Disagreement -->|"Yes, within history window"| Lost["Hold Kalman state and mark lost"]
    Lost -->|"On the next inference frame"| Crop
    Disagreement -->|"No, or already recovering"| Validate["Validate measurement in frame K coordinates"]
    YOLO -->|"Add crop origin to each candidate box"| Map["Candidates in frame K coordinates"]
    Map --> Size["Check against frozen reference size"]
    Size --> Validate
    Validate --> Transform["Map accepted center into stabilized coordinates using pose K"]
    Transform --> History["Kalman history in stabilized coordinates"]
    History --> Publish
    History -->|"Accepted YOLO box corrects Kalman at K"| Search["Predict search box for the next inference frame"]
    Search --> FrameSearch["Project center, velocity, and uncertainty into inference frame"]
    FrameSearch --> Worker
```

### Block descriptions

- **Camera.** Supplies each frame to the application.
- **User-selected box or explicit seed.** Supplies the initial box and class on the matching frame. The worker uses the box to initialize NanoTracker’s template.
- **Timestamp and frame ID.** Tags each frame with an increasing ID and its capture time so measurements can be applied to the right frame.
- **Predict to capture time and return result.** Projects the latest committed Kalman state to the incoming frame’s timestamp and returns a result without waiting for inference.
- **Camera motion worker.** Reads a separate latest-frame slot that shares the copy already made at submission. At up to 12 capture samples per second it fits background translation and rotation on grayscale images resized to at most 320 pixels wide. It masks the target in both images and uses at most 80 feature points. The worker publishes only completed poses.
- **Latest completed camera pose.** Compose accepted transforms in capture order. When the fit fails or the gap exceeds 250 ms, hold the completed pose and use the newer image as the next matching reference. Reset on target reselection or inference worker restart. The pose attached at submission is used for both publication and inference for that frame.
- **Latest pending frame.** Holds one frame for inference. A newer submission replaces the waiting frame while the worker finishes its current job.
- **Single inference worker.** Takes the newest pending frame and runs NanoTracker or, on a recovery turn while lost, VisDrone YOLO.
- **NanoTracker.** Searches near the predicted box using the selected target’s template and returns a candidate box and score.
- **Crop frame K around its Kalman prediction.** Give uncertainty room on both sides, split the motion margin 70% along Kalman velocity and 30% behind it, and pad to twice the last reliable box dimensions when needed. Apply the frame cap and clip to the image.
- **VisDrone YOLO.** Searches the crop for detections and returns candidate boxes in crop coordinates.
- **Candidates in frame K coordinates.** Adds the crop’s top-left offset to each returned box so validation and Kalman use full-frame coordinates. Reject candidate size mismatches against the frozen reference before computing appearance.
- **Tracker–prediction disagreement.** Compare the NanoTracker box with the Kalman box for the same frame in image coordinates. If the box passes the score threshold but has IoU below 0.50, reject it, clear the tracker hint, and send the next eligible job to YOLO. Expired results cannot trigger this transition. The decision records `tracker_prediction_iou`, `tracker_prediction_iou_threshold`, and `tracker_prediction_iou_low` when the trigger fires.
- **Measurement validation and history.** Check the frame-space box, then map the accepted center through the inverse source-frame pose before correcting Kalman at the capture timestamp. The filter stores stabilized center and velocity. Project center, velocity and covariance back to image coordinates for search and publication. The rigid transform leaves area and aspect ratio as measured.
- **Predict search box for the next inference frame.** Projects the corrected state to the next selected frame’s capture time. NanoTracker uses this prediction to position its search.

## Tracking result message

`EdgeTracker.submit()` returns one immutable `TrackingResult` for each submitted frame. Once initialized, the output box is the Kalman prediction at that frame’s capture time, based on the latest committed state.

| Field | Type | Meaning |
| --- | --- | --- |
| `frame_id` | `int` | ID of the submitted frame this result describes. |
| `capture_time` | `float` | Capture timestamp of that frame in monotonic seconds, using the caller’s clock. |
| `target_id` | `int` | Selection identifier local to this `EdgeTracker` instance. It changes when the caller submits a new seed or resets the selection. |
| `box` | `BoundingBox \| None` | Estimated target box in full-frame pixels as `(x, y, width, height)`. The `x` and `y` coordinates refer to the top-left corner. It is `None` before initialization. During `lost` or `stalled`, any box is a prediction for display or diagnostics. |
| `status` | `str` | Current tracking state reported by `EdgeTracker`. See the state table below. |
| `measurement_frame` | `int \| None` | Source frame ID of the latest committed measurement or initialization seed. It can be older than `frame_id` because inference runs asynchronously. It is `None` during acquisition. |
| `measurement_age` | `float \| None` | Seconds from the source measurement’s capture time to this result’s `capture_time`. It is `None` during acquisition. |
| `position_std` | `tuple[float, float] \| None` | Kalman standard deviations of the predicted box center as `(sigma_x, sigma_y)` in pixels. Larger values mean greater position uncertainty. It is `None` during acquisition. |

| Status | When it is returned |
| --- | --- |
| `acquiring` | The worker has yet to initialize the current selection. |
| `tracking` | The latest committed state is within the freshness limit and there are no consecutive rejections. After loss, a fresh accepted NanoTracker measurement is required to return to this state. |
| `coasting` | One consecutive inference result was rejected and the latest committed state is still within the freshness limit. |
| `lost` | The rejection count reached its limit or the measurement age exceeded the freshness limit. Recovery stays in this state while a YOLO correction awaits NanoTracker confirmation. |
| `stalled` | An active inference job has been unfinished for at least `INFERENCE_STALL_SECONDS`. This takes precedence over the target states, including during initialization. |

If YOLO measures frame 303 and the worker commits that correction before frame 307 arrives, the result for frame 307 has `frame_id=307` and `measurement_frame=303` until a newer measurement is accepted. At steady 30 FPS, its measurement age is about 133 ms. The box and `position_std` describe the prediction at frame 307’s capture time.

## Frame flow and delayed measurement updates

```mermaid
flowchart TD
    Frame["Frame N arrives"] --> Attach["Attach latest completed pose to frame N"]
    Attach --> Predict["Predict stabilized state and project into frame N"]
    Predict --> Output["Return result N"]
    Attach --> Replace["Replace pending inference frame"]
    Replace --> Run["Process most recent eligible frame K"]
    Run --> Check{"Valid match for current target and within history window?"}
    Check -->|Yes| Stabilize["Map center using inverse pose attached to K"]
    Stabilize --> Correct["Correct at capture time K"]
    Correct --> Replay["Replay later accepted measurements if present"]
    Replay --> Commit["Commit snapshot for future frames"]
    Commit --> Next["Use predicted box on the next NanoTracker search"]
    Check -->|No| Drop["Discard result"]
```

### Flow step descriptions

- **Frame N arrives.** The application submits current frame N with its capture timestamp. The pipeline attaches the latest completed camera pose, which may be from an earlier frame.
- **Predict from latest committed state.** The output path reads the newest completed Kalman state and advances it to frame N’s capture time.
- **Return result N.** The caller receives the predicted box and tracking status for N. Before initialization, the result has an empty box and reports `acquiring`.
- **Replace pending inference frame.** Store frame N as the only waiting inference frame.
- **Process most recent eligible frame K.** The worker takes the latest frame available when it becomes free. Frames can continue arriving while K is in flight.
- **Valid match for current target and within history window?** The result must pass the matching gates, belong to the current selection, and arrive within the allowed measurement age.
- **Correct at capture time K.** Map the measurement center with the inverse of frame K’s attached pose, then apply it at K’s timestamp. Newer camera poses do not alter the earlier measurement.
- **Replay later accepted measurements if present.** Reapply later measurements in capture order if they already exist. The single worker completes jobs in order, so in this pipeline a measurement arrives late relative to published results. Later measurements would already be in history only if another measurement source were introduced.
- **Commit snapshot for future frames.** Make the updated state available to subsequent submissions. Previously returned results stay fixed.
- **Use predicted box on the next NanoTracker search.** Advance the updated state to the next inference frame and use the resulting box to guide NanoTracker.
- **Discard result.** Skip the Kalman correction. Subsequent frames can still receive predictions from the latest accepted state.

Acquisition starts when the caller submits a user-selected box or an explicit annotation seed with its matching frame and class. Until then the pipeline publishes `acquiring` results with empty boxes. VisDrone YOLO runs only after the selected target is marked lost. NanoTracker owns the selected appearance template. Reject unrelated or ambiguous YOLO recovery candidates using class, appearance and Kalman motion uncertainty.

Coast following one ordinary rejection. A fresh low-IoU disagreement enters recovery immediately. After two consecutive rejected inference jobs or excessive measurement age, alternate YOLO and NanoTracker recovery. Use a configured freshness threshold based on the healthy measurement interval. Continue returning estimates during loss. Tag work with the selection generation, and bound pending frames and history. Correct delayed results at capture time. Already returned outputs remain immutable.

On each YOLO turn, start with the predicted box in frame K. Add three position standard deviations on each side first. Spend any remaining room on the motion margin, capped at twice the predicted dimension. Split this margin 70% along motion and 30% behind, or evenly on stationary axes. Pad evenly if the crop is still below twice the last reliable NanoTracker box width or height. The 35% frame cap per axis takes priority, and clipping at the image boundary can reduce the resulting crop. The reference starts at the seed, refreshes only after an accepted NanoTracker update during tracking or coasting, and stays fixed during recovery and confirmation. Log `search_minimum_size`, `search_uncertainty_margin`, `search_lead`, `search_trail`, and the actual `search_crop`.

If the primary search yields no eligible match or is empty, retry once around a fresh NanoTracker hint rejected by the motion gate before loss. The hint crop remains symmetric at 1.5 times the hint dimensions, subject to the same frame cap. An appearance match on this retry restarts Kalman from the detection with zero velocity, and the two NanoTracker confirmations still apply.

The recovery appearance gate is 0.40, lowered from 0.65 after reviewing Car1 recovery candidates. A test at 0.35 reduced the mean IoU substantially, so keep 0.40 until further validation supports another value. Before appearance scoring, require each YOLO box dimension to be between one quarter and four times the frozen reference dimension and its area to be at least 15% of the reference area. Apply this check to both crops and log `size_gate_failed` with the width, height, and area ratios. Detections that pass the size check can still override the full motion gate through appearance, with the normal appearance gap required when multiple candidates pass. If appearance rejects the only class-matching, motion-gated detection and its detector confidence is at least 0.70, accept it as a unique high-confidence recovery candidate. Every YOLO candidate is included in the diagnostic decision with its box, class, detector score, appearance score when evaluated, and rejection reason. When a candidate passes the appearance gate, initialize NanoTracker from that verified box so it can track the recovered appearance. A detector-confidence-only fallback does not replace the NanoTracker template.

The Kalman state has seven values and a 7 × 7 covariance matrix.

| State | Description | Source |
| --- | --- | --- |
| $c_x$ | Horizontal box center in pixels | Measured |
| $c_y$ | Vertical box center in pixels | Measured |
| $s$ | Box area $w h$ in square pixels | Measured |
| $r$ | Aspect ratio $w / h$ | Measured |
| $\dot{c}_x$ | Horizontal velocity in pixels per second | Estimated |
| $\dot{c}_y$ | Vertical velocity in pixels per second | Estimated |
| $\dot{s}$ | Area change in square pixels per second | Estimated |

Prediction advances the center and area using their estimated rates. The aspect ratio stays constant between measurements. The filter reconstructs width as $\sqrt{s r}$ and height as $\sqrt{s/r}$. If a shrinking prediction would cross zero area, it holds the last positive area and resets the area rate for that prediction. Noise for area and aspect ratio is scaled to the initialization box. The motion gate checks the center, area, and aspect ratio together.

After YOLO corrects the filter, keep the target `lost` until two accepted NanoTracker measurements pass the recovery appearance gate and freshness limit. The worker tries NanoTracker again after the first confirmation. A failed or stale confirmation resets the count and resumes YOLO and NanoTracker recovery attempts.

Use the history window to decide whether a delayed measurement can still correct Kalman. A YOLO match within that window can guide the retry even when its measurement age already exceeds the freshness limit. Keep publishing `lost` until NanoTracker supplies an accepted measurement within the freshness limit. A failed or stale confirmation sends the worker back to its next YOLO recovery turn.

## Conditions for YOLO recovery and handoff

The pipeline enters `lost` through any of these paths:

- **Immediate tracker–prediction disagreement.** While tracking or coasting, NanoTracker returns a valid positive-size box with score at least `TRACKER_MIN_SCORE` (`0.90`), but its IoU with the Kalman prediction for that frame is below `TRACKER_MIN_PREDICTION_IOU` (`0.50`). If the result is older than `MEASUREMENT_HISTORY_SECONDS` (`1.0 s`), it is discarded as stale and cannot trigger this path.
- **Repeated rejection.** During tracking or coasting, two consecutive inference jobs fail to produce an accepted NanoTracker measurement. Examples include a low score, invalid box, failed motion gate, or inference error. A single ordinary rejection reports `coasting` while the last measurement is still fresh. A YOLO attempt with no eligible detection is a failed recovery attempt and keeps the already-lost target in recovery.
- **Measurement timeout.** The latest accepted measurement becomes older than `MEASUREMENT_FRESHNESS_SECONDS` (`0.40 s`). The status check uses a strict `>` comparison, so the transition occurs once the age exceeds 0.40 seconds.

When the target is lost, the next eligible worker job runs YOLO if the detector turn is due and there is no NanoTracker confirmation in progress. A YOLO attempt is followed by NanoTracker; a failed NanoTracker attempt makes YOLO eligible again. After the first fresh NanoTracker confirmation, the next job remains NanoTracker so it can supply the second confirmation. A worker restart returns the pipeline to `acquiring` and requires a new seed rather than starting YOLO recovery without a target template.

YOLO first searches the bounded Kalman crop. If a recent NanoTracker box was rejected by the motion gate before loss and the primary crop is empty or has no eligible match, it retries once around that hint. A low-IoU disagreement clears that hint. YOLO candidates must match the target class, have valid dimensions, pass the frozen-reference size gate, and then pass the appearance or unique high-confidence rule described above. A verified appearance match can override the motion gate; when multiple candidates pass appearance, the best candidate must lead the runner-up by at least `RECOVERY_MIN_APPEARANCE_GAP` (`0.10`).

An accepted YOLO box is applied at its source frame timestamp if it is within the history window. It guides the next NanoTracker search but does not by itself change the public state from `lost`. A fresh NanoTracker result must have score at least `0.90`, pass the Kalman motion gate and recovery appearance gate (`0.40`), and arrive within `0.40 s`. Two consecutive confirmations return the pipeline to `tracking`. A failed, invalid, low-score, or stale confirmation resets the count and resumes alternating recovery attempts.

## Pipeline constants

Camera compensation is opt-in via `EdgeTracker(camera_compensation=True)` or the debugger flag `--camera-compensation`. The Car1 debug task enables it. The camera worker uses the `CAMERA_MOTION_*` constants in `edge_config.py`. A rigid fit requires at least 12 inliers and 50% support. The log records the pose source frame and age on each result and decision. The `camera_motion` event records translation, rotation, inliers and the fit decision. The magenta arrow shows the estimated motion of the target relative to the background, projected into the search frame.

Performance acceptance compares the same input schedule and seed with compensation on and off. At 30 Hz require one result per frame, p99 submission below 33.3 ms, and no more than a 5% regression in p95 submission or sustained inference throughput on repeated runs. Measure dev host and edge hardware separately.

Define the pipeline’s tunable values as named, read-only constants in `nanotracker.edge_config`. Use those names at the call sites and in the runtime example. The values below are starting values for deployment testing. The stall threshold is fixed by this plan.

| Constant | Value | Purpose |
| --- | --- | --- |
| `TARGET_CAPTURE_FPS` | 30 | Expected input rate for 30 results per second. |
| `PENDING_FRAME_CAPACITY` | 1 | Keep the latest frame waiting for inference. |
| `TRACKER_MIN_SCORE` | 0.90 | Minimum NanoTracker score for a measurement. |
| `TRACKER_MIN_PREDICTION_IOU` | 0.50 | Minimum tracker–Kalman IoU while tracking or coasting. |
| `MAX_CONSECUTIVE_REJECTIONS` | 2 | Inference rejections that trigger loss. |
| `MEASUREMENT_FRESHNESS_SECONDS` | 0.40 | Maximum measurement age for `tracking`. Calibrate against healthy visual update intervals on the target device. |
| `MEASUREMENT_HISTORY_SECONDS` | 1.0 | Maximum age at which a delayed measurement can be applied. Keep it at least as large as the freshness limit. |
| `INFERENCE_STALL_SECONDS` | 10.0 | Elapsed time from job start before declaring `stalled`. |
| `RECOVERY_CROP_SIGMA` | 3.0 | Margin per crop side in center-position standard deviations. |
| `RECOVERY_CROP_LEAD_SECONDS` | 0.25 | Convert estimated motion into a budget for the extra search margin. |
| `RECOVERY_CROP_MAX_LEAD_TARGETS` | 2.0 | Cap directional extension by target dimensions. |
| `RECOVERY_CROP_BACKWARD_FRACTION` | 0.30 | Share of the extra margin behind the predicted box on each moving axis. |
| `RECOVERY_CROP_MAX_FRAME_FRACTION` | 0.35 | Maximum crop width and height as a fraction of the corresponding frame dimension. |
| `RECOVERY_CROP_MIN_REFERENCE_SCALE` | 2.0 | Minimum primary crop dimensions relative to the frozen reference box, subject to frame cap and clipping. |
| `RECOVERY_HINT_CROP_SCALE` | 1.5 | Scale the fallback crop around a rejected NanoTracker hint. |
| `RECOVERY_MIN_REFERENCE_AREA_RATIO` | 0.15 | Minimum YOLO candidate area relative to the frozen reference box. |
| `RECOVERY_MAX_DIMENSION_RATIO` | 4.0 | Maximum ratio in either direction between each YOLO box dimension and the frozen reference dimension. |
| `RECOVERY_MIN_APPEARANCE` | 0.40 | Minimum appearance similarity for normal recovery candidates. |
| `RECOVERY_MIN_DETECTOR_SCORE` | 0.70 | Minimum detector confidence for the unique-candidate fallback when appearance is below its gate. |
| `RECOVERY_MIN_APPEARANCE_GAP` | 0.10 | Minimum appearance advantage over the second-best YOLO candidate. |
| `RECOVERY_NANO_CONFIRMATIONS` | 2 | Fresh, accepted NanoTracker recovery measurements required to return to `tracking`. |
| `YOLO_WEIGHTS_PATH` | Set per deployment | Path to the VisDrone-trained detector weights. |
| `YOLO_INPUT_SIZE` | 640 | Detector input size for the target runtime. |
| `YOLO_MIN_CONFIDENCE` | 0.25 | Minimum detector confidence for forwarding a candidate to EdgeTracker. |
| `MOTION_GATE_MAX_SQUARED_DISTANCE` | 13.28 | Maximum squared Mahalanobis distance for candidate center, area, and aspect ratio. |
| `KALMAN_PROCESS_ACCELERATION_DIAGONAL` | `(400, 400, 2)` | Process noise for horizontal, vertical, and area velocity. |
| `KALMAN_MEASUREMENT_VARIANCE_DIAGONAL` | `(16, 16, 0.08, 0.08)` | Measurement variances for center, area, and aspect ratio. |
| `KALMAN_INITIAL_COVARIANCE_DIAGONAL` | `(16, 16, 0.08, 0.08, 2500, 2500, 2)` | Initial variances in state order. |
| `KALMAN_RATIO_PROCESS_VARIANCE` | 0.08 | Aspect ratio uncertainty added per second. |
| `LOG_QUEUE_CAPACITY` | 1,024 | Maximum diagnostic records waiting to be written. |
| `LOG_SCHEMA_VERSION` | 1 | Diagnostic JSON Lines format version. |

Pass the detector constants explicitly at startup. EdgeTracker checks class, motion, and appearance and ranks surviving candidates by appearance.

## Inference stall and restart

- Record the monotonic start time when the worker begins NanoTracker initialization, a tracking update, or YOLO recovery. Time spent waiting in the latest-frame slot does not count.
- The output path checks elapsed time independently of the inference call. At 10 seconds, it publishes `stalled` on the next submitted frame and invalidates the stalled job’s result. This also protects against a late completion after a restart.
- Run inference in a worker process that the application can terminate and replace. Keep capture and result publication outside that process. A stalled worker stays marked `stalled` until its replacement is ready.
- After restart, return to `acquiring` and request a new target seed. While the target is `lost` or the worker is `stalled`, downstream consumers can show the estimate as an overlay and should stop acting on it.

## Normal tracking sequence from capture to result

In this example, tracking is healthy and frame 98 is the latest accepted measurement when frame 100 arrives. NanoTracker finishes processing frame 100 after frame 101 has been submitted and before frame 102 arrives.

```mermaid
sequenceDiagram
    participant Camera
    participant Edge as EdgeTracker
    participant Worker as Inference worker
    participant Motion as Camera motion worker
    participant Nano as NanoTracker
    participant Kalman as Kalman history

    rect rgba(59, 130, 246, 0.18)
        Camera->>Edge: Submit frame 100 with its capture timestamp
        Edge->>Edge: Queue frame 100 with latest completed pose and project prediction from frame 98
        Edge-->>Camera: Return result for frame 100, tracking, measurement frame 98
        Edge-)Motion: Offer frame 100 without waiting
        Motion-->>Edge: Commit pose for use by later submissions
    end
    rect rgba(245, 158, 11, 0.23)
        Edge->>Worker: Worker takes pending frame 100
        Worker->>Nano: Search frame 100 around the prediction projected using pose 100
    end
    rect rgba(59, 130, 246, 0.18)
        Camera->>Edge: Submit frame 101 while inference runs
        Edge-->>Camera: Return result for frame 101, tracking, measurement frame 98
    end
    rect rgba(245, 158, 11, 0.23)
        Nano-->>Worker: Return candidate box and score for frame 100
        Note over Worker: Box is valid, score is at least 0.90, and motion check passes
    end
    rect rgba(34, 197, 94, 0.19)
        Worker->>Kalman: Invert attached pose 100 for the measurement center and correct at capture time
        Worker->>Edge: Commit corrected state with measurement frame 100
    end
    rect rgba(59, 130, 246, 0.18)
        Camera->>Edge: Submit frame 102
        Edge->>Edge: Predict to frame 102 from the corrected state
        Edge-->>Camera: Return result for frame 102, tracking, measurement frame 100
    end
```

Blue shows frame submission and output, amber shows NanoTracker inference and validation, and green shows the Kalman update. The result for frame 100 is available before its own measurement. Once accepted, that measurement improves future results. The results already returned for frames 100 and 101 stay fixed.

## Recovery scenario from NanoTracker loss to reacquisition

This example uses 30 FPS input and assumes the last accepted measurement came from frame 299. Frame numbers illustrate one possible schedule. The worker takes whichever frame is newest when it becomes free.

The **Camera** submits frames to **EdgeTracker**, which returns predictions and holds the latest pending frame. The **Inference worker** runs **NanoTracker** for visual tracking or **VisDrone YOLO** for a recovery turn. **Kalman history** stores accepted measurements and supplies the predictions used for output and search.

**Color key**

- **Blue** · Frame submission and output
- **Amber** · Frame selection, NanoTracker search, and retry
- **Red** · Rejected measurements and continued loss
- **Purple** · YOLO detection and candidate validation
- **Green** · Kalman prediction, correction, and state updates

```mermaid
sequenceDiagram
    participant Camera
    participant Edge as EdgeTracker
    participant Worker as Inference worker
    participant Nano as NanoTracker
    participant YOLO as VisDrone YOLO
    participant Kalman as Kalman history

    rect rgba(59, 130, 246, 0.18)
        Camera->>Edge: Submit frame 300
        Edge-->>Camera: Return frame 300 prediction, tracking
    end
    rect rgba(245, 158, 11, 0.23)
        Edge->>Worker: Take frame 300
        Worker->>Nano: Search around frame 300 prediction
    end
    rect rgba(59, 130, 246, 0.18)
        Camera->>Edge: Submit frame 301
        Edge-->>Camera: Return frame 301 prediction, tracking
        Camera->>Edge: Submit frame 302, replacing pending frame 301
        Edge-->>Camera: Return frame 302 prediction, tracking
    end
    rect rgba(239, 68, 68, 0.20)
        Nano-->>Worker: First measurement rejected, begin coasting
    end
    rect rgba(245, 158, 11, 0.23)
        Edge->>Worker: Take frame 302
        Worker->>Nano: Search around frame 302 prediction
    end
    rect rgba(59, 130, 246, 0.18)
        Camera->>Edge: Submit frame 303
        Edge-->>Camera: Return frame 303 prediction, coasting
    end
    rect rgba(239, 68, 68, 0.20)
        Nano-->>Worker: Second measurement rejected, mark lost
    end

    rect rgba(245, 158, 11, 0.23)
        Edge->>Worker: Take pending frame 303
    end
    rect rgba(34, 197, 94, 0.19)
        Worker->>Kalman: Predict target at frame 303 capture time
        Kalman-->>Worker: Project predicted center, velocity, and uncertainty using attached pose 303
    end
    rect rgba(168, 85, 247, 0.20)
        Worker->>YOLO: Search frame 303 along the projected target motion relative to the background
    end
    loop Frames 304 through 306 while YOLO runs
        rect rgba(59, 130, 246, 0.18)
            Camera->>Edge: Submit next frame, replacing any pending frame
            Edge-->>Camera: Return Kalman prediction, lost
        end
    end
    rect rgba(168, 85, 247, 0.20)
        YOLO-->>Worker: Return candidate boxes in crop coordinates
        Note over Worker: Map to frame coordinates and check class, motion, and appearance
    end
    alt A candidate passes validation and is within the history window
        rect rgba(34, 197, 94, 0.19)
            Worker->>Kalman: Invert attached pose 303 for the accepted box center and correct at capture time
            Worker->>Edge: Commit measurement frame 303 and keep status lost
        end
        opt YOLO measurement is already older than the freshness limit
            Note over Edge,Worker: Use the history correction to guide the retry, keep status lost
        end
        rect rgba(245, 158, 11, 0.23)
            Edge->>Worker: Take latest pending frame 306
        end
        rect rgba(34, 197, 94, 0.19)
            Worker->>Kalman: Predict corrected box at frame 306 capture time
            Kalman-->>Worker: Search box projected using the pose attached to frame 306
        end
        rect rgba(245, 158, 11, 0.23)
            Worker->>Nano: Retry on frame 306 using the existing target template
        end
        rect rgba(59, 130, 246, 0.18)
            Camera->>Edge: Submit frame 307
            Edge-->>Camera: Return corrected prediction, lost pending confirmation
        end
        rect rgba(245, 158, 11, 0.23)
            Nano-->>Worker: Return frame 306 box and score
        end
        alt NanoTracker measurement passes recovery checks and is fresh
            rect rgba(34, 197, 94, 0.19)
                Worker->>Kalman: Correct at frame 306 capture time
                Worker->>Edge: Commit confirmed recovery
            end
            rect rgba(59, 130, 246, 0.18)
                Camera->>Edge: Submit frame 308
                Edge-->>Camera: Return corrected prediction, tracking
            end
        else NanoTracker measurement is rejected or stale
            rect rgba(239, 68, 68, 0.20)
                Note over Edge,Worker: Keep status lost and schedule the next YOLO turn
            end
        end
    else No candidate is accepted or the result is outside the history window
        rect rgba(245, 158, 11, 0.23)
            Edge->>Worker: Take latest pending frame 306
            Worker->>Nano: Try recovery using the current Kalman prediction
        end
        rect rgba(239, 68, 68, 0.20)
            Note over Edge,Worker: Keep publishing lost predictions until NanoTracker confirms recovery
        end
    end
```

- **Frame 303 is the YOLO measurement frame.** The worker uses its capture timestamp even though the result arrives after frame 306 has already been published.
- **Frame 306 is the first NanoTracker retry in this example.** The worker uses the corrected Kalman state to search frame 306, while the frame 306 result already returned to the caller stays fixed.
- **Frame 307 still reports `lost`.** The prediction already incorporates the YOLO correction. Frame 308 reports `tracking` if NanoTracker’s frame 306 result passes the recovery checks and is still fresh.

## Car1 loss and recovery, frames 132–137

This short successful handoff comes from `build/edge-debug-20261202-131347-273343.jsonl` (run `24c2dee4ef394f5d9c84271f41a605fe`), using CUDA NanoTracker, CPU VisDrone YOLO, camera-motion compensation, and 10 FPS Car1 video. Boxes are full-frame `(x, y, width, height)` pixels, rounded to one decimal. The screenshot sequence and per-frame walkthrough are saved under `/home/user/Pictures/Screenshots/car1-loss-to-handoff.md`.

![Six Car1 debugger frames showing loss, YOLO selection, NanoTracker confirmation, and resumed tracking.](images/car1-recovery-visual.png)

Red is the published Kalman box, orange is a NanoTracker result, magenta is the YOLO crop, yellow is the selected YOLO match, cyan is confirmation 2, and green marks completed handoff.

### Frame 132 — mismatch triggers recovery

Published status is `tracking` with Kalman box `(672.7, 392.2, 40.9, 41.4)`. NanoTracker returns `(657.1, 392.8, 40.8, 42.0)` with score `1.000`, but tracker-to-prediction IoU is `0.432`, below the `0.50` gate. The result is rejected and recovery is scheduled.

### Frame 133 — loss is published

The frame 132 rejection is committed. Status changes to `lost`, and the Kalman prediction `(677.1, 392.7, 40.9, 41.4)` advances from the last accepted measurement at frame 131. The worker starts YOLO recovery.

### Frame 134 — YOLO selects the likely car

The published prediction is `(677.8, 392.2, 40.8, 41.3)`. YOLO searches crop `(648, 346, 117, 118)` and returns two class-3 candidates. A is `(659.3, 419.1, 36.3, 15.3)`, detector score `0.338`, appearance `0.482`. It stays eligible by appearance despite failing the motion gate, but ranks below B. B is `(658.9, 393.8, 35.6, 37.9)`, detector score `0.250`, appearance `0.810`, and leads A by `0.328`. This passes the `0.40` appearance threshold and `0.10` ambiguity gap, so B initializes NanoTracker. The public result remains `lost` pending confirmation.

### Frame 135 — first NanoTracker confirmation

The published box comes from YOLO’s frame 134 measurement: `(662.6, 393.8, 36.9, 38.0)`, still `lost`. NanoTracker returns `(657.9, 395.0, 36.9, 38.1)`, score `1.000`, appearance `0.968`. It is fresh confirmation `1/2`.

### Frame 136 — second confirmation completes

The published box uses the accepted frame 135 measurement: `(657.4, 394.6, 36.2, 37.3)`, still `lost`. NanoTracker returns `(658.0, 396.8, 35.8, 37.3)`, score `1.000`, appearance `0.945`. Confirmation `2/2` completes after this frame was published.

### Frame 137 — tracking resumes

The frame 136 confirmation is committed. Status returns to `tracking` with box `(655.1, 396.1, 35.3, 36.5)`. NanoTracker passes normal checks with tracker-to-prediction IoU `0.782`.

## Runtime interface

Use `nanotracker.edge.EdgeTracker` as a context manager. Pass `inference_factory` a spawn-compatible callable that builds a NanoTracker and a detector in the restartable worker. The detector accepts a BGR crop and returns class IDs, confidence, and boxes in that crop’s pixel coordinates. A caller can also pass prebuilt models for in-process evaluation. Automatic termination of a hung inference call requires the process worker. The `nanotracker.yolo.VisDroneYOLO` adapter wraps an already loaded Ultralytics detection model. Supply VisDrone-trained weights and choose the inference runtime for the board. The detector class IDs must match the seed's class ID. [Ultralytics detection results](https://docs.ultralytics.com/tasks/detect/)

```python
import time

from nanotracker.edge import Detection, EdgeTracker
from nanotracker.edge_config import MEASUREMENT_FRESHNESS_SECONDS

# build_models is a top-level callable that constructs NanoTracker and VisDrone YOLO.
with EdgeTracker(inference_factory=build_models, freshness_seconds=MEASUREMENT_FRESHNESS_SECONDS) as edge:
    for frame_id, frame in enumerate(camera_frames):
        # Prefer the camera's capture timestamp in monotonic seconds when available.
        seed = Detection(selected_box, selected_class_id, 1.0) if frame_id == seed_frame_id else None
        result = edge.submit(frame_id, time.monotonic(), frame, seed=seed)
        publish(result)
```

Use one capture producer and keep `publish` within the per-frame time budget. `submit` copies the frame so the camera can reuse its buffer. Only frames chosen by the worker enter either tracker. Pass `seed=Detection(box, class_id, 1.0)` when submitting the selected box’s matching frame. Use `reset_selection()` to wait for a new seed. Inspect `last_error` for the most recent inference failure.

If a measurement for frame 100 finishes after output 103, update the state at frame 100 and propagate to frame 104 using its capture timestamp. Kalman prediction uses actual elapsed time, including skipped inference frames. The publisher reads the latest committed snapshot while the worker is updating history. A frame carries the completed pose visible at its submission, so a late pose cannot change that frame’s measurement coordinates. The history stores accepted measurements and a prior state, while the frame scheduler retains the latest pending frame, the active job and any selected seed waiting for initialization.

## Debugging and diagnostic logging

Run recorded video through `examples/edge_debug.py` with a deployed VisDrone model and a new local log path. The Car1 VS Code task passes `--fullscreen --annotations data/car1.csv`. The debugger opens paused and shows the frame 0 annotation as the blue seed box. The CSV supplies only this first box. Without `--annotations`, select the target on the first frame. Press **Space** to pause or continue, **N** to step one frame, **R** to select a new seed on the next frame while paused, or **Q** to quit.

- **Pause** stops reading video after the current submission. Any waiting inference frame is discarded and logged. The active job can finish or reach the 10-second stall deadline. The next unread video frame stays available.
- **Step** submits exactly one frame after the worker is idle. The preview displays the Kalman estimate in red and the raw NanoTracker result in orange, then shows its inference outcome, score when available, and decision reason. When YOLO runs, its directional search crop is magenta, its selected match is yellow, NanoTracker confirmations are cyan, and resumed tracking is green. Each `measurement_decision` log records `tracker_box`, including rejected NanoTracker results. Another step can start once the inference outcome is ready.
- **Continue** resumes from the next unread frame at the video’s nominal rate and uses the normal latest-frame queue. Debug playback pauses once on the first published `lost` result and rearms after `tracking` returns.
- **Clocks.** Kalman and measurement age use video timestamps. Inference durations and the stall deadline use elapsed monotonic time. Pausing playback leaves video time fixed.

Use `EdgeLog` with `EdgeTracker(log=log)` to capture the same diagnostics during live operation. Each line is a JSON object with `schema_version`, `run_id`, `sequence`, `event`, and `elapsed_ms`. The first record includes the inference backend, model identifiers, and pipeline constants. A pipeline-start record includes the effective freshness and history limits.

| Events | What to inspect |
| --- | --- |
| `result_published`, `tracking_transition` | Match the emitted box and status to `frame_id`, `measurement_frame`, and `target_id`. |
| `inference_started`, `inference_finished`, `measurement_decision` | Join by `job_id` to see the engine, duration, score, thresholds, predicted box, YOLO crop, and decision reason when available. |
| `pending_frame_replaced`, `pending_frame_dropped`, `debug_paused`, `debug_step`, `debug_resumed` | Explain why a frame was skipped or when an operator changed playback. |
| `worker_stalled`, `worker_restarted` | Identify the stalled job and when a new seed is required. |

The writer uses a bounded background queue. A sequence gap and the next record’s `dropped_records` field identify records lost to a full queue. The log contains local diagnostic metadata and can be given to an LLM for offline analysis. Start with the frame range around a loss and correlate inference decisions with the published results.

## Deployment acceptance

- Replay `car1` and `car4` at `TARGET_CAPTURE_FPS` on the target board with deployed models. Use annotations only to evaluate tracking and identity recovery.
- Verify one ordered output per submitted frame while inference runs above the frame interval, during loss, and during a worker restart. Measure capture-to-publication latency separately from `submit()` time.
- Verify the exact stall boundary with a controlled clock, including just below 10 seconds and at 10 seconds. Verify that a late result from a replaced worker is discarded and that a new seed restarts acquisition.
- Verify that one debug step consumes one frame and waits for its outcome. Parse a JSON Lines trace through YOLO recovery and NanoTracker confirmation, then verify that slow log writes leave frame submission responsive.
- Measure visual update rate, measurement age, time to reacquire, and wrong-target recoveries. Include an ambiguous same-class detection, a stale YOLO correction, and a failed NanoTracker confirmation. Set board-specific latency and recovery acceptance limits before tuning the constants.

## To do

- Compare YOLO input sizes 512 and 416 against 640 on Car1 and Car4. Record detector/recovery accuracy and inference time before changing `YOLO_INPUT_SIZE`.

## Verification results

A workstation replay submitted 60 synthetic 1280×720 frames per run at 30 FPS. Every run returned 60 ordered results.

| Simulated inference delay | Output rate | P99 submit time | Maximum submit time |
| --- | ---: | ---: | ---: |
| 50 ms | 30.00 Hz | 3.22 ms | 4.26 ms |
| 100 ms | 30.00 Hz | 2.01 ms | 2.27 ms |
| 250 ms | 30.01 Hz | 1.94 ms | 2.70 ms |

Submit time includes copying the input frame and returning the result. Camera capture and downstream publication are outside this measurement. NanoTracker's predicted search and appearance comparison also passed a CUDA smoke test. Board timing and VisDrone recovery with deployed weights remain to be measured.

The downloaded YOLO11s export detected cars on the first full frame of both `car1` and `car4`. A forced-loss smoke test exercised the actual YOLO crop in the worker with both CPU and CUDA NanoTracker. The cropped Car1 frame yielded no eligible YOLO match, and the following NanoTracker attempt restored tracking. Recovery accuracy over complete clips is still pending.

### Camera compensation validation

The Car1 comparison replayed frames 0 through 380 at 10 FPS, seeded with `data/car1-manual-seed.json`. With compensation, the target stayed in `tracking` through frames 127–133. The uncompensated run was lost at frames 131–133. The compensated run returned to `tracking` on frame 341 and tracked through 352, with red box IoU between 0.37 and 0.70 in frames 341–352. The uncompensated run was lost from 342 through 352, and none of its YOLO crops in that interval covered the annotated car. The compensated run did not invoke YOLO on frames 127–133 or 340–352, so those intervals provide no direct comparison of crop arrows. Annotations were used only after tracking to measure overlap. The 12 Hz cap permits the same samples as the original 15 Hz setting on this 10 FPS input.

The 30 Hz check ran two pairs of 240-frame replays paced at 30 Hz with 30 Hz capture timestamps, reversing the order of the settings on the second pair. The host was an Intel Core Ultra 9 285H with a GeForce RTX 5070 Laptop GPU. NanoTracker ran on CUDA and VisDrone YOLO ran on CPU in the normal inference subprocess.

| Pair | Compensation | Results | p95 submission | p99 submission | Completed inference jobs |
| --- | --- | --- | --- | --- | --- |
| 1 | Off | 240 | 1.985 ms | 2.632 ms | 169 |
| 1 | On | 240 | 1.833 ms | 2.552 ms | 189 |
| 2 | Off | 240 | 1.353 ms | 2.083 ms | 186 |
| 2 | On | 240 | 1.419 ms | 2.394 ms | 196 |

Both pairs met the host submission budget after reducing the camera sampling ceiling from 15 to 12 Hz. Completed inference jobs exclude the seed and include the final drained job. Compensation changed the mix of NanoTracker and YOLO jobs, so these counts measure end-to-end pipeline throughput on the replay. They do not isolate model speed. Edge hardware timing remains unmeasured. Local diagnostic traces are in `build/camera-motion-car1-*.jsonl` and `build/camera-motion-30hz-tuned-*.jsonl`.

## Requirements

### Models and inputs

| Purpose | Local files | Setup |
| --- | --- | --- |
| NanoTracker on CPU or NVIDIA CUDA | `models/nanotrackv3/nanotrack_backbone.onnx` and `models/nanotrackv3/nanotrack_head.onnx` | Both models are included in the repository. |
| NanoTracker on RK3566 | `models/nanotrackv3_rknn_rk3566/` | The template backbone, search backbone, and head are included in the repository and standard wheel. |
| VisDrone recovery | `models/visdrone/yolo11s-visdrone.onnx` | Download the pinned RISEF YOLO11s ONNX export below. Its model card lists AGPL-3.0. Use `--class-id 3` for cars with this export. |
| Recorded-video debugging | `data/car1.mp4`, `data/car4.mp4`, or another local video | A desktop display and an OpenCV build with GUI support are required. Draw the initial target box in the debugger. |

The detector is a community model trained on VisDrone. The published metadata lists a 640-pixel input size and ten VisDrone classes. [Model card](https://huggingface.co/RISEF/yolov11s-visdrone)

```bash
mkdir -p models/visdrone
curl --fail --location --retry 3 \
  'https://huggingface.co/RISEF/yolov11s-visdrone/resolve/16d8d1709ae6fd7a9920398fbed5612e6208e0f0/weights/best.onnx' \
  --output models/visdrone/yolo11s-visdrone.onnx.part &&
printf '%s\n' '5abd18e5b630c330e68fe56b2bdc3875b10fbea07fe6912bde3cb9e68b58ca23  models/visdrone/yolo11s-visdrone.onnx.part' |
  sha256sum --check &&
mv -n models/visdrone/yolo11s-visdrone.onnx.part models/visdrone/yolo11s-visdrone.onnx
```

### Workstation dependencies

Run from the repository root. The commands below reproduce the tested Python 3.11 workstation setup. The base install supplies NumPy, OpenCV, and PyYAML. Ultralytics uses CPU PyTorch and ONNX Runtime for detector inference in this setup. [Ultralytics installation](https://docs.ultralytics.com/quickstart) · [PyTorch wheel versions](https://pytorch.org/get-started/previous-versions/)

```bash
uv sync --inexact
uv pip install --index-url https://download.pytorch.org/whl/cpu \
  'torch==2.11.0+cpu' 'torchvision==0.26.0+cpu'
uv pip install 'ultralytics==8.4.224' 'onnx==1.23.2'
```

Choose one ONNX Runtime package per environment. The GPU package supplies both CPU and CUDA execution providers. The tested CUDA configuration uses an NVIDIA RTX 5070 Laptop GPU, driver 580.178.04, and ONNX Runtime GPU 1.30.0. In that configuration `--engine onnx_cuda` runs NanoTracker on CUDA while the VisDrone detector runs on CPU. [ONNX Runtime CUDA requirements](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)

```bash
# CPU-only workstation
uv pip install 'onnxruntime==1.30.0'

# NVIDIA workstation with compatible driver and CUDA 13 libraries
uv pip install 'onnxruntime-gpu[cuda,cudnn]==1.30.0'
```

Launch the debugger with `--no-sync` so the project runner keeps the separately installed inference dependencies.

```bash
uv run --no-sync python examples/edge_debug.py --input data/car1.mp4 \
  --engine onnx_cuda --weights models/visdrone/yolo11s-visdrone.onnx \
  --class-id 3
```

Use `--engine onnx` for CPU NanoTracker. The debugger creates a timestamped diagnostic log under `build/`. Pass `--log PATH` to select another new file.

### RK3566 board

Use a board with an enabled RK3566 NPU runtime and a matching ARM64 RKNN Toolkit Lite2 wheel. The Python 3.11 wheel for Toolkit Lite2 2.3.2 is staged in this checkout under `data/edge-prerequisites/`. Install it on the board and use `--engine rk3566`. The VisDrone ONNX detector still needs ARM64-compatible Ultralytics, PyTorch, and ONNX Runtime packages on that board. Board installation and timing remain unverified. [Radxa board setup](radxa-zero3w-rknn.md) · [Rockchip Toolkit Lite2 packages](https://github.com/airockchip/rknn-toolkit2/tree/v2.3.2/rknn-toolkit-lite2/packages)
