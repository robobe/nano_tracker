# FEARTracker video example

`examples/feartracker_video.py` runs the official FEARTracker implementation on one video. It starts with an ROI selection on frame 0, then shows FEAR's predicted box in green. Input frames are converted from OpenCV BGR to RGB because FEARTracker expects RGB arrays. Press **Q** or **Escape** to close the preview. `examples/feartracker_debug.py` adds pause, frame stepping, reseeding, FPS, and an optional ground-truth overlay.

The script defaults to CPU and streams frames instead of loading the whole video into memory. Select CUDA with `--device cuda` when the installed backend supports it.

## Prepare FEARTracker

FEARTracker is external source, but the demo uses this project's current `uv` environment. The FEAR source checkout is local at `third_party/FEARTracker/` and is ignored by Git. To recreate it after a fresh clone, and fetch the pinned Mobile Vision source it uses:

```bash
git clone https://github.com/PinataFarms/FEARTracker.git third_party/FEARTracker
git clone https://github.com/facebookresearch/mobile-vision.git third_party/mobile-vision
git -C third_party/mobile-vision checkout --detach 51804a6873ae1029257cf652179c960cceeecc75
```

Install FEAR's additional Python dependencies into `.venv` with `uv`:

```bash
uv pip install --python .venv/bin/python -r requirements-fear.txt
```

PyTorch and torchvision are hardware-specific and are not included in `requirements-fear.txt`; keep the project's existing CPU or CUDA PyTorch installation in `.venv`. Albumentations pulls in headless OpenCV, so restore the GUI build needed by the preview after installing the FEAR requirements:

```bash
uv pip uninstall --python .venv/bin/python opencv-python-headless
uv pip install --python .venv/bin/python --reinstall 'opencv-python>=4.9'
```

The FEAR-XS checkpoint is downloaded to the ignored `models/feartracker/FEAR-XS-NoEmbs.ckpt` path. The example disables the config's initialization-only pretrained backbone download and loads all network weights from this checkpoint.

To download it again on another checkout:

```bash
mkdir -p models/feartracker
curl -L --fail https://raw.githubusercontent.com/PinataFarms/FEARTracker/main/evaluate/checkpoints/FEAR-XS-NoEmbs.ckpt \
  -o models/feartracker/FEAR-XS-NoEmbs.ckpt
```

The downloaded file's SHA-256 is `8efe7dfd3498e385f332fd655f360a848d723f5fd77c2d433b2c084029616be5`.

## Run on Car1

From this project root, after preparing `.venv` as above:

```bash
uv run --no-sync python examples/feartracker_video.py --fear-root third_party/FEARTracker \
  --onnx-model models/feartracker/FEAR-XS-NoEmbs.onnx --video data/car1.mp4 --device cpu
```

Select the car in the first frame. This command uses the exported ONNX graph; omit `--onnx-model` to run the PyTorch checkpoint instead. For a CUDA-enabled PyTorch/ONNX Runtime setup, change `--device cpu` to `--device cuda`.

In VS Code, run **Tasks: Run Task → Run FEARTracker ONNX Car1 (CPU)**. It uses `uv run --no-sync` with this workspace's `.venv`, the local source checkout, and the exported ONNX graph.

For frame-by-frame inspection, run **Tasks: Run Task → Debug FEARTracker Car1 (CPU)**. The task uses the first Car1 annotation as the initial box and displays annotations in blue with FEAR's result in green. Press **Space** to play/pause, **N** to advance one frame while paused, **R** to reselect the target on the current frame, and **Q** or **Escape** to quit.

## FEARTracker with estimator and YOLO recovery

Run **Tasks: Run Task → Debug FEAR + Kalman + YOLO Car1 (CPU)** or **Debug FEAR + Kalman + YOLO Car4 (CPU)** to use FEARTracker as the primary tracker with the edge pipeline's Kalman estimator, loss gates, directional YOLO search crop, detection validation, recovery confirmations, camera-motion compensation, and JSONL diagnostics. Each task uses the matching video and annotation CSV. The magenta rectangle and arrow show the YOLO crop and estimated motion. Red is the Kalman estimate, orange is FEAR's measurement, yellow is a YOLO candidate, cyan marks a recovery confirmation, and green marks completed handoff. Use the same **Space**, **N**, **R**, and **Q** controls as the simple debugger.

FEAR's classification confidence supplies the tracker score. YOLO candidates use a small HSV color-histogram similarity against the selected target for appearance validation, because FEAR does not provide NanoTracker's appearance-comparison API. This keeps YOLO matching inexpensive; it is a color cue and can be ambiguous when objects have similar colors.

The histogram uses the `RECOVERY_APPEARANCE_HISTOGRAM_BINS` setting in `nanotracker.edge_config`; all existing recovery thresholds remain shared with the NanoTracker pipeline.

The debug window shows `LOST / RECOVERY` when the target loses tracking. Loss is triggered by two consecutive rejected updates, an accepted-measurement age above 0.40 seconds, or a recent valid tracker box with score at least 0.90 and IoU below 0.50 against the Kalman prediction. When loss pauses playback, press **N** to process one recovery frame or **Space** to continue. Orange is the latest FEAR measurement and includes its source frame number; red is the current Kalman estimate.

The simple FEAR video example above is a minimal single-object demonstration. It does not use NanoTracker, Kalman prediction, YOLO recovery, or a ground-truth overlay.

## Export FEAR-XS to ONNX

The exporter runs FEAR's PyTorch model on CPU and writes the verified graph to the ignored `models/feartracker/FEAR-XS-NoEmbs.onnx` path:

```bash
uv run --no-sync python scripts/export_feartracker_onnx.py
```

Install exactly one ONNX Runtime package in `.venv` to export and run the ONNX demo: `onnxruntime` for CPU or `onnxruntime-gpu` for a CUDA-enabled installation. Do not install both providers in the same environment. `onnx` is included in `requirements-fear.txt`.

The graph accepts fixed-size, normalized RGB crops: template `[1,3,128,128]` and search `[1,3,256,256]`. It returns FEAR's raw regression map `[1,4,16,16]` and classification logits `[1,1,16,16]`. With `--onnx-model`, the demo feeds those outputs into FEAR's existing Python confidence processing and box decoder. Use `--fear-root`, `--checkpoint`, or `--output` with the exporter to override paths.
