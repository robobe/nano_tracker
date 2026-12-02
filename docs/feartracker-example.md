# FEARTracker video example

`examples/feartracker_video.py` runs the official FEARTracker implementation on one video. It starts with an ROI selection on frame 0, then shows FEAR's predicted box in green. Input frames are converted from OpenCV BGR to RGB because FEARTracker expects RGB arrays. Press **Q** or **Escape** to close the preview.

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

This is a minimal single-object demonstration. It has no NanoTracker, Kalman prediction, YOLO recovery, or ground-truth overlay.

## Export FEAR-XS to ONNX

The exporter runs FEAR's PyTorch model on CPU and writes the verified graph to the ignored `models/feartracker/FEAR-XS-NoEmbs.onnx` path:

```bash
uv run --no-sync python scripts/export_feartracker_onnx.py
```

Install exactly one ONNX Runtime package in `.venv` to export and run the ONNX demo: `onnxruntime` for CPU or `onnxruntime-gpu` for a CUDA-enabled installation. Do not install both providers in the same environment. `onnx` is included in `requirements-fear.txt`.

The graph accepts fixed-size, normalized RGB crops: template `[1,3,128,128]` and search `[1,3,256,256]`. It returns FEAR's raw regression map `[1,4,16,16]` and classification logits `[1,1,16,16]`. With `--onnx-model`, the demo feeds those outputs into FEAR's existing Python confidence processing and box decoder. Use `--fear-root`, `--checkpoint`, or `--output` with the exporter to override paths.
