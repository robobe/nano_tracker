# NanoTracker

NanoTrack V3 single-object tracking library and local-video demos for Python. Supports RK3566 NPU inference and ONNX Runtime CPU/CUDA inference.

For an overview of the FEARTracker + Kalman + YOLO recovery example, see the [FEARTracker edge debug guide](docs/feartracker-edge-debug.md).

## Overview

- Select an object by drawing a box in a video demo or passing its box and OpenCV frame to the Python library.
- Track the selected object locally with NanoTrack V3 and read its bounding box and confidence score.
- For live video, use the edge pipeline to publish a result for every input frame while inference runs in the background. A Kalman filter predicts the box between measurements, and VisDrone YOLO helps recover a lost target.

## Features

- A small API: `NanoTracker.init()` and `update()`, with `BoundingBox` results.
- RK3566 inference using bundled static FP16 RKNN models; ONNX CPU and CUDA engines using the included ONNX models.
- Interactive video demos and an optional annotation/IoU workflow.
- FEARTracker comparison and edge-pipeline demos with Kalman estimation and YOLO recovery handoff.
- Numbered JPEG sequence conversion to H.264 MP4, with annotation scaling and metadata sidecars.

## Architecture

`NanoTracker` validates inputs and selects an inference engine. `TrackerCore` handles cropping, model matching, and box updates; engine classes handle model loading and inference. Demos and conversion tools sit outside the tracking core.

## Requirements

- Python **3.10+**; `uv` for the commands below.
- Base dependencies: NumPy, OpenCV, and PyYAML (installed by `uv sync`).
- RK3566: a compatible board, enabled NPU/driver, and a matching ARM64 RKNN Toolkit Lite2 wheel.
- ONNX CPU: separately installed `onnxruntime`. CUDA requires a compatible ONNX Runtime GPU installation and NVIDIA driver.
- The edge video debugger also uses Ultralytics, PyTorch, ONNX, and a local VisDrone detector model. [Edge pipeline requirements](docs/edge-video-tracking-pipeline-plan.md#requirements)
- The optional FEARTracker example and ONNX exporter use external source checkouts under ignored `third_party/` and model files under ignored `models/feartracker/`. Install FEAR's extra packages into `.venv` with `uv`; setup is in [the example guide](docs/feartracker-example.md).
- Interactive demos require a graphical display and OpenCV GUI support. The annotation GUI and sequence converter also need Tkinter; the converter needs FFmpeg with H.264 encoding support.

## Installation

Run from the repository root:

```bash
uv sync
```

This installs the library and base dependencies. The standard wheel bundles RK3566 models; inference runtimes are installed separately.

For CPU inference from this checkout:

```bash
uv pip install onnxruntime
```

For RK3566, enable the NPU and install the board driver (`rknpu2-rk356x` on Radxa Zero 3W), then install the Lite2 wheel matching your board's Python version:

```bash
uv pip install /path/to/rknn_toolkit_lite2-2.3.2-cp311-cp311-manylinux_2_17_aarch64.manylinux2014_aarch64.whl
```

This wheel name is an example for ARM64 Python 3.11. Obtain the matching wheel from [Rockchip Toolkit2](https://github.com/airockchip/rknn-toolkit2). Use `uv run --no-sync` after separately installing a runtime to preserve it.

## Quick Start

With the CPU runtime installed, pass an existing local video explicitly:

```bash
uv run --no-sync nanotracker-demo /path/to/video.mp4 --engine onnx
```

Select the target ROI and confirm it in the OpenCV window. Playback displays a green tracking box and confidence. Press `q` or Escape to exit. The preview is not recorded.

On a configured RK3566 board, use `--engine rk3566` instead.

## Usage

### Library API

Images are non-empty `HxWx3` NumPy arrays in OpenCV BGR order. Boxes use `(x, y, width, height)` pixel coordinates with positive width and height. `update()` returns a `BoundingBox` named tuple and confidence; use `np.asarray(bbox)` if an array is needed.

```python
import cv2
from nanotracker import BoundingBox, Engine, NanoTracker

video = cv2.VideoCapture("/path/to/video.mp4")
try:
    ok, first_frame = video.read()
    if not ok:
        raise RuntimeError("Could not read the video")

    tracker = NanoTracker(engine=Engine.ONNX)
    # Replace these coordinates with the target box in the first frame.
    tracker.init(first_frame, BoundingBox(x=100, y=80, width=60, height=45))
    while True:
        ok, frame = video.read()
        if not ok:
            break
        bbox, confidence = tracker.update(frame)
        print(f"Box: {bbox}, confidence: {confidence:.2f}")
finally:
    video.release()
```

`NanoTracker()` defaults to `Engine.RK3566` in this checkout. Other implemented choices are `Engine.ONNX` and `Engine.ONNX_CUDA`. `Engine.NCNN` is reserved and raises `EngineUnavailableError`; the separate NCNN classification tutorial does not implement a tracker engine.

Use `nanotracker.version()` or `NanoTracker.version()` to read the installed version. Catch `NanoTrackerError` for library errors, including missing models, unavailable engines, invalid images, tracking before initialization, and inference failures. Invalid boxes raise `ValueError`; a constructor engine that is not an `Engine` value raises `TypeError`.

### FEARTracker comparison example

The optional standalone example runs FEARTracker on Car1, asks you to select the target in frame 0, and displays its predicted box. It defaults to CPU:

```bash
uv run --no-sync python examples/feartracker_video.py --fear-root third_party/FEARTracker \
  --onnx-model models/feartracker/FEAR-XS-NoEmbs.onnx --video data/car1.mp4 --device cpu
```

This uses the exported ONNX model. In VS Code, use **Tasks: Run Task → Run FEARTracker ONNX Car1 (CPU)** with the current project environment. For pause, step, reseed, and ground-truth overlay, run **Debug FEARTracker Car1 (CPU)**. To run FEAR with the Kalman estimator and YOLO recovery handoff, choose **Debug FEAR + Kalman + YOLO Car1 (CPU)** or **Debug FEAR + Kalman + YOLO Car4 (CPU)**. See [FEARTracker example setup](docs/feartracker-example.md) for source checkout, checkpoint, `.venv` package setup, and export instructions.

To export the FEAR-XS neural network to a fixed-shape ONNX graph after installing ONNX Runtime, run:

```bash
uv run --no-sync python scripts/export_feartracker_onnx.py
```

The verified graph is written to ignored `models/feartracker/FEAR-XS-NoEmbs.onnx`. It returns the model's regression and classification maps; FEAR's Python tracker still handles crop and box decoding.

### Edge video pipeline

`nanotracker.edge.EdgeTracker` returns a timestamped result per input frame while NanoTracker runs asynchronously. Submit a selected box to initialize tracking. When the target is lost, VisDrone YOLO searches only the crop around the Kalman prediction. The bounded crop extends in the direction of Kalman velocity. At a steady 30 FPS input, the result stream runs at 30 Hz. See the [edge pipeline design and integration example](docs/edge-video-tracking-pipeline-plan.md).

With Ultralytics and local VisDrone weights available, run the recorded-video debugger. Use the class ID for the selected object in your detector’s label map.

```bash
uv run --no-sync python examples/edge_debug.py --input data/car1.mp4 --engine onnx_cuda \
  --weights models/visdrone/yolo11s-visdrone.onnx --class-id 3 --camera-compensation \
  --fullscreen --annotations data/car1.csv
```

Camera compensation estimates background translation and rotation on a separate worker. The red box uses the latest completed camera pose, and the magenta arrow shows estimated target motion relative to the background. Library callers can opt in with `EdgeTracker(camera_compensation=True)`.

The Car1 debugger opens full screen and starts paused on frame 0. The blue box marks the annotation used to seed tracking. When launched without `--annotations`, the debugger prompts for a box on the first frame. **Space** starts or pauses playback, **N** steps one frame and waits for its inference outcome, and **R** selects a new seed while paused. The red box shows the Kalman estimate and the orange box shows NanoTracker's raw result. When YOLO runs, its magenta search crop and arrow show the search region and motion direction. Its selected match is yellow, NanoTracker confirmations are cyan, and resumed tracking is green. The on-frame outcome identifies the engine and handoff decision. Playback pauses automatically on tracking loss. Each inference decision logs NanoTracker's raw `tracker_box` to the timestamped JSON Lines trace under `build/`.

In VS Code, open **Tasks: Run Task** and choose **Debug Car1 YOLO-Nano Handoff (CUDA)** or **Debug Car4 YOLO-Nano Handoff (CUDA)**. Both use CUDA NanoTracker, VisDrone YOLO, and camera compensation. Each opens full screen and starts paused with the frame 0 box from its annotation CSV.

### Annotation GUI

The search crop is orange during normal tracking and cyan when guided by Kalman during recovery. Drone-motion compensation starts off. Enable it with **Compensate drone motion**. When compensation moves the crop, a magenta outline shows its original position. Recovery checks candidates against the original target and a recent appearance reference. See the [search-area and overlay guide](docs/nanotracker-search-area.md).

Choose **Tasks: Run Task → Run Car1 Tracking GUI** to open the full 877-frame UAV123 10 FPS Car1 sequence using CUDA. Draw a box around the car on frame 0 and press **Start**. You can choose `data/car1.csv` for the ground-truth overlay after selecting the initial box.

In VS Code, choose **Tasks: Run Task → Run Car4 Tracking GUI** to play the bundled video using CUDA. The GUI takes the initial box from frame 0 of [car4.csv](data/car4.csv) and starts tracking automatically. The tracker box is green, ground truth is blue, and the Kalman-filtered box is yellow. Use the **Bounding box overlays** legend to toggle each box during playback or while paused.

```bash
uv run --no-sync python examples/nanotracker_gui.py --device cuda --car4
```

The separate ONNX GUI supports selecting a video, drawing an ROI, optional annotation CSV, IoU, and estimator controls:

```bash
uv run --no-sync python examples/nanotracker_gui.py --device cpu
```

Annotation CSV uses the header `frame,x,y,width,height` and zero-based frame numbers. Missing frame rows are allowed. See [Python usage](docs/usage.md) for workflow details; its older root-level commands and automatic GPU dependency claim are outdated. Use the paths and runtime installation instructions in this README.

### Convert an image sequence to MP4

```bash
uv run python scripts/image_sequence_to_mp4.py
```

Choose a contiguous numbered JPEG folder, destination, FPS, and resolution. `Source` keeps the source dimensions; other resolutions preserve the aspect ratio with black letterboxing. Output is H.264 MP4.

Check **Import annotations** to load UAV123 `x,y,width,height` text rows or NanoTracker `frame,x,y,width,height` CSV. The converter writes a matching `<video-name>.csv`, with boxes scaled and letterboxed to match the video. Each input image must have exactly one annotation row when annotations are imported.

Every conversion writes `<video-name>.json` with the source folder, frame count, FPS, source/output resolutions, and annotation paths when selected.

## Configuration

| Setting | Default | Purpose |
|---|---|---|
| Demo `--engine` | `rk3566` | Select `rk3566`, `onnx`, or `onnx_cuda`; `ncnn` is not implemented. |
| Demo `--model-path` / API `model_path` | Bundled or checkout models | Override the engine model directory. |
| Demo positional `video` | Package-relative `demo_data/car4.mp4` | Pass an existing video explicitly; the default sample is not bundled by the current build configuration. |
| GUI `--device` | `auto` | Select ONNX CPU/CUDA, with CPU fallback in auto mode. |
| Converter presets | `scripts/video_presets.yaml` | FPS: 10, 20, 30; resolutions: `Source`, `640x360`, `1280x720`. |

ONNX model directories must contain `nanotrack_backbone.onnx` and `nanotrack_head.onnx`. RK3566 directories must contain `backbone_template.rknn`, `backbone_search.rknn`, and `head.rknn`. ONNX models are available under `models/nanotrackv3` in the checkout but are not included in the standard RK3566 wheel.

## Project Structure

```text
src/nanotracker/  Library, tracking core, engines, and packaged demo
examples/        Video entry points, tracker comparison, and annotation GUI
scripts/         Conversion, ONNX export, CUDA checks, and CPU wheel build tools
models/          ONNX, RK3566, and local FEAR checkpoint files
third_party/     Optional external tracker source checkouts
ncnn_demo/       Standalone NCNN classification tutorial
tests/          Library API tests
docs/           Guides and saved implementation plans
```

## Development

Use `uv sync` for the development environment. Package version **0.1.0** and dependencies are declared in `pyproject.toml`; Hatchling builds the package.

```bash
uv build
```

To build a separate CPU wheel with ONNX models, the CPU runtime dependency, and ONNX defaults:

```bash
uv run python scripts/build_cpu_wheel.py
```

The CPU wheel is written to `dist/cpu/`. Formatting, linting, and a dedicated debugging workflow are unspecified in the project configuration.

## Testing

Run the API tests, converter tests, and GUI calculation self-check:

```bash
uv run python -m unittest discover -s tests
uv run python scripts/test_image_sequence_to_mp4.py
uv run python examples/nanotracker_gui.py --self-check
```

These checks do not validate real model inference or RK3566 hardware. With a separately configured CUDA runtime, use `uv run --no-sync python scripts/check_cuda.py` to check actual CUDA model execution.

## Documentation

- [Python usage](docs/usage.md) — annotation GUI workflow; see the command/dependency corrections above.
- [How NanoTrack works](docs/how-nanotrack-works.md) — models and matching explained.
- [FEARTracker example](docs/feartracker-example.md) — external setup, simple run, and frame-by-frame debug controls.
- [FEARTracker edge debug guide](docs/feartracker-edge-debug.md) — pipeline flow, loss/recovery decisions, overlays, controls, and logs.
- [NCNN Python tutorial](docs/ncnn-python-tutorial.md) — standalone image classification example.
- [Radxa Zero 3W RKNN setup](docs/radxa-zero3w-rknn.md) — NPU setup and model conversion. Its legacy `nanotracker_gui.py --engine rknn` runner commands do not match the current entry point; use `nanotracker-demo /path/to/video.mp4 --engine rk3566` with a display. The packaged demo has no headless option.

### Saved plans

Plans record design work and do not guarantee that every item is implemented.

- [Library plan](docs/library-plan.md)
- [FEARTracker example plan](docs/feartracker-example-plan.md)
- [FEARTracker ONNX export plan](docs/feartracker-onnx-export-plan.md)
- [FEARTracker debug demo plan](docs/feartracker-debug-plan.md)
- [FEARTracker estimator and YOLO handoff plan](docs/feartracker-yolo-handoff-plan.md)
- [RK3566 library plan](docs/rk3566-library-plan.md)
- [Version API plan](docs/version-api-plan.md)
- [Library exceptions plan](docs/library-exceptions-plan.md)
- [NCNN Python tutorial plan](docs/ncnn-python-tutorial-plan.md)
- [Radxa Zero 3W RKNN plan](docs/radxa-zero3w-rknn-plan.md)
- [Image-sequence converter plan](docs/image-sequence-mp4-converter-plan.md)
- [Kalman-estimator GUI plan](docs/kalman-estimator-gui-plan.md)

## Troubleshooting

- **Video cannot be read:** pass an existing video path explicitly and check that OpenCV can decode it.
- **Missing model files:** check the engine-specific filenames above and pass `--model-path` or `model_path` for an external directory.
- **Runtime unavailable:** install the runtime for the selected engine. On RK3566, check the NPU driver and matching Lite2 wheel. Use `--no-sync` when running with separately installed runtime packages.
- **CUDA unavailable:** check the NVIDIA driver and runtime compatibility. Do not install CPU and GPU ONNX Runtime wheels together. Run `scripts/check_cuda.py` to verify execution.
- **GUI cannot open:** run in a graphical session with OpenCV GUI support; the annotation GUI and converter additionally need Tkinter.

## Roadmap

No committed release roadmap is specified. Saved plans are linked above for design context.

## Contributing

A contribution policy is unspecified. Include reproduction steps for bugs and run the relevant checks before submitting changes.

## License

A project-wide license is unspecified. The vendored NanoTrack V3 models come from [HonglinChu/SiamTrackers NanoTrack](https://github.com/HonglinChu/SiamTrackers/tree/master/NanoTrack), licensed under Apache-2.0. Its license and model-change notice are in [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES/).
