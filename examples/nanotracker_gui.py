#!/usr/bin/env python3
"""Track one selected object in a local video with NanoTrack V3.

The user selects an initial box, the backbone extracts template and search features,
and the head ranks candidate boxes on each following frame. The best candidate updates
the tracked box, which OpenCV displays alongside optional ground-truth annotations.
"""

import argparse
import base64
import csv
import queue
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from nanotracker.camera_motion import background_motion


ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "nanotrackv3"
BACKBONE = MODEL_DIR / "nanotrack_backbone.onnx"
HEAD = MODEL_DIR / "nanotrack_head.onnx"

CONTEXT_AMOUNT = 0.5  # Extra context around the target box.
EXEMPLAR_SIZE = 127  # Template crop size in pixels.
INSTANCE_SIZE = 255  # Search crop size in pixels.
OUTPUT_SIZE = 15  # Matching-head grid width and height.
STRIDE = 16  # Input pixels represented by one output cell.
WINDOW_INFLUENCE = 0.455  # Bias toward locations near the previous target.
KALMAN_MIN_SCORE = 0.9
KALMAN_MIN_APPEARANCE = 0.65
KALMAN_MIN_RECENT_APPEARANCE = 0.75
APPEARANCE_CHECK_INTERVAL = 3
PENALTY_K = 0.138  # Penalize abrupt scale or aspect-ratio changes.
LR = 0.348  # Update rate for the tracked box.


def iou(a: np.ndarray, b: np.ndarray) -> float:
    """Intersection over union for two [x, y, width, height] boxes."""
    left, top = np.maximum(a[:2], b[:2])
    right, bottom = np.minimum(a[:2] + a[2:], b[:2] + b[2:])
    intersection = np.prod(np.maximum(0, [right - left, bottom - top]))
    union = a[2] * a[3] + b[2] * b[3] - intersection
    return float(intersection / union) if union else 0.0


def load_annotations(path: str | None) -> dict[int, np.ndarray]:
    """Load frame-indexed ground-truth boxes from an optional CSV file."""
    if not path:
        return {}
    with open(path, newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        required = {"frame", "x", "y", "width", "height"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError("annotation CSV must have frame,x,y,width,height headers")
        return {
            int(row["frame"]): np.array(
                [float(row["x"]), float(row["y"]), float(row["width"]), float(row["height"])]
            )
            for row in reader
        }


def crop_box(center: np.ndarray, size: int) -> tuple[int, int, int, int]:
    x, y = np.floor(center - size / 2).astype(int)
    return int(x), int(y), size, size


def crop(frame: np.ndarray, box: tuple[int, int, int, int], output_size: int, mean: np.ndarray) -> np.ndarray:
    """Extract a padded square crop and convert it to an NCHW float tensor."""
    x0, y0, width, height = box
    x1, y1 = x0 + width - 1, y0 + height - 1
    left, top = max(0, -x0), max(0, -y0)
    right, bottom = max(0, x1 - frame.shape[1] + 1), max(0, y1 - frame.shape[0] + 1)
    padded = cv2.copyMakeBorder(frame, top, bottom, left, right, cv2.BORDER_CONSTANT, value=mean.tolist())
    patch = padded[y0 + top : y1 + top + 1, x0 + left : x1 + left + 1]
    if output_size != width:
        patch = cv2.resize(patch, (output_size, output_size))
    return patch.transpose(2, 0, 1)[None].astype(np.float32)


class KalmanBoxEstimator:
    """Estimate center, square root of area, and aspect ratio with constant velocities."""

    def __init__(self) -> None:
        self.filter = cv2.KalmanFilter(8, 4)
        self.filter.transitionMatrix = np.eye(8, dtype=np.float32)
        self.filter.transitionMatrix[:4, 4:] = np.eye(4, dtype=np.float32)
        self.filter.measurementMatrix = np.hstack((np.eye(4), np.zeros((4, 4)))).astype(np.float32)
        self.filter.processNoiseCov = np.eye(8, dtype=np.float32) * 0.01
        self.filter.measurementNoiseCov = np.eye(4, dtype=np.float32) * 0.1
        self.filter.errorCovPost = np.eye(8, dtype=np.float32)

    @staticmethod
    def _state(box: np.ndarray | tuple[float, float, float, float]) -> np.ndarray:
        x, y, width, height = box
        size = np.sqrt(width * height)
        return np.array([x + width / 2, y + height / 2, size, width / height], dtype=np.float32)

    @staticmethod
    def _box(state: np.ndarray) -> np.ndarray:
        center_x, center_y, size, ratio = state[:4].ravel()
        size = max(1.0, float(size))
        aspect_scale = np.sqrt(max(0.001, float(ratio)))
        width, height = max(1.0, size * aspect_scale), max(1.0, size / aspect_scale)
        return np.array([center_x - width / 2, center_y - height / 2, width, height], dtype=np.float32)

    def initialize(self, box: np.ndarray | tuple[float, float, float, float]) -> None:
        state = self._state(box)
        self.filter.statePost = np.r_[state, np.zeros(4, dtype=np.float32)].reshape(8, 1)

    def predict(self) -> np.ndarray:
        return self._box(self.filter.predict())

    def center_nis(self, measurement: np.ndarray) -> float:
        """Measure the center residual relative to its predicted covariance."""
        h = self.filter.measurementMatrix[:2]
        r = self.filter.measurementNoiseCov[:2, :2]
        residual = self._state(measurement)[:2] - (h @ self.filter.statePre).ravel()
        covariance = h @ self.filter.errorCovPre @ h.T + r
        return float(residual @ np.linalg.solve(covariance, residual))

    def correct(self, measurement: np.ndarray) -> np.ndarray:
        return self._box(self.filter.correct(self._state(measurement).reshape(4, 1)))


def should_correct(estimate: np.ndarray, measurement: np.ndarray, enabled: bool, threshold: float) -> bool:
    """Return whether a low-overlap measurement should be rejected."""
    return enabled and iou(estimate, measurement) < threshold


def matching_annotation(video_path: str | Path) -> Path | None:
    """Return the sibling CSV sharing the selected video's basename, when present."""
    candidate = Path(video_path).with_suffix(".csv")
    return candidate if candidate.is_file() else None


def project_search_center(center, transform, side, frame_shape) -> np.ndarray:
    projected = (transform @ np.r_[center, 1])[:2]
    height, width = frame_shape[:2]
    if (np.isfinite(projected).all() and np.all(projected >= 0)
            and np.all(projected < [width, height]) and np.linalg.norm(projected - center) <= side / 2):
        return projected
    return center


class NanoTracker:
    def __init__(self, device: str):
        """Load ONNX models and prepare the candidate grid and motion window."""
        import onnxruntime as ort

        if device != "cpu" and hasattr(ort, "preload_dlls"):
            ort.preload_dlls(directory="")
        available = ort.get_available_providers()
        if device == "cuda" and "CUDAExecutionProvider" not in available:
            raise RuntimeError("CUDA was requested but CUDAExecutionProvider is unavailable")
        providers = ["CPUExecutionProvider"] if device == "cpu" else ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if device == "auto" and "CUDAExecutionProvider" not in available:
            providers = ["CPUExecutionProvider"]
        self.backbone = ort.InferenceSession(BACKBONE, providers=providers)
        self.provider = self.backbone.get_providers()[0]
        if device == "cuda" and self.provider != "CUDAExecutionProvider":
            raise RuntimeError("CUDA was requested but ONNX Runtime could not initialize it")
        self.head = ort.InferenceSession(HEAD, providers=[self.provider])
        coordinates = np.arange(OUTPUT_SIZE) * STRIDE - (OUTPUT_SIZE // 2) * STRIDE
        x, y = np.meshgrid(coordinates, coordinates)
        self.points = np.column_stack((x.ravel(), y.ravel())).astype(np.float32)
        window = np.outer(np.hanning(OUTPUT_SIZE), np.hanning(OUTPUT_SIZE))
        self.window = window.ravel()

    def _run_backbone(self, image: np.ndarray) -> np.ndarray:
        """Extract features from a template or search image tensor."""
        return self.backbone.run(None, {"input": image})[0]

    def _run_head(self, template: np.ndarray, search: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Match template and search features to produce scores and box offsets."""
        return self.head.run(None, {"input1": template, "input2": search})

    def _template_features(self, frame: np.ndarray, center: np.ndarray, size: np.ndarray) -> np.ndarray:
        context = size + CONTEXT_AMOUNT * size.sum()
        side = round(np.sqrt(context[0] * context[1]))
        template = crop(frame, crop_box(center, side), EXEMPLAR_SIZE, self.mean)
        return self._run_backbone(template)

    def verify_appearance(self, frame: np.ndarray, box: np.ndarray, score: float, center_nis: float) -> bool:
        """Check the fixed and recent references. Adapt only on strong matches."""
        x, y, width, height = box
        center = np.array([x + (width - 1) / 2, y + (height - 1) / 2])
        candidate = self._template_features(frame, center, box[2:]).ravel()
        candidate = candidate / max(np.linalg.norm(candidate), 1e-10)
        original_match = float(self.original_appearance @ candidate)
        recent_match = float(self.recent_appearance @ candidate)
        accepted = original_match >= KALMAN_MIN_APPEARANCE or recent_match >= KALMAN_MIN_RECENT_APPEARANCE
        if accepted and score >= 0.95 and center_nis <= 50 and (original_match >= 0.75 or recent_match >= 0.80):
            recent = 0.8 * self.recent_appearance + 0.2 * candidate
            self.recent_appearance = recent / np.linalg.norm(recent)
        return accepted

    def initialize(self, frame: np.ndarray, box: tuple[float, float, float, float]) -> None:
        """Store the initial box and extract its template features."""
        x, y, width, height = box
        self.center = np.array([x + (width - 1) / 2, y + (height - 1) / 2])
        self.size = np.array([width, height])
        self.mean = frame.mean(axis=(0, 1))
        self.template = self._template_features(frame, self.center, self.size)
        reference = self.template.ravel()
        self.original_appearance = reference / max(np.linalg.norm(reference), 1e-10)
        self.recent_appearance = self.original_appearance

    def reset(self, box: np.ndarray, frame: np.ndarray) -> None:
        """Move the search state to an externally supplied box without replacing its template."""
        x, y, width, height = box
        self.center = np.clip(np.array([x + (width - 1) / 2, y + (height - 1) / 2]), 0, [frame.shape[1], frame.shape[0]])
        self.size = np.clip(np.array([width, height]), 10, [frame.shape[1], frame.shape[0]])

    def track(self, frame: np.ndarray, motion: np.ndarray | None = None) -> tuple[np.ndarray, float]:
        """Score candidate boxes in a new frame and update the tracked box."""
        context = self.size + CONTEXT_AMOUNT * self.size.sum()
        template_size = np.sqrt(context[0] * context[1])
        scale = EXEMPLAR_SIZE / template_size
        side = round(template_size * INSTANCE_SIZE / EXEMPLAR_SIZE)
        self.original_search_box = crop_box(self.center, side)
        self.motion_applied = False
        if motion is not None:
            projected = project_search_center(self.center, motion, side, frame.shape)
            self.motion_applied = projected is not self.center
            self.center = projected
        self.search_box = crop_box(self.center, side)
        search = crop(frame, self.search_box, INSTANCE_SIZE, self.mean)
        search_features = self._run_backbone(search)
        cls, loc = self._run_head(self.template, search_features)

        logits = cls[0].reshape(2, -1).T
        scores = np.exp(logits[:, 1] - np.logaddexp(logits[:, 0], logits[:, 1]))
        delta = loc[0].reshape(4, -1).copy()
        delta[0] = self.points[:, 0] - delta[0]
        delta[1] = self.points[:, 1] - delta[1]
        delta[2] = self.points[:, 0] + delta[2]
        delta[3] = self.points[:, 1] + delta[3]
        boxes = np.vstack(((delta[0] + delta[2]) / 2, (delta[1] + delta[3]) / 2, delta[2] - delta[0], delta[3] - delta[1]))

        def change(value: np.ndarray) -> np.ndarray:
            """Return a symmetric ratio penalty no smaller than one."""
            return np.maximum(value, 1 / value)

        def padded_size(width: np.ndarray, height: np.ndarray) -> np.ndarray:
            """Calculate NanoTrack's context-padded box size."""
            pad = (width + height) / 2
            return np.sqrt((width + pad) * (height + pad))

        scale_penalty = change(padded_size(boxes[2], boxes[3]) / padded_size(self.size[0] * scale, self.size[1] * scale))
        ratio_penalty = change((self.size[0] / self.size[1]) / (boxes[2] / boxes[3]))
        penalty = np.exp(-(ratio_penalty * scale_penalty - 1) * PENALTY_K)
        best = np.argmax(penalty * scores * (1 - WINDOW_INFLUENCE) + self.window * WINDOW_INFLUENCE)
        box = boxes[:, best] / scale
        learning_rate = penalty[best] * scores[best] * LR
        self.center += box[:2]
        self.size = self.size * (1 - learning_rate) + box[2:] * learning_rate
        self.center = np.clip(self.center, 0, [frame.shape[1], frame.shape[0]])
        self.size = np.clip(self.size, 10, [frame.shape[1], frame.shape[0]])
        return np.r_[self.center - self.size / 2, self.size], float(scores[best])


def draw_box(frame: np.ndarray, box: np.ndarray, color: tuple[int, int, int], label: str, *, ground_truth: bool = False) -> None:
    """Draw a labeled bounding box on an OpenCV frame."""
    x, y, width, height = np.round(box).astype(int)
    cv2.rectangle(frame, (x, y), (x + width, y + height), color, 1 if ground_truth else 2)
    label_y = min(frame.shape[0] - 4, y + height + 18) if ground_truth else max(18, y - 6)
    cv2.putText(frame, label, (x, label_y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)


def self_check() -> None:
    """Check the bounding-box overlap helper on known cases."""
    assert iou(np.array([0, 0, 10, 10]), np.array([0, 0, 10, 10])) == 1.0
    assert iou(np.array([0, 0, 2, 2]), np.array([3, 3, 2, 2])) == 0.0

    estimator = KalmanBoxEstimator()
    initial = np.array([10, 20, 40, 10])
    estimator.initialize(initial)
    assert np.allclose(estimator.filter.statePost[:4, 0], [30, 25, 20, 4])
    assert np.allclose(estimator.predict(), initial)
    assert estimator.center_nis(initial) == 0.0
    assert estimator.center_nis(initial + [10, 0, 0, 0]) > 0.0
    posterior = estimator.correct(np.array([20, 20, 36, 16]))
    assert 36 < posterior[2] < 40 and 10 < posterior[3] < 16


def parse_roi(value: str) -> tuple[float, float, float, float]:
    """Parse and validate an ``x,y,width,height`` command-line ROI."""
    try:
        box = tuple(float(number) for number in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("ROI must be x,y,width,height") from error
    if len(box) != 4 or box[2] <= 0 or box[3] <= 0:
        raise argparse.ArgumentTypeError("ROI must be x,y,width,height with positive width and height")
    return box


def warm_tracker(device: str) -> NanoTracker:
    """Load and exercise both models before the user begins drawing an ROI."""
    tracker = NanoTracker(device)
    frame = np.zeros((255, 255, 3), dtype=np.uint8)
    tracker.initialize(frame, (80, 80, 64, 64))
    tracker.track(frame)
    return tracker


BOX_LEGEND = {
    "final": ((0, 0, 255), "Final", "Selected output"),
    "tracker": ((0, 255, 0), "Tracker", "Raw tracker result"),
    "truth": ((255, 0, 0), "Ground truth", "CSV annotation"),
    "kalman": ((0, 255, 255), "Kalman", "Filtered or predicted box"),
    "search": ((0, 165, 255), "Search", "Normal tracker crop"),
    "recovery": ((255, 255, 0), "Kalman search", "Recovery crop"),
    "original": ((255, 0, 255), "Original search", "Crop before motion compensation"),
}


class TrackerApp:
    """One-window GUI for video selection, ROI selection, and live tracking."""

    PREVIEW_WIDTH = 960
    PREVIEW_HEIGHT = 540

    def __init__(
        self, root, device: str, video_path: str | None = None, *,
        autoplay_annotations: bool = False, auto_load_annotations: bool = True,
    ) -> None:
        import tkinter as tk
        from tkinter import messagebox, ttk

        self.root, self.tk, self.ttk, self.device = root, tk, ttk, device
        self.video_path = tk.StringVar(value=video_path or "")
        self.annotation_path = tk.StringVar()
        self.auto_load_annotations = auto_load_annotations
        self.visible_boxes = {kind: tk.BooleanVar(value=True) for kind in BOX_LEGEND}
        self.visible_boxes["truth"].set(auto_load_annotations)
        self.correct_tracker = tk.BooleanVar()
        self.compensate_motion = tk.BooleanVar(value=False)
        self.threshold = tk.StringVar(value="0.20")
        self.status = tk.StringVar(value="Warming ONNX Runtime…")
        self.capture = None
        self.first_frame: np.ndarray | None = None
        self.display_frame: np.ndarray | None = None
        self.box_overlays: dict[str, tuple[np.ndarray | tuple[int, int, int, int], str]] = {}
        self.autoplay = False
        self.annotations: dict[int, np.ndarray] = {}
        self.roi: tuple[float, float, float, float] | None = None
        self.drag_start: tuple[float, float] | None = None
        self.roi_shape = None
        self.frame_shape = None
        self.preview_scale = 1.0
        self.preview_offset = (0, 0)
        self.photo = None
        self.tracker: NanoTracker | None = None
        self.estimator: KalmanBoxEstimator | None = None
        self.running = False
        self.paused = False
        self.play_timer = None
        self.frame_index = 0
        self.warm_results: queue.Queue[tuple[str, object]] = queue.Queue()

        root.title("NanoTracker")
        root.columnconfigure(1, weight=1)
        root.rowconfigure(5, weight=1)
        self._path_row("Video", self.video_path, self.choose_video, 0, "Choose video")
        self.ttk.Label(root, text="Annotations").grid(row=1, column=0, padx=8, pady=4, sticky="w")
        self.annotation_entry = ttk.Entry(root, textvariable=self.annotation_path)
        self.annotation_entry.grid(row=1, column=1, padx=8, pady=4, sticky="ew")
        self.annotation_button = ttk.Button(root, text="Choose CSV", command=self.choose_annotations)
        self.annotation_button.grid(row=1, column=2, padx=8, pady=4)
        legend = ttk.LabelFrame(root, text="Bounding box overlays")
        legend.grid(row=2, column=0, columnspan=3, padx=8, pady=4, sticky="ew")
        for index, (kind, (color, name, description)) in enumerate(BOX_LEGEND.items()):
            row, column = divmod(index, 4)
            item = ttk.Frame(legend)
            item.grid(row=row, column=column, padx=6, sticky="w")
            blue, green, red = color
            tk.Label(item, background=f"#{red:02x}{green:02x}{blue:02x}", width=2).pack(side="left")
            ttk.Checkbutton(
                item, text=f"{name} · {description}", variable=self.visible_boxes[kind], command=self.render_frame,
            ).pack(side="left")
        controls = ttk.Frame(root)
        controls.grid(row=3, column=0, columnspan=3, padx=8, pady=4, sticky="ew")
        correction = ttk.Checkbutton(controls, text="Correct tracker on disagreement", variable=self.correct_tracker)
        correction.pack(side="left", padx=(12, 4))
        ttk.Label(controls, text="IoU threshold").pack(side="left", padx=(8, 4))
        ttk.Spinbox(controls, from_=0.01, to=0.99, increment=0.01, textvariable=self.threshold, width=5).pack(side="left")
        buttons = ttk.Frame(root)
        buttons.grid(row=4, column=0, columnspan=3, padx=8, pady=4, sticky="e")
        ttk.Checkbutton(
            buttons, text="Compensate drone motion", variable=self.compensate_motion,
            command=lambda: correction.configure(state="disabled" if self.compensate_motion.get() else "normal"),
        ).pack(side="left", padx=4)
        self.start_button = ttk.Button(buttons, text="Start", command=self.start, state="disabled")
        self.start_button.pack(side="left", padx=4)
        self.pause_button = ttk.Button(buttons, text="Pause", command=self.pause, state="disabled")
        self.pause_button.pack(side="left", padx=4)
        self.step_button = ttk.Button(buttons, text="Step frame", command=self.step, state="disabled")
        self.step_button.pack(side="left", padx=4)
        self.stop_button = ttk.Button(buttons, text="Stop", command=self.stop, state="disabled")
        self.stop_button.pack(side="left", padx=4)
        self.canvas = tk.Canvas(root, width=self.PREVIEW_WIDTH, height=self.PREVIEW_HEIGHT, background="black", highlightthickness=0)
        self.canvas.grid(row=5, column=0, columnspan=3, padx=8, pady=4, sticky="nsew")
        self.canvas.bind("<ButtonPress-1>", self.begin_roi)
        self.canvas.bind("<B1-Motion>", self.drag_roi)
        self.canvas.bind("<ButtonRelease-1>", self.finish_roi)
        ttk.Label(root, textvariable=self.status).grid(row=6, column=0, columnspan=3, padx=8, pady=(0, 8), sticky="w")

        threading.Thread(target=self._warm, daemon=True).start()
        root.after(50, self.poll_warmup)
        if video_path:
            self.load_video()
        if autoplay_annotations and self.first_frame is not None:
            csv_path = Path(video_path).with_suffix(".csv")
            self.annotation_path.set(str(csv_path))
            try:
                seed = load_annotations(str(csv_path))[0]
                if not np.isfinite(seed).all() or min(seed[2:]) <= 0:
                    raise ValueError("Frame 0 box must be finite with positive dimensions.")
            except (OSError, KeyError, ValueError):
                messagebox.showerror("Preset annotations", f"A valid frame 0 box is required in {csv_path}.")
            else:
                self.roi = tuple(seed)
                self.autoplay = True
                self.show_frame(self.first_frame)

    def _path_row(self, label, variable, command, row, button_label) -> None:
        self.ttk.Label(self.root, text=label).grid(row=row, column=0, padx=8, pady=4, sticky="w")
        self.ttk.Entry(self.root, textvariable=variable).grid(row=row, column=1, padx=8, pady=4, sticky="ew")
        self.ttk.Button(self.root, text=button_label, command=command).grid(row=row, column=2, padx=8, pady=4)

    def _warm(self) -> None:
        try:
            self.warm_results.put(("ready", warm_tracker(self.device)))
        except Exception as error:
            self.warm_results.put(("error", error))

    def poll_warmup(self) -> None:
        try:
            kind, value = self.warm_results.get_nowait()
        except queue.Empty:
            self.root.after(50, self.poll_warmup)
            return
        if kind == "error":
            self.status.set(f"Cannot start ONNX Runtime: {value}")
            return
        self.tracker = value
        self.status.set(f"Ready: {self.tracker.provider}. Choose a video and draw its ROI.")
        if self.first_frame is not None:
            self.start_button.configure(state="normal")
        if self.autoplay:
            self.autoplay = False
            self.start()

    def choose_video(self) -> None:
        from tkinter import filedialog

        path = filedialog.askopenfilename(title="Choose video", filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv"), ("All files", "*.*")])
        if path:
            self.video_path.set(path)
            self.load_video()

    def choose_annotations(self) -> None:
        from tkinter import filedialog

        path = filedialog.askopenfilename(title="Choose annotation CSV", filetypes=[("CSV files", "*.csv")])
        if path:
            self.annotation_path.set(path)

    def load_video(self) -> None:
        from tkinter import messagebox

        self.autoplay = False
        self.stop()
        if self.capture:
            self.capture.release()
        self.capture = cv2.VideoCapture(self.video_path.get())
        ok, self.first_frame = self.capture.read()
        if not ok:
            self.first_frame = None
            messagebox.showerror("Cannot read video", "Cannot read the selected video.")
            return
        self.capture.set(cv2.CAP_PROP_POS_FRAMES, 1)
        self.roi = None
        self.frame_index = 0
        annotation = matching_annotation(self.video_path.get()) if self.auto_load_annotations else None
        self.annotation_path.set(str(annotation) if annotation else "")
        self.show_frame(self.first_frame)
        if self.tracker:
            self.start_button.configure(state="normal")
        self.status.set("Draw a box around the target, then press Start.")

    def begin_roi(self, event) -> None:
        if self.first_frame is None or self.running:
            return
        self.drag_start = (event.x, event.y)
        if self.roi_shape:
            self.canvas.delete(self.roi_shape)
        self.roi_shape = self.canvas.create_rectangle(event.x, event.y, event.x, event.y, outline="white", width=2)

    def drag_roi(self, event) -> None:
        if self.drag_start and self.roi_shape:
            self.canvas.coords(self.roi_shape, *self.drag_start, event.x, event.y)

    def finish_roi(self, event) -> None:
        if not self.drag_start or self.first_frame is None:
            return
        x0, y0 = self.drag_start
        x1, y1 = event.x, event.y
        self.drag_start = None
        left, top = min(x0, x1), min(y0, y1)
        width, height = abs(x1 - x0), abs(y1 - y0)
        if width < 2 or height < 2:
            self.status.set("Draw a larger target box.")
            return
        offset_x, offset_y = self.preview_offset
        self.roi = ((left - offset_x) / self.preview_scale, (top - offset_y) / self.preview_scale, width / self.preview_scale, height / self.preview_scale)
        self.status.set("ROI selected. Press Start.")

    def start(self) -> None:
        from tkinter import messagebox

        if not self.tracker:
            self.status.set("Still warming ONNX Runtime…")
            return
        if self.first_frame is None or not self.capture:
            messagebox.showerror("Choose video", "Choose a readable video first.")
            return
        if not self.roi:
            messagebox.showerror("Draw ROI", "Draw a box around the target first.")
            return
        try:
            threshold = float(self.threshold.get())
            if not 0 < threshold < 1:
                raise ValueError
            self.annotations = load_annotations(self.annotation_path.get()) if self.annotation_path.get() else {}
        except (OSError, ValueError):
            messagebox.showerror("Annotations or threshold", "Use a valid annotation CSV and an IoU threshold between 0 and 1.")
            return
        self.tracker.initialize(self.first_frame, self.roi)
        self.previous_gray = cv2.cvtColor(self.first_frame, cv2.COLOR_BGR2GRAY)
        self.estimator = KalmanBoxEstimator()
        self.estimator.initialize(self.roi)
        self.recovering = False
        self.capture.set(cv2.CAP_PROP_POS_FRAMES, 1)
        self.frame_index = 0
        self.running, self.paused = True, False
        if self.roi_shape:
            self.canvas.delete(self.roi_shape)
            self.roi_shape = None
        self.start_button.configure(state="disabled")
        self.pause_button.configure(state="normal", text="Pause")
        self.stop_button.configure(state="normal")
        self.status.set(f"Tracking with {self.tracker.provider}.")
        initial = np.asarray(self.roi)
        boxes = {"tracker": (initial, "track")}
        truth = self.annotations.get(0)
        if truth is not None:
            boxes["truth"] = (truth, "truth")
        boxes["final"] = (initial, "Final: initial")
        self.show_frame(self.first_frame, boxes)
        self.play_timer = self.root.after(1, self.play_next)

    def pause(self) -> None:
        if not self.running:
            return
        self.set_paused(not self.paused)
        self.status.set(f"Paused at frame {self.frame_index}." if self.paused else "Playing…")
        if not self.paused:
            self.play_timer = self.root.after(1, self.play_next)

    def set_paused(self, paused: bool) -> None:
        if self.play_timer is not None:
            self.root.after_cancel(self.play_timer)
            self.play_timer = None
        self.paused = paused
        self.pause_button.configure(text="Play" if paused else "Pause")
        self.step_button.configure(state="normal" if paused else "disabled")

    def play_next(self) -> None:
        self.play_timer = None
        self.track_next()
        if self.running and not self.paused:
            self.play_timer = self.root.after(1, self.play_next)

    def step(self) -> None:
        if self.running and self.paused:
            self.track_next()

    def stop(self) -> None:
        was_running = self.running
        self.running = False
        self.set_paused(False)
        self.pause_button.configure(state="disabled", text="Pause")
        self.stop_button.configure(state="disabled")
        if self.tracker and self.first_frame is not None:
            self.start_button.configure(state="normal")
        if was_running:
            self.show_frame(self.first_frame)
            self.status.set("Stopped. Draw a new ROI or press Start to restart.")

    def track_next(self) -> None:
        if not self.running or not self.capture or not self.tracker or not self.estimator:
            return
        ok, frame = self.capture.read()
        if not ok:
            self.stop()
            self.status.set("Video complete.")
            return
        started = time.perf_counter()
        estimate = self.estimator.predict()
        enabled = self.compensate_motion.get()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        was_recovering = self.recovering
        motion = None
        if self.recovering:
            self.tracker.reset(estimate, frame)
        elif enabled:
            motion = background_motion(self.previous_gray, gray, self.tracker.center, self.tracker.size)
        self.previous_gray = gray
        measurement, confidence = self.tracker.track(frame, motion)
        self.frame_index += 1
        corrected = should_correct(
            estimate, measurement, self.correct_tracker.get() and not enabled and not self.recovering,
            float(self.threshold.get()),
        )
        if corrected:
            self.tracker.reset(estimate, frame)
        elif confidence < KALMAN_MIN_SCORE:
            self.recovering = True
        elif self.recovering or self.frame_index % APPEARANCE_CHECK_INTERVAL == 0:
            center_nis = self.estimator.center_nis(measurement)
            self.recovering = not self.tracker.verify_appearance(frame, measurement, confidence, center_nis)
            if not self.recovering:
                estimate = self.estimator.correct(measurement)
        display = frame.copy()
        boxes = {}
        if self.tracker.search_box != self.tracker.original_search_box:
            boxes["original"] = (self.tracker.original_search_box, "")
        search_kind = "recovery" if was_recovering else "search"
        boxes[search_kind] = (self.tracker.search_box, BOX_LEGEND[search_kind][1])
        boxes["tracker"] = (measurement, "track")
        boxes["kalman"] = (estimate, "Kalman")
        truth = self.annotations.get(self.frame_index)
        if truth is not None:
            boxes["truth"] = (truth, f"truth IoU {iou(measurement, truth):.2f}")
        elapsed = time.perf_counter() - started
        motion_status = "off" if not enabled else "applied" if self.tracker.motion_applied else "skipped"
        suffix = " corrected" if corrected else ""
        recovery = " | reacquiring" if self.recovering else ""
        status = f"Frame {self.frame_index} | Tracker score {confidence:.3f} | FPS {int(1 / elapsed):03d}{suffix} | motion {motion_status}{recovery}"
        cv2.putText(display, status, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        boxes["final"] = (estimate, "Final: Kalman") if self.recovering or corrected else (measurement, "Final: track")
        self.show_frame(display, boxes)
        if self.recovering and not was_recovering:
            reason = "low tracker score" if confidence < KALMAN_MIN_SCORE else "appearance mismatch"
            self.set_paused(True)
            self.status.set(f"Tracking lost at frame {self.frame_index} ({reason}). Step frame or Play.")
        elif was_recovering and not self.recovering:
            self.status.set(f"Target reacquired at frame {self.frame_index}.")
        elif self.paused:
            state = "Searching around the Kalman prediction" if self.recovering else "Tracking"
            self.status.set(f"{state} at frame {self.frame_index}. Step frame or Play.")

    def show_frame(self, frame: np.ndarray, boxes: dict | None = None) -> None:
        self.display_frame = frame
        self.box_overlays = boxes if boxes is not None else {}
        self.render_frame()

    def render_frame(self) -> None:
        frame = self.display_frame
        if frame is None:
            return
        if self.box_overlays:
            frame = frame.copy()
        for kind, (box, label) in self.box_overlays.items():
            if not self.visible_boxes[kind].get():
                continue
            color = BOX_LEGEND[kind][0]
            if kind in ("original", "search", "recovery"):
                cv2.rectangle(frame, box, color, 1 if kind == "original" else 2)
                if label:
                    x, y, _, _ = box
                    cv2.putText(frame, label, (max(0, x), max(18, y - 6)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
            else:
                draw_box(frame, box, color, label, ground_truth=kind == "truth")
        height, width = frame.shape[:2]
        self.preview_scale = min(self.PREVIEW_WIDTH / width, self.PREVIEW_HEIGHT / height)
        preview_size = (round(width * self.preview_scale), round(height * self.preview_scale))
        preview = cv2.resize(frame, preview_size)
        offset_x = (self.PREVIEW_WIDTH - preview_size[0]) // 2
        offset_y = (self.PREVIEW_HEIGHT - preview_size[1]) // 2
        self.preview_offset = (offset_x, offset_y)
        canvas_frame = np.zeros((self.PREVIEW_HEIGHT, self.PREVIEW_WIDTH, 3), dtype=np.uint8)
        canvas_frame[offset_y : offset_y + preview_size[1], offset_x : offset_x + preview_size[0]] = preview
        ok, encoded = cv2.imencode(".png", canvas_frame)
        if not ok:
            return
        self.photo = self.tk.PhotoImage(data=base64.b64encode(encoded.tobytes()), format="png")
        if self.frame_shape:
            self.canvas.itemconfigure(self.frame_shape, image=self.photo)
        else:
            self.frame_shape = self.canvas.create_image(0, 0, image=self.photo, anchor="nw")
        self.canvas.tag_lower(self.frame_shape)
        if self.roi_shape:
            self.canvas.delete(self.roi_shape)
            self.roi_shape = None
        if self.roi and not self.running:
            x, y, width, height = self.roi
            self.roi_shape = self.canvas.create_rectangle(x * self.preview_scale + offset_x, y * self.preview_scale + offset_y, (x + width) * self.preview_scale + offset_x, (y + height) * self.preview_scale + offset_y, outline="white", width=2)


def main() -> None:
    """Run the one-screen GUI or preserve the existing headless mode."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--input", help="local video path; omitting it opens the file chooser")
    source.add_argument("--car4", dest="preset", action="store_const", const="car4",
                        help="play Car4 using its frame 0 annotation")
    source.add_argument("--car1", dest="preset", action="store_const", const="car1",
                        help="open the full Car1 sequence for manual target selection")
    parser.add_argument("--roi", type=parse_roi, help="initial box: x,y,width,height")
    parser.add_argument("--no-display", action="store_true", help="run without OpenCV windows")
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    if args.preset and args.no_display:
        parser.error(f"--{args.preset} requires the GUI")
    if args.self_check:
        self_check()
        return
    if not BACKBONE.is_file() or not HEAD.is_file():
        sys.exit(f"NanoTrack V3 model files are missing from {MODEL_DIR}")
    if args.no_display and (not args.input or not args.roi):
        sys.exit("--no-display requires --input and --roi")

    if not args.no_display:
        import tkinter as tk

        video_path = str(ROOT / "data" / f"{args.preset}.mp4") if args.preset else args.input
        if args.preset and not Path(video_path).is_file():
            parser.error(f"Preset video is missing: {video_path}")
        root = tk.Tk()
        TrackerApp(
            root, args.device, video_path,
            autoplay_annotations=args.preset == "car4", auto_load_annotations=args.preset != "car1",
        )
        root.mainloop()
        return

    capture = cv2.VideoCapture(args.input)
    ok, frame = capture.read()
    if not ok:
        sys.exit("Cannot read the selected video")
    try:
        tracker = NanoTracker(args.device)
    except Exception as error:
        sys.exit(f"Cannot start ONNX Runtime: {error}")
    tracker.initialize(frame, args.roi)
    print(f"Using {tracker.provider}")

    frame_index = 0
    total_seconds = 0.0
    while True:
        started = time.perf_counter()
        ok, frame = capture.read()
        if not ok:
            break
        frame_index += 1
        predicted, confidence = tracker.track(frame)
        elapsed = time.perf_counter() - started
        total_seconds += elapsed
        fps = 1 / elapsed
    capture.release()
    if frame_index:
        print(f"Processed {frame_index} frames at {frame_index / total_seconds:.1f} FPS")


if __name__ == "__main__":
    main()
