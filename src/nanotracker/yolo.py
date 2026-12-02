"""Adapter for an Ultralytics detector loaded with VisDrone-trained weights."""

from .edge import Detection
from .types import BoundingBox


class VisDroneYOLO:
    """Wrap a caller-owned Ultralytics YOLO model with the edge detector interface."""

    def __init__(self, model, **predict_options):
        self._model = model
        self._options = predict_options
        self._options.setdefault("verbose", False)

    def __call__(self, image):
        for result in self._model.predict(image, **self._options):
            if result.boxes is None:
                continue
            boxes = result.boxes.cpu().numpy()
            for corners, score, class_id in zip(boxes.xyxy, boxes.conf, boxes.cls):
                x1, y1, x2, y2 = map(float, corners)
                yield Detection(BoundingBox(x1, y1, x2 - x1, y2 - y1), int(class_id), float(score))
