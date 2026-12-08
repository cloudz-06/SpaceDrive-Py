"""
object_detection.py — Lightweight Pretrained YOLO Object Detection

Integrates Ultralytics YOLO11n (`yolo11n.pt`) for road-scene detection
with GPU/CPU fallback, configurable confidence thresholds, class filtering,
and structured JSON-ready bounding-box outputs.
"""

from dataclasses import asdict, dataclass
import time
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from config import (
    DEFAULT_DETECTION_CONF,
    DEFAULT_DETECTION_IOU,
    DEFAULT_INFERENCE_SIZE,
    ROAD_SCENE_CLASSES,
    YOLO_MODEL_NAME,
)
from utils.hardware import release_gpu_memory, select_device


@dataclass
class DetectionResult:
    """Structured output returned by ObjectDetector.detect()."""

    detections: List[Dict[str, Any]]
    count: int
    class_counts: Dict[str, int]
    inference_time_ms: float
    device_used: str
    model_name: str
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Serializes detection result to dictionary."""
        return asdict(self)


class ObjectDetector:
    """
    Wrapper around a lightweight pretrained YOLO model (default: yolo11n.pt).
    Separates model loading from inference and exposes explicit GPU release.
    """

    def __init__(
        self,
        model_name: str = YOLO_MODEL_NAME,
        prefer_gpu: bool = True,
        imgsz: int = DEFAULT_INFERENCE_SIZE,
        model_loader: Optional[Callable[[str], Any]] = None,
    ) -> None:
        self.model_name = model_name
        self.prefer_gpu = prefer_gpu
        self.imgsz = imgsz
        self._model_loader = model_loader
        self._model: Any = None
        self.device: str = select_device(prefer_gpu=prefer_gpu)
        self.load_error: Optional[str] = None

    @property
    def is_loaded(self) -> bool:
        """Returns True when model weights are currently loaded in memory."""
        return self._model is not None

    def load_model(self) -> None:
        """Loads pretrained YOLO weights onto selected device (with CPU fallback)."""
        if self._model is not None:
            return
        self.device = select_device(prefer_gpu=self.prefer_gpu)
        try:
            if self._model_loader is not None:
                self._model = self._model_loader(self.model_name)
            else:
                from ultralytics import YOLO

                self._model = YOLO(self.model_name)
            self.load_error = None
        except Exception as exc:
            self._model = None
            self.load_error = f"Failed to load YOLO model '{self.model_name}': {exc}"
            raise RuntimeError(self.load_error) from exc

    def unload_model(self) -> None:
        """Releases YOLO model weights and clears GPU cache."""
        self._model = None
        release_gpu_memory()

    def detect(
        self,
        image_bgr: np.ndarray,
        conf_threshold: float = DEFAULT_DETECTION_CONF,
        iou_threshold: float = DEFAULT_DETECTION_IOU,
        allowed_classes: Optional[Sequence[str]] = ROAD_SCENE_CLASSES,
    ) -> DetectionResult:
        """
        Runs object detection on a single BGR image.
        Falls back cleanly to CPU if CUDA inference raises a runtime/OOM error.
        """
        if image_bgr is None or image_bgr.size == 0:
            raise ValueError("Input image is empty.")

        if not self.is_loaded:
            self.load_model()

        allowed_set = {c.lower() for c in allowed_classes} if allowed_classes else None
        t0 = time.perf_counter()
        device_used = self.device

        try:
            results = self._model.predict(
                source=image_bgr,
                conf=float(conf_threshold),
                iou=float(iou_threshold),
                imgsz=int(self.imgsz),
                device=device_used,
                verbose=False,
            )
        except RuntimeError as exc:
            if "cuda" in str(exc).lower() and device_used != "cpu":
                device_used = "cpu"
                self.device = "cpu"
                release_gpu_memory()
                results = self._model.predict(
                    source=image_bgr,
                    conf=float(conf_threshold),
                    iou=float(iou_threshold),
                    imgsz=int(self.imgsz),
                    device="cpu",
                    verbose=False,
                )
            else:
                raise

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        detections: List[Dict[str, Any]] = []
        class_counts: Dict[str, int] = {}

        if results:
            res = results[0]
            names_map = getattr(res, "names", getattr(self._model, "names", {}))
            boxes = getattr(res, "boxes", None)
            if boxes is not None and len(boxes) > 0:
                xyxy_arr = boxes.xyxy.cpu().numpy() if hasattr(boxes.xyxy, "cpu") else np.asarray(boxes.xyxy)
                conf_arr = boxes.conf.cpu().numpy() if hasattr(boxes.conf, "cpu") else np.asarray(boxes.conf)
                cls_arr = boxes.cls.cpu().numpy() if hasattr(boxes.cls, "cpu") else np.asarray(boxes.cls)

                obj_idx = 1
                for xyxy, conf_val, cls_val in zip(xyxy_arr, conf_arr, cls_arr):
                    cls_id = int(cls_val)
                    cls_name = str(names_map.get(cls_id, f"class_{cls_id}")).lower()
                    conf_f = float(conf_val)

                    if conf_f < float(conf_threshold):
                        continue
                    if allowed_set is not None and cls_name not in allowed_set:
                        continue

                    x1, y1, x2, y2 = [int(round(v)) for v in xyxy[:4]]
                    detections.append(
                        {
                            "object_id": obj_idx,
                            "class": cls_name,
                            "confidence": round(conf_f, 4),
                            "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
                            "tracking_id": None,
                        }
                    )
                    class_counts[cls_name] = class_counts.get(cls_name, 0) + 1
                    obj_idx += 1

        return DetectionResult(
            detections=detections,
            count=len(detections),
            class_counts=class_counts,
            inference_time_ms=round(elapsed_ms, 2),
            device_used=device_used,
            model_name=self.model_name,
        )
