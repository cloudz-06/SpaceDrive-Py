"""
object_tracking.py — Multi-Object Video Tracking via ByteTrack

Maintains persistent tracking IDs across consecutive video frames using
Ultralytics ByteTrack integration (with GPU/CPU fallback and clean reset
between videos).
"""

from dataclasses import dataclass
import time
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from config import (
    BYTETRACK_CONFIG,
    DEFAULT_DETECTION_CONF,
    DEFAULT_DETECTION_IOU,
    DEFAULT_INFERENCE_SIZE,
    ROAD_SCENE_CLASSES,
    YOLO_MODEL_NAME,
)
from utils.hardware import release_gpu_memory, select_device


@dataclass
class TrackingFrameResult:
    """Tracked detections for a single video frame."""

    frame_id: int
    detections: List[Dict[str, Any]]
    count: int
    tracked_count: int
    active_track_ids: List[int]
    inference_time_ms: float
    device_used: str


class ByteTrackObjectTracker:
    """
    Sequential frame tracker wrapping Ultralytics YOLO + ByteTrack.
    Assigns consistent tracking IDs across frames when the tracker can
    associate objects; tentative unmatched detections retain tracking_id=None.
    """

    def __init__(
        self,
        model_name: str = YOLO_MODEL_NAME,
        tracker_config: str = BYTETRACK_CONFIG,
        prefer_gpu: bool = True,
        imgsz: int = DEFAULT_INFERENCE_SIZE,
        model_loader: Optional[Callable[[str], Any]] = None,
    ) -> None:
        self.model_name = model_name
        self.tracker_config = tracker_config
        self.prefer_gpu = prefer_gpu
        self.imgsz = imgsz
        self._model_loader = model_loader
        self._model: Any = None
        self.device: str = select_device(prefer_gpu=prefer_gpu)
        self.unique_track_ids: set[int] = set()

    @property
    def is_loaded(self) -> bool:
        """Returns True if underlying detector/tracker model is loaded."""
        return self._model is not None

    def load_model(self) -> None:
        """Loads YOLO model weights for ByteTrack inference."""
        if self._model is not None:
            return
        self.device = select_device(prefer_gpu=self.prefer_gpu)
        if self._model_loader is not None:
            self._model = self._model_loader(self.model_name)
        else:
            from ultralytics import YOLO

            self._model = YOLO(self.model_name)

    def reset_tracker(self) -> None:
        """Resets internal ByteTrack state before processing a new video."""
        self.unique_track_ids.clear()
        if self._model is not None and hasattr(self._model, "predictor") and self._model.predictor is not None:
            self._model.predictor.trackers = None

    def unload_model(self) -> None:
        """Releases model weights and clears GPU cache."""
        self.reset_tracker()
        self._model = None
        release_gpu_memory()

    def track_frame(
        self,
        frame_bgr: np.ndarray,
        frame_id: int = 0,
        conf_threshold: float = DEFAULT_DETECTION_CONF,
        iou_threshold: float = DEFAULT_DETECTION_IOU,
        allowed_classes: Optional[Sequence[str]] = ROAD_SCENE_CLASSES,
    ) -> TrackingFrameResult:
        """
        Runs detection + ByteTrack association on one sequential video frame.
        """
        if frame_bgr is None or frame_bgr.size == 0:
            raise ValueError("Video frame is empty.")

        if not self.is_loaded:
            self.load_model()

        allowed_set = {c.lower() for c in allowed_classes} if allowed_classes else None
        t0 = time.perf_counter()
        device_used = self.device

        try:
            results = self._model.track(
                source=frame_bgr,
                persist=True,
                tracker=self.tracker_config,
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
                results = self._model.track(
                    source=frame_bgr,
                    persist=True,
                    tracker=self.tracker_config,
                    conf=float(conf_threshold),
                    iou=float(iou_threshold),
                    imgsz=int(self.imgsz),
                    device="cpu",
                    verbose=False,
                )
            else:
                raise

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        detections: List[Dict[str, Any]] = []
        active_ids: List[int] = []

        if results:
            res = results[0]
            names_map = getattr(res, "names", getattr(self._model, "names", {}))
            boxes = getattr(res, "boxes", None)
            if boxes is not None and len(boxes) > 0:
                xyxy_arr = boxes.xyxy.cpu().numpy() if hasattr(boxes.xyxy, "cpu") else np.asarray(boxes.xyxy)
                conf_arr = boxes.conf.cpu().numpy() if hasattr(boxes.conf, "cpu") else np.asarray(boxes.conf)
                cls_arr = boxes.cls.cpu().numpy() if hasattr(boxes.cls, "cpu") else np.asarray(boxes.cls)

                ids_raw = getattr(boxes, "id", None)
                if ids_raw is not None:
                    id_arr = ids_raw.cpu().numpy() if hasattr(ids_raw, "cpu") else np.asarray(ids_raw)
                else:
                    id_arr = [None] * len(xyxy_arr)

                obj_idx = 1
                for xyxy, conf_val, cls_val, raw_tid in zip(xyxy_arr, conf_arr, cls_arr, id_arr):
                    cls_id = int(cls_val)
                    cls_name = str(names_map.get(cls_id, f"class_{cls_id}")).lower()
                    conf_f = float(conf_val)

                    if conf_f < float(conf_threshold):
                        continue
                    if allowed_set is not None and cls_name not in allowed_set:
                        continue

                    track_id = int(raw_tid) if raw_tid is not None and np.isfinite(float(raw_tid)) else None
                    if track_id is not None:
                        active_ids.append(track_id)
                        self.unique_track_ids.add(track_id)

                    x1, y1, x2, y2 = [int(round(v)) for v in xyxy[:4]]
                    detections.append(
                        {
                            "object_id": obj_idx,
                            "class": cls_name,
                            "confidence": round(conf_f, 4),
                            "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
                            "tracking_id": track_id,
                        }
                    )
                    obj_idx += 1

        return TrackingFrameResult(
            frame_id=int(frame_id),
            detections=detections,
            count=len(detections),
            tracked_count=len(active_ids),
            active_track_ids=active_ids,
            inference_time_ms=elapsed_ms,
            device_used=device_used,
        )
