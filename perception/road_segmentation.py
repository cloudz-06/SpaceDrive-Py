"""
road_segmentation.py — Drivable Road Segmentation & In-Road Lane Marking Analysis

Combines:
  1. Pretrained SegFormer-B0 (Cityscapes) semantic segmentation to separate
     drivable road (class 0) and sidewalk/non-drivable regions.
  2. In-road Computer Vision lane-marking detector operating strictly inside
     the drivable road mask to avoid false positives on sky/buildings.

Honesty guardrail: Road segmentation and lane-line detection are reported and
tracked separately. If lane markings are absent or obscured, `lane_markings_detected`
is explicitly False.
"""

from dataclasses import dataclass
import time
from typing import Any, Callable, Dict, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from config import CITYSCAPES_ROAD_CLASS_ID, ROAD_SEG_MODEL_ID
from utils.hardware import release_gpu_memory, select_device
from utils.visualization import overlay_road_and_lanes


@dataclass
class RoadSegmentationResult:
    """Structured output for drivable road & lane-marking analysis."""

    available: bool
    road_detected: bool
    lane_markings_detected: bool
    road_coverage_pct: float
    lane_coverage_pct: float
    lane_segment_count: int
    backend: str
    lane_method: str
    inference_time_ms: float
    road_mask: Optional[np.ndarray] = None  # uint8 HxW (0 or 1)
    lane_mask: Optional[np.ndarray] = None  # uint8 HxW (0 or 1)
    overlay_bgr: Optional[np.ndarray] = None
    note: str = ""
    error: Optional[str] = None

    def metadata_dict(self) -> Dict[str, Any]:
        """JSON-safe summary payload for structured exports."""
        payload: Dict[str, Any] = {
            "available": self.available,
            "road_detected": self.road_detected,
            "lane_markings_detected": self.lane_markings_detected,
            "road_coverage_pct": round(self.road_coverage_pct, 2),
            "lane_coverage_pct": round(self.lane_coverage_pct, 2),
            "lane_segment_count": self.lane_segment_count,
            "road_backend": self.backend,
            "lane_method": self.lane_method,
            "inference_time_ms": self.inference_time_ms,
            "note": self.note,
        }
        if self.error is not None:
            payload["error"] = self.error
        return payload


def detect_lane_markings_in_road(
    image_bgr: np.ndarray, road_mask: np.ndarray
) -> Tuple[np.ndarray, int]:
    """
    Detects painted white and yellow lane markings strictly inside `road_mask`.
    Uses HLS color thresholding + morphological edge cleaning + probabilistic Hough lines.
    Returns (lane_mask_uint8, line_segment_count).
    """
    h, w = image_bgr.shape[:2]
    if road_mask is None or not np.any(road_mask > 0):
        return np.zeros((h, w), dtype=np.uint8), 0

    road_u8 = (road_mask > 0).astype(np.uint8)
    # Erode road mask slightly so curb edges are not misclassified as outer lane lines
    erode_k = max(3, int(round(min(h, w) * 0.015)) | 1)
    road_interior = cv2.erode(road_u8, np.ones((erode_k, erode_k), dtype=np.uint8), iterations=1)
    if not np.any(road_interior):
        road_interior = road_u8

    hls = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HLS)
    # White lane markings: high lightness, low saturation (filters warm sunlit cobblestones)
    white_mask = cv2.inRange(hls, np.array([0, 200, 0]), np.array([180, 255, 65]))
    # Yellow lane markings: hue ~15-35 with high saturation
    yellow_mask = cv2.inRange(hls, np.array([15, 90, 110]), np.array([35, 240, 255]))

    # Detect local brightness contrast on asphalt using morphological top-hat on blurred gray
    gray = cv2.GaussianBlur(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    tophat_k = cv2.getStructuringElement(cv2.MORPH_RECT, (19, 5))
    tophat = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, tophat_k)
    _, ridge_mask = cv2.threshold(tophat, 36, 255, cv2.THRESH_BINARY)

    combined = cv2.bitwise_or(cv2.bitwise_and(white_mask, ridge_mask), yellow_mask)
    combined = cv2.bitwise_and(combined, combined, mask=road_interior)

    # Clean isolated specular/textured brick noise
    open_k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    cleaned = cv2.morphologyEx(combined, cv2.MORPH_OPEN, open_k)

    # Extract coherent line segments inside road interior
    edges = cv2.Canny(cleaned, 60, 160)
    min_line_len = max(28, int(min(h, w) * 0.08))
    lines = cv2.HoughLinesP(
        edges,
        rho=1.0,
        theta=np.pi / 180.0,
        threshold=32,
        minLineLength=min_line_len,
        maxLineGap=max(8, int(min(h, w) * 0.025)),
    )

    lane_mask = np.zeros((h, w), dtype=np.uint8)
    valid_segments = 0
    if lines is not None and len(lines) > 0:
        thickness = max(2, int(round(min(h, w) / 240)))
        for seg in np.asarray(lines).reshape(-1, 4):
            x1, y1, x2, y2 = [int(v) for v in seg]
            dx = abs(x2 - x1)
            dy = abs(y2 - y1)
            # Keep perspective lane orientations (avoid horizontal cobblestone/shadow strips)
            angle_deg = np.degrees(np.arctan2(dy, max(1, dx)))
            if 22.0 <= angle_deg <= 84.0:
                cv2.line(lane_mask, (x1, y1), (x2, y2), 1, thickness=thickness)
                valid_segments += 1

    # Reject overly cluttered texture detections (>20 fragments indicates cobblestone glare rather than lanes)
    if valid_segments > 20:
        return np.zeros((h, w), dtype=np.uint8), 0

    return lane_mask, valid_segments


class RoadLaneAnalyzer:
    """
    Pretrained SegFormer-B0 Cityscapes drivable road segmenter paired with
    deterministic in-road lane-marking extraction.
    """

    def __init__(
        self,
        model_id: str = ROAD_SEG_MODEL_ID,
        prefer_gpu: bool = True,
        backend_loader: Optional[Callable[[str, str], tuple[Any, Any]]] = None,
    ) -> None:
        self.model_id = model_id
        self.prefer_gpu = prefer_gpu
        self._backend_loader = backend_loader
        self._processor: Any = None
        self._model: Any = None
        self.device: str = select_device(prefer_gpu=prefer_gpu)
        self.load_error: Optional[str] = None

    @property
    def is_loaded(self) -> bool:
        """Returns True if segmentation processor and model are loaded."""
        return self._processor is not None and self._model is not None

    def load_model(self) -> None:
        """Loads pretrained SegFormer-B0 Cityscapes weights onto GPU or CPU."""
        if self.is_loaded:
            return
        self.device = select_device(prefer_gpu=self.prefer_gpu)
        try:
            if self._backend_loader is not None:
                self._processor, self._model = self._backend_loader(self.model_id, self.device)
            else:
                from transformers import AutoImageProcessor, AutoModelForSemanticSegmentation

                self._processor = AutoImageProcessor.from_pretrained(self.model_id)
                self._model = AutoModelForSemanticSegmentation.from_pretrained(self.model_id)
                self._model.to(self.device)
                self._model.eval()
            self.load_error = None
        except Exception as exc:
            self._processor = None
            self._model = None
            self.load_error = f"Failed to load road segmentation model '{self.model_id}': {exc}"
            raise RuntimeError(self.load_error) from exc

    def unload_model(self) -> None:
        """Releases SegFormer weights and frees CUDA memory."""
        self._processor = None
        self._model = None
        release_gpu_memory()

    def analyze(self, image_bgr: np.ndarray) -> RoadSegmentationResult:
        """
        Segments drivable road regions and detects lane markings inside the road.
        """
        if image_bgr is None or image_bgr.size == 0:
            raise ValueError("Input image is empty.")

        t0 = time.perf_counter()
        try:
            if not self.is_loaded:
                self.load_model()
        except Exception as exc:
            return RoadSegmentationResult(
                available=False,
                road_detected=False,
                lane_markings_detected=False,
                road_coverage_pct=0.0,
                lane_coverage_pct=0.0,
                lane_segment_count=0,
                backend=self.model_id,
                lane_method="cv-in-road-markings",
                inference_time_ms=0.0,
                note="Road segmentation unavailable because model failed to load.",
                error=str(exc),
            )

        h, w = image_bgr.shape[:2]
        # Downscale oversized frames to ~640 px max side for fast, low-VRAM segmentation
        max_side = max(h, w)
        if max_side > 640:
            scale = 640.0 / max_side
            proc_bgr = cv2.resize(
                image_bgr, (max(64, int(w * scale)), max(64, int(h * scale))), interpolation=cv2.INTER_AREA
            )
        else:
            proc_bgr = image_bgr

        rgb_pil = Image.fromarray(cv2.cvtColor(proc_bgr, cv2.COLOR_BGR2RGB))

        try:
            import torch

            inputs = self._processor(images=rgb_pil, return_tensors="pt")
            if self.device != "cpu":
                inputs = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in inputs.items()}

            with torch.no_grad():
                outputs = self._model(**inputs)
                logits = outputs.logits

            upsampled = torch.nn.functional.interpolate(
                logits,
                size=(h, w),
                mode="bilinear",
                align_corners=False,
            )
            seg_map = upsampled.argmax(dim=1).squeeze(0).detach().cpu().numpy()
        except Exception as exc:
            return RoadSegmentationResult(
                available=False,
                road_detected=False,
                lane_markings_detected=False,
                road_coverage_pct=0.0,
                lane_coverage_pct=0.0,
                lane_segment_count=0,
                backend=self.model_id,
                lane_method="cv-in-road-markings",
                inference_time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                note="Road segmentation inference failed.",
                error=str(exc),
            )

        road_mask = (seg_map == CITYSCAPES_ROAD_CLASS_ID).astype(np.uint8)
        road_pixels = int(np.sum(road_mask))
        total_pixels = max(1, h * w)
        road_pct = 100.0 * road_pixels / float(total_pixels)
        road_detected = road_pct >= 1.0

        lane_mask, lane_segments = detect_lane_markings_in_road(image_bgr, road_mask)
        lane_pixels = int(np.sum(lane_mask > 0))
        lane_pct = 100.0 * lane_pixels / float(total_pixels)
        lane_detected = lane_segments > 0 and lane_pixels > 0

        overlay_bgr = overlay_road_and_lanes(image_bgr, road_mask if road_detected else None, lane_mask if lane_detected else None)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        if not road_detected:
            note = "No significant drivable road region detected in scene."
        elif not lane_detected:
            note = "Drivable road segmented; no clear painted lane markings detected in scene."
        else:
            note = f"Drivable road segmented ({road_pct:.1f}%) with {lane_segments} detected lane-marking segment(s)."

        return RoadSegmentationResult(
            available=True,
            road_detected=road_detected,
            lane_markings_detected=lane_detected,
            road_coverage_pct=road_pct,
            lane_coverage_pct=lane_pct,
            lane_segment_count=lane_segments,
            backend="segformer-b0-cityscapes",
            lane_method="cv-in-road-markings",
            inference_time_ms=elapsed_ms,
            road_mask=road_mask,
            lane_mask=lane_mask,
            overlay_bgr=overlay_bgr,
            note=note,
        )
