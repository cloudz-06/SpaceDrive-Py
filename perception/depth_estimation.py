"""
depth_estimation.py — Monocular Relative Depth Estimation Module

Integrates Depth Anything V2 Small (`depth-anything/Depth-Anything-V2-Small-hf`)
as a lightweight, RTX 3050 (6 GB VRAM) friendly alternative to UniDepthV2.

RESEARCH INTEGRITY GUARDRAIL:
  Depth Anything V2 outputs affine-invariant RELATIVE depth (normalized [0, 1]),
  NOT metric distance in meters. Every output explicitly carries `depth_type="relative"`
  and `is_metric=False`.
"""

from dataclasses import asdict, dataclass
import time
from typing import Any, Callable, Dict, Optional

import cv2
import numpy as np
from PIL import Image

from config import DEPTH_MODEL_ID
from utils.hardware import release_gpu_memory, select_device
from utils.visualization import colorize_depth_map


@dataclass
class DepthEstimationResult:
    """Container for monocular depth map predictions and strict scale metadata."""

    available: bool
    depth_type: str  # Strictly "relative" unless metric calibration + metric model used
    is_metric: bool
    units: str
    model_name: str
    device_used: str
    inference_time_ms: float
    depth_normalized: Optional[np.ndarray] = None  # Float32 HxW in [0, 1] (1=near, 0=far)
    depth_colormap_bgr: Optional[np.ndarray] = None
    stats: Optional[Dict[str, float]] = None
    error: Optional[str] = None

    def metadata_dict(self) -> Dict[str, Any]:
        """JSON-safe summary payload (excludes heavy pixel arrays)."""
        payload: Dict[str, Any] = {
            "available": self.available,
            "type": self.depth_type,
            "is_metric": self.is_metric,
            "units": self.units,
            "model_name": self.model_name,
            "device_used": self.device_used,
            "inference_time_ms": self.inference_time_ms,
        }
        if self.stats is not None:
            payload["stats"] = self.stats
        if self.error is not None:
            payload["error"] = self.error
        return payload


class MonocularDepthEstimator:
    """
    Modular monocular depth estimator wrapping Depth Anything V2 Small.
    Designed so UniDepthV2 or calibrated metric models can be swapped in later.
    """

    def __init__(
        self,
        model_id: str = DEPTH_MODEL_ID,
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
        """Returns True if processor and weights are loaded."""
        return self._processor is not None and self._model is not None

    def load_model(self) -> None:
        """Loads pretrained Depth Anything V2 Small weights onto GPU or CPU."""
        if self.is_loaded:
            return
        self.device = select_device(prefer_gpu=self.prefer_gpu)
        try:
            if self._backend_loader is not None:
                self._processor, self._model = self._backend_loader(self.model_id, self.device)
            else:
                from transformers import AutoImageProcessor, AutoModelForDepthEstimation

                self._processor = AutoImageProcessor.from_pretrained(self.model_id)
                self._model = AutoModelForDepthEstimation.from_pretrained(self.model_id)
                self._model.to(self.device)
                self._model.eval()
            self.load_error = None
        except Exception as exc:
            self._processor = None
            self._model = None
            self.load_error = f"Failed to load depth model '{self.model_id}': {exc}"
            raise RuntimeError(self.load_error) from exc

    def unload_model(self) -> None:
        """Releases depth model weights and frees CUDA memory."""
        self._processor = None
        self._model = None
        release_gpu_memory()

    def estimate_depth(self, image_bgr: np.ndarray) -> DepthEstimationResult:
        """
        Generates a normalized [0, 1] relative depth map for a BGR image.
        Never reports metric meters because Depth Anything V2 produces relative depth.
        """
        if image_bgr is None or image_bgr.size == 0:
            raise ValueError("Input image is empty.")

        try:
            if not self.is_loaded:
                self.load_model()
        except Exception as exc:
            return DepthEstimationResult(
                available=False,
                depth_type="unavailable",
                is_metric=False,
                units="none",
                model_name=self.model_id,
                device_used=self.device,
                inference_time_ms=0.0,
                error=str(exc),
            )

        h, w = image_bgr.shape[:2]
        rgb_pil = Image.fromarray(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
        t0 = time.perf_counter()

        try:
            import torch

            inputs = self._processor(images=rgb_pil, return_tensors="pt")
            if self.device != "cpu":
                inputs = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in inputs.items()}

            with torch.no_grad():
                outputs = self._model(**inputs)
                predicted_depth = outputs.predicted_depth

            if predicted_depth.ndim == 2:
                predicted_depth = predicted_depth.unsqueeze(0).unsqueeze(0)
            elif predicted_depth.ndim == 3:
                predicted_depth = predicted_depth.unsqueeze(1)

            interp = torch.nn.functional.interpolate(
                predicted_depth,
                size=(h, w),
                mode="bicubic",
                align_corners=False,
            )
            raw_depth = interp.squeeze().detach().cpu().float().numpy()
        except Exception as exc:
            return DepthEstimationResult(
                available=False,
                depth_type="unavailable",
                is_metric=False,
                units="none",
                model_name=self.model_id,
                device_used=self.device,
                inference_time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                error=f"Depth inference failed: {exc}",
            )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        if raw_depth.shape[:2] != (h, w) or not np.all(np.isfinite(raw_depth)):
            return DepthEstimationResult(
                available=False,
                depth_type="unavailable",
                is_metric=False,
                units="none",
                model_name=self.model_id,
                device_used=self.device,
                inference_time_ms=elapsed_ms,
                error="Invalid or non-finite depth prediction returned by model.",
            )

        d_min = float(np.min(raw_depth))
        d_max = float(np.max(raw_depth))
        span = d_max - d_min
        if span < 1e-6:
            norm_depth = np.zeros((h, w), dtype=np.float32)
        else:
            norm_depth = ((raw_depth - d_min) / span).astype(np.float32)

        color_bgr = colorize_depth_map(norm_depth)
        stats = {
            "raw_min": round(d_min, 4),
            "raw_max": round(d_max, 4),
            "norm_mean": round(float(np.mean(norm_depth)), 4),
            "norm_std": round(float(np.std(norm_depth)), 4),
        }

        return DepthEstimationResult(
            available=True,
            depth_type="relative",
            is_metric=False,
            units="relative_normalized",
            model_name=self.model_id,
            device_used=self.device,
            inference_time_ms=elapsed_ms,
            depth_normalized=norm_depth,
            depth_colormap_bgr=color_bgr,
            stats=stats,
        )

    @staticmethod
    def extract_bbox_relative_depth(
        depth_normalized: Optional[np.ndarray], bbox: Dict[str, int]
    ) -> Optional[float]:
        """
        Computes median normalized relative depth inside a bounding box [0, 1].
        Higher values indicate closer objects in Depth Anything inverse depth space.
        """
        if depth_normalized is None:
            return None
        h, w = depth_normalized.shape[:2]
        x1 = max(0, min(w - 1, int(bbox["x1"])))
        y1 = max(0, min(h - 1, int(bbox["y1"])))
        x2 = max(x1 + 1, min(w, int(bbox["x2"])))
        y2 = max(y1 + 1, min(h, int(bbox["y2"])))
        patch = depth_normalized[y1:y2, x1:x2]
        if patch.size == 0:
            return None
        return round(float(np.median(patch)), 4)
