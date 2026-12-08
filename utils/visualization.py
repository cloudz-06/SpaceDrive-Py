"""
visualization.py — OpenCV & Colormap Visualization Helpers for SpaceDrive 2.0

Draws YOLO bounding boxes + tracking IDs, colorizes relative depth maps,
builds side-by-side comparisons, and renders translucent road/lane overlays.
"""

from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


# Distinct BGR palette for road-scene object classes
_CLASS_COLORS: Dict[str, Tuple[int, int, int]] = {
    "car": (255, 178, 46),           # Cyan-blue
    "truck": (0, 140, 255),          # Orange
    "bus": (0, 95, 255),             # Deep orange
    "motorcycle": (214, 112, 218),   # Orchid
    "bicycle": (180, 229, 80),       # Mint
    "person": (60, 220, 120),        # Green
    "traffic light": (0, 215, 255),  # Amber
    "stop sign": (60, 60, 240),      # Red
}


def _color_for_class(label: str, tracking_id: Optional[int] = None) -> Tuple[int, int, int]:
    """Selects deterministic BGR color for class or tracking ID."""
    if tracking_id is not None:
        hue = int((tracking_id * 47) % 180)
        hsv = np.uint8([[[hue, 220, 245]]])
        bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
        return (int(bgr[0]), int(bgr[1]), int(bgr[2]))
    return _CLASS_COLORS.get(label.lower(), (200, 200, 50))


def draw_detections(
    image_bgr: np.ndarray,
    detections: Sequence[Dict[str, Any]],
    show_confidence: bool = True,
    show_tracking_id: bool = True,
) -> np.ndarray:
    """
    Draws bounding boxes, class labels, confidence scores, and optional
    ByteTrack tracking IDs onto a copy of `image_bgr`.
    """
    canvas = image_bgr.copy()
    h, w = canvas.shape[:2]
    thickness = max(2, int(round(min(h, w) / 360)))
    font_scale = max(0.45, min(0.85, min(h, w) / 900.0))

    for det in detections:
        bbox = det["bbox"]
        x1 = max(0, min(w - 1, int(round(bbox["x1"]))))
        y1 = max(0, min(h - 1, int(round(bbox["y1"]))))
        x2 = max(0, min(w - 1, int(round(bbox["x2"]))))
        y2 = max(0, min(h - 1, int(round(bbox["y2"]))))

        cls_name = str(det.get("class", "object"))
        conf = float(det.get("confidence", 0.0))
        track_id = det.get("tracking_id")
        color = _color_for_class(cls_name, track_id)

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)

        parts = [cls_name]
        if show_tracking_id and track_id is not None:
            parts.append(f"ID:{track_id}")
        if show_confidence:
            parts.append(f"{conf:.2f}")
        text = " | ".join(parts)

        (tw, th), baseline = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, max(1, thickness - 1)
        )
        label_y1 = max(0, y1 - th - baseline - 6)
        label_y2 = max(th + baseline + 6, y1)
        label_x1 = max(0, min(x1, w - tw - 10))
        label_x2 = min(w - 1, label_x1 + tw + 8)

        cv2.rectangle(canvas, (label_x1, label_y1), (label_x2, label_y2), color, -1)
        cv2.putText(
            canvas,
            text,
            (label_x1 + 4, label_y2 - baseline - 3),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (15, 15, 15),
            max(1, thickness - 1),
            cv2.LINE_AA,
        )

    return canvas


def colorize_depth_map(
    depth_normalized: np.ndarray,
    colormap: int = cv2.COLORMAP_INFERNO,
    label_text: str = "Relative Depth (Near = Bright | Far = Dark, NOT Metric)",
) -> np.ndarray:
    """
    Converts a normalized [0, 1] depth array into a BGR colormap visualization
    with an explicit non-metric label banner.
    """
    clipped = np.clip(depth_normalized, 0.0, 1.0)
    gray_u8 = (clipped * 255.0).astype(np.uint8)
    colored = cv2.applyColorMap(gray_u8, colormap)

    # Clear research integrity banner at bottom of depth map
    h, w = colored.shape[:2]
    bar_h = max(24, int(h * 0.055))
    cv2.rectangle(colored, (0, h - bar_h), (w, h), (18, 22, 30), -1)
    cv2.putText(
        colored,
        label_text,
        (10, h - max(6, bar_h // 4)),
        cv2.FONT_HERSHEY_SIMPLEX,
        max(0.4, min(0.65, w / 1600.0)),
        (235, 240, 250),
        1,
        cv2.LINE_AA,
    )
    return colored


def create_side_by_side(left_bgr: np.ndarray, right_bgr: np.ndarray) -> np.ndarray:
    """Resizes `right_bgr` to match `left_bgr` height and concatenates horizontally."""
    lh, lw = left_bgr.shape[:2]
    rh, rw = right_bgr.shape[:2]
    if rh != lh or rw != lw:
        right_resized = cv2.resize(right_bgr, (lw, lh), interpolation=cv2.INTER_LINEAR)
    else:
        right_resized = right_bgr
    divider = np.full((lh, 4, 3), 240, dtype=np.uint8)
    return np.hstack([left_bgr, divider, right_resized])


def overlay_road_and_lanes(
    image_bgr: np.ndarray,
    road_mask: Optional[np.ndarray],
    lane_mask: Optional[np.ndarray],
    road_alpha: float = 0.32,
) -> np.ndarray:
    """
    Draws translucent green drivable road mask and bright yellow/cyan lane
    marking overlay on a copy of `image_bgr`.
    """
    canvas = image_bgr.copy()
    h, w = canvas.shape[:2]

    if road_mask is not None:
        if road_mask.shape[:2] != (h, w):
            road_mask = cv2.resize(road_mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        road_bool = road_mask > 0
        if np.any(road_bool):
            overlay = canvas.copy()
            overlay[road_bool] = (90, 200, 70)  # Teal-green drivable area
            canvas = cv2.addWeighted(overlay, road_alpha, canvas, 1.0 - road_alpha, 0.0)

            # Draw road boundary contours cleanly
            contours, _ = cv2.findContours(
                road_bool.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
            )
            cv2.drawContours(canvas, contours, -1, (40, 255, 160), 2)

    if lane_mask is not None:
        if lane_mask.shape[:2] != (h, w):
            lane_mask = cv2.resize(lane_mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
        lane_bool = lane_mask > 0
        if np.any(lane_bool):
            canvas[lane_bool] = (0, 240, 255)  # High-contrast yellow-cyan lane lines

    return canvas
