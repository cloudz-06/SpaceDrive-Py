"""
road_segmentation.py — Drivable Road Segmentation & Multi-Cue Perspective Lane Analysis

Combines:
  1. Pretrained SegFormer-B0 (Cityscapes) semantic segmentation to separate
     drivable road (class 0) from vehicles, pedestrians, sky, and buildings.
  2. Lighting-invariant, perspective-aware CV lane-marking detector using:
       - Soft SegFormer road-mask spatial constraint (dilated to preserve outer edge lines)
         with automatic perspective trapezoid ROI fallback when segmentation is absent/imperfect
       - CIE LAB + HLS white/yellow color analysis & CLAHE contrast normalization
       - Multi-scale symmetric horizontal ridge filtering (suppresses concrete seams & shadow edges)
       - Adaptive thresholding + Canny edge fusion
       - Elongated stripe connected-component extraction + HoughLinesP (detects short dashes)
       - Perspective angle/crosswalk filtering & collinear cluster separation into Left / Right lanes
       - Bounded optional polynomial curve fitting when sufficient multi-dash support exists

Honesty guardrail: Road segmentation, left lane detection, and right lane detection are
tracked independently. If lane markings are absent or obscured, `lane_markings_detected`
is False and no imaginary lane lines are drawn.
"""

from dataclasses import dataclass
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from config import (
    CITYSCAPES_ROAD_CLASS_ID,
    LANE_CANONICAL_HEIGHT,
    LANE_DETECTOR_METHOD,
    ROAD_SEG_MODEL_ID,
)
from utils.hardware import release_gpu_memory, select_device
from utils.visualization import overlay_lanes, overlay_road_and_lanes


@dataclass
class LaneDetectionResult:
    """Detailed lane-marking extraction outputs for left and right boundaries."""

    lane_markings_detected: bool
    left_lane_detected: bool
    right_lane_detected: bool
    left_segment_count: int
    right_segment_count: int
    lane_segment_count: int
    lane_coverage_pct: float
    left_mask: np.ndarray          # uint8 HxW (0 or 1)
    right_mask: np.ndarray         # uint8 HxW (0 or 1)
    combined_mask: np.ndarray      # uint8 HxW (0 or 1)
    left_curve_points: Optional[np.ndarray] = None
    right_curve_points: Optional[np.ndarray] = None
    road_mask_used: bool = False
    inference_time_ms: float = 0.0
    method: str = LANE_DETECTOR_METHOD


@dataclass
class RoadSegmentationResult:
    """Structured output for drivable road & left/right lane-marking analysis."""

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
    left_lane_detected: bool = False
    right_lane_detected: bool = False
    left_segment_count: int = 0
    right_segment_count: int = 0
    lane_inference_time_ms: float = 0.0
    left_lane_mask: Optional[np.ndarray] = None
    right_lane_mask: Optional[np.ndarray] = None
    road_only_overlay_bgr: Optional[np.ndarray] = None
    lane_overlay_bgr: Optional[np.ndarray] = None
    left_curve_points: Optional[np.ndarray] = None
    right_curve_points: Optional[np.ndarray] = None
    road_mask_used_for_lanes: bool = True

    def metadata_dict(self) -> Dict[str, Any]:
        """JSON-safe summary payload for structured exports and UI telemetry."""
        payload: Dict[str, Any] = {
            "available": self.available,
            "road_detected": self.road_detected,
            "lane_markings_detected": self.lane_markings_detected,
            "left_lane_detected": self.left_lane_detected,
            "right_lane_detected": self.right_lane_detected,
            "road_coverage_pct": round(self.road_coverage_pct, 2),
            "lane_coverage_pct": round(self.lane_coverage_pct, 2),
            "lane_segment_count": self.lane_segment_count,
            "left_segment_count": self.left_segment_count,
            "right_segment_count": self.right_segment_count,
            "left_curve_fitted": self.left_curve_points is not None,
            "right_curve_fitted": self.right_curve_points is not None,
            "road_mask_used_for_lanes": self.road_mask_used_for_lanes,
            "road_backend": self.backend,
            "lane_method": self.lane_method,
            "inference_time_ms": self.inference_time_ms,
            "lane_inference_time_ms": self.lane_inference_time_ms,
            "note": self.note,
        }
        if self.error is not None:
            payload["error"] = self.error
        return payload


def _shift_mean_x(arr: np.ndarray, offset: int, ksize: int = 7) -> np.ndarray:
    """Computes horizontal local box mean shifted by `offset` pixels (+right / -left)."""
    blur = cv2.boxFilter(arr, ddepth=-1, ksize=(ksize, 3), borderType=cv2.BORDER_REPLICATE)
    h, w = blur.shape
    out = np.empty_like(blur)
    if offset > 0:
        if offset >= w:
            return np.broadcast_to(blur[:, -1:], (h, w)).copy()
        out[:, : w - offset] = blur[:, offset:]
        out[:, w - offset :] = blur[:, -1:]
    elif offset < 0:
        d = -offset
        if d >= w:
            return np.broadcast_to(blur[:, :1], (h, w)).copy()
        out[:, d:] = blur[:, : w - d]
        out[:, :d] = blur[:, :1]
    else:
        return blur
    return out


def _perspective_roi_mask(h: int, w: int, top_frac: float = 0.47) -> np.ndarray:
    """Returns a forward-looking perspective trapezoid ROI covering lower road region."""
    mask = np.zeros((h, w), dtype=np.uint8)
    y_top = int(round(h * top_frac))
    pts = np.array(
        [
            [int(round(w * 0.02)), h - 1],
            [int(round(w * 0.98)), h - 1],
            [int(round(w * 0.72)), y_top],
            [int(round(w * 0.28)), y_top],
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(mask, [pts], 1)
    return mask


def _build_spatial_roi(
    ph: int,
    pw: int,
    road_mask: Optional[np.ndarray],
    use_road_mask: bool,
    allow_roi_fallback: bool,
) -> Tuple[np.ndarray, float, bool]:
    """
    Constructs a soft spatial road ROI:
      - If SegFormer `road_mask` is healthy (>= 1.5% area), dilates it moderately
        (~2.4% of min dim) so outer edge/curb markings are never clipped, and
        estimates `road_cx` in the lower 30% of the frame.
      - If `road_mask` is absent/imperfect and `allow_roi_fallback=True`, falls
        back cleanly to the perspective trapezoid ROI.
    """
    persp = _perspective_roi_mask(ph, pw, top_frac=0.47)
    if use_road_mask and road_mask is not None and np.any(road_mask > 0):
        rm_small = cv2.resize((road_mask > 0).astype(np.uint8), (pw, ph), interpolation=cv2.INTER_NEAREST)
        road_area_frac = float(np.mean(rm_small > 0))
        if road_area_frac >= 0.015:
            ys, xs = np.where(rm_small > 0)
            y_top = max(int(ph * 0.42), min(int(ph * 0.72), int(np.percentile(ys, 2))))
            dk = max(5, int(round(min(ph, pw) * 0.024)) | 1)
            rm_soft = cv2.dilate(rm_small, np.ones((dk, dk), dtype=np.uint8), iterations=1)
            roi = np.where(np.arange(ph)[:, None] >= y_top, rm_soft, 0).astype(np.uint8)
            road_cx = pw * 0.5
            lower_ys = ys >= int(ph * 0.70)
            if np.any(lower_ys):
                road_cx = float(np.median(xs[lower_ys]))
            return roi, road_cx, True

    if allow_roi_fallback:
        return persp, pw * 0.5, False
    return np.zeros((ph, pw), dtype=np.uint8), pw * 0.5, False


def _compute_lane_candidate_mask(
    proc_bgr: np.ndarray, roi_mask: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, bool]:
    """
    Fuses CIE LAB + HLS white/yellow cues, symmetric horizontal luminance ridges,
    adaptive thresholding, and Canny edges to isolate painted lane markings inside `roi_mask`.
    Returns `(filtered_candidates_u8, canny_near_u8, is_low_light)`.
    """
    ph, pw = proc_bgr.shape[:2]
    roi_bool = roi_mask > 0

    lab = cv2.cvtColor(proc_bgr, cv2.COLOR_BGR2LAB)
    hls = cv2.cvtColor(proc_bgr, cv2.COLOR_BGR2HLS)
    L_u8 = lab[:, :, 0]
    a_u8 = lab[:, :, 1]
    b_u8 = lab[:, :, 2]
    H_u8 = hls[:, :, 0]
    S_u8 = hls[:, :, 2]

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    L_eq = clahe.apply(L_u8)

    L_f = cv2.GaussianBlur(L_u8.astype(np.float32), (3, 3), 0)
    Leq_f = cv2.GaussianBlur(L_eq.astype(np.float32), (3, 3), 0)
    b_f = cv2.GaussianBlur(b_u8.astype(np.float32), (3, 3), 0)

    road_L_med = float(np.median(L_u8[roi_bool]))
    is_low_light = road_L_med < 75.0

    # Multi-scale horizontal stripe ridge: paint must be brighter than BOTH left & right road neighbors.
    ridge_L = np.zeros((ph, pw), dtype=np.float32)
    ridge_Leq = np.zeros((ph, pw), dtype=np.float32)
    ridge_b = np.zeros((ph, pw), dtype=np.float32)
    ridge_L_asym = np.zeros((ph, pw), dtype=np.float32)

    for frac in (0.008, 0.016, 0.025):
        d = max(4, int(round(pw * frac)))
        k = max(3, int(round(d * 0.55)) | 1)
        dl = L_f - _shift_mean_x(L_f, -d, k)
        dr = L_f - _shift_mean_x(L_f, d, k)
        rl = np.minimum(dl, dr)
        asym = np.where((dl >= 5.5) & (dr >= 5.5), 0.5 * (dl + dr), 0.0)
        req = np.minimum(Leq_f - _shift_mean_x(Leq_f, -d, k), Leq_f - _shift_mean_x(Leq_f, d, k))
        rb = np.minimum(b_f - _shift_mean_x(b_f, -d, k), b_f - _shift_mean_x(b_f, d, k))

        ridge_L = np.maximum(ridge_L, np.maximum(0.0, rl))
        ridge_L_asym = np.maximum(ridge_L_asym, asym)
        ridge_Leq = np.maximum(ridge_Leq, np.maximum(0.0, req))
        ridge_b = np.maximum(ridge_b, np.maximum(0.0, rb))

    adapt = cv2.adaptiveThreshold(
        L_eq, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 27, -11
    )
    blurred_g = cv2.GaussianBlur(L_u8, (5, 5), 0)
    canny = cv2.Canny(blurred_g, 42 if is_low_light else 55, 120 if is_low_light else 155)
    canny_near = cv2.dilate(canny, np.ones((3, 3), dtype=np.uint8), iterations=1)

    min_white_ridge = 10.5 if is_low_light else max(10.5, 0.078 * road_L_med)
    min_white_L = max(68.0, road_L_med + 16.0) if is_low_light else max(108.0, road_L_med * 0.90)

    # Avoid pure CLAHE over-amplification of faint dark-asphalt night specular blotches
    clahe_boost = ((ridge_Leq >= 20.0) & (adapt > 0)) if not is_low_light else ((ridge_Leq >= 22.0) & (ridge_L >= 7.5))

    white_cand = (
        ((ridge_L >= min_white_ridge) | ((ridge_L_asym >= 18.0) & (ridge_Leq >= 15.0)) | clahe_boost)
        & (L_f >= min_white_L)
        & ((S_u8 <= 90) | (ridge_L >= 20.0))
        & (a_u8 <= 145)
        & ((canny_near > 0) | (adapt > 0))
    )

    yellow_cand = (
        (ridge_b >= 5.5)
        & ((ridge_L >= 3.5) | (b_f >= 141.0))
        & (L_f >= (58.0 if is_low_light else 88.0))
        & (H_u8 >= 10)
        & (H_u8 <= 42)
        & (S_u8 >= 35)
        & (a_u8 <= 148)
    )

    cand = ((white_cand | yellow_cand) & roi_bool).astype(np.uint8) * 255
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, np.ones((2, 2), dtype=np.uint8))
    cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, np.ones((3, 3), dtype=np.uint8))
    return cand, canny_near, is_low_light


def _suppress_crosswalk_and_collect_blobs(
    cand: np.ndarray, ph: int, pw: int
) -> Tuple[np.ndarray, List[Tuple[int, int, int, int]]]:
    """
    Filters connected components by minimum/maximum stripe geometry, suppresses
    zebra crosswalk rows (>= 4 aligned lower-road blocks), and extracts oriented dash
    line segments from elongated small/medium stripes.
    """
    num_cc, labels, stats, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
    filtered = np.zeros_like(cand)
    max_blob_w = int(pw * 0.14)
    min_cc_area = max(12, int(round(ph * pw * 0.000014)))

    dash_blobs: List[Tuple[int, int, int, int, Tuple[int, int, int, int]]] = []
    blob_records: List[Dict[str, Any]] = []

    for cid in range(1, num_cc):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        bx = int(stats[cid, cv2.CC_STAT_LEFT])
        by = int(stats[cid, cv2.CC_STAT_TOP])
        bw = int(stats[cid, cv2.CC_STAT_WIDTH])
        bh = int(stats[cid, cv2.CC_STAT_HEIGHT])
        if area < min_cc_area:
            continue
        if bw > max_blob_w and bh < int(ph * 0.06):
            continue
        filtered[labels == cid] = 255

        if 16 <= area <= int(ph * pw * 0.005) and bw < int(pw * 0.12):
            ys_c, xs_c = np.where(labels[by : by + bh, bx : bx + bw] == cid)
            pts_c = np.stack([xs_c + bx, ys_c + by], axis=1).astype(np.float32)
            rect = cv2.minAreaRect(pts_c)
            rw_rect, rh_rect = rect[1]
            long_s = max(rw_rect, rh_rect)
            short_s = max(1.0, min(rw_rect, rh_rect))
            box = (bx, by, bx + bw, by + bh)
            blob_records.append(
                {"cx": bx + bw * 0.5, "cy": by + bh * 0.5, "bw": bw, "bh": bh, "box": box}
            )
            if long_s >= 10.0 and (long_s / short_s) >= 1.75:
                box_pts = cv2.boxPoints(rect)
                d01 = np.hypot(*(box_pts[1] - box_pts[0]))
                d12 = np.hypot(*(box_pts[2] - box_pts[1]))
                if d01 >= d12:
                    p_a = 0.5 * (box_pts[0] + box_pts[3])
                    p_b = 0.5 * (box_pts[1] + box_pts[2])
                else:
                    p_a = 0.5 * (box_pts[0] + box_pts[1])
                    p_b = 0.5 * (box_pts[2] + box_pts[3])
                dash_blobs.append(
                    (int(round(p_a[0])), int(round(p_a[1])), int(round(p_b[0])), int(round(p_b[1])), box)
                )

    crosswalk_boxes: set[Tuple[int, int, int, int]] = set()
    lower_blobs = [
        b
        for b in blob_records
        if b["cy"] >= ph * 0.65 and ph * 0.03 <= b["bh"] <= ph * 0.22 and b["bw"] >= 10
    ]
    for b in lower_blobs:
        row_band = [
            o
            for o in lower_blobs
            if abs(o["cy"] - b["cy"]) <= ph * 0.05 and abs(o["bh"] - b["bh"]) <= ph * 0.08
        ]
        if len(row_band) >= 4:
            xs_rb = sorted(o["cx"] for o in row_band)
            tight_gaps = [d for d in np.diff(xs_rb) if pw * 0.022 <= d <= pw * 0.14]
            if len(tight_gaps) >= 3:
                for o in row_band:
                    x0, y0, x1, y1 = o["box"]
                    filtered[y0:y1, x0:x1] = 0
                    crosswalk_boxes.add(o["box"])

    kept_dashes = [
        (x1, y1, x2, y2) for (x1, y1, x2, y2, box) in dash_blobs if box not in crosswalk_boxes
    ]
    return filtered, kept_dashes


def _extract_candidate_segments(
    filtered: np.ndarray,
    canny_near: np.ndarray,
    dash_blobs: List[Tuple[int, int, int, int]],
    ph: int,
    pw: int,
) -> List[Dict[str, Any]]:
    """Extracts perspective-valid line segments from HoughLinesP + compact dash components."""
    hough_input = cv2.bitwise_or(filtered, cv2.bitwise_and(canny_near, filtered))
    min_line_len = max(12, int(round(min(ph, pw) * 0.018)))
    max_line_gap = max(10, int(round(min(ph, pw) * 0.022)))
    lines = cv2.HoughLinesP(
        hough_input,
        rho=1.0,
        theta=np.pi / 180.0,
        threshold=16,
        minLineLength=min_line_len,
        maxLineGap=max_line_gap,
    )

    cand_support = cv2.dilate(filtered, np.ones((3, 3), dtype=np.uint8), iterations=1) > 0
    raw_segs: List[Dict[str, Any]] = []

    def _add(x1: int, y1: int, x2: int, y2: int, is_blob: bool) -> None:
        if y1 < y2:
            x1, y1, x2, y2 = x2, y2, x1, y1
        dy = y1 - y2
        dx = x2 - x1
        if dy < 6:
            return
        angle = np.degrees(np.arctan2(dy, max(1, abs(dx))))
        if not (11.0 <= angle <= 84.5):
            return
        seg_len = float(np.hypot(dx, dy))
        n_samp = max(7, int(round(seg_len / 2.0)))
        xs_s = np.clip(np.round(np.linspace(x1, x2, n_samp)).astype(int), 0, pw - 1)
        ys_s = np.clip(np.round(np.linspace(y1, y2, n_samp)).astype(int), 0, ph - 1)
        if float(np.mean(cand_support[ys_s, xs_s])) < 0.56:
            return
        slope = dx / float(dy)
        x_vp = x1 + slope * (y1 - 0.45 * ph)
        x_bot = x1 + slope * (y1 - (ph - 1))
        if not (-0.50 * pw <= x_vp <= 1.50 * pw):
            return
        raw_segs.append(
            {
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "cx": 0.5 * (x1 + x2),
                "cy": 0.5 * (y1 + y2),
                "len": seg_len,
                "slope": slope,
                "x_bot": x_bot,
                "x_vp": x_vp,
                "is_blob": is_blob,
            }
        )

    if lines is not None:
        for seg in np.asarray(lines).reshape(-1, 4):
            _add(int(seg[0]), int(seg[1]), int(seg[2]), int(seg[3]), is_blob=False)
    for bseg in dash_blobs:
        _add(*bseg, is_blob=True)

    dedup: List[Dict[str, Any]] = []
    raw_segs.sort(key=lambda s: (not s["is_blob"], s["len"]), reverse=True)
    for s in raw_segs:
        if not any(
            abs(s["cx"] - k["cx"]) < pw * 0.015
            and abs(s["cy"] - k["cy"]) < ph * 0.018
            and abs(s["slope"] - k["slope"]) < 0.30
            for k in dedup
        ):
            dedup.append(s)
    return dedup


def _assign_left_right_and_cluster(
    raw_segs: List[Dict[str, Any]],
    ref_cx: float,
    ph: int,
    pw: int,
    is_low_light: bool,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Separates segments cleanly into left and right lane rails and keeps dominant collinear clusters."""
    pos_slope = [s for s in raw_segs if s["slope"] > 0.14]
    neg_slope = [s for s in raw_segs if s["slope"] < -0.14]

    left_cand: List[Dict[str, Any]] = []
    right_cand: List[Dict[str, Any]] = []

    for s in raw_segs:
        if s["cy"] > ph * 0.88 and (s["cx"] > pw * 0.93 or s["cx"] < pw * 0.07) and s["len"] < ph * 0.10:
            continue
        if s["slope"] > 0.12 and s["cx"] <= ref_cx + pw * 0.04 and s["x_bot"] <= ref_cx + pw * 0.06:
            left_cand.append(s)
        elif s["slope"] < -0.12 and s["cx"] >= ref_cx - pw * 0.02 and s["x_bot"] >= ref_cx + pw * 0.02:
            right_cand.append(s)
        elif s["slope"] < -0.55 and not pos_slope and s["cx"] >= pw * 0.30 and s["x_bot"] >= ref_cx - pw * 0.05:
            # Left-turning curve: right boundary sweeps steeply left above ego hood
            right_cand.append(s)
        elif s["cx"] < ref_cx - pw * 0.04 and (abs(s["slope"]) <= 0.45 or not neg_slope):
            left_cand.append(s)
        elif s["cx"] > ref_cx + pw * 0.05 and (abs(s["slope"]) <= 0.45 or not pos_slope):
            right_cand.append(s)

    def _best_cluster(segs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if len(segs) <= 1:
            cluster = segs
        else:
            cluster = []
            best_score = -1.0
            for anchor in segs:
                cand_c = [
                    s
                    for s in segs
                    if abs(s["x_bot"] - anchor["x_bot"]) <= pw * 0.14
                    and abs(s["x_vp"] - anchor["x_vp"]) <= pw * 0.18
                    and abs(s["slope"] - anchor["slope"]) <= 0.55
                ]
                ys_c = [s["y1"] for s in cand_c] + [s["y2"] for s in cand_c]
                span = max(ys_c) - min(ys_c)
                score = sum(s["len"] for s in cand_c) + 1.2 * span + 10.0 * len(cand_c)
                if score > best_score:
                    best_score = score
                    cluster = cand_c

        if not cluster:
            return []
        # Reject chaotic pavement specular glare clusters (especially at night)
        if is_low_light and len(cluster) >= 3:
            slope_std = float(np.std([s["slope"] for s in cluster]))
            if slope_std > 0.38:
                return []
        total_len = sum(s["len"] for s in cluster)
        ys_all = [s["y1"] for s in cluster] + [s["y2"] for s in cluster]
        y_span = max(ys_all) - min(ys_all)
        min_single = max(32.0, min(ph, pw) * 0.065)
        has_multi = len(cluster) >= 2 and y_span >= ph * 0.09 and total_len >= ph * 0.045
        has_single = total_len >= min_single and y_span >= ph * 0.06
        return cluster if (has_multi or has_single) else []

    return _best_cluster(left_cand), _best_cluster(right_cand)


def _fit_lane_curve(
    segs: List[Dict[str, Any]], ph: int, pw: int, scale: float
) -> Optional[np.ndarray]:
    """
    Fits a bounded degree-1/degree-2 curve `x(y)` strictly across detected y-bounds
    only when sufficient coherent points and low residual error exist.
    """
    if len(segs) < 2:
        return None
    ys: List[float] = []
    xs: List[float] = []
    for s in segs:
        pts_n = max(4, int(round(s["len"] / 5.0)))
        ys.extend(np.linspace(s["y2"], s["y1"], pts_n))
        xs.extend(np.linspace(s["x2"], s["x1"], pts_n))
    ys_a = np.asarray(ys, dtype=np.float64)
    xs_a = np.asarray(xs, dtype=np.float64)
    y_span = float(ys_a.max() - ys_a.min())
    if y_span < ph * 0.10:
        return None
    deg = 2 if (len(segs) >= 3 and y_span >= ph * 0.18) else 1
    try:
        coeffs = np.polyfit(ys_a, xs_a, deg=deg)
    except Exception:
        return None
    preds = np.polyval(coeffs, ys_a)
    if float(np.sqrt(np.mean((preds - xs_a) ** 2))) > pw * 0.025:
        return None
    y_min = int(max(0, round(ys_a.min())))
    y_max = int(min(ph - 1, round(ys_a.max() + ph * 0.04)))
    y_plot = np.linspace(y_min, y_max, 24)
    x_plot = np.clip(np.polyval(coeffs, y_plot), 0, pw - 1)
    curve_proc = np.stack([x_plot, y_plot], axis=1)
    return np.round(curve_proc / scale).astype(np.int32)


def detect_lane_markings_detailed(
    image_bgr: np.ndarray,
    road_mask: Optional[np.ndarray] = None,
    *,
    use_road_mask: bool = True,
    allow_roi_fallback: bool = True,
) -> LaneDetectionResult:
    """
    Detects left and right lane markings from original `image_bgr` using multi-cue
    color/ridge/edge analysis constrained softly by `road_mask` (with perspective ROI fallback).
    """
    t0 = time.perf_counter()
    if image_bgr is None or image_bgr.size == 0:
        raise ValueError("Input image is empty.")
    h, w = image_bgr.shape[:2]

    empty_mask = np.zeros((h, w), dtype=np.uint8)
    if float(np.ptp(image_bgr)) < 8.0:
        return LaneDetectionResult(
            lane_markings_detected=False,
            left_lane_detected=False,
            right_lane_detected=False,
            left_segment_count=0,
            right_segment_count=0,
            lane_segment_count=0,
            lane_coverage_pct=0.0,
            left_mask=empty_mask.copy(),
            right_mask=empty_mask.copy(),
            combined_mask=empty_mask.copy(),
            road_mask_used=False,
            inference_time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    scale = min(1.0, float(LANE_CANONICAL_HEIGHT) / float(h))
    pw = max(64, int(round(w * scale)))
    ph = max(48, int(round(h * scale)))
    proc = cv2.resize(image_bgr, (pw, ph), interpolation=cv2.INTER_AREA) if scale < 1.0 else image_bgr

    roi_mask, road_cx, used_road = _build_spatial_roi(
        ph, pw, road_mask, use_road_mask=use_road_mask, allow_roi_fallback=allow_roi_fallback
    )
    if not np.any(roi_mask > 0):
        return LaneDetectionResult(
            lane_markings_detected=False,
            left_lane_detected=False,
            right_lane_detected=False,
            left_segment_count=0,
            right_segment_count=0,
            lane_segment_count=0,
            lane_coverage_pct=0.0,
            left_mask=empty_mask.copy(),
            right_mask=empty_mask.copy(),
            combined_mask=empty_mask.copy(),
            road_mask_used=used_road,
            inference_time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    cand, canny_near, is_low_light = _compute_lane_candidate_mask(proc, roi_mask)
    filtered, dash_blobs = _suppress_crosswalk_and_collect_blobs(cand, ph, pw)
    raw_segs = _extract_candidate_segments(filtered, canny_near, dash_blobs, ph, pw)
    left_segs, right_segs = _assign_left_right_and_cluster(
        raw_segs, road_cx, ph, pw, is_low_light=is_low_light
    )

    left_curve = _fit_lane_curve(left_segs, ph, pw, scale)
    right_curve = _fit_lane_curve(right_segs, ph, pw, scale)

    left_mask = np.zeros((h, w), dtype=np.uint8)
    right_mask = np.zeros((h, w), dtype=np.uint8)
    thick = max(3, int(round(min(h, w) / 180)))
    for s in left_segs:
        cv2.line(
            left_mask,
            (int(round(s["x1"] / scale)), int(round(s["y1"] / scale))),
            (int(round(s["x2"] / scale)), int(round(s["y2"] / scale))),
            1,
            thickness=thick,
        )
    for s in right_segs:
        cv2.line(
            right_mask,
            (int(round(s["x1"] / scale)), int(round(s["y1"] / scale))),
            (int(round(s["x2"] / scale)), int(round(s["y2"] / scale))),
            1,
            thickness=thick,
        )

    combined_mask = np.logical_or(left_mask > 0, right_mask > 0).astype(np.uint8)
    total_segments = len(left_segs) + len(right_segs)
    lane_pct = 100.0 * float(np.sum(combined_mask > 0)) / float(max(1, h * w))
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    return LaneDetectionResult(
        lane_markings_detected=total_segments > 0 and int(np.sum(combined_mask > 0)) > 0,
        left_lane_detected=len(left_segs) > 0,
        right_lane_detected=len(right_segs) > 0,
        left_segment_count=len(left_segs),
        right_segment_count=len(right_segs),
        lane_segment_count=total_segments,
        lane_coverage_pct=lane_pct,
        left_mask=left_mask,
        right_mask=right_mask,
        combined_mask=combined_mask,
        left_curve_points=left_curve,
        right_curve_points=right_curve,
        road_mask_used=used_road,
        inference_time_ms=elapsed_ms,
    )


def detect_lane_markings_in_road(
    image_bgr: np.ndarray,
    road_mask: Optional[np.ndarray],
    *,
    use_road_mask: bool = True,
) -> Tuple[np.ndarray, int]:
    """
    Backward-compatible tuple API returning `(combined_lane_mask_uint8, segment_count)`.
    Supports fallback to perspective ROI when `road_mask` is None/imperfect.
    """
    res = detect_lane_markings_detailed(
        image_bgr,
        road_mask,
        use_road_mask=use_road_mask,
        allow_roi_fallback=True,
    )
    return res.combined_mask, res.lane_segment_count


class RoadLaneAnalyzer:
    """
    Pretrained SegFormer-B0 Cityscapes drivable road segmenter paired with
    lighting-invariant, perspective-aware left/right lane-marking detection.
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

    def analyze(
        self,
        image_bgr: np.ndarray,
        *,
        use_road_mask: bool = True,
    ) -> RoadSegmentationResult:
        """
        Segments drivable road regions and detects left/right lane markings
        using original `image_bgr` softly constrained by SegFormer's road mask.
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
                lane_method=LANE_DETECTOR_METHOD,
                inference_time_ms=0.0,
                note="Road segmentation unavailable because model failed to load.",
                error=str(exc),
            )

        h, w = image_bgr.shape[:2]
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
                lane_method=LANE_DETECTOR_METHOD,
                inference_time_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                note="Road segmentation inference failed.",
                error=str(exc),
            )

        road_mask = (seg_map == CITYSCAPES_ROAD_CLASS_ID).astype(np.uint8)
        road_pixels = int(np.sum(road_mask))
        total_pixels = max(1, h * w)
        road_pct = 100.0 * road_pixels / float(total_pixels)
        road_detected = road_pct >= 1.0

        lane_res = detect_lane_markings_detailed(
            image_bgr,
            road_mask if road_detected else None,
            use_road_mask=use_road_mask,
            allow_roi_fallback=True,
        )

        road_only_overlay = overlay_road_and_lanes(
            image_bgr,
            road_mask if road_detected else None,
            lane_mask=None,
        )
        lane_only_overlay = overlay_lanes(
            image_bgr,
            left_mask=lane_res.left_mask if lane_res.left_lane_detected else None,
            right_mask=lane_res.right_mask if lane_res.right_lane_detected else None,
            left_curve_points=lane_res.left_curve_points,
            right_curve_points=lane_res.right_curve_points,
        )
        combined_overlay = overlay_road_and_lanes(
            image_bgr,
            road_mask if road_detected else None,
            lane_mask=lane_res.combined_mask if lane_res.lane_markings_detected else None,
            left_mask=lane_res.left_mask if lane_res.left_lane_detected else None,
            right_mask=lane_res.right_mask if lane_res.right_lane_detected else None,
            left_curve_points=lane_res.left_curve_points,
            right_curve_points=lane_res.right_curve_points,
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        if not road_detected and not lane_res.lane_markings_detected:
            note = "No significant drivable road region or lane markings detected in scene."
        elif not lane_res.lane_markings_detected:
            note = f"Drivable road segmented ({road_pct:.1f}%); no clear painted lane markings detected in scene."
        else:
            lr_parts = []
            if lane_res.left_lane_detected:
                lr_parts.append(f"Left ({lane_res.left_segment_count} seg)")
            if lane_res.right_lane_detected:
                lr_parts.append(f"Right ({lane_res.right_segment_count} seg)")
            side_desc = " & ".join(lr_parts)
            road_prefix = (
                f"Drivable road segmented ({road_pct:.1f}%)"
                if road_detected
                else "Road mask limited; perspective ROI fallback used"
            )
            note = (
                f"{road_prefix} with {lane_res.lane_segment_count} lane-marking segment(s) "
                f"[{side_desc}; {lane_res.lane_coverage_pct:.2f}% coverage]."
            )

        return RoadSegmentationResult(
            available=True,
            road_detected=road_detected,
            lane_markings_detected=lane_res.lane_markings_detected,
            road_coverage_pct=road_pct,
            lane_coverage_pct=lane_res.lane_coverage_pct,
            lane_segment_count=lane_res.lane_segment_count,
            backend="segformer-b0-cityscapes",
            lane_method=lane_res.method,
            inference_time_ms=elapsed_ms,
            road_mask=road_mask,
            lane_mask=lane_res.combined_mask,
            overlay_bgr=combined_overlay,
            note=note,
            left_lane_detected=lane_res.left_lane_detected,
            right_lane_detected=lane_res.right_lane_detected,
            left_segment_count=lane_res.left_segment_count,
            right_segment_count=lane_res.right_segment_count,
            lane_inference_time_ms=lane_res.inference_time_ms,
            left_lane_mask=lane_res.left_mask,
            right_lane_mask=lane_res.right_mask,
            road_only_overlay_bgr=road_only_overlay,
            lane_overlay_bgr=lane_only_overlay,
            left_curve_points=lane_res.left_curve_points,
            right_curve_points=lane_res.right_curve_points,
            road_mask_used_for_lanes=lane_res.road_mask_used,
        )
