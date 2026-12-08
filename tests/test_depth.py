"""
test_depth.py — Unit tests for perception/depth_estimation.py and perception/road_segmentation.py
"""

from types import SimpleNamespace

import cv2
import numpy as np
import torch

from perception.depth_estimation import MonocularDepthEstimator
from perception.road_segmentation import (
    RoadLaneAnalyzer,
    detect_lane_markings_detailed,
    detect_lane_markings_in_road,
)


class _FakeDepthModel:
    def to(self, device):
        return self

    def eval(self):
        return self

    def __call__(self, **kwargs):
        grad = torch.linspace(1.0, 10.0, 64, dtype=torch.float32).repeat(64, 1).unsqueeze(0)
        return SimpleNamespace(predicted_depth=grad)


class _FakeNanDepthModel(_FakeDepthModel):
    def __call__(self, **kwargs):
        bad = torch.full((1, 16, 16), float("nan"), dtype=torch.float32)
        return SimpleNamespace(predicted_depth=bad)


def _fake_processor(images, return_tensors="pt"):
    return {"pixel_values": torch.zeros((1, 3, 64, 64), dtype=torch.float32)}


def test_depth_estimation_relative_labelling_and_output():
    estimator = MonocularDepthEstimator(
        prefer_gpu=False,
        backend_loader=lambda mid, dev: (_fake_processor, _FakeDepthModel()),
    )
    img = np.full((240, 320, 3), 120, dtype=np.uint8)
    res = estimator.estimate_depth(img)

    assert res.available is True
    assert res.depth_type == "relative"
    assert res.is_metric is False
    assert res.units == "relative_normalized"
    assert res.depth_normalized is not None
    assert res.depth_normalized.shape == (240, 320)
    assert float(res.depth_normalized.min()) >= 0.0
    assert float(res.depth_normalized.max()) <= 1.0
    assert res.depth_colormap_bgr is not None
    assert res.depth_colormap_bgr.shape == (240, 320, 3)

    meta = res.metadata_dict()
    assert meta["type"] == "relative"
    assert meta["is_metric"] is False

    med = estimator.extract_bbox_relative_depth(
        res.depth_normalized, {"x1": 100, "y1": 50, "x2": 200, "y2": 150}
    )
    assert med is not None and 0.0 <= med <= 1.0


def test_depth_estimation_handles_nan_prediction():
    estimator = MonocularDepthEstimator(
        prefer_gpu=False,
        backend_loader=lambda mid, dev: (_fake_processor, _FakeNanDepthModel()),
    )
    img = np.zeros((120, 160, 3), dtype=np.uint8)
    res = estimator.estimate_depth(img)
    assert res.available is False
    assert res.depth_type == "unavailable"
    assert res.error is not None


class _FakeRoadSegModel:
    def to(self, device):
        return self

    def eval(self):
        return self

    def __call__(self, **kwargs):
        # 2-class logits (class 0 = road bottom half, class 1 = non-road top half)
        logits = torch.zeros((1, 2, 64, 64), dtype=torch.float32)
        logits[:, 1, :32, :] = 5.0
        logits[:, 0, 32:, :] = 5.0
        return SimpleNamespace(logits=logits)


def test_road_segmentation_and_lane_distinction():
    analyzer = RoadLaneAnalyzer(
        prefer_gpu=False,
        backend_loader=lambda mid, dev: (_fake_processor, _FakeRoadSegModel()),
    )

    # Synthetic scene with dark asphalt road on bottom half + bright diagonal white lane lines
    img = np.full((240, 320, 3), 55, dtype=np.uint8)
    cv2.line(img, (80, 235), (140, 130), (250, 250, 250), 5)
    cv2.line(img, (240, 235), (180, 130), (250, 250, 250), 5)

    res = analyzer.analyze(img)
    assert res.available is True
    assert res.road_detected is True
    assert res.road_coverage_pct > 40.0
    assert res.lane_markings_detected is True
    assert res.lane_segment_count >= 1
    assert res.overlay_bgr is not None and res.overlay_bgr.shape == (240, 320, 3)

    # Now test plain uniform asphalt road with NO lane markings
    img_plain = np.full((240, 320, 3), 55, dtype=np.uint8)
    res_plain = analyzer.analyze(img_plain)
    assert res_plain.road_detected is True
    assert res_plain.lane_markings_detected is False
    assert "no clear painted lane markings" in res_plain.note.lower()


def test_detect_lane_markings_empty_mask():
    img = np.zeros((120, 160, 3), dtype=np.uint8)
    mask = np.zeros((120, 160), dtype=np.uint8)
    lanes, cnt = detect_lane_markings_in_road(img, mask)
    assert cnt == 0
    assert int(lanes.sum()) == 0


def test_lane_detector_left_right_colors_dashed_and_roi_fallback():
    h, w = 360, 640
    img = np.full((h, w, 3), 60, dtype=np.uint8)
    # Dashed white left lane & yellow right lane in lower perspective region
    for y0, y1 in [(345, 315), (295, 270), (250, 228), (212, 194)]:
        x0_l = int(140 + (350 - y0) * 0.65)
        x1_l = int(140 + (350 - y1) * 0.65)
        cv2.line(img, (x0_l, y0), (x1_l, y1), (242, 242, 242), 6)

        x0_r = int(500 - (350 - y0) * 0.65)
        x1_r = int(500 - (350 - y1) * 0.65)
        cv2.line(img, (x0_r, y0), (x1_r, y1), (40, 200, 235), 6)

    # With healthy SegFormer road mask covering bottom half
    road_mask = np.zeros((h, w), dtype=np.uint8)
    road_mask[175:, :] = 1
    with_road = detect_lane_markings_detailed(img, road_mask, use_road_mask=True)
    assert with_road.lane_markings_detected is True
    assert with_road.left_lane_detected is True
    assert with_road.right_lane_detected is True
    assert with_road.lane_segment_count >= 2
    assert with_road.road_mask_used is True

    # Imperfect / absent road mask still succeeds via perspective ROI fallback
    no_road = detect_lane_markings_detailed(img, None, use_road_mask=False)
    assert no_road.lane_markings_detected is True
    assert no_road.left_lane_detected is True
    assert no_road.right_lane_detected is True
    assert no_road.road_mask_used is False

    # Verify Cyan left / Yellow right rendering + zero hallucination on blank road
    analyzer = RoadLaneAnalyzer(
        prefer_gpu=False,
        backend_loader=lambda mid, dev: (_fake_processor, _FakeRoadSegModel()),
    )
    res_lanes = analyzer.analyze(img)
    assert res_lanes.left_lane_detected is True
    assert res_lanes.right_lane_detected is True
    assert res_lanes.lane_overlay_bgr is not None
    # Left mask rendered Cyan (B=255, G=255, R=0); Right mask Yellow (B=0, G=255, R=255)
    assert np.all(res_lanes.lane_overlay_bgr[res_lanes.left_lane_mask > 0] == [255, 255, 0])
    assert np.all(res_lanes.lane_overlay_bgr[res_lanes.right_lane_mask > 0] == [0, 255, 255])

    plain_road = np.full((h, w, 3), 55, dtype=np.uint8)
    res_plain = analyzer.analyze(plain_road)
    assert res_plain.lane_markings_detected is False
    assert res_plain.left_lane_detected is False
    assert res_plain.right_lane_detected is False
    assert np.array_equal(res_plain.lane_overlay_bgr, plain_road)
