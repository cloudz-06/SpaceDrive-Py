"""
test_detection.py — Unit tests for perception/object_detection.py
"""

from types import SimpleNamespace

import numpy as np
import pytest

from perception.object_detection import ObjectDetector


class _FakeBoxes:
    def __init__(self, xyxy, conf, cls):
        self.xyxy = np.array(xyxy, dtype=np.float32)
        self.conf = np.array(conf, dtype=np.float32)
        self.cls = np.array(cls, dtype=np.float32)

    def __len__(self):
        return len(self.xyxy)


class _FakeYOLO:
    names = {0: "person", 2: "car", 9: "traffic light", 15: "cat"}

    def predict(self, source, conf, iou, imgsz, device, verbose):
        boxes = _FakeBoxes(
            xyxy=[
                [100, 120, 280, 260],  # car, 0.92
                [310, 140, 350, 250],  # person, 0.81
                [400, 50, 430, 110],   # traffic light, 0.30 (below 0.35)
                [20, 20, 80, 80],      # cat, 0.95 (filtered out by road classes)
            ],
            conf=[0.92, 0.81, 0.30, 0.95],
            cls=[2, 0, 9, 15],
        )
        return [SimpleNamespace(boxes=boxes, names=self.names)]


def test_detection_structure_filtering_and_thresholds():
    detector = ObjectDetector(prefer_gpu=False, model_loader=lambda name: _FakeYOLO())
    img = np.zeros((480, 640, 3), dtype=np.uint8)

    res = detector.detect(img, conf_threshold=0.35, allowed_classes=("car", "person", "traffic light"))
    assert res.count == 2
    assert res.class_counts == {"car": 1, "person": 1}
    assert res.detections[0]["object_id"] == 1
    assert res.detections[0]["class"] == "car"
    assert res.detections[0]["confidence"] == pytest.approx(0.92, abs=1e-3)
    assert res.detections[0]["bbox"] == {"x1": 100, "y1": 120, "x2": 280, "y2": 260}
    assert res.detections[0]["tracking_id"] is None
    assert res.detections[1]["class"] == "person"


def test_detection_lower_threshold_includes_traffic_light():
    detector = ObjectDetector(prefer_gpu=False, model_loader=lambda name: _FakeYOLO())
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    res = detector.detect(img, conf_threshold=0.25, allowed_classes=("car", "person", "traffic light"))
    assert res.count == 3
    assert "traffic light" in res.class_counts


def test_detection_empty_image_raises():
    detector = ObjectDetector(prefer_gpu=False, model_loader=lambda name: _FakeYOLO())
    with pytest.raises(ValueError, match="empty"):
        detector.detect(np.array([], dtype=np.uint8))


def test_detection_unload_releases_model():
    detector = ObjectDetector(prefer_gpu=False, model_loader=lambda name: _FakeYOLO())
    detector.load_model()
    assert detector.is_loaded is True
    detector.unload_model()
    assert detector.is_loaded is False
