"""
test_tracking.py — Unit tests for perception/object_tracking.py & app dashboard smoke check
"""

from types import SimpleNamespace

import numpy as np

from perception.object_tracking import ByteTrackObjectTracker


class _MultiFrameTrackModel:
    names = {0: "person", 2: "car"}

    def __init__(self):
        self.call_num = 0
        self.predictor = SimpleNamespace(trackers="active")

    def track(self, source, persist, tracker, conf, iou, imgsz, device, verbose):
        self.call_num += 1
        # Simulate temporary disappearance of person on frame 2, reappearing with ID 2
        if self.call_num in (1, 3):
            boxes = _BoxesList(
                [[50, 50, 150, 150], [200, 80, 240, 180]],
                [0.91, 0.84],
                [2, 0],
                [1, 2],
            )
        else:
            boxes = _BoxesList([[55, 50, 155, 150]], [0.90], [2], [1])
        return [SimpleNamespace(boxes=boxes, names=self.names)]


class _BoxesList:
    def __init__(self, xyxy, conf, cls, tids):
        self.xyxy = np.array(xyxy, dtype=np.float32)
        self.conf = np.array(conf, dtype=np.float32)
        self.cls = np.array(cls, dtype=np.float32)
        self.id = np.array(tids, dtype=np.float32)

    def __len__(self):
        return len(self.xyxy)


def test_bytetrack_consistent_ids_and_temporary_disappearance():
    tracker = ByteTrackObjectTracker(prefer_gpu=False, model_loader=lambda n: _MultiFrameTrackModel())
    frame = np.zeros((240, 320, 3), dtype=np.uint8)

    r1 = tracker.track_frame(frame, frame_id=0)
    assert r1.active_track_ids == [1, 2]

    r2 = tracker.track_frame(frame, frame_id=1)
    assert r2.active_track_ids == [1]

    r3 = tracker.track_frame(frame, frame_id=2)
    assert r3.active_track_ids == [1, 2]
    assert tracker.unique_track_ids == {1, 2}

    tracker.reset_tracker()
    assert tracker.unique_track_ids == set()


def test_streamlit_dashboard_imports_and_registry():
    import app

    reg = app.PerceptionRegistry(prefer_gpu=False)
    assert reg.detector is not None
    assert reg.depth_estimator is not None
    assert reg.road_analyzer is not None
    assert reg.tracker is not None


def test_streamlit_dashboard_renders_all_pages():
    from pathlib import Path
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=20)
    at.run()
    assert not at.exception

    for page_name in [
        "Image Analysis (Upload)",
        "Video Analysis (Upload)",
        "nuScenes Real-World Gallery",
        "Scene Analysis",
        "System Information",
        "Home / Overview",
    ]:
        at.sidebar.radio[0].set_value(page_name).run()
        assert not at.exception, f"Exception on page {page_name}: {at.exception}"
