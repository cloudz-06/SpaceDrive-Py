"""
test_video.py — Unit tests for perception/video_processing.py and utils/export.py
"""

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from perception.object_tracking import ByteTrackObjectTracker
from perception.video_processing import VideoInputError, inspect_video, process_video
from utils.export import build_frame_record, ensure_output_directories, export_json_record


def _create_dummy_video(path: Path, num_frames: int = 8, size=(320, 240)) -> Path:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 10.0, size)
    for i in range(num_frames):
        frame = np.full((size[1], size[0], 3), 35, dtype=np.uint8)
        cv2.rectangle(frame, (30 + i * 10, 90), (90 + i * 10, 150), (0, 200, 255), -1)
        writer.write(frame)
    writer.release()
    return path


class _FakeBoxesTrack:
    def __init__(self, frame_idx: int):
        shift = frame_idx * 5
        self.xyxy = np.array([[30 + shift, 90, 90 + shift, 150]], dtype=np.float32)
        self.conf = np.array([0.88], dtype=np.float32)
        self.cls = np.array([2], dtype=np.float32)
        self.id = np.array([1], dtype=np.float32)

    def __len__(self):
        return 1


class _FakeTrackModel:
    names = {2: "car"}

    def __init__(self):
        self.step = 0
        self.predictor = SimpleNamespace(trackers=object())

    def track(self, source, persist, tracker, conf, iou, imgsz, device, verbose):
        self.step += 1
        return [SimpleNamespace(boxes=_FakeBoxesTrack(self.step), names=self.names)]


def test_video_validation_and_invalid_handling(tmp_path: Path):
    valid_vid = _create_dummy_video(tmp_path / "sample.mp4", num_frames=6)
    meta = inspect_video(valid_vid)
    assert meta.width == 320
    assert meta.height == 240
    assert meta.total_frames >= 5

    empty_file = tmp_path / "empty.mp4"
    empty_file.write_bytes(b"")
    with pytest.raises(VideoInputError, match="empty"):
        inspect_video(empty_file)

    bad_ext = tmp_path / "bad.txt"
    bad_ext.write_text("not video", encoding="utf-8")
    with pytest.raises(VideoInputError, match="Unsupported video format"):
        inspect_video(bad_ext)

    corrupt_vid = tmp_path / "corrupt.avi"
    corrupt_vid.write_bytes(b"corrupted bytes here")
    with pytest.raises(VideoInputError):
        inspect_video(corrupt_vid)


def test_sequential_video_processing_and_json_export(tmp_path: Path):
    vid_path = _create_dummy_video(tmp_path / "drive.mp4", num_frames=6)
    tracker = ByteTrackObjectTracker(prefer_gpu=False, model_loader=lambda n: _FakeTrackModel())

    res = process_video(
        video_path=vid_path,
        tracker=tracker,
        frame_stride=2,
        max_frames=10,
        save_outputs=True,
        output_dir=tmp_path / "out",
    )

    assert res.processed_frames == 3  # frames 0, 2, 4
    assert res.unique_tracking_ids == [1]
    assert res.output_video_path is not None and res.output_video_path.exists()
    assert res.output_json_path is not None and res.output_json_path.exists()
    assert len(res.frame_records) == 3
    assert res.frame_records[0]["frame_id"] == 0
    assert res.frame_records[1]["frame_id"] == 2
    assert res.frame_records[1]["detections"][0]["tracking_id"] == 1


def test_json_export_schema(tmp_path: Path):
    dirs = ensure_output_directories(tmp_path / "outputs")
    rec = build_frame_record(
        frame_id=0,
        image_width=1280,
        image_height=720,
        detections=[{"object_id": 1, "class": "car", "confidence": 0.94, "bbox": {"x1": 10, "y1": 20, "x2": 100, "y2": 120}, "tracking_id": None}],
        depth_info={"available": True, "type": "relative"},
        road_info={"available": True},
    )
    out_file = export_json_record(rec, dirs["json"] / "frame0.json")
    assert out_file.exists()
    text = out_file.read_text(encoding="utf-8")
    assert '"type": "relative"' in text
    assert '"detection_count": 1' in text
