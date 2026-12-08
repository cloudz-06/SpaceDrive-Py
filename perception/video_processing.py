"""
video_processing.py — Sequential OpenCV Video Ingestion & Frame-by-Frame Pipeline

Validates short road-scene videos (.mp4, .avi, .mov, .mkv), streams frames
sequentially without loading the entire video into RAM, runs ByteTrack object
tracking plus optional depth and road/lane analysis, writes processed video
outputs, and exports frame-level structured JSON metadata.
"""

from dataclasses import asdict, dataclass
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import cv2
import numpy as np

from config import (
    DEFAULT_DETECTION_CONF,
    DEFAULT_VIDEO_FRAME_STRIDE,
    MAX_VIDEO_DURATION_SEC,
    MAX_VIDEO_FILE_MB,
    MAX_VIDEO_PROCESS_FRAMES,
    ROAD_SCENE_CLASSES,
    SUPPORTED_VIDEO_EXTENSIONS,
)
from perception.depth_estimation import MonocularDepthEstimator
from perception.object_tracking import ByteTrackObjectTracker
from perception.road_segmentation import RoadLaneAnalyzer
from utils.export import build_frame_record, ensure_output_directories, export_json_record
from utils.visualization import draw_detections, overlay_road_and_lanes


class VideoInputError(ValueError):
    """Raised when a video fails format, size, or decode validation."""


@dataclass
class VideoMetadata:
    """Header metadata extracted from a video file."""

    filename: str
    extension: str
    width: int
    height: int
    fps: float
    total_frames: int
    duration_sec: float
    file_size_mb: float

    def to_dict(self) -> Dict[str, Any]:
        """Returns dictionary representation of video metadata."""
        return asdict(self)


@dataclass
class VideoProcessingResult:
    """Summary and outputs produced by processing a video sequentially."""

    metadata: VideoMetadata
    processed_frames: int
    frame_stride: int
    truncated_by_limit: bool
    unique_tracking_ids: List[int]
    frame_records: List[Dict[str, Any]]
    sample_previews: List[Tuple[int, np.ndarray]]
    output_video_path: Optional[Path]
    output_json_path: Optional[Path]
    total_time_sec: float
    warning: Optional[str] = None


def inspect_video(
    video_path: Union[str, Path], max_file_mb: int = MAX_VIDEO_FILE_MB
) -> VideoMetadata:
    """Validates video file existence, extension, size, and OpenCV decodability."""
    path = Path(video_path)
    if not path.exists() or not path.is_file():
        raise VideoInputError(f"Video file not found: {path}")

    ext = path.suffix.lower()
    if ext not in SUPPORTED_VIDEO_EXTENSIONS:
        allowed = ", ".join(e.lstrip(".").upper() for e in SUPPORTED_VIDEO_EXTENSIONS)
        raise VideoInputError(f"Unsupported video format '{ext}'. Supported: {allowed}.")

    file_size_bytes = path.stat().st_size
    if file_size_bytes == 0:
        raise VideoInputError(f"Video file '{path.name}' is empty (0 bytes).")
    file_size_mb = round(file_size_bytes / (1024 * 1024), 2)
    if file_size_mb > max_file_mb:
        raise VideoInputError(
            f"Video size ({file_size_mb:.1f} MB) exceeds safety limit ({max_file_mb} MB)."
        )

    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise VideoInputError(f"Failed to open video stream '{path.name}' with OpenCV.")

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        if width <= 0 or height <= 0:
            raise VideoInputError(f"Video '{path.name}' has invalid frame dimensions ({width}x{height}).")

        # Verify at least one frame decodes cleanly
        ok, frame = cap.read()
        if not ok or frame is None or frame.size == 0:
            raise VideoInputError(f"Video '{path.name}' contains no readable frames.")
    finally:
        cap.release()

    effective_fps = fps if fps > 0.0 else 30.0
    duration_sec = round(total_frames / effective_fps, 2) if total_frames > 0 else 0.0

    return VideoMetadata(
        filename=path.name,
        extension=ext,
        width=width,
        height=height,
        fps=round(effective_fps, 2),
        total_frames=total_frames,
        duration_sec=duration_sec,
        file_size_mb=file_size_mb,
    )


def process_video(
    video_path: Union[str, Path],
    tracker: ByteTrackObjectTracker,
    depth_estimator: Optional[MonocularDepthEstimator] = None,
    road_analyzer: Optional[RoadLaneAnalyzer] = None,
    frame_stride: int = DEFAULT_VIDEO_FRAME_STRIDE,
    max_frames: int = MAX_VIDEO_PROCESS_FRAMES,
    conf_threshold: float = DEFAULT_DETECTION_CONF,
    allowed_classes: Optional[Sequence[str]] = ROAD_SCENE_CLASSES,
    run_depth: bool = False,
    run_road: bool = False,
    save_outputs: bool = True,
    output_dir: Optional[Path] = None,
    max_previews: int = 6,
    progress_callback: Optional[Callable[[int, int, Dict[str, Any], np.ndarray], None]] = None,
) -> VideoProcessingResult:
    """
    Streams video frames sequentially, applies ByteTrack tracking and optional
    depth / road segmentation, writes an annotated .mp4, and exports frame JSON.
    """
    meta = inspect_video(video_path)
    stride = max(1, int(frame_stride))
    frame_limit = max(1, int(max_frames))

    warning_msg: Optional[str] = None
    if meta.duration_sec > MAX_VIDEO_DURATION_SEC:
        warning_msg = (
            f"Video duration ({meta.duration_sec:.1f}s) exceeds recommended "
            f"{MAX_VIDEO_DURATION_SEC:.0f}s; processing up to {frame_limit} sampled frames."
        )

    tracker.reset_tracker()
    dirs = ensure_output_directories(output_dir) if save_outputs else None
    stem = Path(video_path).stem

    out_video_path: Optional[Path] = None
    out_json_path: Optional[Path] = None
    writer: Optional[cv2.VideoWriter] = None

    if dirs is not None:
        out_video_path = dirs["videos"] / f"{stem}_tracked.mp4"
        out_json_path = dirs["json"] / f"{stem}_video_perception.json"
        out_fps = max(1.0, meta.fps / float(stride))
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_video_path), fourcc, out_fps, (meta.width, meta.height))
        if not writer.isOpened():
            writer.release()
            writer = None
            out_video_path = None

    estimated_samples = (
        min(frame_limit, max(1, (meta.total_frames + stride - 1) // stride))
        if meta.total_frames > 0
        else frame_limit
    )

    cap = cv2.VideoCapture(str(video_path))
    frame_records: List[Dict[str, Any]] = []
    sample_previews: List[Tuple[int, np.ndarray]] = []
    raw_idx = 0
    processed_count = 0
    truncated = False
    t_start = time.perf_counter()

    try:
        while True:
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                break

            if raw_idx % stride != 0:
                raw_idx += 1
                continue

            if processed_count >= frame_limit:
                truncated = True
                break

            track_res = tracker.track_frame(
                frame_bgr,
                frame_id=raw_idx,
                conf_threshold=conf_threshold,
                allowed_classes=allowed_classes,
            )

            canvas = frame_bgr.copy()
            road_info: Dict[str, Any] = {"available": False}
            if run_road and road_analyzer is not None:
                road_res = road_analyzer.analyze(frame_bgr)
                road_info = road_res.metadata_dict()
                if road_res.available:
                    left_ok = getattr(road_res, "left_lane_detected", False)
                    right_ok = getattr(road_res, "right_lane_detected", False)
                    canvas = overlay_road_and_lanes(
                        canvas,
                        road_res.road_mask if road_res.road_detected else None,
                        road_res.lane_mask if road_res.lane_markings_detected else None,
                        left_mask=getattr(road_res, "left_lane_mask", None) if left_ok else None,
                        right_mask=getattr(road_res, "right_lane_mask", None) if right_ok else None,
                        left_curve_points=getattr(road_res, "left_curve_points", None),
                        right_curve_points=getattr(road_res, "right_curve_points", None),
                    )

            depth_info: Dict[str, Any] = {"available": False, "type": "not_run"}
            if run_depth and depth_estimator is not None:
                depth_res = depth_estimator.estimate_depth(frame_bgr)
                depth_info = depth_res.metadata_dict()

            canvas = draw_detections(canvas, track_res.detections, show_confidence=True, show_tracking_id=True)

            # Frame & tracking HUD overlay
            hud_text = (
                f"Frame {raw_idx} | Objects: {track_res.count} | "
                f"Tracked IDs: {track_res.tracked_count}"
            )
            cv2.rectangle(canvas, (8, 8), (470, 36), (15, 20, 28), -1)
            cv2.putText(canvas, hud_text, (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (235, 245, 255), 1, cv2.LINE_AA)

            if writer is not None:
                writer.write(canvas)

            timestamp_sec = raw_idx / meta.fps if meta.fps > 0 else 0.0
            rec = build_frame_record(
                frame_id=raw_idx,
                image_width=meta.width,
                image_height=meta.height,
                detections=track_res.detections,
                depth_info=depth_info,
                road_info=road_info,
                timestamp_sec=timestamp_sec,
                source_name=meta.filename,
            )
            frame_records.append(rec)

            if len(sample_previews) < max_previews:
                sample_previews.append((raw_idx, canvas.copy()))

            processed_count += 1
            if progress_callback is not None:
                progress_callback(processed_count, estimated_samples, rec, canvas)

            raw_idx += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    total_time_sec = round(time.perf_counter() - t_start, 3)
    unique_ids = sorted(tracker.unique_track_ids)

    if out_json_path is not None:
        video_payload = {
            "schema_version": "spacedrive-2.0-week1-video",
            "video_metadata": meta.to_dict(),
            "processing": {
                "frame_stride": stride,
                "processed_frames": processed_count,
                "truncated_by_limit": truncated,
                "unique_tracking_ids": unique_ids,
                "total_time_sec": total_time_sec,
            },
            "frames": frame_records,
        }
        export_json_record(video_payload, out_json_path)

    return VideoProcessingResult(
        metadata=meta,
        processed_frames=processed_count,
        frame_stride=stride,
        truncated_by_limit=truncated,
        unique_tracking_ids=unique_ids,
        frame_records=frame_records,
        sample_previews=sample_previews,
        output_video_path=out_video_path,
        output_json_path=out_json_path,
        total_time_sec=total_time_sec,
        warning=warning_msg,
    )
