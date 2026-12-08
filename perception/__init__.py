"""
perception package — Real-World Visual Perception Pipeline (SpaceDrive 2.0 Week 1)

Provides modular components for:
  - Image upload & validation (image_input.py)
  - Pretrained YOLO object detection (object_detection.py)
  - Monocular relative depth estimation (depth_estimation.py)
  - Road segmentation & in-road lane detection (road_segmentation.py)
  - ByteTrack multi-object video tracking (object_tracking.py)
  - Sequential OpenCV video stream processing (video_processing.py)
"""

from .depth_estimation import DepthEstimationResult, MonocularDepthEstimator
from .image_input import (
    ImageInputError,
    ImageLoadResult,
    ImageMetadata,
    load_image_from_bytes,
    load_image_from_path,
    validate_image_extension,
)
from .image_pipeline import ImagePerceptionResult, process_image
from .nuscenes_gallery import (
    NuScenesGalleryEntry,
    NuScenesGalleryStatus,
    check_nuscenes_availability,
    clear_gallery_cache,
    load_nuscenes_entry_full_image,
    load_nuscenes_gallery,
)
from .object_detection import DetectionResult, ObjectDetector
from .object_tracking import ByteTrackObjectTracker, TrackingFrameResult
from .road_segmentation import (
    LaneDetectionResult,
    RoadLaneAnalyzer,
    RoadSegmentationResult,
    detect_lane_markings_detailed,
    detect_lane_markings_in_road,
)
from .video_processing import (
    VideoInputError,
    VideoMetadata,
    VideoProcessingResult,
    inspect_video,
    process_video,
)

__all__ = [
    "ImageInputError",
    "ImageMetadata",
    "ImageLoadResult",
    "ImagePerceptionResult",
    "process_image",
    "NuScenesGalleryEntry",
    "NuScenesGalleryStatus",
    "check_nuscenes_availability",
    "clear_gallery_cache",
    "load_nuscenes_gallery",
    "load_nuscenes_entry_full_image",
    "validate_image_extension",
    "load_image_from_path",
    "load_image_from_bytes",
    "DetectionResult",
    "ObjectDetector",
    "DepthEstimationResult",
    "MonocularDepthEstimator",
    "LaneDetectionResult",
    "RoadSegmentationResult",
    "RoadLaneAnalyzer",
    "detect_lane_markings_detailed",
    "detect_lane_markings_in_road",
    "TrackingFrameResult",
    "ByteTrackObjectTracker",
    "VideoInputError",
    "VideoMetadata",
    "VideoProcessingResult",
    "inspect_video",
    "process_video",
]
