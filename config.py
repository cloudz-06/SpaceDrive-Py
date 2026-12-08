"""
config.py — SpaceDrive-Py Configuration Constants

Migrated from constants across input.h, positional_encoding.h,
trajectory.h, and collision.h in SpaceDrive-C.

Preserves all compile-time constants, coordinate conventions,
weights, and geometric thresholds identically to the C implementation.
"""

# ------------------------------------------------------------------ #
#  Environment & Vehicle Constants (from input.h)                    #
# ------------------------------------------------------------------ #

MAX_OBJECTS: int = 64
MAX_NAME_LEN: int = 32

# Default vehicle and safety dimensions (meters)
DEFAULT_SAFETY_RADIUS: float = 8.0
DEFAULT_EGO_LENGTH: float = 4.5
DEFAULT_EGO_WIDTH: float = 2.0
DEFAULT_EGO_HEIGHT: float = 1.5
DEFAULT_OBJ_RADIUS: float = 1.0

# ------------------------------------------------------------------ #
#  Positional Encoding Constants (from positional_encoding.h)        #
# ------------------------------------------------------------------ #

# Total encoding vector length (must be a positive multiple of 6)
PE_DIM: int = 48

# Temperature base in Section 3.1 formula: PE_a(p, 2i) = sin(p / 10000^(2i/d_a))
# Preserved at 10000.0 to match SpaceDrive-C positional_encoding.h
PE_BASE: float = 10000.0

# Number of encoding values printed in full scene summaries
PE_PRINT_MAX: int = 12

# ------------------------------------------------------------------ #
#  Trajectory Generation Constants (from trajectory.h)               #
# ------------------------------------------------------------------ #

NUM_CANDIDATES: int = 5
NUM_WAYPOINTS: int = 8

# Longitudinal step between waypoints (m)
STEP_FORWARD: float = 2.0

# Lateral offsets per waypoint step (m)
STEP_LATERAL_SLIGHT: float = 0.7
STEP_LATERAL_STRONG: float = 1.4

# ------------------------------------------------------------------ #
#  Collision Detection & Scoring Constants (from collision.h)        #
# ------------------------------------------------------------------ #

# Additional clearance margin added to geometric radii (m)
COLLISION_MARGIN: float = 0.10

# Scoring weights
W_CLEARANCE: float = 3.0
W_DEVIATION: float = 1.5
W_LENGTH: float = 0.2
W_SMOOTHNESS: float = 1.0

# Sentinel clearance for empty roads (from collision.c)
EMPTY_ROAD_CLEARANCE: float = 999.0
MAX_CLEARANCE_CAP: float = 20.0

# ------------------------------------------------------------------ #
#  SpaceDrive 2.0 — Week 1 Real-World Perception Configuration        #
# ------------------------------------------------------------------ #

from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parent
OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
OUTPUT_IMAGES_DIR: Path = OUTPUTS_DIR / "images"
OUTPUT_VIDEOS_DIR: Path = OUTPUTS_DIR / "videos"
OUTPUT_DEPTH_DIR: Path = OUTPUTS_DIR / "depth"
OUTPUT_JSON_DIR: Path = OUTPUTS_DIR / "json"

# Image & Video Upload Guardrails (12-16 GB RAM / 6 GB VRAM safe defaults)
SUPPORTED_IMAGE_EXTENSIONS: tuple[str, ...] = (".jpg", ".jpeg", ".png")
SUPPORTED_VIDEO_EXTENSIONS: tuple[str, ...] = (".mp4", ".avi", ".mov", ".mkv")
DEFAULT_INFERENCE_SIZE: int = 640
MAX_VIDEO_FILE_MB: int = 200
MAX_VIDEO_DURATION_SEC: float = 120.0
MAX_VIDEO_PROCESS_FRAMES: int = 450
DEFAULT_VIDEO_FRAME_STRIDE: int = 2

# Object Detection (YOLO11n — lightweight, ~5.4 MB, COCO-80)
YOLO_MODEL_NAME: str = "yolo11n.pt"
DEFAULT_DETECTION_CONF: float = 0.35
DEFAULT_DETECTION_IOU: float = 0.45
ROAD_SCENE_CLASSES: tuple[str, ...] = (
    "car",
    "motorcycle",
    "bicycle",
    "bus",
    "truck",
    "person",
    "traffic light",
    "stop sign",
)

# Monocular Depth Estimation (Depth Anything V2 Small — relative depth)
DEPTH_MODEL_ID: str = "depth-anything/Depth-Anything-V2-Small-hf"
DEPTH_FALLBACK_COLORMAP: str = "inferno"

# Road & Lane Analysis (SegFormer-B0 Cityscapes + Multi-Cue Perspective Lane Detector)
ROAD_SEG_MODEL_ID: str = "nvidia/segformer-b0-finetuned-cityscapes-1024-1024"
CITYSCAPES_ROAD_CLASS_ID: int = 0
CITYSCAPES_SIDEWALK_CLASS_ID: int = 1
LANE_CANONICAL_HEIGHT: int = 720
LANE_DETECTOR_METHOD: str = "cv-multi-cue-perspective"

# Object Tracking (Ultralytics ByteTrack)
BYTETRACK_CONFIG: str = "bytetrack.yaml"

# ------------------------------------------------------------------ #
#  nuScenes Real-World Dataset Gallery Configuration                 #
# ------------------------------------------------------------------ #

import os

NUSCENES_DATA_ROOT: Path = Path(
    os.environ.get("SPACEDRIVE_NUSCENES_ROOT", str(PROJECT_ROOT / "data" / "nuscenes"))
)
NUSCENES_VERSION: str = os.environ.get("SPACEDRIVE_NUSCENES_VERSION", "v1.0-mini")
NUSCENES_CAMERA: str = "CAM_FRONT"
NUSCENES_GALLERY_MAX_IMAGES: int = 25
NUSCENES_THUMBNAIL_SIZE: tuple[int, int] = (320, 180)
NUSCENES_OFFICIAL_URL: str = "https://www.nuscenes.org/nuscenes"

