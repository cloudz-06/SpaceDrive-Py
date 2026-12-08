"""
utils package — Hardware telemetry, visual overlays, and structured JSON/media export.
"""

from .export import (
    build_frame_record,
    ensure_output_directories,
    export_json_record,
    save_depth_outputs,
    save_processed_image,
)
from .hardware import (
    HardwareSnapshot,
    get_hardware_snapshot,
    release_gpu_memory,
    select_device,
)
from .visualization import (
    colorize_depth_map,
    create_side_by_side,
    draw_detections,
    overlay_road_and_lanes,
)

__all__ = [
    "HardwareSnapshot",
    "get_hardware_snapshot",
    "select_device",
    "release_gpu_memory",
    "draw_detections",
    "colorize_depth_map",
    "create_side_by_side",
    "overlay_road_and_lanes",
    "ensure_output_directories",
    "build_frame_record",
    "export_json_record",
    "save_processed_image",
    "save_depth_outputs",
]
