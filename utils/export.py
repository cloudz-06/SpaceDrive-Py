"""
export.py — Structured Output Serialization and Media Saving

Builds consistent per-frame / per-image JSON schemas compatible with
downstream Week 2 3D spatial projection and writes processed images,
depth maps, videos, and JSON reports into `outputs/`.
"""

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import cv2
import numpy as np

from config import (
    OUTPUT_DEPTH_DIR,
    OUTPUT_IMAGES_DIR,
    OUTPUT_JSON_DIR,
    OUTPUT_VIDEOS_DIR,
    OUTPUTS_DIR,
)


def ensure_output_directories(base_dir: Optional[Path] = None) -> Dict[str, Path]:
    """Creates organized output subdirectories and returns their Paths."""
    root = Path(base_dir) if base_dir is not None else OUTPUTS_DIR
    dirs = {
        "root": root,
        "images": root / "images" if base_dir else OUTPUT_IMAGES_DIR,
        "videos": root / "videos" if base_dir else OUTPUT_VIDEOS_DIR,
        "depth": root / "depth" if base_dir else OUTPUT_DEPTH_DIR,
        "json": root / "json" if base_dir else OUTPUT_JSON_DIR,
    }
    for p in dirs.values():
        p.mkdir(parents=True, exist_ok=True)
    return dirs


def build_frame_record(
    frame_id: int,
    image_width: int,
    image_height: int,
    detections: Sequence[Dict[str, Any]],
    depth_info: Optional[Dict[str, Any]] = None,
    road_info: Optional[Dict[str, Any]] = None,
    timestamp_sec: Optional[float] = None,
    source_name: Optional[str] = None,
    source_metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Constructs the canonical SpaceDrive 2.0 structured perception record
    for a single image or video frame, preserving input source and dataset metadata.
    """
    formatted_detections: List[Dict[str, Any]] = []
    for idx, det in enumerate(detections, start=1):
        bbox = det["bbox"]
        bbox_list = [
            int(round(bbox["x1"])),
            int(round(bbox["y1"])),
            int(round(bbox["x2"])),
            int(round(bbox["y2"])),
        ]
        formatted_detections.append(
            {
                "object_id": int(det.get("object_id", idx)),
                "class": str(det.get("class", "unknown")),
                "confidence": round(float(det.get("confidence", 0.0)), 4),
                "bbox": bbox_list,
                "bbox_dict": {
                    "x1": bbox_list[0],
                    "y1": bbox_list[1],
                    "x2": bbox_list[2],
                    "y2": bbox_list[3],
                },
                "tracking_id": det.get("tracking_id", None),
            }
        )

    depth_payload: Dict[str, Any] = (
        dict(depth_info)
        if depth_info is not None
        else {"available": False, "type": "unavailable"}
    )
    road_payload: Dict[str, Any] = (
        dict(road_info)
        if road_info is not None
        else {"available": False}
    )

    input_source = "user_upload"
    dataset_metadata: Optional[Dict[str, Any]] = None
    if source_metadata:
        input_source = str(source_metadata.get("input_source", "user_upload"))
        dataset_metadata = {
            k: v for k, v in source_metadata.items() if k != "input_source"
        }

    record: Dict[str, Any] = {
        "schema_version": "spacedrive-2.0-week1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "frame_id": int(frame_id),
        "timestamp_sec": round(float(timestamp_sec), 4) if timestamp_sec is not None else None,
        "source": source_name,
        "input_source": input_source,
        "dataset_metadata": dataset_metadata,
        "image_width": int(image_width),
        "image_height": int(image_height),
        "detection_count": len(formatted_detections),
        "detections": formatted_detections,
        "depth": depth_payload,
        "road_analysis": road_payload,
    }
    return record


def export_json_record(record: Dict[str, Any], out_path: Path) -> Path:
    """Writes a structured JSON perception record cleanly to disk."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)
    return out_path


def save_processed_image(image_bgr: np.ndarray, out_path: Path) -> Path:
    """Saves an annotated BGR image to disk and validates write success."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ok = cv2.imwrite(str(out_path), image_bgr)
    if not ok:
        raise IOError(f"Failed to write image to {out_path}")
    return out_path


def save_depth_outputs(
    depth_color_bgr: np.ndarray,
    depth_normalized: np.ndarray,
    out_dir: Path,
    stem: str,
) -> Dict[str, Path]:
    """Saves both colorized depth visualization PNG and raw relative .npy map."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    vis_path = out_dir / f"{stem}_depth.png"
    npy_path = out_dir / f"{stem}_depth_relative.npy"
    save_processed_image(depth_color_bgr, vis_path)
    np.save(str(npy_path), depth_normalized.astype(np.float32))
    return {"visualization": vis_path, "raw_npy": npy_path}
