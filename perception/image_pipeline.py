"""
image_pipeline.py — Unified Single-Image Perception Pipeline

Shared entry point `process_image(...)` used identically by:
  1. User-uploaded photographs (Streamlit Image Upload)
  2. Real-world nuScenes dataset gallery images (CAM_FRONT)
  3. CLI image execution (`python main.py --image ...`)

Ensures identical YOLO11n detection, Depth Anything V2 relative depth estimation,
SegFormer-B0 road segmentation, in-road lane detection, visualization overlays,
and structured JSON exports regardless of image origin.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np

from config import DEFAULT_DETECTION_CONF, ROAD_SCENE_CLASSES
from perception.depth_estimation import DepthEstimationResult, MonocularDepthEstimator
from perception.image_input import ImageLoadResult
from perception.object_detection import DetectionResult, ObjectDetector
from perception.road_segmentation import RoadLaneAnalyzer, RoadSegmentationResult
from utils.export import (
    build_frame_record,
    ensure_output_directories,
    export_json_record,
    save_depth_outputs,
    save_processed_image,
)
from utils.visualization import create_side_by_side, draw_detections


@dataclass
class ImagePerceptionResult:
    """Complete visual perception outputs and export paths for one image."""

    image_result: ImageLoadResult
    detection_result: DetectionResult
    annotated_bgr: np.ndarray
    depth_result: Optional[DepthEstimationResult]
    side_by_side_depth_bgr: Optional[np.ndarray]
    road_result: Optional[RoadSegmentationResult]
    record: Dict[str, Any]
    timings_ms: Dict[str, float]
    input_source: str
    source_metadata: Optional[Dict[str, Any]]
    img_out_path: Optional[Path] = None
    road_out_path: Optional[Path] = None
    lane_out_path: Optional[Path] = None
    depth_vis_path: Optional[Path] = None
    depth_npy_path: Optional[Path] = None
    json_path: Optional[Path] = None


def process_image(
    image: ImageLoadResult,
    detector: ObjectDetector,
    depth_estimator: Optional[MonocularDepthEstimator] = None,
    road_analyzer: Optional[RoadLaneAnalyzer] = None,
    *,
    conf_threshold: float = DEFAULT_DETECTION_CONF,
    allowed_classes: Optional[Sequence[str]] = ROAD_SCENE_CLASSES,
    enable_depth: bool = True,
    enable_road: bool = True,
    save_outputs: bool = True,
    output_dir: Optional[Path] = None,
    source_metadata: Optional[Dict[str, Any]] = None,
) -> ImagePerceptionResult:
    """
    Runs the full SpaceDrive 2.0 single-image perception pipeline on an
    already-validated `ImageLoadResult`.

    Parameters:
      image            -- ImageLoadResult (from user upload or nuScenes gallery)
      detector         -- ObjectDetector instance (YOLO11n)
      depth_estimator  -- Optional MonocularDepthEstimator (Depth Anything V2 Small)
      road_analyzer    -- Optional RoadLaneAnalyzer (SegFormer-B0 + CV lane detector)
      conf_threshold   -- Confidence threshold for YOLO filtering
      allowed_classes  -- Allowed class labels (None = all COCO classes)
      enable_depth     -- Run relative depth estimation if estimator provided
      enable_road      -- Run road/lane segmentation if analyzer provided
      save_outputs     -- Write annotated images, depth maps, and JSON to outputs/
      output_dir       -- Optional override root directory for saved outputs
      source_metadata  -- Origin metadata distinguishing user uploads vs nuScenes
    """
    if image is None or image.image_bgr is None or image.image_bgr.size == 0:
        raise ValueError("Cannot process empty ImageLoadResult.")

    meta_dict = dict(source_metadata) if source_metadata else {"input_source": "user_upload"}
    input_source = str(meta_dict.get("input_source", "user_upload"))

    timings: Dict[str, float] = {}
    det_res = detector.detect(
        image.image_bgr,
        conf_threshold=conf_threshold,
        allowed_classes=allowed_classes,
    )
    timings["detection_ms"] = det_res.inference_time_ms
    annotated_bgr = draw_detections(image.image_bgr, det_res.detections, show_tracking_id=False)

    depth_res: Optional[DepthEstimationResult] = None
    side_by_side_bgr: Optional[np.ndarray] = None
    if enable_depth and depth_estimator is not None:
        depth_res = depth_estimator.estimate_depth(image.image_bgr)
        timings["depth_ms"] = depth_res.inference_time_ms
        if depth_res.available and depth_res.depth_normalized is not None:
            for det in det_res.detections:
                det["relative_depth"] = depth_estimator.extract_bbox_relative_depth(
                    depth_res.depth_normalized, det["bbox"]
                )
            if depth_res.depth_colormap_bgr is not None:
                side_by_side_bgr = create_side_by_side(image.image_bgr, depth_res.depth_colormap_bgr)

    road_res: Optional[RoadSegmentationResult] = None
    if enable_road and road_analyzer is not None:
        road_res = road_analyzer.analyze(image.image_bgr)
        timings["road_ms"] = road_res.inference_time_ms

    # Build canonical JSON record preserving source & dataset metadata
    record = build_frame_record(
        frame_id=0,
        image_width=image.metadata.width,
        image_height=image.metadata.height,
        detections=det_res.detections,
        depth_info=depth_res.metadata_dict() if depth_res else {"available": False, "type": "skipped"},
        road_info=road_res.metadata_dict() if road_res else {"available": False},
        source_name=image.metadata.filename,
        source_metadata=meta_dict,
    )
    for rec_det, src_det in zip(record["detections"], det_res.detections):
        if "relative_depth" in src_det:
            rec_det["relative_depth"] = src_det["relative_depth"]

    img_out_path: Optional[Path] = None
    road_out_path: Optional[Path] = None
    lane_out_path: Optional[Path] = None
    depth_vis_path: Optional[Path] = None
    depth_npy_path: Optional[Path] = None
    json_path: Optional[Path] = None

    if save_outputs:
        dirs = ensure_output_directories(output_dir)
        stem = Path(image.metadata.filename).stem
        if input_source == "nuscenes_dataset" and meta_dict.get("scene_name"):
            stem = f"nuscenes_{meta_dict['scene_name']}_{stem}"

        img_out_path = save_processed_image(annotated_bgr, dirs["images"] / f"{stem}_detections.png")
        if depth_res and depth_res.available and depth_res.depth_normalized is not None and depth_res.depth_colormap_bgr is not None:
            dpaths = save_depth_outputs(
                depth_res.depth_colormap_bgr,
                depth_res.depth_normalized,
                dirs["depth"],
                stem,
            )
            depth_vis_path = dpaths.get("visualization")
            depth_npy_path = dpaths.get("raw_npy")

        if road_res and road_res.available and road_res.overlay_bgr is not None:
            road_out_path = save_processed_image(road_res.overlay_bgr, dirs["images"] / f"{stem}_road_lanes.png")
            lane_overlay = getattr(road_res, "lane_overlay_bgr", None)
            if lane_overlay is not None:
                lane_out_path = save_processed_image(lane_overlay, dirs["images"] / f"{stem}_lanes.png")

        json_path = export_json_record(record, dirs["json"] / f"{stem}_perception.json")

    return ImagePerceptionResult(
        image_result=image,
        detection_result=det_res,
        annotated_bgr=annotated_bgr,
        depth_result=depth_res,
        side_by_side_depth_bgr=side_by_side_bgr,
        road_result=road_res,
        record=record,
        timings_ms=timings,
        input_source=input_source,
        source_metadata=meta_dict,
        img_out_path=img_out_path,
        road_out_path=road_out_path,
        lane_out_path=lane_out_path,
        depth_vis_path=depth_vis_path,
        depth_npy_path=depth_npy_path,
        json_path=json_path,
    )
