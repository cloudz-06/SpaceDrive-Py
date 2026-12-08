"""
app.py — SpaceDrive 2.0 Streamlit Dashboard

Visual Perception & Scene Analysis Platform (Week 1: Real-World Perception +
Real-World nuScenes CAM_FRONT Image Gallery).

Launch with: streamlit run app.py
"""

import importlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Optional, Sequence

import cv2
import numpy as np
import streamlit as st

from config import (
    DEFAULT_DETECTION_CONF,
    DEFAULT_INFERENCE_SIZE,
    DEFAULT_VIDEO_FRAME_STRIDE,
    DEPTH_MODEL_ID,
    MAX_VIDEO_DURATION_SEC,
    MAX_VIDEO_FILE_MB,
    MAX_VIDEO_PROCESS_FRAMES,
    NUSCENES_CAMERA,
    NUSCENES_DATA_ROOT,
    NUSCENES_GALLERY_MAX_IMAGES,
    NUSCENES_OFFICIAL_URL,
    NUSCENES_VERSION,
    ROAD_SCENE_CLASSES,
    ROAD_SEG_MODEL_ID,
    YOLO_MODEL_NAME,
)
from perception.depth_estimation import MonocularDepthEstimator
from perception.image_input import ImageInputError, ImageLoadResult, load_image_from_bytes
from perception.image_pipeline import ImagePerceptionResult, process_image
from perception.nuscenes_gallery import (
    NuScenesGalleryEntry,
    NuScenesGalleryStatus,
    check_nuscenes_availability,
    clear_gallery_cache,
    load_nuscenes_entry_full_image,
    load_nuscenes_gallery,
)
from perception.object_detection import ObjectDetector
from perception.object_tracking import ByteTrackObjectTracker
from perception.road_segmentation import RoadLaneAnalyzer
from perception.video_processing import VideoInputError, inspect_video, process_video
from utils.hardware import get_hardware_snapshot, release_gpu_memory


class PerceptionRegistry:
    """Lazy-loading manager for perception models to fit 6 GB VRAM comfortably."""

    def __init__(self, prefer_gpu: bool = True) -> None:
        self.prefer_gpu = prefer_gpu
        self.detector = ObjectDetector(
            model_name=YOLO_MODEL_NAME,
            prefer_gpu=prefer_gpu,
            imgsz=DEFAULT_INFERENCE_SIZE,
        )
        self.depth_estimator = MonocularDepthEstimator(
            model_id=DEPTH_MODEL_ID,
            prefer_gpu=prefer_gpu,
        )
        self.road_analyzer = RoadLaneAnalyzer(
            model_id=ROAD_SEG_MODEL_ID,
            prefer_gpu=prefer_gpu,
        )
        self.tracker = ByteTrackObjectTracker(
            model_name=YOLO_MODEL_NAME,
            prefer_gpu=prefer_gpu,
            imgsz=DEFAULT_INFERENCE_SIZE,
        )

    def unload_all(self) -> None:
        """Unloads all loaded perception models and clears CUDA cache."""
        self.detector.unload_model()
        self.depth_estimator.unload_model()
        self.road_analyzer.unload_model()
        self.tracker.unload_model()
        release_gpu_memory()


@st.cache_resource
def get_model_registry(
    prefer_gpu: bool = True, _cache_version: str = "2026.12-lane-v2"
) -> PerceptionRegistry:
    """Returns cached PerceptionRegistry instance across Streamlit reruns."""
    import perception.road_segmentation as road_seg_mod
    import utils.visualization as vis_mod

    if not hasattr(vis_mod, "overlay_lanes"):
        importlib.reload(vis_mod)
    if not hasattr(road_seg_mod, "detect_lane_markings_detailed"):
        importlib.reload(road_seg_mod)
    reg = PerceptionRegistry(prefer_gpu=prefer_gpu)
    reg.road_analyzer = road_seg_mod.RoadLaneAnalyzer(
        model_id=ROAD_SEG_MODEL_ID,
        prefer_gpu=prefer_gpu,
    )
    return reg


@st.cache_data(show_spinner=False)
def get_cached_nuscenes_gallery(
    dataroot: str, version: str, max_images: int = NUSCENES_GALLERY_MAX_IMAGES
) -> NuScenesGalleryStatus:
    """Caches nuScenes gallery metadata and thumbnails across Streamlit interactions."""
    return load_nuscenes_gallery(
        dataroot=dataroot,
        version=version,
        camera=NUSCENES_CAMERA,
        max_images=max_images,
        use_cache=True,
    )


def _apply_dark_theme_css() -> None:
    """Injects crisp dark-mode automotive research styling."""
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #0b0f17;
            color: #e2e8f0;
        }
        [data-testid="stSidebar"] {
            background-color: #111827;
            border-right: 1px solid #1e293b;
        }
        .sd-card {
            background: #131b2b;
            border: 1px solid #24324a;
            border-radius: 10px;
            padding: 16px 18px;
            margin-bottom: 12px;
        }
        .sd-gallery-card {
            background: #131b2b;
            border: 1px solid #24324a;
            border-radius: 8px;
            padding: 10px;
            margin-bottom: 8px;
        }
        .sd-gallery-card-selected {
            background: #132238;
            border: 2px solid #38bdf8;
            border-radius: 8px;
            padding: 9px;
            margin-bottom: 8px;
        }
        .sd-title {
            font-size: 1.85rem;
            font-weight: 700;
            color: #f8fafc;
            margin-bottom: 4px;
        }
        .sd-subtitle {
            font-size: 0.98rem;
            color: #94a3b8;
            margin-bottom: 16px;
        }
        .sd-badge {
            display: inline-block;
            padding: 3px 10px;
            border-radius: 999px;
            font-size: 0.78rem;
            font-weight: 600;
            background: #1e293b;
            color: #38bdf8;
            border: 1px solid #334155;
            margin-right: 6px;
            margin-bottom: 4px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _bgr_to_rgb(img_bgr: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def _encode_png_bytes(img_bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", img_bgr)
    if not ok:
        return b""
    return bytes(buf)


def _run_shared_image_pipeline(
    registry: PerceptionRegistry,
    loaded_image: ImageLoadResult,
    conf_threshold: float,
    selected_classes: Sequence[str],
    enable_depth: bool,
    enable_road: bool,
    source_metadata: Dict[str, Any],
    result_state_key: str,
) -> ImagePerceptionResult:
    """
    Single shared execution bridge calling `process_image(...)` for both
    User-Uploaded Images and nuScenes Real-World Gallery Images.
    """
    with st.spinner("Running SpaceDrive 2.0 perception pipeline..."):
        res = process_image(
            image=loaded_image,
            detector=registry.detector,
            depth_estimator=registry.depth_estimator if enable_depth else None,
            road_analyzer=registry.road_analyzer if enable_road else None,
            conf_threshold=conf_threshold,
            allowed_classes=list(selected_classes) if selected_classes else None,
            enable_depth=enable_depth,
            enable_road=enable_road,
            save_outputs=True,
            source_metadata=source_metadata,
        )

    st.session_state["last_timings"] = res.timings_ms
    st.session_state["last_scene_record"] = res.record
    st.session_state[result_state_key] = res
    return res


def _render_image_perception_results(res: ImagePerceptionResult) -> None:
    """
    Unified result visualizer shared by uploaded photographs and nuScenes gallery selections.
    """
    det_res = res.detection_result
    depth_res = res.depth_result
    road_res = res.road_result

    # Clearly identify input origin
    if res.input_source == "nuscenes_dataset":
        dmeta = res.source_metadata or {}
        st.success(
            f"Input Source: **nuScenes Real-World Dataset** | Camera: `{dmeta.get('camera', NUSCENES_CAMERA)}` | "
            f"Scene: `{dmeta.get('scene_name', 'N/A')}` | Sample Token: `{dmeta.get('sample_token', 'N/A')[:12]}...`"
        )
    else:
        st.info(f"Input Source: **User-Uploaded Image** (`{res.image_result.metadata.filename}`)")

    # Key summary metrics
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Detected Objects", det_res.count)
    m2.metric("Device", det_res.device_used.upper())
    total_ms = sum(res.timings_ms.values())
    m3.metric("Total Latency", f"{total_ms:.1f} ms")
    m4.metric(
        "Depth Output",
        "Relative [0,1]" if (depth_res and depth_res.available) else "Unavailable/Skipped",
    )
    m5.metric(
        "Drivable Road",
        f"{road_res.road_coverage_pct:.1f}%" if (road_res and road_res.available) else "Skipped",
    )

    # Expandable nuScenes Dataset Metadata when source is nuScenes
    if res.input_source == "nuscenes_dataset" and res.source_metadata:
        dmeta = res.source_metadata
        with st.expander("nuScenes Dataset Metadata", expanded=True):
            mc1, mc2, mc3 = st.columns(3)
            mc1.write(f"**Dataset:** {dmeta.get('dataset', 'nuScenes')} (`{dmeta.get('dataset_version', NUSCENES_VERSION)}`)")
            mc1.write(f"**Camera:** `{dmeta.get('camera', 'CAM_FRONT')}`")
            mc2.write(f"**Scene:** `{dmeta.get('scene_name', 'N/A')}`")
            mc2.write(f"**Scene Token:** `{dmeta.get('scene_token', 'N/A')}`")
            mc3.write(f"**Sample Token:** `{dmeta.get('sample_token', 'N/A')}`")
            mc3.write(f"**Timestamp:** `{dmeta.get('timestamp', 'N/A')}` ({dmeta.get('timestamp_formatted', '')})")
            if dmeta.get("scene_description"):
                st.caption(f"**Scene Description:** {dmeta['scene_description']}")

    # Side-by-side Original vs Detections
    col_a, col_b = st.columns(2)
    col_a.subheader("Original Real-World Image")
    col_a.image(res.image_result.image_rgb, use_container_width=True)

    col_b.subheader(f"Object Detections ({det_res.count} objects)")
    col_b.image(_bgr_to_rgb(res.annotated_bgr), use_container_width=True)

    # Detection labels & confidence table
    if det_res.detections:
        st.subheader("Detection Labels & Confidence Scores")
        st.dataframe(det_res.detections, use_container_width=True)
    else:
        st.write("No objects detected above the configured confidence threshold.")

    # Depth Map Visualization
    if depth_res is not None:
        st.subheader("Monocular Depth Estimation (Relative Scale — NOT Metric)")
        if depth_res.available and res.side_by_side_depth_bgr is not None:
            st.warning(
                "Research Integrity Notice: Depth Anything V2 predicts relative inverse depth normalized to [0, 1]. "
                "It is NOT calibrated metric distance in meters."
            )
            st.image(
                _bgr_to_rgb(res.side_by_side_depth_bgr),
                caption=f"Original (Left) vs Relative Depth Heatmap (Right) | {depth_res.inference_time_ms:.1f} ms ({depth_res.device_used})",
                use_container_width=True,
            )
        elif depth_res.error:
            st.error(f"Depth estimation unavailable: {depth_res.error}")

    # Road Segmentation & Lane Detection
    if road_res is not None:
        st.subheader("Road Segmentation & Lane Analysis")
        if road_res.available and road_res.overlay_bgr is not None:
            left_det = getattr(road_res, "left_lane_detected", False)
            right_det = getattr(road_res, "right_lane_detected", False)
            left_cnt = getattr(road_res, "left_segment_count", 0)
            right_cnt = getattr(road_res, "right_segment_count", 0)
            lane_ms = getattr(road_res, "lane_inference_time_ms", 0.0)
            lane_vis_bgr = getattr(road_res, "lane_overlay_bgr", None)
            road_only_bgr = getattr(road_res, "road_only_overlay_bgr", None)

            lm1, lm2, lm3, lm4 = st.columns(4)
            lm1.metric(
                "Left Lane (Cyan)",
                f"Detected ({left_cnt} seg)" if left_det else "Not Detected",
            )
            lm2.metric(
                "Right Lane (Yellow)",
                f"Detected ({right_cnt} seg)" if right_det else "Not Detected",
            )
            lm3.metric(
                "Total Segments / Coverage",
                f"{road_res.lane_segment_count} seg | {road_res.lane_coverage_pct:.2f}%",
            )
            lm4.metric(
                "Lane / Total Time",
                f"{lane_ms:.1f} ms / {road_res.inference_time_ms:.1f} ms",
            )

            if not road_res.lane_markings_detected:
                st.warning(
                    "No painted lane markings detected in this scene "
                    f"(Road coverage: {road_res.road_coverage_pct:.2f}%). "
                    "No imaginary lane overlays are drawn."
                )
            else:
                st.info(road_res.note)

            # Side-by-side Original vs Lane Detection Result
            l_orig_col, l_det_col = st.columns(2)
            l_orig_col.image(
                res.image_result.image_rgb,
                caption="Original Real-World Image",
                use_container_width=True,
            )
            l_det_col.image(
                _bgr_to_rgb(lane_vis_bgr if lane_vis_bgr is not None else road_res.overlay_bgr),
                caption=(
                    "Lane Marking Detection Result (Cyan = Left Lane | Yellow = Right Lane)"
                    if road_res.lane_markings_detected
                    else "Lane Marking Detection Result (No Lane Markings Detected)"
                ),
                use_container_width=True,
            )

            # Road Segmentation, Combined Road + Lane Overlay, and Metadata
            r_tab1, r_tab2, r_tab3 = st.tabs(
                ["Combined Road & Lane Overlay", "SegFormer Road Segmentation", "Telemetry JSON"]
            )
            with r_tab1:
                st.image(
                    _bgr_to_rgb(road_res.overlay_bgr),
                    caption=(
                        f"Green = SegFormer Drivable Road ({road_res.road_coverage_pct:.1f}%) | "
                        f"Cyan = Left | Yellow = Right | {road_res.inference_time_ms:.1f} ms"
                    ),
                    use_container_width=True,
                )
            with r_tab2:
                st.image(
                    _bgr_to_rgb(road_only_bgr if road_only_bgr is not None else road_res.overlay_bgr),
                    caption=f"SegFormer-B0 Drivable Road Mask ({road_res.road_coverage_pct:.2f}%)",
                    use_container_width=True,
                )
            with r_tab3:
                st.json(road_res.metadata_dict())
        elif road_res.error:
            st.error(f"Road segmentation unavailable: {road_res.error}")

    # Timing breakdown & Download Controls
    st.subheader("Downloads & Saved Outputs")
    dl_cols = st.columns(5)
    dl_cols[0].download_button(
        "Download Detections (PNG)",
        data=_encode_png_bytes(res.annotated_bgr),
        file_name="detections.png",
        mime="image/png",
        use_container_width=True,
    )
    if depth_res and depth_res.available and depth_res.depth_colormap_bgr is not None:
        dl_cols[1].download_button(
            "Download Depth Map (PNG)",
            data=_encode_png_bytes(depth_res.depth_colormap_bgr),
            file_name="relative_depth.png",
            mime="image/png",
            use_container_width=True,
        )
    lane_dl_bgr = getattr(road_res, "lane_overlay_bgr", None) if road_res else None
    if road_res and road_res.available and lane_dl_bgr is not None:
        dl_cols[2].download_button(
            "Download Lanes (PNG)",
            data=_encode_png_bytes(lane_dl_bgr),
            file_name="lanes.png",
            mime="image/png",
            use_container_width=True,
        )
    if road_res and road_res.available and road_res.overlay_bgr is not None:
        dl_cols[3].download_button(
            "Download Road + Lanes (PNG)",
            data=_encode_png_bytes(road_res.overlay_bgr),
            file_name="road_lanes.png",
            mime="image/png",
            use_container_width=True,
        )
    dl_cols[4].download_button(
        "Download Scene JSON",
        data=json.dumps(res.record, indent=2),
        file_name="scene_perception.json",
        mime="application/json",
        use_container_width=True,
    )
    if res.json_path and res.img_out_path:
        st.caption(f"Saved automatically to `{res.json_path}` and `{res.img_out_path}`.")


def _render_home_page(registry: PerceptionRegistry) -> None:
    st.markdown(
        '<div class="sd-title">SpaceDrive 2.0 — Visual Perception & Scene Analysis</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="sd-subtitle">Real-World Computer Vision Pipeline '
        '(Inspired by SpaceDrive, CVPR 2026)</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<span class="sd-badge">YOLO11n Detection</span>'
        '<span class="sd-badge">Depth Anything V2 (Relative)</span>'
        '<span class="sd-badge">SegFormer-B0 + In-Road Lanes</span>'
        '<span class="sd-badge">ByteTrack Video Tracking</span>'
        '<span class="sd-badge">nuScenes CAM_FRONT Gallery</span>',
        unsafe_allow_html=True,
    )
    st.write("")

    hw = get_hardware_snapshot()
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Compute Device", "GPU (CUDA)" if hw.cuda_available else "CPU Fallback")
    col2.metric("GPU", hw.gpu_name.replace("NVIDIA GeForce ", ""))
    col3.metric("VRAM Free / Total", f"{hw.vram_free_mb:.0f} / {hw.vram_total_mb:.0f} MB")
    col4.metric("System RAM Free", f"{hw.ram_available_gb:.1f} / {hw.ram_total_gb:.1f} GB")

    st.subheader("Three Supported Input Modes")
    ic1, ic2, ic3 = st.columns(3)
    with ic1:
        st.markdown(
            """
            <div class="sd-card">
            <h4>1. Upload an Image</h4>
            <p>Upload any JPG, JPEG, or PNG street photograph to run YOLO11n detection,
            relative depth estimation, road segmentation, and lane analysis.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with ic2:
        st.markdown(
            """
            <div class="sd-card">
            <h4>2. Upload a Video</h4>
            <p>Upload MP4, AVI, MOV, or MKV road clips for memory-safe sequential processing
            with persistent ByteTrack object tracking IDs and MP4/JSON export.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with ic3:
        nus_ok, nus_msg = check_nuscenes_availability(NUSCENES_DATA_ROOT, NUSCENES_VERSION)
        status_badge = "Ready" if nus_ok else "Setup Needed"
        st.markdown(
            f"""
            <div class="sd-card">
            <h4>3. nuScenes Gallery ({status_badge})</h4>
            <p>Browse up to 25 real-world <code>CAM_FRONT</code> driving frames from the official
            nuScenes dataset (<code>{NUSCENES_VERSION}</code>) and analyze via the same pipeline.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    c_left, c_right = st.columns([1.15, 1.0])
    with c_left:
        st.markdown(
            """
            <div class="sd-card">
            <h4>Unified Perception Architecture</h4>
            <p>
            Both user-uploaded photographs and real-world nuScenes <code>CAM_FRONT</code> gallery frames
            pass through a single shared <code>process_image()</code> entry point — ensuring identical
            detections, depth visualization, road/lane overlays, and canonical JSON exports with origin metadata.
            </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c_right:
        st.markdown(
            f"""
            <div class="sd-card">
            <h4>Perception Model Stack</h4>
            <ul>
              <li><b>Detector:</b> <code>{YOLO_MODEL_NAME}</code> (Loaded: {registry.detector.is_loaded})</li>
              <li><b>Depth Estimator:</b> <code>{DEPTH_MODEL_ID}</code> (Relative Depth, Loaded: {registry.depth_estimator.is_loaded})</li>
              <li><b>Road Segmentation:</b> <code>{ROAD_SEG_MODEL_ID}</code> (Loaded: {registry.road_analyzer.is_loaded})</li>
              <li><b>Video Tracker:</b> Ultralytics <code>ByteTrack</code> (Loaded: {registry.tracker.is_loaded})</li>
            </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_image_page(registry: PerceptionRegistry) -> None:
    st.header("1. Upload an Image — Road Photograph Analysis")
    uploaded = st.file_uploader(
        "Upload a road scene photograph (JPG, JPEG, PNG)",
        type=["jpg", "jpeg", "png"],
        key="sd_image_uploader",
    )

    c1, c2, c3, c4 = st.columns([1.2, 1.8, 0.9, 0.9])
    conf = c1.slider("Confidence Threshold", 0.10, 0.95, float(DEFAULT_DETECTION_CONF), 0.05)
    selected_classes = c2.multiselect(
        "Road-Scene Class Filter",
        options=list(ROAD_SCENE_CLASSES),
        default=list(ROAD_SCENE_CLASSES),
    )
    enable_depth = c3.checkbox("Estimate Depth", value=True)
    enable_road = c4.checkbox("Road & Lanes", value=True)

    if uploaded is None:
        st.info("Upload a `.jpg`, `.jpeg`, or `.png` road photograph to run visual perception.")
        return

    try:
        loaded = load_image_from_bytes(uploaded.getvalue(), uploaded.name)
    except ImageInputError as exc:
        st.error(f"Invalid image upload: {exc}")
        return

    st.caption(
        f"Image: `{loaded.metadata.filename}` | Format: `{loaded.metadata.format}` | "
        f"Dimensions: `{loaded.metadata.width} x {loaded.metadata.height}` | "
        f"Size: `{loaded.metadata.file_size_bytes / 1024:.1f} KB`"
    )

    if st.button("Run Image Perception", type="primary", use_container_width=True):
        _run_shared_image_pipeline(
            registry=registry,
            loaded_image=loaded,
            conf_threshold=conf,
            selected_classes=selected_classes,
            enable_depth=enable_depth,
            enable_road=enable_road,
            source_metadata={
                "input_source": "user_upload",
                "filename": loaded.metadata.filename,
                "format": loaded.metadata.format,
            },
            result_state_key="last_image_result",
        )

    res = st.session_state.get("last_image_result")
    if res is not None:
        _render_image_perception_results(res)
    else:
        st.image(loaded.image_rgb, caption="Uploaded Photograph Preview", use_container_width=True)


def _render_nuscenes_gallery_page(registry: PerceptionRegistry) -> None:
    st.header("Real-World Driving Dataset — nuScenes")
    st.caption(
        "Browse representative real-world `CAM_FRONT` frames from the official nuScenes dataset "
        "and run them through the shared SpaceDrive perception pipeline."
    )

    default_root = os.environ.get("SPACEDRIVE_NUSCENES_ROOT", str(NUSCENES_DATA_ROOT))
    default_version = os.environ.get("SPACEDRIVE_NUSCENES_VERSION", NUSCENES_VERSION)

    with st.expander("Dataset Path & Version Configuration", expanded=False):
        cfg_col1, cfg_col2, cfg_col3 = st.columns([2.2, 1.0, 0.8])
        custom_root = cfg_col1.text_input(
            "nuScenes Root Directory",
            value=st.session_state.get("nuscenes_root_override", default_root),
        )
        custom_version = cfg_col2.text_input(
            "Dataset Version",
            value=st.session_state.get("nuscenes_version_override", default_version),
        )
        if cfg_col3.button("Apply / Rescan", use_container_width=True):
            st.session_state["nuscenes_root_override"] = custom_root.strip()
            st.session_state["nuscenes_version_override"] = custom_version.strip()
            clear_gallery_cache()
            get_cached_nuscenes_gallery.clear()
            st.rerun()

    active_root = st.session_state.get("nuscenes_root_override", default_root)
    active_version = st.session_state.get("nuscenes_version_override", default_version)

    gallery_status = get_cached_nuscenes_gallery(
        dataroot=active_root,
        version=active_version,
        max_images=NUSCENES_GALLERY_MAX_IMAGES,
    )

    if not gallery_status.available:
        st.warning(gallery_status.message)
        st.markdown(
            f"""
            <div class="sd-card">
            <h4>How to Set Up the Official nuScenes Mini Dataset</h4>
            <ol>
              <li>Register and accept the dataset terms at <a href="{NUSCENES_OFFICIAL_URL}" target="_blank">{NUSCENES_OFFICIAL_URL}</a>.</li>
              <li>Download <b>nuScenes Mini</b> (<code>v1.0-mini</code>, ~4 GB).</li>
              <li>Extract the archive into:<br/><code>{active_root}</code></li>
              <li>Verify the folder contains <code>{active_version}/scene.json</code>, <code>sample.json</code>,
                  <code>sample_data.json</code>, and <code>samples/CAM_FRONT/*.jpg</code>.</li>
              <li>Click <b>Apply / Rescan</b> above once extracted.</li>
            </ol>
            <p style="color:#94a3b8; font-size:0.86rem;">
            SpaceDrive strictly displays genuine nuScenes <code>CAM_FRONT</code> photographs and does not
            generate synthetic placeholders when the dataset is absent.
            </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    # Dataset available — display metrics and 20-25 card responsive grid
    gm1, gm2, gm3, gm4 = st.columns(4)
    gm1.metric("Dataset", "nuScenes")
    gm2.metric("Version", gallery_status.version)
    gm3.metric("Camera Channel", gallery_status.camera)
    gm4.metric("Gallery Images", f"{gallery_status.entry_count} (across {gallery_status.scene_count} scenes)")

    entries = gallery_status.entries
    if "nuscenes_selected_token" not in st.session_state and entries:
        st.session_state["nuscenes_selected_token"] = entries[0].sample_data_token

    selected_token = st.session_state.get("nuscenes_selected_token")
    selected_entry = next(
        (e for e in entries if e.sample_data_token == selected_token),
        entries[0] if entries else None,
    )

    st.subheader(f"Gallery ({len(entries)} Real-World CAM_FRONT Frames)")
    num_cols = 5
    for row_start in range(0, len(entries), num_cols):
        row_entries = entries[row_start : row_start + num_cols]
        cols = st.columns(num_cols)
        for col, entry in zip(cols, row_entries):
            is_sel = selected_entry is not None and entry.sample_data_token == selected_entry.sample_data_token
            card_cls = "sd-gallery-card-selected" if is_sel else "sd-gallery-card"
            with col:
                st.markdown(f'<div class="{card_cls}">', unsafe_allow_html=True)
                if entry.thumbnail_rgb is not None:
                    st.image(entry.thumbnail_rgb, use_container_width=True)
                st.markdown(f"**#{entry.index} · {entry.scene_name}**")
                st.caption(f"{entry.timestamp_formatted}\n`{entry.sample_token[:10]}...`")
                btn_label = "Selected" if is_sel else "Select Image"
                btn_type = "primary" if is_sel else "secondary"
                if st.button(
                    btn_label,
                    key=f"nus_sel_{entry.sample_data_token}",
                    type=btn_type,
                    use_container_width=True,
                ):
                    st.session_state["nuscenes_selected_token"] = entry.sample_data_token
                    st.rerun()
                st.markdown("</div>", unsafe_allow_html=True)

    if selected_entry is None:
        return

    st.divider()
    st.subheader(f"Selected Frame: #{selected_entry.index} — {selected_entry.scene_name} (CAM_FRONT)")

    try:
        full_loaded = load_nuscenes_entry_full_image(selected_entry)
    except ImageInputError as exc:
        st.error(f"Could not read selected dataset image: {exc}")
        return

    prev_c1, prev_c2 = st.columns([1.35, 1.0])
    with prev_c1:
        st.image(
            full_loaded.image_rgb,
            caption=f"{selected_entry.scene_name} | {selected_entry.camera} | {full_loaded.metadata.width}x{full_loaded.metadata.height}",
            use_container_width=True,
        )
    with prev_c2:
        st.markdown("**Selected Sample Metadata**")
        st.json(selected_entry.to_metadata_dict())
        conf = st.slider(
            "Confidence Threshold",
            0.10,
            0.95,
            float(DEFAULT_DETECTION_CONF),
            0.05,
            key="nus_conf",
        )
        selected_classes = st.multiselect(
            "Road-Scene Class Filter",
            options=list(ROAD_SCENE_CLASSES),
            default=list(ROAD_SCENE_CLASSES),
            key="nus_classes",
        )
        opt_c1, opt_c2 = st.columns(2)
        enable_depth = opt_c1.checkbox("Estimate Depth", value=True, key="nus_depth")
        enable_road = opt_c2.checkbox("Road & Lanes", value=True, key="nus_road")

        if st.button("Analyze Image", type="primary", use_container_width=True, key="nus_analyze_btn"):
            _run_shared_image_pipeline(
                registry=registry,
                loaded_image=full_loaded,
                conf_threshold=conf,
                selected_classes=selected_classes,
                enable_depth=enable_depth,
                enable_road=enable_road,
                source_metadata=selected_entry.to_source_metadata(gallery_status.version),
                result_state_key="last_nuscenes_result",
            )

    nus_res = st.session_state.get("last_nuscenes_result")
    if nus_res is not None:
        st.divider()
        st.subheader("nuScenes Perception Analysis Results")
        _render_image_perception_results(nus_res)


def _render_video_page(registry: PerceptionRegistry) -> None:
    st.header("2. Video Perception & ByteTrack Object Tracking")
    st.caption(
        f"Memory guardrails (16 GB RAM / 6 GB VRAM): sequential frame streaming, batch size 1, "
        f"recommended max duration {MAX_VIDEO_DURATION_SEC:.0f}s, max file {MAX_VIDEO_FILE_MB} MB, "
        f"cap {MAX_VIDEO_PROCESS_FRAMES} processed frames."
    )

    uploaded_vid = st.file_uploader(
        "Upload a short road-scene video (MP4, AVI, MOV, MKV)",
        type=["mp4", "avi", "mov", "mkv"],
        key="sd_video_uploader",
    )

    vc1, vc2, vc3, vc4 = st.columns(4)
    stride = vc1.slider("Frame Stride (process every Nth frame)", 1, 10, int(DEFAULT_VIDEO_FRAME_STRIDE))
    max_frames = vc2.slider("Max Processed Frames", 10, int(MAX_VIDEO_PROCESS_FRAMES), 90, 10)
    conf = vc3.slider("Confidence Threshold", 0.10, 0.95, float(DEFAULT_DETECTION_CONF), 0.05, key="vid_conf")
    run_road_vid = vc4.checkbox("Road Overlay per Frame", value=False)

    selected_classes = st.multiselect(
        "Tracked Classes",
        options=list(ROAD_SCENE_CLASSES),
        default=list(ROAD_SCENE_CLASSES),
        key="vid_classes",
    )

    if uploaded_vid is None:
        st.info("Upload a short `.mp4` or `.avi` road video to extract frames and track vehicles/pedestrians.")
        return

    temp_dir = Path(tempfile.gettempdir()) / "spacedrive_uploads"
    temp_dir.mkdir(parents=True, exist_ok=True)
    temp_vid_path = temp_dir / uploaded_vid.name
    temp_vid_path.write_bytes(uploaded_vid.getvalue())

    try:
        meta = inspect_video(temp_vid_path)
    except VideoInputError as exc:
        st.error(f"Invalid video upload: {exc}")
        return

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Resolution", f"{meta.width}x{meta.height}")
    m2.metric("FPS", f"{meta.fps:.1f}")
    m3.metric("Total Frames", f"{meta.total_frames}")
    m4.metric("Duration / Size", f"{meta.duration_sec:.1f}s / {meta.file_size_mb:.1f} MB")

    if st.button("Process Video with ByteTrack", type="primary", use_container_width=True):
        progress_bar = st.progress(0.0, text="Starting sequential video pipeline...")
        status_slot = st.empty()
        preview_slot = st.empty()

        def on_frame(done: int, est_total: int, rec: Dict[str, Any], annotated_bgr: np.ndarray) -> None:
            frac = min(1.0, done / max(1, est_total))
            progress_bar.progress(
                frac,
                text=f"Processed {done}/{est_total} sampled frames (raw frame #{rec['frame_id']})",
            )
            if done == 1 or done % 5 == 0:
                status_slot.caption(
                    f"Frame #{rec['frame_id']} | Detections: {rec['detection_count']}"
                )
                preview_slot.image(
                    _bgr_to_rgb(annotated_bgr),
                    caption=f"Live Tracked Preview — Frame #{rec['frame_id']}",
                    use_container_width=True,
                )

        res = process_video(
            video_path=temp_vid_path,
            tracker=registry.tracker,
            road_analyzer=registry.road_analyzer if run_road_vid else None,
            frame_stride=stride,
            max_frames=max_frames,
            conf_threshold=conf,
            allowed_classes=selected_classes if selected_classes else None,
            run_depth=False,
            run_road=run_road_vid,
            save_outputs=True,
            progress_callback=on_frame,
        )
        progress_bar.progress(1.0, text="Video processing complete!")
        st.session_state["last_video_result"] = res
        if res.frame_records:
            st.session_state["last_scene_record"] = res.frame_records[-1]
        st.session_state["last_timings"] = {"video_total_ms": round(res.total_time_sec * 1000.0, 1)}

    vid_res = st.session_state.get("last_video_result")
    if vid_res is not None:
        if vid_res.warning:
            st.warning(vid_res.warning)

        vm1, vm2, vm3 = st.columns(3)
        vm1.metric("Frames Processed", vid_res.processed_frames)
        vm2.metric("Unique Track IDs", len(vid_res.unique_tracking_ids))
        vm3.metric("Total Time", f"{vid_res.total_time_sec:.2f} s")

        if vid_res.sample_previews:
            st.subheader("Sample Processed Video Frames")
            cols = st.columns(min(3, len(vid_res.sample_previews)))
            for idx, (fid, frame_bgr) in enumerate(vid_res.sample_previews):
                cols[idx % len(cols)].image(
                    _bgr_to_rgb(frame_bgr),
                    caption=f"Frame #{fid}",
                    use_container_width=True,
                )

        dl_v1, dl_v2 = st.columns(2)
        if vid_res.output_video_path and Path(vid_res.output_video_path).exists():
            dl_v1.download_button(
                "Download Processed Video (MP4)",
                data=Path(vid_res.output_video_path).read_bytes(),
                file_name=Path(vid_res.output_video_path).name,
                mime="video/mp4",
                use_container_width=True,
            )
        if vid_res.output_json_path and Path(vid_res.output_json_path).exists():
            dl_v2.download_button(
                "Download Video Tracking JSON",
                data=Path(vid_res.output_json_path).read_text(encoding="utf-8"),
                file_name=Path(vid_res.output_json_path).name,
                mime="application/json",
                use_container_width=True,
            )


def _render_scene_analysis_page() -> None:
    st.header("Structured Scene Analysis")
    vid_res = st.session_state.get("last_video_result")
    record = st.session_state.get("last_scene_record")

    if vid_res is not None and vid_res.frame_records:
        source_choice = st.radio(
            "Inspect Source",
            ["Latest Processed Record", "Select Video Frame"],
            horizontal=True,
        )
        if source_choice == "Select Video Frame":
            frame_ids = [r["frame_id"] for r in vid_res.frame_records]
            chosen_fid = st.selectbox("Frame ID", frame_ids)
            record = next(r for r in vid_res.frame_records if r["frame_id"] == chosen_fid)

    if record is None:
        st.info("Analyze an uploaded image, nuScenes gallery frame, or video first to inspect JSON metadata.")
        return

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Input Source", record.get("input_source", "user_upload"))
    s2.metric("Detected Objects", record.get("detection_count", 0))
    depth_meta = record.get("depth", {})
    s3.metric("Depth Type", str(depth_meta.get("type", "unavailable")).upper())
    road_meta = record.get("road_analysis", {})
    s4.metric(
        "Road Segmented",
        f"{road_meta.get('road_coverage_pct', 0.0):.1f}%" if road_meta.get("available") else "N/A",
    )

    if record.get("dataset_metadata"):
        with st.expander("Dataset Metadata", expanded=True):
            st.json(record["dataset_metadata"])

    st.subheader("Detected Objects Table")
    dets = record.get("detections", [])
    if dets:
        st.dataframe(dets, use_container_width=True)
    else:
        st.write("No objects detected in this frame under current threshold/filter settings.")

    st.subheader("Depth & Road Metadata")
    c_meta1, c_meta2 = st.columns(2)
    c_meta1.markdown("**Depth Status (Strictly Relative Unless Calibrated)**")
    c_meta1.json(depth_meta)
    c_meta2.markdown("**Road & Lane Analysis Status**")
    c_meta2.json(road_meta)

    st.subheader("Canonical JSON Record")
    st.json(record)


def _render_system_info_page(registry: PerceptionRegistry) -> None:
    st.header("System Hardware & Model Status")
    hw = get_hardware_snapshot()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("GPU Model", hw.gpu_name)
    c2.metric("VRAM Used / Total", f"{hw.vram_used_mb:.0f} / {hw.vram_total_mb:.0f} MB")
    c3.metric("CPU Logical Cores", hw.cpu_count)
    c4.metric("RAM Used / Total", f"{hw.ram_used_pct:.1f}% of {hw.ram_total_gb:.1f} GB")

    st.subheader("Runtime Environment")
    st.json(hw.to_dict())

    st.subheader("Model Residency Status")
    model_rows = [
        {
            "Module": "Object Detection",
            "Model": registry.detector.model_name,
            "Loaded": registry.detector.is_loaded,
            "Device": registry.detector.device,
        },
        {
            "Module": "Monocular Depth",
            "Model": registry.depth_estimator.model_id,
            "Loaded": registry.depth_estimator.is_loaded,
            "Device": registry.depth_estimator.device,
        },
        {
            "Module": "Road Segmentation",
            "Model": registry.road_analyzer.model_id,
            "Loaded": registry.road_analyzer.is_loaded,
            "Device": registry.road_analyzer.device,
        },
        {
            "Module": "ByteTrack Tracker",
            "Model": f"{registry.tracker.model_name} + bytetrack.yaml",
            "Loaded": registry.tracker.is_loaded,
            "Device": registry.tracker.device,
        },
    ]
    st.table(model_rows)

    timings = st.session_state.get("last_timings")
    if timings:
        st.subheader("Last Measured Processing Times (ms)")
        st.json(timings)

    if st.button("Release GPU Memory & Unload All Models", use_container_width=True):
        registry.unload_all()
        st.success("All loaded models released and CUDA memory cache cleared.")
        st.rerun()


def main() -> None:
    """Main Streamlit entrypoint."""
    st.set_page_config(
        page_title="SpaceDrive 2.0 — Visual Perception & Scene Analysis",
        page_icon="🚗",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _apply_dark_theme_css()

    with st.sidebar:
        st.title("SpaceDrive 2.0")
        st.caption("Visual Perception & Scene Analysis")
        page = st.radio(
            "Navigation",
            [
                "Home / Overview",
                "Image Analysis (Upload)",
                "Video Analysis (Upload)",
                "nuScenes Real-World Gallery",
                "Scene Analysis",
                "System Information",
            ],
        )
        st.divider()
        prefer_gpu = st.checkbox("Prefer CUDA GPU Inference", value=True)
        registry = get_model_registry(prefer_gpu=prefer_gpu)

    if page == "Home / Overview":
        _render_home_page(registry)
    elif page == "Image Analysis (Upload)":
        _render_image_page(registry)
    elif page == "Video Analysis (Upload)":
        _render_video_page(registry)
    elif page == "nuScenes Real-World Gallery":
        _render_nuscenes_gallery_page(registry)
    elif page == "Scene Analysis":
        _render_scene_analysis_page()
    elif page == "System Information":
        _render_system_info_page(registry)


if __name__ == "__main__":
    main()
