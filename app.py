"""
app.py — SpaceDrive 2.0 Streamlit Dashboard

Visual Perception & Scene Analysis Platform (Week 1: Real-World Perception).
Launch with: streamlit run app.py
"""

from pathlib import Path
import tempfile
from typing import Any, Dict, List, Optional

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
    ROAD_SCENE_CLASSES,
    ROAD_SEG_MODEL_ID,
    YOLO_MODEL_NAME,
)
from perception.depth_estimation import MonocularDepthEstimator
from perception.image_input import ImageInputError, load_image_from_bytes
from perception.object_detection import ObjectDetector
from perception.object_tracking import ByteTrackObjectTracker
from perception.road_segmentation import RoadLaneAnalyzer
from perception.video_processing import VideoInputError, inspect_video, process_video
from utils.export import (
    build_frame_record,
    ensure_output_directories,
    export_json_record,
    save_depth_outputs,
    save_processed_image,
)
from utils.hardware import get_hardware_snapshot, release_gpu_memory
from utils.visualization import create_side_by_side, draw_detections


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
def get_model_registry(prefer_gpu: bool = True) -> PerceptionRegistry:
    """Returns cached PerceptionRegistry instance across Streamlit reruns."""
    return PerceptionRegistry(prefer_gpu=prefer_gpu)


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


def _render_home_page(registry: PerceptionRegistry) -> None:
    st.markdown(
        '<div class="sd-title">SpaceDrive 2.0 — Visual Perception & Scene Analysis</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="sd-subtitle">Week 1 Real-World Computer Vision Pipeline '
        '(Inspired by SpaceDrive, CVPR 2026)</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<span class="sd-badge">YOLO11n Detection</span>'
        '<span class="sd-badge">Depth Anything V2 (Relative)</span>'
        '<span class="sd-badge">SegFormer-B0 + In-Road Lanes</span>'
        '<span class="sd-badge">ByteTrack Video Tracking</span>',
        unsafe_allow_html=True,
    )
    st.write("")

    hw = get_hardware_snapshot()
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Compute Device", "GPU (CUDA)" if hw.cuda_available else "CPU Fallback")
    col2.metric("GPU", hw.gpu_name.replace("NVIDIA GeForce ", ""))
    col3.metric("VRAM Free / Total", f"{hw.vram_free_mb:.0f} / {hw.vram_total_mb:.0f} MB")
    col4.metric("System RAM Free", f"{hw.ram_available_gb:.1f} / {hw.ram_total_gb:.1f} GB")

    c_left, c_right = st.columns([1.15, 1.0])
    with c_left:
        st.markdown(
            """
            <div class="sd-card">
            <h4>Project Overview</h4>
            <p>
            SpaceDrive 2.0 upgrades the SpaceDrive-Py spatial planning prototype from manual CLI coordinates
            to real-world visual perception. Upload road photographs or short driving videos to run
            pretrained object detection, monocular relative depth estimation, drivable road and lane analysis,
            and persistent multi-object tracking — exporting structured JSON ready for Week 2 3D projection.
            </p>
            <ul>
              <li><b>Image Analysis:</b> JPG/JPEG/PNG detection, relative depth heatmaps, road + lane overlay.</li>
              <li><b>Video Analysis:</b> Memory-safe sequential OpenCV frame streaming with ByteTrack IDs.</li>
              <li><b>Scene Analysis:</b> Bounding boxes, class breakdowns, relative depth stats, JSON export.</li>
              <li><b>Preserved Core:</b> Original SpaceDrive-Py 3D PE & trajectory modules remain intact.</li>
            </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c_right:
        st.markdown(
            f"""
            <div class="sd-card">
            <h4>Perception Model Stack & Hardware Compatibility</h4>
            <ul>
              <li><b>Detector:</b> <code>{YOLO_MODEL_NAME}</code> (Loaded: {registry.detector.is_loaded})</li>
              <li><b>Depth Estimator:</b> <code>{DEPTH_MODEL_ID}</code> (Relative Depth, Loaded: {registry.depth_estimator.is_loaded})</li>
              <li><b>Road Segmentation:</b> <code>{ROAD_SEG_MODEL_ID}</code> (Loaded: {registry.road_analyzer.is_loaded})</li>
              <li><b>Video Tracker:</b> Ultralytics <code>ByteTrack</code> (Loaded: {registry.tracker.is_loaded})</li>
            </ul>
            <p style="color:#94a3b8; font-size:0.86rem;">
            Research note: Depth Anything V2 outputs affine-invariant <b>relative depth</b> (not metric distance in meters).
            Road segmentation (Cityscapes) and in-road lane-marking detection are evaluated separately.
            </p>
            </div>
            """,
            unsafe_allow_html=True,
        )


def _render_image_page(registry: PerceptionRegistry) -> None:
    st.header("Image Perception Pipeline")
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

    run_btn = st.button("Run Image Perception", type="primary", use_container_width=True)
    if run_btn:
        dirs = ensure_output_directories()
        stem = Path(loaded.metadata.filename).stem
        timings: Dict[str, float] = {}

        with st.spinner("Running object detection..."):
            det_res = registry.detector.detect(
                loaded.image_bgr,
                conf_threshold=conf,
                allowed_classes=selected_classes if selected_classes else None,
            )
        timings["detection_ms"] = det_res.inference_time_ms
        annotated_bgr = draw_detections(loaded.image_bgr, det_res.detections, show_tracking_id=False)
        img_out_path = save_processed_image(annotated_bgr, dirs["images"] / f"{stem}_detections.png")

        depth_res = None
        side_by_side_bgr = None
        depth_paths = {}
        if enable_depth:
            with st.spinner("Estimating relative monocular depth..."):
                depth_res = registry.depth_estimator.estimate_depth(loaded.image_bgr)
            timings["depth_ms"] = depth_res.inference_time_ms
            if depth_res.available and depth_res.depth_normalized is not None:
                for det in det_res.detections:
                    det["relative_depth"] = registry.depth_estimator.extract_bbox_relative_depth(
                        depth_res.depth_normalized, det["bbox"]
                    )
                if depth_res.depth_colormap_bgr is not None:
                    side_by_side_bgr = create_side_by_side(loaded.image_bgr, depth_res.depth_colormap_bgr)
                    depth_paths = save_depth_outputs(
                        depth_res.depth_colormap_bgr,
                        depth_res.depth_normalized,
                        dirs["depth"],
                        stem,
                    )

        road_res = None
        road_out_path = None
        if enable_road:
            with st.spinner("Segmenting drivable road & analyzing lane markings..."):
                road_res = registry.road_analyzer.analyze(loaded.image_bgr)
            timings["road_ms"] = road_res.inference_time_ms
            if road_res.available and road_res.overlay_bgr is not None:
                road_out_path = save_processed_image(road_res.overlay_bgr, dirs["images"] / f"{stem}_road_lanes.png")

        record = build_frame_record(
            frame_id=0,
            image_width=loaded.metadata.width,
            image_height=loaded.metadata.height,
            detections=det_res.detections,
            depth_info=depth_res.metadata_dict() if depth_res else {"available": False, "type": "skipped"},
            road_info=road_res.metadata_dict() if road_res else {"available": False},
            source_name=loaded.metadata.filename,
        )
        # Preserve per-box relative depth if extracted
        for rec_det, src_det in zip(record["detections"], det_res.detections):
            if "relative_depth" in src_det:
                rec_det["relative_depth"] = src_det["relative_depth"]

        json_path = export_json_record(record, dirs["json"] / f"{stem}_perception.json")

        st.session_state["last_timings"] = timings
        st.session_state["last_scene_record"] = record
        st.session_state["last_image_bundle"] = {
            "orig_rgb": loaded.image_rgb,
            "annotated_bgr": annotated_bgr,
            "det_res": det_res,
            "depth_res": depth_res,
            "side_by_side_bgr": side_by_side_bgr,
            "road_res": road_res,
            "record": record,
            "img_out_path": str(img_out_path),
            "road_out_path": str(road_out_path) if road_out_path else None,
            "depth_vis_path": str(depth_paths.get("visualization", "")) if depth_paths else None,
            "json_path": str(json_path),
        }

    bundle = st.session_state.get("last_image_bundle")
    if bundle is not None:
        det_res = bundle["det_res"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Detected Objects", det_res.count)
        m2.metric("Detection Latency", f"{det_res.inference_time_ms:.1f} ms")
        depth_res = bundle["depth_res"]
        road_res = bundle["road_res"]
        m3.metric(
            "Depth Output",
            "Relative [0,1]" if (depth_res and depth_res.available) else "Unavailable/Skipped",
        )
        m4.metric(
            "Drivable Road",
            f"{road_res.road_coverage_pct:.1f}%" if (road_res and road_res.available) else "Skipped",
        )

        col_a, col_b = st.columns(2)
        col_a.subheader("Original Image")
        col_a.image(bundle["orig_rgb"], use_container_width=True)

        col_b.subheader(f"Detections ({det_res.count} objects)")
        col_b.image(_bgr_to_rgb(bundle["annotated_bgr"]), use_container_width=True)

        if depth_res is not None:
            st.subheader("Monocular Depth Estimation (Relative Scale — NOT Metric)")
            if depth_res.available and bundle["side_by_side_bgr"] is not None:
                st.warning(
                    "Research Integrity Notice: Depth Anything V2 predicts relative inverse depth normalized to [0, 1]. "
                    "It is NOT calibrated metric distance in meters."
                )
                st.image(
                    _bgr_to_rgb(bundle["side_by_side_bgr"]),
                    caption=f"Original (Left) vs Relative Depth Heatmap (Right) | {depth_res.inference_time_ms:.1f} ms",
                    use_container_width=True,
                )
            elif depth_res.error:
                st.error(f"Depth estimation unavailable: {depth_res.error}")

        if road_res is not None:
            st.subheader("Road Segmentation & Lane Analysis")
            if road_res.available and road_res.overlay_bgr is not None:
                st.info(road_res.note)
                r_col1, r_col2 = st.columns([1.4, 1.0])
                r_col1.image(
                    _bgr_to_rgb(road_res.overlay_bgr),
                    caption="Green = SegFormer Drivable Road | Cyan/Yellow = In-Road Detected Lane Markings",
                    use_container_width=True,
                )
                r_col2.json(road_res.metadata_dict())
            elif road_res.error:
                st.error(f"Road segmentation unavailable: {road_res.error}")

        st.subheader("Downloads & Saved Outputs")
        dl1, dl2, dl3, dl4 = st.columns(4)
        dl1.download_button(
            "Download Detections (PNG)",
            data=_encode_png_bytes(bundle["annotated_bgr"]),
            file_name="detections.png",
            mime="image/png",
            use_container_width=True,
        )
        if depth_res and depth_res.available and depth_res.depth_colormap_bgr is not None:
            dl2.download_button(
                "Download Depth Map (PNG)",
                data=_encode_png_bytes(depth_res.depth_colormap_bgr),
                file_name="relative_depth.png",
                mime="image/png",
                use_container_width=True,
            )
        if road_res and road_res.available and road_res.overlay_bgr is not None:
            dl3.download_button(
                "Download Road Overlay (PNG)",
                data=_encode_png_bytes(road_res.overlay_bgr),
                file_name="road_lanes.png",
                mime="image/png",
                use_container_width=True,
            )
        import json as _json

        dl4.download_button(
            "Download Scene JSON",
            data=_json.dumps(bundle["record"], indent=2),
            file_name="scene_perception.json",
            mime="application/json",
            use_container_width=True,
        )
        st.caption(f"Saved automatically to `{bundle['json_path']}` and `{bundle['img_out_path']}`.")
    else:
        st.image(loaded.image_rgb, caption="Uploaded Photograph Preview", use_container_width=True)


def _render_video_page(registry: PerceptionRegistry) -> None:
    st.header("Video Perception & ByteTrack Object Tracking")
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

    suffix = Path(uploaded_vid.name).suffix or ".mp4"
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
        st.info("Process an image or video first to inspect structured detections, depth, tracking, and JSON.")
        return

    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Frame ID", record.get("frame_id", 0))
    s2.metric("Detected Objects", record.get("detection_count", 0))
    depth_meta = record.get("depth", {})
    s3.metric("Depth Type", str(depth_meta.get("type", "unavailable")).upper())
    road_meta = record.get("road_analysis", {})
    s4.metric(
        "Road Segmented",
        f"{road_meta.get('road_coverage_pct', 0.0):.1f}%" if road_meta.get("available") else "N/A",
    )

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
        st.caption("Week 1: Real-World Visual Perception")
        page = st.radio(
            "Navigation",
            [
                "Home / Overview",
                "Image Analysis",
                "Video Analysis",
                "Scene Analysis",
                "System Information",
            ],
        )
        st.divider()
        prefer_gpu = st.checkbox("Prefer CUDA GPU Inference", value=True)
        registry = get_model_registry(prefer_gpu=prefer_gpu)

    if page == "Home / Overview":
        _render_home_page(registry)
    elif page == "Image Analysis":
        _render_image_page(registry)
    elif page == "Video Analysis":
        _render_video_page(registry)
    elif page == "Scene Analysis":
        _render_scene_analysis_page()
    elif page == "System Information":
        _render_system_info_page(registry)


if __name__ == "__main__":
    main()
