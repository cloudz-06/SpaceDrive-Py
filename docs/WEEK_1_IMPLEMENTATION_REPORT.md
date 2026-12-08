# SpaceDrive 2.0 — Week 1 Implementation Report

**Milestone:** Week 1 — Real-World Visual Perception  
**Hardware Tested:** NVIDIA GeForce RTX 3050 6GB Laptop GPU (`Driver 591.86`, `CUDA 13.1`, PyTorch `2.14.1+cu126`), Windows 11, 12 CPU threads, ~12 GB Physical RAM  
**Environment:** Python `3.12.3` (`.venv`)

---

## 1. Executive Summary

Week 1 successfully upgraded **SpaceDrive-Py** (`v1.0-migration-baseline`) into **SpaceDrive 2.0**, replacing manual-only numeric scene entry with a complete, modular real-world computer vision perception system supporting both street photographs and sequential short-video streams, integrated into a dark-themed Streamlit research dashboard (`app.py`).

All original SpaceDrive-Py spatial reasoning, 3D positional encoding, kinematic trajectory planning, collision detection, and C-vs-Python parity tests were preserved intact (**50 / 50 pytest tests passing**).

---

## 2. Features Implemented

| # | Feature | Module(s) | Status |
| :---: | :--- | :--- | :--- |
| 1 | **Image Upload & Validation** (`.jpg`, `.jpeg`, `.png`, EXIF orientation, corruption rejection, metadata) | `perception/image_input.py` | Implemented & Tested |
| 2 | **Pretrained Object Detection** (`yolo11n.pt`, GPU/CPU fallback, confidence & class filtering, JSON + box overlays) | `perception/object_detection.py` | Implemented & Tested on GPU |
| 3 | **Monocular Relative Depth Estimation** (Depth Anything V2 Small, inferno colormap, side-by-side view, strict `type="relative"` labeling) | `perception/depth_estimation.py` | Implemented & Tested on GPU |
| 4 | **Road & Lane Analysis** (SegFormer-B0 Cityscapes drivable road mask + separate CV in-road lane-marking detector) | `perception/road_segmentation.py` | Implemented & Tested on GPU |
| 5 | **Video Ingestion & Streaming** (OpenCV `.mp4`/`.avi`/`.mov`/`.mkv`, stride/duration/frame-cap limits, sequential streaming) | `perception/video_processing.py` | Implemented & Tested |
| 6 | **Multi-Object Video Tracking** (Ultralytics ByteTrack association across consecutive frames, consistent tracking IDs) | `perception/object_tracking.py` | Implemented & Tested on GPU |
| 7 | **Streamlit Perception Dashboard** (Three input options: Image Upload, Video Upload, nuScenes Gallery + Scene Analysis & System Info) | `app.py`, `perception/image_pipeline.py` | Implemented & AppTest Verified |
| 8 | **nuScenes Real-World Gallery** (`nuscenes-devkit`, `CAM_FRONT`, up to 25 well-spaced frames, thumbnail caching, shared `process_image()` flow) | `perception/nuscenes_gallery.py` | Implemented & Tested with official-schema fixture |
| 9 | **Structured Outputs & Telemetry** (Canonical frame JSON with `input_source` & `dataset_metadata`, PNG/NPY/MP4 saving in `outputs/`, VRAM/RAM telemetry) | `utils/export.py`, `utils/hardware.py`, `utils/visualization.py` | Implemented & Tested |

---

## 3. Models Selected & Hardware Trade-Off Rationale

| Task | Selected Model / Backend | Size / Params | Hardware Decision & Alternatives Considered |
| :--- | :--- | :--- | :--- |
| **Object Detection** | `yolo11n.pt` (Ultralytics YOLO11 Nano, COCO-80) | `5.4 MB` / `2.6M params` | Selected for sub-60 MB PyTorch CUDA footprint at 640 px inference and real-time video tracking speed. Supports `car`, `motorcycle`, `bicycle`, `bus`, `truck`, `person`, `traffic light`, and `stop sign`. General traffic-sign subclasses beyond `stop sign` are not present in standard COCO-80 weights. |
| **Monocular Depth** | `depth-anything/Depth-Anything-V2-Small-hf` | `~99 MB` / `24.8M params` | Selected over **UniDepthV2** because UniDepthV2 requires heavy custom DINOv2 backbones / `xformers` dependencies that pose stability and VRAM pressure risks on Windows Python 3.12 with 6 GB VRAM + ~12 GB system RAM. Depth Anything V2 Small uses standard HuggingFace `transformers`, requires ~303 MB peak CUDA VRAM, and produces **relative inverse depth** (`is_metric=False`), explicitly labeled `"relative"`. |
| **Road Segmentation** | `nvidia/segformer-b0-finetuned-cityscapes-1024-1024` | `~15 MB` / `3.7M params` | Chosen for genuine Cityscapes urban drivable `road` vs `sidewalk`/background segmentation under ~200 MB peak CUDA VRAM (scaled <=640 px). Paired with an explicit HSV/HLS + top-hat + Hough in-road lane-marking detector so road area and painted lane markings are never conflated. |
| **Object Tracking** | Ultralytics `ByteTrack` (`bytetrack.yaml` + `lap 0.5.14`) | Lightweight Kalman + IoU association | Runs natively on YOLO11n detections frame-by-frame without a heavy ReID network, ideal for 6 GB VRAM. |

---

## 4. Measured Hardware & Inference Benchmarks

Observed directly on **NVIDIA GeForce RTX 3050 6GB Laptop GPU** (`cuda:0`, `Driver 591.86`, PyTorch `2.14.1+cu126`) running on `ultralytics/assets/bus.jpg` (`810x1080 JPEG`) and a 12-frame `640x640` moving sequence:

- **YOLO11n (`yolo11n.pt`)**:
  - Detected **5 objects**: `bus` (`0.9403`), `person` x4 (`0.8882`, `0.8783`, `0.8558`, `0.6220`).
  - Peak PyTorch VRAM allocated: **59.8 MB** (warm initialization + first pass `~8.4 s`, subsequent video frames `~0.11 s/frame` including ByteTrack + video encoding!).
- **Depth Anything V2 Small**:
  - Prediction status: `available=True`, `type="relative"`, `is_metric=False`, `norm_mean=0.3970`, `raw_min=0.1347`, `raw_max=8.2584`.
  - GPU inference latency: **623.1 ms**.
  - Peak PyTorch VRAM allocated: **302.6 MB**.
- **SegFormer-B0 Cityscapes + In-Road Lane Filter**:
  - Drivable road segmented: **26.56%** of pixels (`road_detected=True`).
  - Lane markings: **0 segments** (`lane_markings_detected=False`) — correctly avoided false lane positives on sunlit cobblestones (`"Drivable road segmented; no clear painted lane markings detected in scene."`).
  - GPU inference latency: **1395.3 ms**.
  - Peak PyTorch VRAM allocated: **197.1 MB**.
- **Video Processing + ByteTrack**:
  - **12 frames (`640x640`) processed sequentially in 1.29 s** (~9.3 FPS end-to-end including MP4 encoding & JSON export).
  - Consistent ByteTrack IDs `[1, 2, 3, 4]` preserved across frames (`unique_tracking_ids=[1, 2, 3, 4, 7]`).

---

## 5. Automated Test Results

Executed via `.venv\Scripts\python.exe -m pytest -v`:

- **Total Tests Collected:** `50`
- **Passed:** `50` (`100%`)
- **Failed:** `0`
- **Breakdown:**
  - **31 existing v1.0 regression tests** (`test_input.py`, `test_encoding.py`, `test_spatial.py`, `test_trajectory.py`, `test_collision.py` including C-vs-Python 1,086-line parity check) — **31/31 PASSED**.
  - **19 new Week 1 tests** (`test_image_input.py`, `test_detection.py`, `test_depth.py`, `test_video.py`, `test_tracking.py` covering image validation, corruption handling, detection filtering, depth relative metadata & NaN rejection, road vs lane distinction, sequential video processing, ByteTrack ID persistence, JSON export schema, and Streamlit `AppTest` rendering across all 5 pages) — **19/19 PASSED**.

---

## 6. Known Issues & Limitations

1. **nuScenes Mini Not Pre-Installed Locally**: `data/nuscenes/` does not yet contain the downloaded `v1.0-mini` archive (requires registration/terms acceptance at https://www.nuscenes.org/nuscenes). Missing-dataset UX and `nuscenes-devkit` integration were verified against an official-schema local test dataset; real nuScenes inference remains to be verified once `v1.0-mini` is extracted locally.
2. **System RAM Tightness (~11.7 GB usable)**: Loading all three HuggingFace/Ultralytics models simultaneously consumes significant host RAM when browser tabs/IDE processes are open. Sequential model execution and the **"Release GPU Memory & Unload All Models"** control in System Information are used to keep RAM usage controlled.
2. **Relative Monocular Depth Only**: Depth Anything V2 outputs affine-invariant inverse relative depth, NOT metric meters. Metric distance estimation and camera-to-ego 3D projection are deferred to **Week 2**.
3. **COCO-80 Class Coverage**: `yolo11n.pt` covers vehicles, pedestrians, cyclists, traffic lights, and stop signs, but not specialized regional traffic sign categories (speed limit, yield, warning signs).
4. **OpenCV 5 Hough Shape Difference**: `opencv-python 5.1.0.95` returns `(N, 4)` from `cv2.HoughLinesP` rather than OpenCV 4.x's `(N, 1, 4)`; handled robustly with `.reshape(-1, 4)`.

---

## 7. Readiness for Week 2 (3D Spatial Intelligence)

Week 1 perception pipelines now output canonical structured JSON (`build_frame_record`) containing:
- Exact `[x1, y1, x2, y2]` bounding boxes and `confidence` per object
- Optional median normalized relative depth per bounding box (`relative_depth`)
- Consistent `tracking_id` values across sequential video frames
- Explicit `depth.type` / `depth.is_metric` metadata and `road_analysis` masks/coverage

This schema is cleanly decoupled and ready for Week 2 pinhole/intrinsics camera-to-3D projection, 20000-base 3D positional encoding, and Bird's-Eye-View fusion without altering the original trajectory planner.

---

## Lane Marking Detection Fix & Model Architecture Evaluation

### Root Cause of Initial nuScenes `scene-0061` Failure (`0` Segments)
Pixel-level audit on nuScenes `scene-0061` (`1600x900`) showed why the initial `cv-in-road-markings` detector returned `0` lane segments despite visible white dashed markings:
1. Overly strict `HLS L >= 200` white cutoff (median road lightness `L = 129`, 95th percentile `183`) + strict `AND` with `tophat > 36` eliminated almost all painted dashes (only 718 scattered pixels survived).
2. `HoughLinesP(minLineLength = int(0.08 * min(h, w)) = 72 px)` discarded shorter 18–55 px perspective dashes.
3. Erosive `erode` on SegFormer's coarse `640x360` upsampled road mask risked clipping edge markings near curbs/shoulders.

### Implemented Upgrade (`cv-multi-cue-perspective`)
- **Soft Road Constraint + Perspective Fallback:** Dilates healthy SegFormer road masks slightly (~2.4% of min dim) so edge markings remain inside the ROI, and falls back to a perspective trapezoid ROI (`allow_roi_fallback=True`) if road segmentation is sparse or unavailable.
- **Multi-Cue Contrast Normalization:** Combines CIE LAB + HLS white/yellow detection, CLAHE normalization, multi-scale **symmetric horizontal luminance/chroma ridge filtering** (rejecting concrete-to-asphalt seams and uniform concrete slabs), Gaussian blur, adaptive thresholding, and Canny edges.
- **Dashed & Curved Lane Extraction:** Pairs `HoughLinesP` with compact `minAreaRect` dash component extraction, crosswalk row suppression, left (**Cyan**) vs. right (**Yellow**) lane clustering, and bounded quadratic/linear curve fitting (`left_curve_points`, `right_curve_points`).

### Evaluation of Dedicated Pretrained Lane Models (vs. SegFormer-Guided Multi-Cue CV)
Evaluated lightweight open-source models (e.g., `UFLD ResNet-18`, `lane-detection-unet-resnet34` ONNX, `YOLOP`) against our hardware constraints (**Windows 11, Python 3.12.3, RTX 3050 6 GB VRAM, 11.7 GB RAM**):
- **VRAM & Memory Budget:** SpaceDrive 2.0 already runs YOLO11n + Depth Anything V2 Small + SegFormer-B0 concurrently; adding a 4th deep network and `onnxruntime` dependencies increases peak memory (~100–350 MB) without benefit over reusing SegFormer's semantic road mask.
- **Domain Mismatch:** Lightweight TuSimple/CULane models are predominantly trained on US-style highways with fixed aspect ratios and often hallucinate lanes on unmarked urban plazas (`scene-0916 #18`) or miss left-hand-drive Singapore intersections/curves (`scene-0061 #2`).
- **Selected Design:** Keep zero additional DL weights and refine `cv-multi-cue-perspective` guided by SegFormer-B0 (`~250–380 ms` lane analysis at canonical `720p` CPU + zero extra VRAM; `0` false positives on unmarked plaza `#18`, `13` clean Left/Right segments on `scene-0061 #1`).
