<div align="center">

# SpaceDrive 2.0

### Real-World Visual Perception, 3D Spatial Awareness & Autonomous Trajectory Planning in Python

[![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch CUDA](https://img.shields.io/badge/PyTorch-CUDA%2012.6-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](app.py)
[![pytest](https://img.shields.io/badge/Tests-55%20Passed%20(pytest)-2EA44F?logo=pytest&logoColor=white)](#-testing--verification)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Paper](https://img.shields.io/badge/Inspired%20by-SpaceDrive%20(CVPR%202026)-8A2BE2)](#-research-background--scope)

**Week 1 Visual Perception + Core SpaceDrive-Py Spatial Awareness & Trajectory Planning.**  
*Upload real road photographs or short driving videos to detect vehicles and pedestrians (`YOLO11n`), estimate relative monocular depth (`Depth Anything V2 Small`), segment drivable roads & lane markings (`SegFormer-B0`), track objects across frames (`ByteTrack`), inspect outputs in an interactive Streamlit dashboard, and export structured JSON.*

[Live Demo](#-live-demo) • [Features](#-week-1-perception-features) • [Hardware & Setup](#-environment-setup--installation) • [Launch Dashboard](#-launching-the-streamlit-dashboard) • [Image & Video Usage](#-how-to-use-image--video-pipelines) • [Architecture](#-system-architecture) • [Week 1 Report](docs/WEEK_1_IMPLEMENTATION_REPORT.md)

</div>

---

## ▶ Live Demo

Walkthrough of **SpaceDrive 2.0** running live on an **RTX 3050 Laptop GPU** (`nuScenes Real-World Gallery`, `YOLO11n` object detection, `Depth Anything V2` relative depth estimation, and `SegFormer-B0` + multi-cue Left/Right lane detection on `scene-0061` and urban street scenes):

<div align="center">

[![SpaceDrive 2.0 Live Demo Walkthrough](assets/spacedrive_demo_preview.webp)](assets/spacedrive_demo.mp4)

**[▶ Watch / Download Full HD Demo Video (`assets/spacedrive_demo.mp4` · 1280×680 · 2 min)](assets/spacedrive_demo.mp4)**

</div>

---

## 1. Project Introduction

**SpaceDrive 2.0** evolves the original deterministic SpaceDrive spatial reasoning and kinematic trajectory planning prototype (originally written in C and migrated to Python in v1.0) into a working **real-world computer vision perception system** inspired by:

> **Li et al.**, *"SpaceDrive: Infusing Spatial Awareness into VLM-based Autonomous Driving"*, **CVPR 2026**.

**Week 1 Scope:** Replace manual coordinate entry with real-world visual perception on street photographs and short driving videos, while keeping all existing v1.0 spatial encoding, spatial reasoning, trajectory planning, and regression tests completely intact.

*(Note: SpaceDrive 2.0 is a research-inspired academic engineering prototype, not a full reproduction of Qwen2.5-VL, UniDepthV2 neural training, or closed-loop VLM control.)*

---

## 2. Week 1 Objectives & Implemented Features

| Feature | Implementation | Key Capabilities |
| :--- | :--- | :--- |
| **Image Input** | `perception/image_input.py` | Accepts JPG/JPEG/PNG uploads, validates integrity, applies EXIF orientation, rejects corrupt files gracefully, extracts dimensions & metadata. |
| **Object Detection** | `perception/object_detection.py` | Pretrained **YOLO11n** (`yolo11n.pt`) on GPU (`cuda:0`) with CPU fallback; detects `car`, `motorcycle`, `bicycle`, `bus`, `truck`, `person`, `traffic light`, `stop sign`; configurable confidence threshold & class filters. |
| **Depth Estimation** | `perception/depth_estimation.py` | Pretrained **Depth Anything V2 Small** (`depth-anything/Depth-Anything-V2-Small-hf`); generates inferno depth map + side-by-side comparison; explicitly tagged **`relative` depth (NOT metric distance)**. |
| **Road & Lane Analysis** | `perception/road_segmentation.py` | **SegFormer-B0 Cityscapes** drivable road segmentation paired with an explicit **in-road CV lane-marking detector** (never pretends lane lines exist on unmarked roads). |
| **Video Processing** | `perception/video_processing.py` | Sequential OpenCV frame streaming (`.mp4`, `.avi`, `.mov`, `.mkv`), frame stride, duration/frame safety caps, live progress, zero full-video RAM buffering. |
| **Object Tracking** | `perception/object_tracking.py` | **ByteTrack** multi-object association maintaining consistent tracking IDs across consecutive video frames. |
| **nuScenes Gallery** | `perception/nuscenes_gallery.py` | Official `nuscenes-devkit` loader for `CAM_FRONT` frames (`v1.0-mini`) with cached thumbnails & on-demand full-res loading. |
| **Shared Image Pipeline** | `perception/image_pipeline.py` | Single `process_image()` pipeline unifying uploaded photographs and nuScenes gallery selections. |
| **Streamlit Dashboard** | `app.py` | Dark-themed platform offering 3 input modes (`Image Upload`, `Video Upload`, `nuScenes Real-World Gallery`) + `Scene Analysis` & `System Information`. |
| **Structured Exports** | `utils/export.py` | Canonical JSON records (`frame_id`, `bbox`, `confidence`, `tracking_id`, `depth.type`, `road_analysis`), PNG overlays, `.npy` depth maps, and annotated `.mp4` videos in `outputs/`. |
| **v1.0 Core Preserved** | `main.py`, `spatial/`, `planning/` | 48-D Section 3.1 3D Sine-Cosine PE, 8-way spatial reasoning, 5-path kinematic planner, parametric segment collision checking, and C-parity tests remain intact. |

---

## 3. System Architecture

```text
SpaceDrive-Py/
├── app.py                           # Streamlit dashboard ("SpaceDrive 2.0 — Visual Perception & Scene Analysis")
├── main.py                          # CLI entry (--demo, --tests, --all, --image, --video, interactive)
├── config.py                        # Shared v1 constants + Week 1 model/video/output configuration
├── requirements.txt
│
├── perception/                      # Week 1 Computer Vision Modules
│   ├── image_input.py               # JPG/JPEG/PNG validation & EXIF-aware loading
│   ├── image_pipeline.py            # Unified shared process_image() perception entry point
│   ├── nuscenes_gallery.py          # Official nuScenes-devkit CAM_FRONT gallery & caching
│   ├── object_detection.py          # Pretrained YOLO11n detection + class/confidence filtering
│   ├── depth_estimation.py          # Depth Anything V2 Small (explicitly relative depth)
│   ├── road_segmentation.py         # SegFormer-B0 Cityscapes + multi-cue Left/Right lane detector
│   ├── object_tracking.py           # Ultralytics ByteTrack sequential video tracker
│   └── video_processing.py          # Streaming OpenCV frame loop + annotated MP4/JSON writer
│
├── utils/                           # Hardware, Visualization & Export Utilities
│   ├── hardware.py                  # nvidia-smi + PyTorch CUDA/VRAM/RAM telemetry & cache clearing
│   ├── visualization.py             # Bounding boxes, tracking labels, colormaps, overlays
│   └── export.py                    # Canonical JSON schema & organized output saving
│
├── input/                           # Preserved v1.0 scene dataclasses & interactive CLI input
├── spatial/                         # Preserved v1.0 3D Positional Encoding & spatial reasoning
├── planning/                        # Preserved v1.0 trajectory generation, collision & scoring
├── examples/                        # Preserved v1.0 8 benchmark scenarios
├── tests/                           # 50 automated pytest tests (31 v1 regression + 19 Week 1 perception)
├── outputs/                         # Organized images/, depth/, videos/, and json/ artifacts
└── docs/
    ├── ARCHITECTURE_AUDIT.md        # Phase 1 hardware & project audit
    └── WEEK_1_IMPLEMENTATION_REPORT.md
```

---

## 4. Hardware & Software Requirements

### Hardware (Tested Configuration)
- **GPU:** NVIDIA GeForce RTX 3050 Laptop GPU (`6 GB VRAM`) — CUDA inference uses ~60–303 MB peak allocated VRAM sequentially (CPU fallback supported automatically).
- **RAM:** 16 GB recommended (tested cleanly on ~12 GB physical RAM using frame-by-frame video streaming and on-demand model unloading).
- **Disk Space:** ~5 GB free for CUDA PyTorch + `.venv` + cached pretrained weights.

### Software
- Windows 11 / Linux
- **Python 3.12** (recommended `.venv` for CUDA PyTorch wheel compatibility; Python 3.11+ supported)
- **NVIDIA Driver** supporting CUDA 12.6+ (tested with Driver `591.86` / CUDA `13.1`)

---

## 5. Environment Setup & Installation

### 1. Create Virtual Environment (Python 3.12)
```powershell
cd SpaceDrive-Py
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

### 2. Install CUDA-Enabled PyTorch
```powershell
.\.venv\Scripts\python.exe -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
```
*(CPU-only fallback: omit `--index-url` if no NVIDIA GPU is available.)*

### 3. Install Perception, Dashboard & Test Dependencies
```powershell
.\.venv\Scripts\python.exe -m pip install ultralytics lap opencv-python transformers streamlit psutil pytest
```

### 4. Model Downloads
Pretrained weights download automatically on first inference (requires internet on first run, cached locally thereafter):
- `yolo11n.pt` (~5.4 MB via Ultralytics)
- `depth-anything/Depth-Anything-V2-Small-hf` (~99 MB via HuggingFace Hub)
- `nvidia/segformer-b0-finetuned-cityscapes-1024-1024` (~15 MB via HuggingFace Hub)

---

## 6. Launching the Streamlit Dashboard

```powershell
.\.venv\Scripts\streamlit.exe run app.py
```

The browser opens **SpaceDrive 2.0 — Visual Perception & Scene Analysis** with five navigation sections:
- **Home / Overview**: Project summary, live GPU/VRAM/RAM telemetry, and model residency indicators.
- **Image Analysis**: Upload photographs, tune confidence/classes, inspect boxes, side-by-side relative depth, road/lane overlays, and download PNGs + JSON.
- **Video Analysis**: Stream `.mp4`/`.avi` clips frame-by-frame with configurable stride/max frames, view ByteTrack IDs live, and download processed `.mp4` + `.json`.
- **Scene Analysis**: Inspect structured detection tables, depth & road metadata, and canonical JSON payloads.
- **System Information**: Live GPU/CPU telemetry, inference latencies, and a **Release GPU Memory & Unload All Models** control.

---

## 7. How to Use Image & Video Pipelines (Dashboard or CLI)

### Via CLI (`main.py`)
```powershell
# Run full Week 1 perception on an image and save annotated PNGs + depth + JSON to outputs/
.\.venv\Scripts\python.exe main.py --image path\to\road.jpg --conf 0.35

# Run sequential ByteTrack tracking on a short video
.\.venv\Scripts\python.exe main.py --video path\to\traffic.mp4 --stride 2 --max-frames 120

# Legacy SpaceDrive v1.0 modes (100% preserved)
.\.venv\Scripts\python.exe main.py --demo
.\.venv\Scripts\python.exe main.py --tests
.\.venv\Scripts\python.exe main.py --all
.\.venv\Scripts\python.exe main.py
```

### Interpreting Detection Results
Each detected object contains:
- `object_id`: 1-based per-frame index.
- `class`: Road class (`car`, `truck`, `bus`, `motorcycle`, `bicycle`, `person`, `traffic light`, `stop sign`).
- `confidence`: Model certainty in `[0, 1]` filtered by your confidence threshold.
- `bbox`: Pixel coordinates `[x1, y1, x2, y2]` (top-left to bottom-right).
- `tracking_id`: Persistent integer ID across video frames (`null` for single images or unassociated detections).

### Interpreting Depth Maps (Important Research Distinction)
- Depth maps produced by **Depth Anything V2 Small** use an **INFERNO** colormap where **bright yellow/orange = closer** and **dark purple/black = farther**.
- This output is **affine-invariant relative inverse depth** (`depth.type = "relative"`, `depth.is_metric = false`, normalized `[0, 1]`). **It is NOT calibrated distance in meters.** Never treat relative values as metric depth.

### Interpreting Road & Lane Analysis
- **Green translucent region**: Drivable asphalt predicted by **SegFormer-B0** (Cityscapes road class).
- **Bright yellow/cyan segments**: Painted lane markings detected inside the drivable region by the CV lane filter.
- On unmarked/cobblestone streets, `road_detected` can be `True` while `lane_markings_detected` is honestly reported as `False`.

---

## 8. Real-World nuScenes Image Gallery Setup

### What is nuScenes & Why `CAM_FRONT`?
**nuScenes** (Motional / nuTonomy) is a large-scale, real-world multi-sensor autonomous driving benchmark recorded on urban public streets in Boston and Singapore. SpaceDrive uses its vehicle-mounted forward-facing **`CAM_FRONT`** camera exclusively in the gallery because forward ego-lane perception aligns directly with YOLO object detection, monocular depth estimation, drivable road segmentation, and downstream forward trajectory planning.

### Obtaining & Installing the Official nuScenes Mini Dataset
Because nuScenes requires registration and acceptance of its license terms, it is **not** downloaded automatically:

1. Register and accept the terms at the official nuScenes website:  
   **https://www.nuscenes.org/nuscenes**
2. Download the **nuScenes Mini** (`v1.0-mini`, ~4 GB) split (recommended for fast local development).
3. Extract the archive into `SpaceDrive-Py/data/nuscenes/` so the layout matches:
   ```text
   SpaceDrive-Py/data/nuscenes/
   ├── maps/
   ├── samples/
   │   └── CAM_FRONT/
   ├── sweeps/
   └── v1.0-mini/
       ├── scene.json
       ├── sample.json
       ├── sample_data.json
       └── ...
   ```
4. Install `nuscenes-devkit` (included in `requirements.txt`):
   ```powershell
   .\.venv\Scripts\python.exe -m pip install nuscenes-devkit
   ```

### Configuring the Dataset Path
- Default settings live in `config.py`: `NUSCENES_DATA_ROOT = PROJECT_ROOT / "data" / "nuscenes"` and `NUSCENES_VERSION = "v1.0-mini"`.
- You can also override them via environment variables (`SPACEDRIVE_NUSCENES_ROOT`, `SPACEDRIVE_NUSCENES_VERSION`) or live inside the dashboard's **Dataset Path & Version Configuration** expander.

### Using the Gallery
1. Launch `.\.venv\Scripts\streamlit.exe run app.py`.
2. Choose **nuScenes Real-World Gallery** in the sidebar.
3. Browse the cached grid of up to 25 well-spaced `CAM_FRONT` frames across scenes and click **Select Image** on any card.
4. Inspect the full-resolution preview and metadata, then click **Analyze Image** to run detection, relative depth, road/lane segmentation, and JSON export through the shared `process_image()` pipeline.

---

## 9. Testing & Verification

Run the complete automated test suite (existing v1.0 regression + Week 1 perception + nuScenes gallery + Streamlit AppTest):

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

Latest verified run: **54 passed** (`0` failures). *(Note: nuScenes gallery tests use an official-schema temporary dataset with `nuscenes-devkit`; actual real-world nuScenes image inference still requires placing the downloaded `v1.0-mini` dataset in `data/nuscenes/`.)* See [docs/WEEK_1_IMPLEMENTATION_REPORT.md](docs/WEEK_1_IMPLEMENTATION_REPORT.md) for measured RTX 3050 GPU benchmarks and test details.

---

## 10. Known Limitations & Troubleshooting

### Limitations (Week 1 Scope)
- **No 3D Metric Projection Yet**: Bounding boxes and relative depth are not yet projected into metric `(X, Y, Z)` ego coordinates or fed into the trajectory planner (scheduled for Week 2).
- **COCO Traffic Sign Coverage**: Standard YOLO11n detects `traffic light` and `stop sign`, not full speed-limit/warning sign taxonomies.
- **No VLM / Decoder Training**: No Qwen2.5-VL or LoRA weights are used.

### Troubleshooting
- **Models fail to download (`HF Hub` / Ultralytics)**: Ensure active internet on first run, or pre-cache weights locally; `.env` / `HF_TOKEN` is optional for faster HuggingFace downloads.
- **Low system RAM warning / slow model switching**: Visit **System Information** in the Streamlit sidebar and click **Release GPU Memory & Unload All Models** between large tasks.
- **CUDA not detected**: Verify `nvidia-smi` succeeds and install PyTorch with `--index-url https://download.pytorch.org/whl/cu126` inside `.venv` rather than global CPU Python.
- **ByteTrack `No module named 'lap'`**: Re-run `pip install lap>=0.5.12` inside `.venv`.

---

## 10. License & Attribution

- Released under the [MIT License](LICENSE).
- Research inspiration: **Li et al.**, *"SpaceDrive: Infusing Spatial Awareness into VLM-based Autonomous Driving"*, **CVPR 2026**.

> **Safety Disclaimer:** SpaceDrive 2.0 is a research and educational prototype. It does **not** guarantee real-world driving safety and must never control an actual vehicle.
