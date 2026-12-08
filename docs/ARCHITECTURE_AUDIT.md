# SpaceDrive 2.0 — Phase 1 Architecture & Hardware Audit

**Audit Date:** 2026-12-08  
**Git Checkpoint:** `v1.0-migration-baseline` (commit `8575528`)

---

## 1. Existing Project Audit (`SpaceDrive-Py` v1.0)

| Module / File | Responsibility | Status at Audit |
| :--- | :--- | :--- |
| `main.py` | CLI entry (`--demo`, `--tests`, `--all`, interactive), 17 built-in self-tests | Intact & working |
| `config.py` | Physical constants (`MAX_OBJECTS=64`, `PE_DIM=48`, `PE_BASE=10000.0`, scoring weights) | Intact & extended for Week 1 |
| `input/input_handler.py` | `Vec3`, `BoundingBox`, `EgoVehicle`, `SceneObject`, `Scene`, interactive stdin parsing | Intact & preserved |
| `spatial/positional_encoding.py` | 48-D 3D sine-cosine PE + BEV (`Z=0`) encoder (NumPy) | Intact & preserved |
| `spatial/spatial_reasoning.py` | 3D Euclidean distances, 8-way cone classification, proximity ranking | Intact & preserved |
| `planning/trajectory.py` | 5 kinematic candidate trajectories × 8 BEV waypoints (`16 m` horizon) | Intact & preserved |
| `planning/collision.py` | Waypoint + continuous parametric segment projection checks | Intact & preserved |
| `planning/trajectory_selection.py` | Multi-metric scoring heuristic & emergency-stop handling | Intact & preserved |
| `examples/demo_scenarios.py` | 8 benchmark driving scenarios | Intact & preserved |
| `tests/` (`31` tests) | Unit tests + C-vs-Python 1,086-line parity verification | **31/31 PASSED** |

### Identified Gaps Resolved in Week 1 & nuScenes Gallery Update
- Scene coordinates (`SceneObject`) previously only came from interactive numeric CLI input or hard-coded scenarios.
- Added `perception/` (`image_input.py`, `image_pipeline.py`, `nuscenes_gallery.py`, `object_detection.py`, `depth_estimation.py`, `road_segmentation.py`, `object_tracking.py`, `video_processing.py`), `utils/`, `app.py`, and configured `data/nuscenes/` (`v1.0-mini`, `CAM_FRONT`).
- Unified uploaded photographs and real-world nuScenes `CAM_FRONT` frames through the single shared `process_image()` entry point.

---

## 2. System & GPU Hardware Audit

| Resource | Measured Specification | Impact on Model Selection |
| :--- | :--- | :--- |
| **OS** | Windows 11 (`10.0.26300-SP0`) | Official Windows CUDA PyTorch wheels required |
| **CPU** | 12 logical cores | Suitable for sequential OpenCV video decode |
| **Physical RAM** | ~12.0 GB installed (`12288 MB`, nominal 16 GB class) | Must stream video frame-by-frame; never load full video into RAM; avoid holding all large models simultaneously |
| **GPU** | **NVIDIA GeForce RTX 3050 Laptop GPU** | **6144 MiB (6 GB VRAM)**; Compute Capability 8.6 (Ampere) |
| **NVIDIA Driver / CUDA** | Driver `591.86` (CUDA `13.1` max supported) | Supports PyTorch `cu126` CUDA runtime & FP16 |
| **Python Environments** | `3.14.6` (system default), `3.13`, `3.12.3` | Dedicated `.venv` created on **Python 3.12.3** for CUDA PyTorch / Ultralytics wheel stability |

---

## 3. Hardware-Aware Model Selection Plan

1. **Object Detection:** `yolo11n.pt` (Ultralytics YOLO11 Nano, ~5.4 MB, <350 MB VRAM at 640px, COCO road classes including `car`, `motorcycle`, `bicycle`, `bus`, `truck`, `person`, `traffic light`, `stop sign`).
2. **Monocular Depth Estimation:** **Depth Anything V2 Small** (`depth-anything/Depth-Anything-V2-Small-hf`, ~25M params, ~100 MB, ~500 MB VRAM) selected over UniDepthV2 due to lower VRAM overhead and zero custom C++/xformers compilation risk on Windows. Output explicitly marked `type: "relative"` (never falsely labeled metric meters).
3. **Road & Lane Analysis:** **SegFormer-B0 Cityscapes** (`nvidia/segformer-b0-finetuned-cityscapes-1024-1024`, ~3.7M params, ~350 MB VRAM) for drivable road segmentation (`class 0 = road`) combined with an explicit in-road CV lane-marking detector (distinguishing road region from painted lane lines).
4. **Object Tracking:** Ultralytics **ByteTrack** (`bytetrack.yaml` + `lap`) across sequential video frames (`persist=True`).
5. **Memory Strategy:** Sequential lazy loading + explicit `release_gpu_memory()` (`gc.collect()` + `torch.cuda.empty_cache()`) keeps peak VRAM well under 6 GB.
