"""
test_nuscenes_gallery.py — Unit & Integration Tests for nuScenes CAM_FRONT Gallery

Tests:
  - Missing dataset detection and graceful error messaging
  - Official nuScenes-devkit initialization on valid minimal nuScenes layout
  - Strict CAM_FRONT-only discovery (ignoring CAM_BACK)
  - Representative non-consecutive frame sampling up to max_images=25
  - Thumbnail caching vs on-demand full-resolution loading
  - Passing selected nuScenes images into the shared `process_image()` pipeline
  - JSON export preserving `input_source="nuscenes_dataset"` and dataset metadata
  - Streamlit AppTest rendering of nuScenes gallery (missing + populated states)
"""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch

from perception.depth_estimation import MonocularDepthEstimator
from perception.image_pipeline import process_image
from perception.nuscenes_gallery import (
    check_nuscenes_availability,
    clear_gallery_cache,
    is_devkit_installed,
    load_nuscenes_entry_full_image,
    load_nuscenes_gallery,
)
from perception.object_detection import ObjectDetector
from perception.road_segmentation import RoadLaneAnalyzer


def _write_sample_jpg(path: Path, size=(640, 360), rgb=(45, 90, 140)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.full((size[1], size[0], 3), rgb, dtype=np.uint8)
    Image.fromarray(arr).save(path, format="JPEG")


def _build_minimal_nuscenes_dataset(
    root: Path,
    version: str = "v1.0-mini",
    num_scenes: int = 2,
    samples_per_scene: int = 20,
    corrupt_one: bool = False,
) -> Path:
    """
    Constructs an official-schema minimal nuScenes metadata table set on disk
    so the real `nuscenes.nuscenes.NuScenes` devkit loads cleanly.
    """
    meta_dir = root / version
    meta_dir.mkdir(parents=True, exist_ok=True)

    sensors = [
        {"token": "sensor_front", "channel": "CAM_FRONT", "modality": "camera"},
        {"token": "sensor_back", "channel": "CAM_BACK", "modality": "camera"},
    ]
    calibrated_sensors = [
        {
            "token": "cs_front",
            "sensor_token": "sensor_front",
            "translation": [1.7, 0.0, 1.5],
            "rotation": [0.5, -0.5, 0.5, -0.5],
            "camera_intrinsic": [[1266.4, 0.0, 816.3], [0.0, 1266.4, 491.5], [0.0, 0.0, 1.0]],
        },
        {
            "token": "cs_back",
            "sensor_token": "sensor_back",
            "translation": [-1.0, 0.0, 1.5],
            "rotation": [0.5, 0.5, -0.5, -0.5],
            "camera_intrinsic": [[800.0, 0.0, 800.0], [0.0, 800.0, 450.0], [0.0, 0.0, 1.0]],
        },
    ]
    logs = [
        {
            "token": "log_1",
            "logfile": "n008-test",
            "vehicle": "n008",
            "date_captured": "2018-08-01",
            "location": "singapore-onenorth",
        }
    ]
    ego_poses = [
        {
            "token": "ego_1",
            "timestamp": 1533151603512404,
            "rotation": [1.0, 0.0, 0.0, 0.0],
            "translation": [0.0, 0.0, 0.0],
        }
    ]

    scenes = []
    samples = []
    sample_data = []

    for s_idx in range(num_scenes):
        scene_tok = f"scene_{s_idx:04d}"
        first_samp_tok = f"sample_{s_idx:02d}_00"
        last_samp_tok = f"sample_{s_idx:02d}_{samples_per_scene - 1:02d}"
        scenes.append(
            {
                "token": scene_tok,
                "log_token": "log_1",
                "nbr_samples": samples_per_scene,
                "first_sample_token": first_samp_tok,
                "last_sample_token": last_samp_tok,
                "name": f"scene-{s_idx + 1:04d}",
                "description": f"Synthetic test scene {s_idx + 1}",
            }
        )

        for k in range(samples_per_scene):
            samp_tok = f"sample_{s_idx:02d}_{k:02d}"
            prev_tok = f"sample_{s_idx:02d}_{k - 1:02d}" if k > 0 else ""
            next_tok = f"sample_{s_idx:02d}_{k + 1:02d}" if k + 1 < samples_per_scene else ""
            ts = 1533151603500000 + s_idx * 10_000_000 + k * 500_000
            samples.append(
                {
                    "token": samp_tok,
                    "timestamp": ts,
                    "prev": prev_tok,
                    "next": next_tok,
                    "scene_token": scene_tok,
                }
            )

            # Create CAM_FRONT and CAM_BACK files
            front_rel = f"samples/CAM_FRONT/s{s_idx}_{k:02d}.jpg"
            back_rel = f"samples/CAM_BACK/s{s_idx}_{k:02d}.jpg"
            front_abs = root / front_rel
            if corrupt_one and s_idx == 0 and k == 0:
                front_abs.parent.mkdir(parents=True, exist_ok=True)
                front_abs.write_bytes(b"corrupt-jpeg-payload")
            else:
                _write_sample_jpg(front_abs, size=(640, 360), rgb=(20 + k * 5, 80, 160))
            _write_sample_jpg(root / back_rel, size=(640, 360), rgb=(200, 30, 30))

            sd_front_tok = f"sd_front_{s_idx:02d}_{k:02d}"
            sd_back_tok = f"sd_back_{s_idx:02d}_{k:02d}"
            sample_data.append(
                {
                    "token": sd_front_tok,
                    "sample_token": samp_tok,
                    "ego_pose_token": "ego_1",
                    "calibrated_sensor_token": "cs_front",
                    "timestamp": ts,
                    "fileformat": "jpg",
                    "is_key_frame": True,
                    "height": 360,
                    "width": 640,
                    "filename": front_rel,
                    "prev": f"sd_front_{s_idx:02d}_{k - 1:02d}" if k > 0 else "",
                    "next": f"sd_front_{s_idx:02d}_{k + 1:02d}" if k + 1 < samples_per_scene else "",
                }
            )
            sample_data.append(
                {
                    "token": sd_back_tok,
                    "sample_token": samp_tok,
                    "ego_pose_token": "ego_1",
                    "calibrated_sensor_token": "cs_back",
                    "timestamp": ts,
                    "fileformat": "jpg",
                    "is_key_frame": True,
                    "height": 360,
                    "width": 640,
                    "filename": back_rel,
                    "prev": "",
                    "next": "",
                }
            )

    tables = {
        "attribute": [],
        "calibrated_sensor": calibrated_sensors,
        "category": [],
        "ego_pose": ego_poses,
        "instance": [],
        "log": logs,
        "map": [{"token": "map_1", "log_tokens": ["log_1"], "category": "semantic_prior", "filename": ""}],
        "sample": samples,
        "sample_annotation": [],
        "sample_data": sample_data,
        "scene": scenes,
        "sensor": sensors,
        "visibility": [],
    }
    for name, payload in tables.items():
        (meta_dir / f"{name}.json").write_text(json.dumps(payload), encoding="utf-8")

    return root


class _FakeBoxes:
    xyxy = np.array([[120, 80, 320, 260]], dtype=np.float32)
    conf = np.array([0.93], dtype=np.float32)
    cls = np.array([2], dtype=np.float32)

    def __len__(self):
        return 1


class _FakeYOLO:
    names = {2: "car"}

    def predict(self, source, conf, iou, imgsz, device, verbose):
        return [SimpleNamespace(boxes=_FakeBoxes(), names=self.names)]


class _FakeDepthModel:
    def to(self, dev):
        return self

    def eval(self):
        return self

    def __call__(self, **kwargs):
        return SimpleNamespace(predicted_depth=torch.linspace(1.0, 5.0, 32).repeat(32, 1).unsqueeze(0))


class _FakeRoadModel:
    def to(self, dev):
        return self

    def eval(self):
        return self

    def __call__(self, **kwargs):
        logits = torch.zeros((1, 2, 32, 32), dtype=torch.float32)
        logits[:, 1, :16, :] = 4.0
        logits[:, 0, 16:, :] = 4.0
        return SimpleNamespace(logits=logits)


def test_missing_dataset_handled_gracefully(tmp_path: Path):
    clear_gallery_cache()
    missing_root = tmp_path / "no_nuscenes_here"
    ok, msg = check_nuscenes_availability(missing_root, "v1.0-mini")
    assert ok is False
    assert "not found" in msg.lower()

    status = load_nuscenes_gallery(dataroot=missing_root, version="v1.0-mini", use_cache=False)
    assert status.available is False
    assert status.entry_count == 0
    assert status.entries == []
    assert "nuscenes" in status.message.lower()

    # Panoptic-only extension without base v1.0-mini camera/scene metadata is diagnosed clearly
    panoptic_root = tmp_path / "panoptic_only"
    (panoptic_root / "v1.0-mini").mkdir(parents=True, exist_ok=True)
    (panoptic_root / "panoptic" / "v1.0-mini").mkdir(parents=True, exist_ok=True)
    (panoptic_root / "v1.0-mini" / "panoptic.json").write_text("[]", encoding="utf-8")
    ok_pan, msg_pan = check_nuscenes_availability(panoptic_root, "v1.0-mini")
    assert ok_pan is False
    assert "panoptic" in msg_pan.lower()
    assert "samples/cam_front" in msg_pan.lower()


def test_devkit_gallery_cam_front_metadata_and_caching(tmp_path: Path):
    clear_gallery_cache()
    assert is_devkit_installed() is True
    root = _build_minimal_nuscenes_dataset(tmp_path, num_scenes=2, samples_per_scene=20, corrupt_one=True)

    ok, _ = check_nuscenes_availability(root, "v1.0-mini")
    assert ok is True

    status1 = load_nuscenes_gallery(dataroot=root, version="v1.0-mini", max_images=25, use_cache=True)
    assert status1.available is True
    assert status1.devkit_installed is True
    assert status1.camera == "CAM_FRONT"
    assert status1.scene_count == 2
    assert 20 <= status1.entry_count <= 25

    for entry in status1.entries:
        assert entry.camera == "CAM_FRONT"
        assert "CAM_FRONT" in entry.image_path
        assert "CAM_BACK" not in entry.image_path
        assert entry.scene_name.startswith("scene-")
        assert entry.sample_token.startswith("sample_")
        assert entry.timestamp > 0
        assert entry.thumbnail_rgb is not None
        assert entry.thumbnail_rgb.shape[0] <= 180 and entry.thumbnail_rgb.shape[1] <= 320

    # Cache hit returns identical object cleanly
    status2 = load_nuscenes_gallery(dataroot=root, version="v1.0-mini", max_images=25, use_cache=True)
    assert status2 is status1

    # On-demand full-resolution loading works and gives full dimensions
    full_img = load_nuscenes_entry_full_image(status1.entries[0])
    assert full_img.metadata.width == 640
    assert full_img.metadata.height == 360


def test_selected_nuscenes_image_uses_shared_pipeline_and_exports_metadata(tmp_path: Path):
    clear_gallery_cache()
    root = _build_minimal_nuscenes_dataset(tmp_path / "ds", num_scenes=1, samples_per_scene=5)
    status = load_nuscenes_gallery(dataroot=root, version="v1.0-mini", max_images=5, use_cache=False)
    assert status.available is True
    selected = status.entries[0]

    loaded = load_nuscenes_entry_full_image(selected)
    detector = ObjectDetector(prefer_gpu=False, model_loader=lambda n: _FakeYOLO())
    depth = MonocularDepthEstimator(
        prefer_gpu=False,
        backend_loader=lambda m, d: (lambda images, return_tensors="pt": {"pixel_values": torch.zeros((1, 3, 32, 32))}, _FakeDepthModel()),
    )
    road = RoadLaneAnalyzer(
        prefer_gpu=False,
        backend_loader=lambda m, d: (lambda images, return_tensors="pt": {"pixel_values": torch.zeros((1, 3, 32, 32))}, _FakeRoadModel()),
    )

    out_dir = tmp_path / "out"
    res = process_image(
        image=loaded,
        detector=detector,
        depth_estimator=depth,
        road_analyzer=road,
        save_outputs=True,
        output_dir=out_dir,
        source_metadata=selected.to_source_metadata("v1.0-mini"),
    )

    assert res.input_source == "nuscenes_dataset"
    assert res.detection_result.count == 1
    assert res.depth_result is not None and res.depth_result.depth_type == "relative"
    assert res.road_result is not None and res.road_result.road_detected is True
    assert res.json_path is not None and res.json_path.exists()

    exported = json.loads(res.json_path.read_text(encoding="utf-8"))
    assert exported["input_source"] == "nuscenes_dataset"
    assert exported["dataset_metadata"]["dataset"] == "nuScenes"
    assert exported["dataset_metadata"]["camera"] == "CAM_FRONT"
    assert exported["dataset_metadata"]["scene_name"] == selected.scene_name
    assert exported["dataset_metadata"]["sample_token"] == selected.sample_token


def test_streamlit_nuscenes_gallery_missing_and_populated(tmp_path: Path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    clear_gallery_cache()
    app_path = Path(__file__).resolve().parent.parent / "app.py"

    # 1. Missing dataset view renders gracefully
    monkeypatch.setenv("SPACEDRIVE_NUSCENES_ROOT", str(tmp_path / "missing"))
    at = AppTest.from_file(str(app_path), default_timeout=20)
    at.run()
    at.sidebar.radio[0].set_value("nuScenes Real-World Gallery").run()
    assert not at.exception
    assert len(at.warning) >= 1

    # 2. Populated dataset view renders cards and allows selecting a different image
    ds_root = _build_minimal_nuscenes_dataset(tmp_path / "mini_ds", num_scenes=2, samples_per_scene=12)
    at2 = AppTest.from_file(str(app_path), default_timeout=20)
    at2.run()
    at2.sidebar.radio[0].set_value("nuScenes Real-World Gallery").run()
    at2.text_input[0].set_value(str(ds_root))
    at2.button[0].click().run()
    assert not at2.exception
    assert any("CAM_FRONT" in s.value for s in at2.subheader)
    assert any("Selected Frame: #1" in s.value for s in at2.subheader)

    # Click "Select Image" on card #2 and verify selection updates
    select_btns = [b for b in at2.button if b.label == "Select Image"]
    assert len(select_btns) >= 1
    select_btns[0].click().run()
    assert not at2.exception
    assert any("Selected Frame: #2" in s.value for s in at2.subheader)
