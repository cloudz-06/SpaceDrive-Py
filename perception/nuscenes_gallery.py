"""
nuscenes_gallery.py — Real-World nuScenes CAM_FRONT Image Gallery

Loads the official nuScenes dataset via `nuscenes-devkit` (supporting
`v1.0-mini` by default under `data/nuscenes/`), extracts up to 25 diverse,
well-spaced `CAM_FRONT` camera images across scenes with full dataset metadata,
caches lightweight RGB thumbnails in memory, and loads full-resolution images
only when selected for perception inference.

Never generates placeholder images or fabricates URLs when the dataset is missing.
"""

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from config import (
    NUSCENES_CAMERA,
    NUSCENES_DATA_ROOT,
    NUSCENES_GALLERY_MAX_IMAGES,
    NUSCENES_OFFICIAL_URL,
    NUSCENES_THUMBNAIL_SIZE,
    NUSCENES_VERSION,
)
from perception.image_input import ImageLoadResult, load_image_from_path


@dataclass
class NuScenesGalleryEntry:
    """Metadata + cached thumbnail for a single nuScenes CAM_FRONT sample."""

    index: int
    image_path: str
    filename: str
    scene_name: str
    scene_token: str
    scene_description: str
    sample_token: str
    sample_data_token: str
    timestamp: int
    timestamp_formatted: str
    camera: str
    thumbnail_rgb: Optional[np.ndarray] = None

    def to_metadata_dict(self) -> Dict[str, Any]:
        """Returns JSON-safe dataset metadata (excludes thumbnail pixel array)."""
        data = asdict(self)
        data.pop("thumbnail_rgb", None)
        data["dataset"] = "nuScenes"
        return data

    def to_source_metadata(self, dataset_version: str = NUSCENES_VERSION) -> Dict[str, Any]:
        """Builds `source_metadata` payload for `process_image(...)` and JSON exports."""
        return {
            "input_source": "nuscenes_dataset",
            "dataset": "nuScenes",
            "dataset_version": dataset_version,
            "camera": self.camera,
            "scene_name": self.scene_name,
            "scene_token": self.scene_token,
            "scene_description": self.scene_description,
            "sample_token": self.sample_token,
            "sample_data_token": self.sample_data_token,
            "timestamp": self.timestamp,
            "timestamp_formatted": self.timestamp_formatted,
            "image_path": self.image_path,
        }


@dataclass
class NuScenesGalleryStatus:
    """Result returned by `load_nuscenes_gallery(...)`."""

    available: bool
    devkit_installed: bool
    dataset_root: str
    version: str
    camera: str
    scene_count: int
    entry_count: int
    entries: List[NuScenesGalleryEntry]
    message: str
    error: Optional[str] = None


# In-memory cache keyed by (resolved_root, version, camera, max_images, thumbnail_size)
_GALLERY_CACHE: Dict[Tuple[str, str, str, int, Tuple[int, int]], NuScenesGalleryStatus] = {}


def clear_gallery_cache() -> None:
    """Clears the cached nuScenes gallery metadata and thumbnails."""
    _GALLERY_CACHE.clear()


def _format_nuscenes_timestamp(timestamp_us: int) -> str:
    """Converts nuScenes microsecond epoch timestamp to readable UTC string."""
    try:
        dt = datetime.fromtimestamp(float(timestamp_us) / 1_000_000.0, tz=timezone.utc)
        return dt.strftime("%Y-%m-%d %H:%M:%S UTC")
    except (OSError, OverflowError, ValueError):
        return str(timestamp_us)


def is_devkit_installed() -> bool:
    """Returns True if the official `nuscenes-devkit` package can be imported."""
    try:
        from nuscenes.nuscenes import NuScenes  # noqa: F401

        return True
    except ImportError:
        return False


def check_nuscenes_availability(
    dataroot: Union[str, Path] = NUSCENES_DATA_ROOT,
    version: str = NUSCENES_VERSION,
) -> Tuple[bool, str]:
    """
    Checks whether `nuscenes-devkit` is installed and the configured nuScenes
    metadata directory exists on disk.
    """
    if not is_devkit_installed():
        return (
            False,
            "`nuscenes-devkit` is not installed. Run `pip install nuscenes-devkit` inside `.venv`.",
        )

    root = Path(dataroot)
    if not root.exists():
        return (
            False,
            f"nuScenes dataset directory not found at `{root}`. Download `{version}` from "
            f"{NUSCENES_OFFICIAL_URL} and extract it there.",
        )

    meta_dir = root / version
    required_tables = ("scene.json", "sample.json", "sample_data.json", "sensor.json")
    missing = [t for t in required_tables if not (meta_dir / t).is_file()]
    if missing:
        has_panoptic_only = (meta_dir / "panoptic.json").is_file() or (root / "panoptic" / version).is_dir()
        if has_panoptic_only:
            return (
                False,
                f"Detected nuScenes Panoptic extension files (`panoptic/` / `panoptic.json`) inside `{root}`, "
                f"which contain LiDAR panoptic labels only and no camera images. Download the base `{version}` "
                f"dataset archive (`{version}.tgz`, ~4 GB, containing `samples/CAM_FRONT/` and "
                f"{', '.join(missing)}) from {NUSCENES_OFFICIAL_URL} and extract it into `{root}`.",
            )
        return (
            False,
            f"nuScenes metadata for version `{version}` is incomplete inside `{meta_dir}` "
            f"(missing: {', '.join(missing)}). Verify extracted folder layout.",
        )

    return True, f"nuScenes `{version}` metadata detected at `{root}`."


def _create_thumbnail_rgb(
    image_path: Path, thumb_size: Tuple[int, int]
) -> Optional[np.ndarray]:
    """Reads an image cleanly into a compact RGB thumbnail array and closes handle."""
    try:
        with Image.open(image_path) as img:
            oriented = ImageOps.exif_transpose(img).convert("RGB")
            oriented.thumbnail(thumb_size, Image.Resampling.LANCZOS)
            return np.asarray(oriented, dtype=np.uint8)
    except (UnidentifiedImageError, OSError, ValueError):
        return None


def _select_representative_indices(count: int, target: int) -> List[int]:
    """Selects `target` evenly spaced frame indices across `[0, count - 1]`."""
    if count <= 0 or target <= 0:
        return []
    if count <= target:
        return list(range(count))
    if target == 1:
        return [count // 2]
    # Even spacing avoids adjacent near-identical frames
    indices = sorted({int(round(i * (count - 1) / float(target - 1))) for i in range(target)})
    return indices


def _collect_cam_front_records_for_scene(
    nusc: Any, dataroot: Path, scene: Dict[str, Any], camera: str
) -> List[Dict[str, Any]]:
    """Walks a scene's sample chain and extracts valid `camera` keyframe records."""
    records: List[Dict[str, Any]] = []
    sample_token = scene.get("first_sample_token", "")
    visited_tokens: set[str] = set()

    while sample_token and sample_token not in visited_tokens:
        visited_tokens.add(sample_token)
        sample = nusc.get("sample", sample_token)
        cam_token = sample.get("data", {}).get(camera)
        if cam_token:
            sd = nusc.get("sample_data", cam_token)
            channel = sd.get("channel", "")
            # Guard against wrong camera channel
            if not channel or channel == camera:
                rel_filename = sd.get("filename", "")
                if rel_filename:
                    full_path = Path(dataroot) / rel_filename
                    if full_path.is_file():
                        records.append(
                            {
                                "image_path": str(full_path.resolve()),
                                "filename": full_path.name,
                                "scene_name": str(scene.get("name", scene.get("token", ""))),
                                "scene_token": str(scene.get("token", "")),
                                "scene_description": str(scene.get("description", "")),
                                "sample_token": str(sample_token),
                                "sample_data_token": str(cam_token),
                                "timestamp": int(sd.get("timestamp", sample.get("timestamp", 0))),
                                "camera": camera,
                            }
                        )
        sample_token = sample.get("next", "")

    return records


def load_nuscenes_gallery(
    dataroot: Union[str, Path] = NUSCENES_DATA_ROOT,
    version: str = NUSCENES_VERSION,
    camera: str = NUSCENES_CAMERA,
    max_images: int = NUSCENES_GALLERY_MAX_IMAGES,
    thumbnail_size: Tuple[int, int] = NUSCENES_THUMBNAIL_SIZE,
    nusc_loader: Optional[Callable[[str, str], Any]] = None,
    use_cache: bool = True,
) -> NuScenesGalleryStatus:
    """
    Loads up to `max_images` diverse real-world `CAM_FRONT` images from the
    configured local nuScenes dataset using the official devkit.

    Thumbnails and metadata are cached so UI reruns do not rescan disk tables.
    Returns an informative unavailable status object when the dataset is missing.
    """
    root_path = Path(dataroot)
    cache_key = (
        str(root_path.resolve()) if root_path.exists() else str(root_path),
        version,
        camera,
        int(max_images),
        tuple(thumbnail_size),
    )

    if use_cache and cache_key in _GALLERY_CACHE:
        return _GALLERY_CACHE[cache_key]

    if nusc_loader is None:
        ok, status_msg = check_nuscenes_availability(root_path, version)
        if not ok:
            status = NuScenesGalleryStatus(
                available=False,
                devkit_installed=is_devkit_installed(),
                dataset_root=str(root_path),
                version=version,
                camera=camera,
                scene_count=0,
                entry_count=0,
                entries=[],
                message=status_msg,
                error=status_msg,
            )
            return status

    try:
        if nusc_loader is not None:
            nusc = nusc_loader(version, str(root_path))
        else:
            from nuscenes.nuscenes import NuScenes

            nusc = NuScenes(version=version, dataroot=str(root_path), verbose=False)
    except Exception as exc:
        msg = f"Failed to initialize nuScenes `{version}` at `{root_path}`: {exc}"
        return NuScenesGalleryStatus(
            available=False,
            devkit_installed=is_devkit_installed(),
            dataset_root=str(root_path),
            version=version,
            camera=camera,
            scene_count=0,
            entry_count=0,
            entries=[],
            message=msg,
            error=msg,
        )

    scenes = sorted(list(getattr(nusc, "scene", [])), key=lambda s: str(s.get("name", "")))
    if not scenes:
        msg = f"No scenes found in nuScenes `{version}` at `{root_path}`."
        return NuScenesGalleryStatus(
            available=False,
            devkit_installed=True,
            dataset_root=str(root_path),
            version=version,
            camera=camera,
            scene_count=0,
            entry_count=0,
            entries=[],
            message=msg,
            error=msg,
        )

    per_scene_records: List[List[Dict[str, Any]]] = []
    for sc in scenes:
        recs = _collect_cam_front_records_for_scene(nusc, root_path, sc, camera)
        if recs:
            per_scene_records.append(recs)

    if not per_scene_records:
        msg = (
            f"Loaded {len(scenes)} nuScenes scene(s), but found 0 readable `{camera}` images on disk. "
            f"Verify that `{root_path / 'samples' / camera}` is extracted."
        )
        return NuScenesGalleryStatus(
            available=False,
            devkit_installed=True,
            dataset_root=str(root_path),
            version=version,
            camera=camera,
            scene_count=len(scenes),
            entry_count=0,
            entries=[],
            message=msg,
            error=msg,
        )

    # Distribute target budget evenly across available scenes so frames are diverse
    n_active_scenes = len(per_scene_records)
    base_quota = max(1, max_images // n_active_scenes)
    remainder = max(0, max_images - base_quota * n_active_scenes)

    chosen_raw: List[Dict[str, Any]] = []
    for s_idx, recs in enumerate(per_scene_records):
        quota = base_quota + (1 if s_idx < remainder else 0)
        if len(chosen_raw) >= max_images:
            break
        pick_indices = _select_representative_indices(len(recs), quota)
        for p_idx in pick_indices:
            if len(chosen_raw) >= max_images:
                break
            chosen_raw.append(recs[p_idx])

    # Top up if some scenes had fewer than quota
    if len(chosen_raw) < max_images:
        chosen_tokens = {r["sample_data_token"] for r in chosen_raw}
        for recs in per_scene_records:
            for r in recs:
                if len(chosen_raw) >= max_images:
                    break
                if r["sample_data_token"] not in chosen_tokens:
                    chosen_raw.append(r)
                    chosen_tokens.add(r["sample_data_token"])

    # Sort deterministically by scene name, then timestamp
    chosen_raw.sort(key=lambda r: (r["scene_name"], r["timestamp"]))

    entries: List[NuScenesGalleryEntry] = []
    for item in chosen_raw[:max_images]:
        thumb = _create_thumbnail_rgb(Path(item["image_path"]), thumbnail_size)
        if thumb is None:
            continue
        entries.append(
            NuScenesGalleryEntry(
                index=len(entries) + 1,
                image_path=item["image_path"],
                filename=item["filename"],
                scene_name=item["scene_name"],
                scene_token=item["scene_token"],
                scene_description=item["scene_description"],
                sample_token=item["sample_token"],
                sample_data_token=item["sample_data_token"],
                timestamp=item["timestamp"],
                timestamp_formatted=_format_nuscenes_timestamp(item["timestamp"]),
                camera=camera,
                thumbnail_rgb=thumb,
            )
        )

    if not entries:
        msg = f"Found `{camera}` metadata entries, but none decoded as valid image files."
        status = NuScenesGalleryStatus(
            available=False,
            devkit_installed=True,
            dataset_root=str(root_path),
            version=version,
            camera=camera,
            scene_count=len(scenes),
            entry_count=0,
            entries=[],
            message=msg,
            error=msg,
        )
        return status

    status = NuScenesGalleryStatus(
        available=True,
        devkit_installed=True,
        dataset_root=str(root_path),
        version=version,
        camera=camera,
        scene_count=len(scenes),
        entry_count=len(entries),
        entries=entries,
        message=(
            f"Loaded {len(entries)} `{camera}` images across {len(per_scene_records)} "
            f"nuScenes `{version}` scene(s)."
        ),
    )

    if use_cache:
        _GALLERY_CACHE[cache_key] = status
    return status


def load_nuscenes_entry_full_image(entry: NuScenesGalleryEntry) -> ImageLoadResult:
    """
    Loads the full-resolution image for a single selected `NuScenesGalleryEntry`
    using the shared image validation loader.
    """
    return load_image_from_path(entry.image_path)
