"""
image_input.py — Validated Road-Scene Image Ingestion

Supports JPG, JPEG, and PNG uploads via file path or raw bytes, applies
EXIF orientation normalization, rejects corrupted files cleanly, and
extracts structured image metadata.
"""

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import io
from pathlib import Path
from typing import Any, Dict, Union

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from config import SUPPORTED_IMAGE_EXTENSIONS


class ImageInputError(ValueError):
    """Raised when an uploaded image fails format or integrity validation."""


@dataclass
class ImageMetadata:
    """Metadata describing a validated input photograph."""

    filename: str
    format: str
    width: int
    height: int
    channels: int
    file_size_bytes: int
    loaded_at_utc: str

    def to_dict(self) -> Dict[str, Any]:
        """Returns dictionary representation of image metadata."""
        return asdict(self)


@dataclass
class ImageLoadResult:
    """Validated BGR/RGB NumPy arrays paired with metadata."""

    image_bgr: np.ndarray
    image_rgb: np.ndarray
    metadata: ImageMetadata


def validate_image_extension(filename_or_path: Union[str, Path]) -> str:
    """Validates that the file extension is one of JPG, JPEG, or PNG."""
    ext = Path(filename_or_path).suffix.lower()
    if ext not in SUPPORTED_IMAGE_EXTENSIONS:
        allowed = ", ".join(e.lstrip(".").upper() for e in SUPPORTED_IMAGE_EXTENSIONS)
        raise ImageInputError(
            f"Unsupported image extension '{ext or '<none>'}'. Supported formats: {allowed}."
        )
    return ext


def _decode_pil_bytes(raw_bytes: bytes, filename: str) -> ImageLoadResult:
    """Verifies image integrity with PIL and converts to RGB/BGR uint8 NumPy arrays."""
    if not raw_bytes:
        raise ImageInputError(f"Image '{filename}' is empty (0 bytes).")

    validate_image_extension(filename)

    try:
        # First pass verifies truncated/corrupt byte streams
        with Image.open(io.BytesIO(raw_bytes)) as probe:
            img_format = (probe.format or Path(filename).suffix.lstrip(".")).upper()
            probe.verify()

        # Second pass decodes and applies EXIF rotation
        with Image.open(io.BytesIO(raw_bytes)) as decoded:
            oriented = ImageOps.exif_transpose(decoded)
            rgb_img = oriented.convert("RGB")
            image_rgb = np.asarray(rgb_img, dtype=np.uint8)
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise ImageInputError(f"Corrupted or unreadable image '{filename}': {exc}") from exc

    if image_rgb.ndim != 3 or image_rgb.shape[0] <= 0 or image_rgb.shape[1] <= 0:
        raise ImageInputError(f"Image '{filename}' decoded with invalid dimensions {image_rgb.shape}.")

    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    h, w, c = image_bgr.shape

    metadata = ImageMetadata(
        filename=Path(filename).name,
        format=img_format,
        width=int(w),
        height=int(h),
        channels=int(c),
        file_size_bytes=len(raw_bytes),
        loaded_at_utc=datetime.now(timezone.utc).isoformat(),
    )
    return ImageLoadResult(image_bgr=image_bgr, image_rgb=image_rgb, metadata=metadata)


def load_image_from_path(path: Union[str, Path]) -> ImageLoadResult:
    """Loads and validates an image file from disk."""
    img_path = Path(path)
    if not img_path.exists() or not img_path.is_file():
        raise ImageInputError(f"Image file not found: {img_path}")
    raw_bytes = img_path.read_bytes()
    return _decode_pil_bytes(raw_bytes, img_path.name)


def load_image_from_bytes(raw_bytes: bytes, filename: str) -> ImageLoadResult:
    """Loads and validates an image from an in-memory upload buffer."""
    return _decode_pil_bytes(raw_bytes, filename)
