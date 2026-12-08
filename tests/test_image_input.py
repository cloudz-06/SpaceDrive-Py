"""
test_image_input.py — Unit tests for perception/image_input.py
"""

import io
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from perception.image_input import (
    ImageInputError,
    load_image_from_bytes,
    load_image_from_path,
    validate_image_extension,
)


def _make_image_bytes(fmt: str = "PNG", size=(320, 240)) -> bytes:
    arr = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    arr[:, :, 0] = 60
    arr[:, :, 1] = 130
    arr[:, :, 2] = 200
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format=fmt)
    return buf.getvalue()


def test_supported_extensions():
    assert validate_image_extension("road.jpg") == ".jpg"
    assert validate_image_extension("road.JPEG") == ".jpeg"
    assert validate_image_extension("frame.png") == ".png"


def test_unsupported_extension_raises():
    with pytest.raises(ImageInputError, match="Unsupported image extension"):
        validate_image_extension("scene.bmp")
    with pytest.raises(ImageInputError):
        load_image_from_bytes(b"123", "scene.gif")


def test_load_valid_png_and_jpeg_bytes():
    for ext, fmt in [("road.png", "PNG"), ("road.jpg", "JPEG"), ("road.jpeg", "JPEG")]:
        raw = _make_image_bytes(fmt=fmt, size=(320, 240))
        res = load_image_from_bytes(raw, ext)
        assert res.image_bgr.shape == (240, 320, 3)
        assert res.image_rgb.shape == (240, 320, 3)
        assert res.metadata.width == 320
        assert res.metadata.height == 240
        assert res.metadata.channels == 3
        assert res.metadata.file_size_bytes == len(raw)


def test_load_valid_image_from_disk(tmp_path: Path):
    p = tmp_path / "highway.png"
    p.write_bytes(_make_image_bytes(fmt="PNG", size=(400, 200)))
    res = load_image_from_path(p)
    assert res.metadata.filename == "highway.png"
    assert res.metadata.width == 400
    assert res.metadata.height == 200


def test_corrupted_or_empty_image_rejected():
    with pytest.raises(ImageInputError, match="empty"):
        load_image_from_bytes(b"", "empty.jpg")

    with pytest.raises(ImageInputError, match="Corrupted"):
        load_image_from_bytes(b"not-a-valid-image-stream", "broken.jpg")

    with pytest.raises(ImageInputError, match="not found"):
        load_image_from_path("does_not_exist.png")
