"""
test_encoding.py — Unit tests for spatial/positional_encoding.py
"""

import math
import numpy as np

from config import PE_BASE, PE_DIM
from input.input_handler import Vec3, get_scene_demo
from spatial.positional_encoding import (
    encode_position,
    encode_position_2d_bev,
    pe_encode_scene,
    pe_result_free,
    validate_pe_result,
)


def test_origin_encoding():
    pe = encode_position(Vec3(0.0, 0.0, 0.0), PE_DIM)
    assert pe.values is not None
    assert pe.dim == PE_DIM
    assert np.allclose(pe.values[0::2], 0.0, atol=1e-9)
    assert np.allclose(pe.values[1::2], 1.0, atol=1e-9)
    pe_result_free(pe)


def test_values_finite_and_bounded():
    pe = encode_position(Vec3(12.5, -3.7, 1.2), PE_DIM)
    assert validate_pe_result(pe) is True
    assert pe.values is not None
    assert np.all((pe.values >= -1.0 - 1e-9) & (pe.values <= 1.0 + 1e-9))

    pe_large = encode_position(Vec3(100.0, -200.0, 50.0), PE_DIM)
    assert validate_pe_result(pe_large) is True
    assert np.all((pe_large.values >= -1.0 - 1e-9) & (pe_large.values <= 1.0 + 1e-9))


def test_identical_coordinates_identical_encoding():
    p = Vec3(7.0, 2.0, 0.5)
    pe1 = encode_position(p, PE_DIM)
    pe2 = encode_position(p, PE_DIM)
    assert pe1.values is not None and pe2.values is not None
    assert np.allclose(pe1.values, pe2.values, atol=1e-12)


def test_exact_formula_against_scalar_math():
    pos = Vec3(5.0, -1.5, 2.25)
    pe = encode_position(pos, 48)
    assert pe.values is not None
    d_a = 48 // 3
    coords = [pos.x, pos.y, pos.z]
    expected = []
    for c in coords:
        for i in range(d_a):
            pair = i // 2
            exponent = (2 * pair) / float(d_a)
            divisor = math.pow(PE_BASE, exponent)
            angle = c / divisor
            expected.append(math.sin(angle) if i % 2 == 0 else math.cos(angle))
    assert np.allclose(pe.values, np.array(expected), atol=1e-12)


def test_bev_encoding_matches_z_zero():
    bev = encode_position_2d_bev(5.0, 3.0, PE_DIM)
    full = encode_position(Vec3(5.0, 3.0, 0.0), PE_DIM)
    assert bev.values is not None and full.values is not None
    assert np.allclose(bev.values, full.values, atol=1e-12)


def test_invalid_dimensions_return_null(capsys):
    for bad_dim in (0, -6, 10, 14, 50):
        pe = encode_position(Vec3(1.0, 1.0, 1.0), bad_dim)
        assert pe.values is None
        assert pe.dim == 0
        assert validate_pe_result(pe) is False
    err = capsys.readouterr().err
    assert "[PE] Error:" in err


def test_configurable_valid_dimensions():
    for dim in (6, 24, 48, 96, 192):
        pe = encode_position(Vec3(3.0, -4.0, 1.0), dim)
        assert pe.values is not None
        assert len(pe.values) == dim
        assert pe.dim == dim


def test_double_free_safety():
    pe = encode_position(Vec3(3.0, 4.0, 0.0), PE_DIM)
    pe_result_free(pe)
    pe_result_free(pe)
    assert pe.values is None
    assert pe.dim == 0


def test_pe_encode_scene_prints_all(capsys):
    scene = get_scene_demo()
    pe_encode_scene(scene)
    out = capsys.readouterr().out
    assert "[3] POSITIONAL ENCODING  (3D sine-cosine, dim=48)" in out
    assert "Object 4 (Truck):" in out
