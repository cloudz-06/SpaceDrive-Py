"""
positional_encoding.py — 3D Sine-Cosine Positional Encoding

SpaceDrive-Py: 3D Spatial Awareness and Autonomous Trajectory Planning in Python
Migrated from SpaceDrive-C (positional_encoding.h / positional_encoding.c).

Implements the exact 3D Positional Encoding described in Section 3.1 of:
  "SpaceDrive: Infusing Spatial Awareness into VLM-based Autonomous Driving"
  (Li et al., CVPR 2026)

Formula:
  For axis a in {x, y, z}, sub-dimension index i (0 ... d_a/2 - 1):
    PE_a(p, 2i)   = sin( p / PE_BASE^(2i / d_a) )
    PE_a(p, 2i+1) = cos( p / PE_BASE^(2i / d_a) )

  PE(x, y, z) = [ PE_x(x) || PE_y(y) || PE_z(z) ]
  where PE_BASE = 10000.0 (preserved identically from SpaceDrive-C).
"""

from dataclasses import dataclass
import sys
from typing import Optional

import numpy as np

from config import PE_BASE, PE_DIM, PE_PRINT_MAX
from input.input_handler import Scene, Vec3


@dataclass
class PEResult:
    """Holds the positional encoding vector for a single 3D point."""

    values: Optional[np.ndarray] = None
    dim: int = 0


def _encode_axis(p: float, d_a: int) -> np.ndarray:
    """
    Computes the sine-cosine encoding of scalar coordinate p using d_a dimensions.

    Parameters:
      p   -- scalar coordinate value (meters)
      d_a -- number of dimensions for this axis (must be even, >= 2)
    """
    indices = np.arange(d_a, dtype=np.int64)
    pairs = indices // 2
    exponents = (2.0 * pairs) / float(d_a)
    divisors = np.power(PE_BASE, exponents)
    angles = float(p) / divisors

    out = np.empty(d_a, dtype=np.float64)
    out[0::2] = np.sin(angles[0::2])
    out[1::2] = np.cos(angles[1::2])
    return out


def encode_position(pos: Vec3, total_dim: int = PE_DIM) -> PEResult:
    """
    Computes the 3D positional encoding for a Vec3.

    Parameters:
      pos       -- the 3D coordinate to encode
      total_dim -- total encoding dimension (must be a positive multiple of 6)

    Returns PEResult(values=None, dim=0) if total_dim is invalid.
    """
    if total_dim <= 0 or total_dim % 6 != 0:
        print(
            f"[PE] Error: total_dim ({total_dim}) must be a positive multiple of 6.",
            file=sys.stderr,
        )
        return PEResult(values=None, dim=0)

    d_a = total_dim // 3
    values = np.concatenate(
        [
            _encode_axis(pos.x, d_a),
            _encode_axis(pos.y, d_a),
            _encode_axis(pos.z, d_a),
        ]
    )
    return PEResult(values=values, dim=total_dim)


def encode_position_2d_bev(x: float, y: float, total_dim: int = PE_DIM) -> PEResult:
    """
    Convenience wrapper for Bird's-Eye-View trajectory waypoints where Z = 0.
    Internally calls encode_position with pos.z = 0.0.
    """
    return encode_position(Vec3(x, y, 0.0), total_dim)


def pe_result_free(result: Optional[PEResult]) -> None:
    """
    Clears the array reference held by a PEResult (preserves C API semantics;
    safe to call multiple times or with values=None).
    """
    if result is None:
        return
    result.values = None
    result.dim = 0


def print_pe_result(pos: Vec3, result: Optional[PEResult]) -> None:
    """Prints the first min(PE_PRINT_MAX, result.dim) values of the encoding."""
    if result is None or result.values is None:
        print("  [PE] (unavailable)")
        return

    show = min(result.dim, PE_PRINT_MAX)
    print(f"  PE({pos.x:.2f}, {pos.y:.2f}, {pos.z:.2f}) [showing {show} / {result.dim} values]:")
    line_parts = ["  "]
    for i in range(show):
        line_parts.append(f"{result.values[i]:+.4f} ")
        if (i + 1) % 6 == 0 and (i + 1) < show:
            line_parts.append("\n  ")
    print("".join(line_parts))


def validate_pe_result(result: Optional[PEResult]) -> bool:
    """Returns True if all values in result are finite, False otherwise."""
    if result is None or result.values is None or result.dim <= 0:
        return False
    return bool(np.all(np.isfinite(result.values)))


def pe_encode_scene(scene: Optional[Scene]) -> None:
    """Encodes every object and the ego vehicle in the given Scene and prints a summary."""
    if scene is None:
        return

    print(f"\n[3] POSITIONAL ENCODING  (3D sine-cosine, dim={PE_DIM})")
    print(
        "    Formula: PE_a(p,2i) = sin(p / 10000^(2i/d_a)),  "
        "PE_a(p,2i+1) = cos(p / 10000^(2i/d_a))"
    )
    print(f"    d_a = {PE_DIM // 3} per axis (X/Y/Z each get equal share)\n")

    print("  Ego Vehicle:")
    ego_pe = encode_position(scene.ego.position, PE_DIM)
    print_pe_result(scene.ego.position, ego_pe)
    pe_result_free(ego_pe)

    for i, obj in enumerate(scene.objects):
        print(f"  Object {i + 1} ({obj.name}):")
        pe = encode_position(obj.position, PE_DIM)
        print_pe_result(obj.position, pe)
        pe_result_free(pe)
