"""
spatial_reasoning.py — Spatial Relationship Analysis Module

SpaceDrive-Py: 3D Spatial Awareness and Autonomous Trajectory Planning in Python
Migrated from SpaceDrive-C (spatial_reasoning.h / spatial_reasoning.c).
"""

from dataclasses import dataclass, field
from enum import IntEnum
import math
from typing import List, Optional

from config import PE_DIM
from input.input_handler import Scene, Vec3
from spatial.positional_encoding import encode_position, pe_result_free


class Direction(IntEnum):
    """8-way directional classification relative to the ego vehicle."""

    DIR_AHEAD = 0
    DIR_AHEAD_LEFT = 1
    DIR_AHEAD_RIGHT = 2
    DIR_LEFT = 3
    DIR_RIGHT = 4
    DIR_BEHIND = 5
    DIR_BEHIND_LEFT = 6
    DIR_BEHIND_RIGHT = 7
    DIR_SAME = 8


@dataclass
class ObjectAnalysis:
    """Analysis result for a single surrounding object."""

    object_index: int = 0
    distance: float = 0.0
    relative_pos: Vec3 = field(default_factory=Vec3)
    direction: Direction = Direction.DIR_SAME
    in_safety_zone: int = 0
    proximity_rank: int = 0


@dataclass
class SpatialReport:
    """Full spatial analysis of the entire scene."""

    analyses: List[ObjectAnalysis] = field(default_factory=list)
    num_analyses: int = 0
    num_in_safety_zone: int = 0
    ranked_indices: List[int] = field(default_factory=list)


_DIRECTION_NAMES = {
    Direction.DIR_AHEAD: "Ahead",
    Direction.DIR_AHEAD_LEFT: "Ahead-Left",
    Direction.DIR_AHEAD_RIGHT: "Ahead-Right",
    Direction.DIR_LEFT: "Left",
    Direction.DIR_RIGHT: "Right",
    Direction.DIR_BEHIND: "Behind",
    Direction.DIR_BEHIND_LEFT: "Behind-Left",
    Direction.DIR_BEHIND_RIGHT: "Behind-Right",
    Direction.DIR_SAME: "Same Position",
}


def vec3_distance(a: Vec3, b: Vec3) -> float:
    """Euclidean distance between two Vec3 points."""
    dx = b.x - a.x
    dy = b.y - a.y
    dz = b.z - a.z
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def vec3_subtract(b: Vec3, a: Vec3) -> Vec3:
    """Returns b - a component-wise."""
    return Vec3(b.x - a.x, b.y - a.y, b.z - a.z)


def classify_direction(rel: Vec3) -> Direction:
    """
    8-way directional label from a relative offset.
    Preserves the exact thresholding strategy from spatial_reasoning.c:
      - dist_xy < 0.01 -> DIR_SAME
      - cone_thresh = 0.577 * |rel.x| (tan(30 deg))
      - Preserves the exact (|rel.y| <= cone_thresh or |rel.x| < 0.01) logic
        from the C implementation.
    """
    dist_xy = math.sqrt(rel.x * rel.x + rel.y * rel.y)
    if dist_xy < 0.01:
        return Direction.DIR_SAME

    cone_thresh = 0.577 * abs(rel.x)

    if rel.x >= 0:
        if abs(rel.y) <= cone_thresh or abs(rel.x) < 0.01:
            return Direction.DIR_AHEAD
        elif rel.y > 0:
            return Direction.DIR_AHEAD_LEFT
        else:
            return Direction.DIR_AHEAD_RIGHT
    else:
        if abs(rel.y) <= cone_thresh or abs(rel.x) < 0.01:
            return Direction.DIR_BEHIND
        elif rel.y > 0:
            return Direction.DIR_BEHIND_LEFT
        else:
            return Direction.DIR_BEHIND_RIGHT


def direction_name(d: Direction) -> str:
    """Returns a human-readable string for a Direction."""
    try:
        key = Direction(d)
    except ValueError:
        return "Unknown"
    return _DIRECTION_NAMES.get(key, "Unknown")


def analyse_scene(scene: Optional[Scene]) -> Optional[SpatialReport]:
    """
    Performs full spatial analysis and returns a SpatialReport.
    Uses the ego vehicle's safety_radius for zone checks and ranks objects
    by Euclidean proximity (closest first).
    """
    if scene is None:
        return None

    report = SpatialReport(
        analyses=[],
        num_analyses=scene.num_objects,
        num_in_safety_zone=0,
        ranked_indices=[],
    )

    for i, obj in enumerate(scene.objects):
        rel = vec3_subtract(obj.position, scene.ego.position)
        dist = vec3_distance(obj.position, scene.ego.position)
        direction = classify_direction(rel)
        in_zone = 1 if dist < scene.ego.safety_radius else 0
        if in_zone:
            report.num_in_safety_zone += 1

        report.analyses.append(
            ObjectAnalysis(
                object_index=i,
                distance=dist,
                relative_pos=rel,
                direction=direction,
                in_safety_zone=in_zone,
                proximity_rank=0,
            )
        )

    # Sort indices by ascending distance (stable sort matching C bubble sort tie order)
    report.ranked_indices = sorted(
        range(scene.num_objects),
        key=lambda idx: report.analyses[idx].distance,
    )

    for rank, idx in enumerate(report.ranked_indices):
        report.analyses[idx].proximity_rank = rank + 1

    return report


def print_spatial_report(scene: Optional[Scene], report: Optional[SpatialReport]) -> None:
    """Prints the spatial analysis to stdout, including direction, distance, and PE snippet."""
    if scene is None or report is None:
        return

    print("\n[2] SPATIAL ANALYSIS")
    print("    (Rule-based directional classification from (ΔX,ΔY,ΔZ))")
    print("    Coordinate convention: +X=forward, -X=backward, +Y=left, -Y=right\n")

    if report.num_analyses == 0:
        print("    No surrounding objects detected.")
        return

    print(
        f"  {'Rank':<4}  {'Object':<14}  {'Dist(m)':>8}  {'ΔX':>8}  {'ΔY':>8}  "
        f"{'ΔZ':>8}  {'Direction':<14}  {'Safety':<6}  PE(first 4 vals)"
    )
    print(
        f"  {'----':<4}  {'--------------':<14}  {'-------':>8}  {'------':>8}  "
        f"{'------':>8}  {'------':>8}  {'--------------':<14}  {'------':<6}  ----"
    )

    for idx in report.ranked_indices:
        a = report.analyses[idx]
        o = scene.objects[idx]

        pe = encode_position(o.position, PE_DIM)
        if pe.values is not None and pe.dim >= 4:
            pe_str = f"[{pe.values[0]:+.3f} {pe.values[1]:+.3f} {pe.values[2]:+.3f} {pe.values[3]:+.3f}]"
        else:
            pe_str = "N/A"
        pe_result_free(pe)

        safety_str = "⚠ NEAR" if a.in_safety_zone else "OK"
        print(
            f"  {a.proximity_rank:<4}  {o.name:<14}  {a.distance:8.2f}  "
            f"{a.relative_pos.x:8.2f}  {a.relative_pos.y:8.2f}  {a.relative_pos.z:8.2f}  "
            f"{direction_name(a.direction):<14}  {safety_str:<6}  {pe_str}"
        )

    print(f"\n  Objects in safety zone (< {scene.ego.safety_radius:.1f} m): {report.num_in_safety_zone}")

    if report.num_analyses > 0:
        closest_idx = report.ranked_indices[0]
        print(
            f"  Closest object: {scene.objects[closest_idx].name} "
            f"at {report.analyses[closest_idx].distance:.2f} m "
            f"({direction_name(report.analyses[closest_idx].direction)})"
        )
