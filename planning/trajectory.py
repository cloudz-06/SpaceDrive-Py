"""
trajectory.py — Trajectory Generation Module

SpaceDrive-Py: 3D Spatial Awareness and Autonomous Trajectory Planning in Python
Migrated from SpaceDrive-C (trajectory.h / trajectory.c).

Generates 5 candidate kinematic trajectories starting from ego.position,
with NUM_WAYPOINTS (8) waypoints spaced STEP_FORWARD (2.0 m) apart along +X.
Each waypoint is encoded with the BEV positional encoding (Z forced to 0).
"""

from dataclasses import dataclass, field
from enum import IntEnum
import sys
from typing import List, Optional

from config import (
    MAX_NAME_LEN,
    NUM_CANDIDATES,
    NUM_WAYPOINTS,
    PE_DIM,
    STEP_FORWARD,
    STEP_LATERAL_SLIGHT,
    STEP_LATERAL_STRONG,
)
from input.input_handler import EgoVehicle, Vec3
from spatial.positional_encoding import PEResult, encode_position_2d_bev, pe_result_free
from spatial.spatial_reasoning import vec3_distance


class TrajectoryType(IntEnum):
    """The manoeuvre intent of a candidate path."""

    TRAJ_STRAIGHT = 0
    TRAJ_SLIGHT_LEFT = 1
    TRAJ_STRONG_LEFT = 2
    TRAJ_SLIGHT_RIGHT = 3
    TRAJ_STRONG_RIGHT = 4


@dataclass
class Waypoint:
    """A single point on a trajectory with its BEV positional encoding vector."""

    position: Vec3 = field(default_factory=Vec3)
    pe: PEResult = field(default_factory=PEResult)


@dataclass
class Trajectory:
    """A complete candidate path."""

    id: int = 0
    type: TrajectoryType = TrajectoryType.TRAJ_STRAIGHT
    label: str = "Straight"
    waypoints: List[Waypoint] = field(default_factory=list)
    num_waypoints: int = 0
    total_length: float = 0.0


@dataclass
class TrajectorySet:
    """All generated candidate trajectories."""

    candidates: List[Trajectory] = field(default_factory=list)
    num_candidates: int = 0
    origin: Vec3 = field(default_factory=Vec3)


_TRAJECTORY_LABELS = {
    TrajectoryType.TRAJ_STRAIGHT: "Straight",
    TrajectoryType.TRAJ_SLIGHT_LEFT: "Slight Left",
    TrajectoryType.TRAJ_STRONG_LEFT: "Strong Left",
    TrajectoryType.TRAJ_SLIGHT_RIGHT: "Slight Right",
    TrajectoryType.TRAJ_STRONG_RIGHT: "Strong Right",
}


def trajectory_type_label(traj_type: TrajectoryType) -> str:
    """Returns a readable label for a TrajectoryType."""
    try:
        key = TrajectoryType(traj_type)
    except ValueError:
        return "Unknown"
    return _TRAJECTORY_LABELS.get(key, "Unknown")


def _build_trajectory(
    traj_id: int, traj_type: TrajectoryType, origin: Vec3, dy_step: float
) -> Optional[Trajectory]:
    """
    Populates a Trajectory for the given manoeuvre type.
    Waypoints are spaced STEP_FORWARD m apart in X, dy_step m per step in Y,
    and kept at origin.z in Z. Each waypoint is encoded using BEV PE (Z=0).
    """
    label = trajectory_type_label(traj_type)[: MAX_NAME_LEN - 1]
    waypoints: List[Waypoint] = []
    total_length = 0.0
    prev = origin

    for k in range(NUM_WAYPOINTS):
        step = float(k + 1)
        x = origin.x + STEP_FORWARD * step
        y = origin.y + dy_step * step
        z = origin.z

        pos = Vec3(x, y, z)
        pe = encode_position_2d_bev(x, y, PE_DIM)
        if pe.values is None:
            for wp in waypoints:
                pe_result_free(wp.pe)
            return None

        waypoints.append(Waypoint(position=pos, pe=pe))
        total_length += vec3_distance(pos, prev)
        prev = pos

    return Trajectory(
        id=traj_id,
        type=traj_type,
        label=label,
        waypoints=waypoints,
        num_waypoints=NUM_WAYPOINTS,
        total_length=total_length,
    )


def generate_trajectories(ego: Optional[EgoVehicle]) -> Optional[TrajectorySet]:
    """
    Generates NUM_CANDIDATES trajectories starting from ego.position.
    All waypoints are encoded using the BEV positional encoding module.
    Returns TrajectorySet on success, None on failure.
    """
    if ego is None:
        return None

    specs = [
        (TrajectoryType.TRAJ_STRAIGHT, 0.0),
        (TrajectoryType.TRAJ_SLIGHT_LEFT, +STEP_LATERAL_SLIGHT),
        (TrajectoryType.TRAJ_STRONG_LEFT, +STEP_LATERAL_STRONG),
        (TrajectoryType.TRAJ_SLIGHT_RIGHT, -STEP_LATERAL_SLIGHT),
        (TrajectoryType.TRAJ_STRONG_RIGHT, -STEP_LATERAL_STRONG),
    ]

    candidates: List[Trajectory] = []
    for i, (traj_type, dy_step) in enumerate(specs):
        traj = _build_trajectory(i + 1, traj_type, ego.position, dy_step)
        if traj is None:
            print(f"[TRAJ] Error generating trajectory {i + 1}.", file=sys.stderr)
            for built in candidates:
                for wp in built.waypoints:
                    pe_result_free(wp.pe)
            return None
        candidates.append(traj)

    return TrajectorySet(
        candidates=candidates,
        num_candidates=NUM_CANDIDATES,
        origin=ego.position,
    )


def free_trajectory_set(tset: Optional[TrajectorySet]) -> None:
    """Releases all PE allocations inside a TrajectorySet (preserves C API semantics)."""
    if tset is None:
        return
    for traj in tset.candidates:
        for wp in traj.waypoints:
            pe_result_free(wp.pe)


def print_trajectory_set(tset: Optional[TrajectorySet]) -> None:
    """Prints all trajectories and their waypoints."""
    if tset is None:
        return

    print("\n[4] TRAJECTORY GENERATION")
    print("    Rule-based kinematic planner — NOT the SpaceDrive PE decoder.")
    print(
        f"    Origin: ({tset.origin.x:.2f}, {tset.origin.y:.2f}, {tset.origin.z:.2f}), "
        f"Waypoints: {NUM_WAYPOINTS}, Step: {STEP_FORWARD:.1f} m\n"
    )

    for t in tset.candidates:
        print(f"  Path {t.id}: {t.label:<14}  (len={t.total_length:.2f} m)")
        print(f"    {'WP#':<4}  {'X(m)':>8}  {'Y(m)':>8}  {'Z(m)':>8}   BEV-PE[0..3]")
        for k, wp in enumerate(t.waypoints):
            if wp.pe.values is not None and wp.pe.dim >= 4:
                pe_str = (
                    f"[{wp.pe.values[0]:+.3f} {wp.pe.values[1]:+.3f} "
                    f"{wp.pe.values[2]:+.3f} {wp.pe.values[3]:+.3f}]"
                )
            else:
                pe_str = "N/A"
            wp_label = f"WP{k + 1}"
            print(
                f"    {wp_label:<4}  {wp.position.x:8.2f}  {wp.position.y:8.2f}  "
                f"{wp.position.z:8.2f}   {pe_str}"
            )
        print()
