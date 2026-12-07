"""
collision.py — Geometric Collision Detection Module

SpaceDrive-Py: 3D Spatial Awareness and Autonomous Trajectory Planning in Python
Migrated from SpaceDrive-C (collision.h / collision.c geometric collision checks).

Implements:
  - closest_point_on_segment: parametric projection clamped to [0, 1]
  - check_trajectory_collision: two-level (waypoint + segment) geometric check
"""

from dataclasses import dataclass, field
from enum import IntEnum
import sys
from typing import List, Optional

from config import COLLISION_MARGIN, EMPTY_ROAD_CLEARANCE
from input.input_handler import Scene, Vec3
from planning.trajectory import Trajectory
from spatial.spatial_reasoning import vec3_distance


class TrajectoryStatus(IntEnum):
    """Collision evaluation result for one trajectory."""

    STATUS_SAFE = 0
    STATUS_COLLISION_RISK = 1


@dataclass
class TrajectoryEval:
    """Evaluation result for a single candidate trajectory."""

    trajectory_id: int = 0
    status: TrajectoryStatus = TrajectoryStatus.STATUS_SAFE
    min_clearance: float = sys.float_info.max
    score: float = 0.0
    blocking_obj_idx: int = -1


@dataclass
class CollisionReport:
    """Evaluation results for all candidate trajectories."""

    evals: List[TrajectoryEval] = field(default_factory=list)
    num_evals: int = 0
    selected_id: int = -1
    num_safe: int = 0


def closest_point_on_segment(a: Vec3, b: Vec3, p: Vec3) -> Vec3:
    """
    Returns the closest point Q on segment [a, b] to point p using
    parametric projection:
      t = dot(AP, AB) / dot(AB, AB), clamped to [0, 1]
      Q = a + t * (b - a)
    """
    ab_x = b.x - a.x
    ab_y = b.y - a.y
    ab_z = b.z - a.z

    ap_x = p.x - a.x
    ap_y = p.y - a.y
    ap_z = p.z - a.z

    ab_sq = ab_x * ab_x + ab_y * ab_y + ab_z * ab_z
    if ab_sq < 1e-12:
        return Vec3(a.x, a.y, a.z)

    t = (ap_x * ab_x + ap_y * ab_y + ap_z * ab_z) / ab_sq
    if t < 0.0:
        t = 0.0
    elif t > 1.0:
        t = 1.0

    return Vec3(a.x + t * ab_x, a.y + t * ab_y, a.z + t * ab_z)


def check_trajectory_collision(
    traj: Optional[Trajectory],
    scene: Optional[Scene],
    eval_out: Optional[TrajectoryEval] = None,
) -> TrajectoryStatus:
    """
    Evaluates one trajectory against all scene objects.
    Populates eval_out.min_clearance and eval_out.blocking_obj_idx.
    Preserves the exact early-return order of SpaceDrive-C collision.c:
      - Loops over objects in scene.objects
      - First tests all waypoints individually, returning immediately if d < threshold
      - Then tests all consecutive segments [k, k+1], returning immediately if d < threshold
    """
    if traj is None or scene is None:
        if eval_out is not None:
            eval_out.status = TrajectoryStatus.STATUS_COLLISION_RISK
        return TrajectoryStatus.STATUS_COLLISION_RISK

    target = eval_out if eval_out is not None else TrajectoryEval(trajectory_id=traj.id)
    target.min_clearance = sys.float_info.max
    target.blocking_obj_idx = -1

    ego_radius = scene.ego.bbox.half_width if scene.ego.bbox.half_width > 0.0 else 0.75

    for o_idx, obj in enumerate(scene.objects):
        threshold = ego_radius + obj.radius + COLLISION_MARGIN

        # 1. Waypoint checks
        for wp in traj.waypoints:
            d = vec3_distance(wp.position, obj.position)
            if d < target.min_clearance:
                target.min_clearance = d
                target.blocking_obj_idx = o_idx
            if d < threshold:
                target.status = TrajectoryStatus.STATUS_COLLISION_RISK
                return TrajectoryStatus.STATUS_COLLISION_RISK

        # 2. Segment checks between consecutive waypoints
        for k in range(traj.num_waypoints - 1):
            a = traj.waypoints[k].position
            b = traj.waypoints[k + 1].position
            q = closest_point_on_segment(a, b, obj.position)
            d = vec3_distance(q, obj.position)
            if d < target.min_clearance:
                target.min_clearance = d
                target.blocking_obj_idx = o_idx
            if d < threshold:
                target.status = TrajectoryStatus.STATUS_COLLISION_RISK
                return TrajectoryStatus.STATUS_COLLISION_RISK

    if target.min_clearance >= sys.float_info.max - 1.0:
        target.min_clearance = EMPTY_ROAD_CLEARANCE

    target.status = TrajectoryStatus.STATUS_SAFE
    return TrajectoryStatus.STATUS_SAFE
