"""
planning package — Trajectory generation, collision checking, and path scoring/selection.
"""

from .collision import (
    CollisionReport,
    TrajectoryEval,
    TrajectoryStatus,
    check_trajectory_collision,
    closest_point_on_segment,
)
from .trajectory import (
    Trajectory,
    TrajectorySet,
    TrajectoryType,
    Waypoint,
    free_trajectory_set,
    generate_trajectories,
    print_trajectory_set,
    trajectory_type_label,
)
from .trajectory_selection import (
    evaluate_all_trajectories,
    print_collision_report,
    score_trajectory,
    select_best_trajectory,
)

__all__ = [
    "TrajectoryType",
    "Waypoint",
    "Trajectory",
    "TrajectorySet",
    "trajectory_type_label",
    "generate_trajectories",
    "free_trajectory_set",
    "print_trajectory_set",
    "TrajectoryStatus",
    "TrajectoryEval",
    "CollisionReport",
    "closest_point_on_segment",
    "check_trajectory_collision",
    "score_trajectory",
    "evaluate_all_trajectories",
    "select_best_trajectory",
    "print_collision_report",
]
