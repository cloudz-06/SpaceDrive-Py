"""
trajectory_selection.py — Trajectory Scoring, Evaluation, and Selection

SpaceDrive-Py: 3D Spatial Awareness and Autonomous Trajectory Planning in Python
Migrated from SpaceDrive-C (collision.h / collision.c scoring and selection).

Scoring formula (safe trajectories only):
  score = W_CLEARANCE  * min_clearance (capped at 20.0 m)
        - W_DEVIATION  * sum(|wp.y|)
        - W_LENGTH     * total_length
        + W_SMOOTHNESS * smoothness
"""

import math
import sys
from typing import Optional

from config import (
    COLLISION_MARGIN,
    EMPTY_ROAD_CLEARANCE,
    MAX_CLEARANCE_CAP,
    W_CLEARANCE,
    W_DEVIATION,
    W_LENGTH,
    W_SMOOTHNESS,
)
from input.input_handler import Scene
from planning.collision import (
    CollisionReport,
    TrajectoryEval,
    TrajectoryStatus,
    check_trajectory_collision,
)
from planning.trajectory import Trajectory, TrajectorySet


def score_trajectory(
    traj: Optional[Trajectory], eval_res: Optional[TrajectoryEval]
) -> float:
    """
    Computes the scoring metric for a SAFE trajectory.
    Returns 0.0 for unsafe trajectories or None inputs.
    """
    if traj is None or eval_res is None:
        return 0.0
    if eval_res.status != TrajectoryStatus.STATUS_SAFE:
        return 0.0

    # Metric 1: min_clearance capped at MAX_CLEARANCE_CAP (20.0 m)
    clearance = eval_res.min_clearance
    if clearance > MAX_CLEARANCE_CAP:
        clearance = MAX_CLEARANCE_CAP

    # Metric 2: lateral deviation (sum of |Y| across waypoints)
    lat_dev = sum(abs(wp.position.y) for wp in traj.waypoints)

    # Metric 3: total arc length
    length = traj.total_length

    # Metric 4: smoothness (negative sum of direction-change angles in XY)
    smoothness = 0.0
    for k in range(1, traj.num_waypoints - 1):
        d1x = traj.waypoints[k].position.x - traj.waypoints[k - 1].position.x
        d1y = traj.waypoints[k].position.y - traj.waypoints[k - 1].position.y
        d2x = traj.waypoints[k + 1].position.x - traj.waypoints[k].position.x
        d2y = traj.waypoints[k + 1].position.y - traj.waypoints[k].position.y

        n1 = math.sqrt(d1x * d1x + d1y * d1y)
        n2 = math.sqrt(d2x * d2x + d2y * d2y)
        if n1 > 1e-9 and n2 > 1e-9:
            cos_a = (d1x * d2x + d1y * d2y) / (n1 * n2)
            if cos_a > 1.0:
                cos_a = 1.0
            elif cos_a < -1.0:
                cos_a = -1.0
            smoothness -= abs(math.acos(cos_a))

    score = (
        W_CLEARANCE * clearance
        - W_DEVIATION * lat_dev
        - W_LENGTH * length
        + W_SMOOTHNESS * smoothness
    )
    return score


def evaluate_all_trajectories(
    tset: Optional[TrajectorySet],
    scene: Optional[Scene],
) -> Optional[CollisionReport]:
    """
    Runs collision checks and scoring for the entire TrajectorySet.
    Selects the best safe trajectory (highest score).
    Returns CollisionReport with selected_id = -1 if no safe trajectory exists.
    """
    if tset is None or scene is None:
        return None

    report = CollisionReport(
        evals=[],
        num_evals=tset.num_candidates,
        selected_id=-1,
        num_safe=0,
    )

    best_score = -sys.float_info.max
    best_id = -1

    for traj in tset.candidates:
        eval_item = TrajectoryEval(trajectory_id=traj.id)
        check_trajectory_collision(traj, scene, eval_item)

        if eval_item.status == TrajectoryStatus.STATUS_SAFE:
            eval_item.score = score_trajectory(traj, eval_item)
            report.num_safe += 1

            if eval_item.score > best_score:
                best_score = eval_item.score
                best_id = traj.id
        else:
            eval_item.score = 0.0

        report.evals.append(eval_item)

    report.selected_id = best_id
    return report


def select_best_trajectory(
    report: Optional[CollisionReport], tset: Optional[TrajectorySet]
) -> Optional[Trajectory]:
    """Returns the selected Trajectory object from tset, or None for emergency stop."""
    if report is None or tset is None or report.selected_id < 0:
        return None
    for traj in tset.candidates:
        if traj.id == report.selected_id:
            return traj
    return None


def print_collision_report(
    report: Optional[CollisionReport],
    tset: Optional[TrajectorySet],
    scene: Optional[Scene] = None,
) -> None:
    """Prints the collision analysis and recommended trajectory with waypoints."""
    if report is None or tset is None:
        return
    _ = scene  # preserved parameter parity with C API

    print("\n[5] COLLISION ANALYSIS")
    print(f"    Threshold = ego_radius + obj_radius + {COLLISION_MARGIN:.1f} m margin")
    print(
        "    Segment-level checks performed between every pair of "
        "consecutive waypoints.\n"
    )

    print(f"  {'Path':<8}  {'Label':<16}  {'Status':<14}  {'Min Clear.':>10}  Score")
    print(f"  {'--------':<8}  {'----------------':<16}  {'--------------':<14}  {'----------':>10}  -----")

    for i, e in enumerate(report.evals):
        status_str = "SAFE" if e.status == TrajectoryStatus.STATUS_SAFE else "COLLISION RISK"
        clr_str = "inf" if e.min_clearance >= EMPTY_ROAD_CLEARANCE else f"{e.min_clearance:.2f} m"
        score_str = f"{e.score:.3f}" if e.status == TrajectoryStatus.STATUS_SAFE else "N/A"
        selected_tag = "  ← SELECTED" if e.trajectory_id == report.selected_id else ""
        path_lbl = f"Path {e.trajectory_id:<3}"
        print(
            f"  {path_lbl:<8}  {tset.candidates[i].label:<16}  "
            f"{status_str:<14}  {clr_str:>10}  {score_str}{selected_tag}"
        )

    print("\n[6] RECOMMENDED TRAJECTORY")

    if report.selected_id < 0:
        print("  ⛔  No safe trajectory found.")
        print("      Recommend: emergency stop or requesting remote assistance.")
        print("  NOTE: This system does NOT guarantee real-world driving safety.")
        return

    sel = select_best_trajectory(report, tset)
    if sel is None:
        return

    print(f"  Selected Path: Path {sel.id} — {sel.label}")

    sel_eval = next(
        (e for e in report.evals if e.trajectory_id == report.selected_id), None
    )
    if sel_eval is not None:
        clr_str2 = (
            "inf (no obstacles)"
            if sel_eval.min_clearance >= EMPTY_ROAD_CLEARANCE
            else f"{sel_eval.min_clearance:.2f} m"
        )
        print("  Status        : SAFE")
        print(f"  Score         : {sel_eval.score:.3f}")
        print(f"  Min Clearance : {clr_str2}")
        print(f"  Total Length  : {sel.total_length:.2f} m")

    print("\n  Waypoints:")
    print(f"  {'WP#':<4}  {'X (m)':>9}  {'Y (m)':>9}  {'Z (m)':>9}")
    for k, wp in enumerate(sel.waypoints):
        p = wp.position
        wp_lbl = f"WP{k + 1}"
        print(f"  {wp_lbl:<4}  {p.x:9.3f}  {p.y:9.3f}  {p.z:9.3f}")

    print("\n  NOTE: Trajectory selection uses a deterministic scoring")
    print("        heuristic. This is NOT the neural decoder from SpaceDrive.")
