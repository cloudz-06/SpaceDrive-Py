"""
test_collision.py — Unit tests & C-vs-Python Parity Validation for
planning/collision.py, planning/trajectory_selection.py, and all 8 scenarios.
"""

import math
from pathlib import Path
import re
import subprocess

from config import NUM_CANDIDATES
from examples.demo_scenarios import (
    SCENARIO_BUILDERS,
    build_scenario_all_blocked,
    build_scenario_car_ahead,
    build_scenario_empty_road,
    build_scenario_multiple_obstacles,
    build_scenario_obstacle_left,
    build_scenario_obstacle_right,
    build_scenario_pedestrian_crossing,
    build_scenario_z_coordinates,
    run_scenario,
)
from input.input_handler import BoundingBox, EgoVehicle, ObjectType, Scene, SceneObject, Vec3, get_scene_demo
from planning.collision import (
    TrajectoryEval,
    TrajectoryStatus,
    check_trajectory_collision,
    closest_point_on_segment,
)
from planning.trajectory import generate_trajectories
from planning.trajectory_selection import evaluate_all_trajectories, score_trajectory


def test_closest_point_on_segment():
    a, b = Vec3(0.0, 0.0, 0.0), Vec3(10.0, 0.0, 0.0)
    q_mid = closest_point_on_segment(a, b, Vec3(5.0, 3.0, 0.0))
    assert math.isclose(q_mid.x, 5.0, abs_tol=1e-9)
    assert math.isclose(q_mid.y, 0.0, abs_tol=1e-9)

    q_before = closest_point_on_segment(a, b, Vec3(-2.0, 1.0, 0.0))
    assert math.isclose(q_before.x, 0.0, abs_tol=1e-9)

    q_after = closest_point_on_segment(a, b, Vec3(15.0, 2.0, 0.0))
    assert math.isclose(q_after.x, 10.0, abs_tol=1e-9)

    # Degenerate segment A == B
    q_deg = closest_point_on_segment(a, a, Vec3(4.0, 3.0, 0.0))
    assert q_deg == a


def test_boundary_collision_threshold():
    # ego half_width = 1.0, obj radius = 0.5, margin = 0.1 -> threshold = 1.60 m
    ego = EgoVehicle(position=Vec3(0.0, 0.0, 0.0), bbox=BoundingBox(2.25, 1.0, 0.75))
    tset = generate_trajectories(ego)
    assert tset is not None

    # Distance = 1.59 < 1.60 -> COLLISION RISK
    scene_hit = Scene(
        ego=ego,
        objects=[SceneObject(ObjectType.OBJ_CONE, "Cone", Vec3(4.0, 1.59, 0.0), BoundingBox(), 0.5, 0)],
    )
    ev_hit = TrajectoryEval(trajectory_id=1)
    assert check_trajectory_collision(tset.candidates[0], scene_hit, ev_hit) == TrajectoryStatus.STATUS_COLLISION_RISK

    # Distance = 1.61 >= 1.60 -> SAFE
    scene_safe = Scene(
        ego=ego,
        objects=[SceneObject(ObjectType.OBJ_CONE, "Cone", Vec3(4.0, 1.61, 0.0), BoundingBox(), 0.5, 0)],
    )
    ev_safe = TrajectoryEval(trajectory_id=1)
    assert check_trajectory_collision(tset.candidates[0], scene_safe, ev_safe) == TrajectoryStatus.STATUS_SAFE


def test_scenario_outcomes_match_c():
    # 1. Empty road: all 5 safe, Straight selected, score = 56.800
    rep1 = run_scenario(build_scenario_empty_road(), "Empty", verbose=False)
    assert rep1.num_safe == NUM_CANDIDATES
    assert rep1.selected_id == 1
    assert math.isclose(rep1.evals[0].score, 56.800, abs_tol=1e-3)

    # 2. Car directly ahead (5,0,0), r=2.25 -> threshold=3.35 -> all paths blocked -> emergency stop
    rep2 = run_scenario(build_scenario_car_ahead(), "Car Ahead", verbose=False)
    assert rep2.num_safe == 0
    assert rep2.selected_id == -1

    # 3. Obstacle left (4, 2.0, 0), r=0.3 -> Path 1 Straight is SAFE (2.00 >= 1.40) and highest score (2.800)
    rep3 = run_scenario(build_scenario_obstacle_left(), "Left", verbose=False)
    assert rep3.num_safe == 3
    assert rep3.selected_id == 1
    assert math.isclose(rep3.evals[0].score, 2.800, abs_tol=1e-3)

    # 4. Obstacle right (4, -2.0, 0), r=1.0 -> threshold=2.10 -> Path 2 (Slight Left) selected (-31.563)
    rep4 = run_scenario(build_scenario_obstacle_right(), "Right", verbose=False)
    assert rep4.num_safe == 2
    assert rep4.selected_id == 2
    assert math.isclose(rep4.evals[1].score, -31.563, abs_tol=1e-3)

    # 5. Multiple obstacles -> emergency stop (-1)
    rep5 = run_scenario(build_scenario_multiple_obstacles(), "Multi", verbose=False)
    assert rep5.num_safe == 0
    assert rep5.selected_id == -1

    # 6. Pedestrian crossing -> Path 4 (Slight Right) selected (-36.377)
    rep6 = run_scenario(build_scenario_pedestrian_crossing(), "Ped", verbose=False)
    assert rep6.num_safe == 3
    assert rep6.selected_id == 4
    assert math.isclose(rep6.evals[3].score, -36.377, abs_tol=1e-3)

    # 7. All blocked -> emergency stop (-1)
    rep7 = run_scenario(build_scenario_all_blocked(), "All Blocked", verbose=False)
    assert rep7.num_safe == 0
    assert rep7.selected_id == -1

    # 8. Z coordinates (overpass Z=5, sunken cone Z=-2) -> Straight selected (score = 2.985)
    rep8 = run_scenario(build_scenario_z_coordinates(), "Z coords", verbose=False)
    assert rep8.num_safe == 5
    assert rep8.selected_id == 1
    assert math.isclose(rep8.evals[0].score, 2.985, abs_tol=1e-3)


def test_demo_scene_exact_selection():
    scene = get_scene_demo()
    rep = run_scenario(scene, "Demo", verbose=False)
    assert rep.selected_id == 2  # Slight Left
    assert rep.num_safe == 3
    assert math.isclose(rep.evals[1].min_clearance, 1.65, abs_tol=1e-2)
    assert math.isclose(rep.evals[1].score, -36.235, abs_tol=1e-3)


def test_unsafe_trajectory_score_is_zero():
    ego = EgoVehicle(position=Vec3(0, 0, 0), bbox=BoundingBox(2.25, 1.0, 0.75))
    tset = generate_trajectories(ego)
    assert tset is not None
    ev = TrajectoryEval(trajectory_id=1, status=TrajectoryStatus.STATUS_COLLISION_RISK, min_clearance=0.5)
    assert score_trajectory(tset.candidates[0], ev) == 0.0


def test_c_vs_python_full_parity():
    """
    Runs both SpaceDrive-C/spacedrive.exe --all and SpaceDrive-Py/main.py --all
    and asserts exact agreement on every numerical output, PE snippet, distance,
    collision status, clearance, score, and selected path across all 8 scenarios.
    """
    py_root = Path(__file__).resolve().parent.parent
    c_exe = py_root.parent / "SpaceDrive-C" / "spacedrive.exe"
    if not c_exe.exists():
        return

    c_proc = subprocess.run([str(c_exe), "--all"], capture_output=True, text=True, encoding="utf-8")
    import sys

    py_proc = subprocess.run(
        [sys.executable, str(py_root / "main.py"), "--all"],
        cwd=str(py_root),
        capture_output=True,
        text=True,
        encoding="utf-8",
    )

    assert c_proc.returncode == 0
    assert py_proc.returncode == 0

    c_lines = [line.rstrip() for line in c_proc.stdout.splitlines()]
    py_lines = [line.rstrip() for line in py_proc.stdout.splitlines()]
    assert len(c_lines) == len(py_lines)

    non_brand_diffs = []
    for idx, (cl, pl) in enumerate(zip(c_lines, py_lines), start=1):
        if cl == pl:
            continue
        # Expected branding and UTF-8 column-width header diffs only
        if "SPACEDRIVE-C" in cl and "SPACEDRIVE-PY" in pl:
            continue
        if "SpaceDrive-C" in cl and "SpaceDrive-Py" in pl:
            continue
        if cl.strip().startswith("Rank  Object") and pl.strip().startswith("Rank  Object"):
            continue
        non_brand_diffs.append((idx, cl, pl))

    assert non_brand_diffs == [], f"Unexpected C vs Python diffs: {non_brand_diffs}"
