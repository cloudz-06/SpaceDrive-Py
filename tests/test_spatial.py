"""
test_spatial.py — Unit tests for spatial/spatial_reasoning.py
"""

import math

from input.input_handler import get_scene_demo, Vec3
from spatial.spatial_reasoning import (
    Direction,
    analyse_scene,
    classify_direction,
    direction_name,
    print_spatial_report,
    vec3_distance,
    vec3_subtract,
)


def test_vec3_operations():
    a = Vec3(1.0, 2.0, 3.0)
    b = Vec3(4.0, 6.0, 3.0)
    assert math.isclose(vec3_distance(a, b), 5.0, abs_tol=1e-12)
    diff = vec3_subtract(b, a)
    assert diff == Vec3(3.0, 4.0, 0.0)


def test_classify_direction_all_sectors():
    assert classify_direction(Vec3(0.0, 0.0, 0.0)) == Direction.DIR_SAME
    assert classify_direction(Vec3(10.0, 0.0, 0.0)) == Direction.DIR_AHEAD
    assert classify_direction(Vec3(10.0, 2.0, 0.0)) == Direction.DIR_AHEAD  # within 30 deg cone
    assert classify_direction(Vec3(4.0, 5.0, 0.0)) == Direction.DIR_AHEAD_LEFT
    assert classify_direction(Vec3(4.0, -5.0, 0.0)) == Direction.DIR_AHEAD_RIGHT
    assert classify_direction(Vec3(-10.0, 0.0, 0.0)) == Direction.DIR_BEHIND
    assert classify_direction(Vec3(-4.0, 5.0, 0.0)) == Direction.DIR_BEHIND_LEFT
    assert classify_direction(Vec3(-4.0, -5.0, 0.0)) == Direction.DIR_BEHIND_RIGHT


def test_direction_names():
    assert direction_name(Direction.DIR_AHEAD) == "Ahead"
    assert direction_name(Direction.DIR_AHEAD_LEFT) == "Ahead-Left"
    assert direction_name(Direction.DIR_AHEAD_RIGHT) == "Ahead-Right"
    assert direction_name(Direction.DIR_LEFT) == "Left"
    assert direction_name(Direction.DIR_RIGHT) == "Right"
    assert direction_name(Direction.DIR_BEHIND) == "Behind"
    assert direction_name(Direction.DIR_BEHIND_LEFT) == "Behind-Left"
    assert direction_name(Direction.DIR_BEHIND_RIGHT) == "Behind-Right"
    assert direction_name(Direction.DIR_SAME) == "Same Position"


def test_analyse_demo_scene_ranking_and_safety():
    scene = get_scene_demo()
    report = analyse_scene(scene)
    assert report is not None
    assert report.num_analyses == 4
    # Pedestrian (4.12m) < Car (5.00m) < Cone (5.41m) < Truck (8.14m)
    assert report.ranked_indices == [1, 0, 2, 3]
    assert report.num_in_safety_zone == 3
    assert report.analyses[1].proximity_rank == 1
    assert math.isclose(report.analyses[1].distance, math.sqrt(17.0), abs_tol=1e-9)
    assert report.analyses[3].in_safety_zone == 0


def test_print_spatial_report(capsys):
    scene = get_scene_demo()
    report = analyse_scene(scene)
    print_spatial_report(scene, report)
    out = capsys.readouterr().out
    assert "[2] SPATIAL ANALYSIS" in out
    assert "Objects in safety zone (< 8.0 m): 3" in out
    assert "Closest object: Pedestrian at 4.12 m (Ahead)" in out
