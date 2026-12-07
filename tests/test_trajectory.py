"""
test_trajectory.py — Unit tests for planning/trajectory.py
"""

import math
import numpy as np

from config import NUM_CANDIDATES, NUM_WAYPOINTS, PE_DIM, STEP_FORWARD, STEP_LATERAL_SLIGHT, STEP_LATERAL_STRONG
from input.input_handler import EgoVehicle, Vec3
from planning.trajectory import (
    TrajectoryType,
    free_trajectory_set,
    generate_trajectories,
    trajectory_type_label,
)
from spatial.positional_encoding import encode_position_2d_bev


def test_trajectory_labels():
    assert trajectory_type_label(TrajectoryType.TRAJ_STRAIGHT) == "Straight"
    assert trajectory_type_label(TrajectoryType.TRAJ_SLIGHT_LEFT) == "Slight Left"
    assert trajectory_type_label(TrajectoryType.TRAJ_STRONG_LEFT) == "Strong Left"
    assert trajectory_type_label(TrajectoryType.TRAJ_SLIGHT_RIGHT) == "Slight Right"
    assert trajectory_type_label(TrajectoryType.TRAJ_STRONG_RIGHT) == "Strong Right"


def test_generate_trajectories_origin_and_waypoints():
    ego = EgoVehicle(position=Vec3(2.0, -1.0, 0.5))
    tset = generate_trajectories(ego)
    assert tset is not None
    assert tset.num_candidates == NUM_CANDIDATES
    assert len(tset.candidates) == NUM_CANDIDATES
    assert tset.origin == Vec3(2.0, -1.0, 0.5)

    expected_dy = [0.0, STEP_LATERAL_SLIGHT, STEP_LATERAL_STRONG, -STEP_LATERAL_SLIGHT, -STEP_LATERAL_STRONG]
    for idx, traj in enumerate(tset.candidates):
        assert traj.id == idx + 1
        assert traj.num_waypoints == NUM_WAYPOINTS
        assert len(traj.waypoints) == NUM_WAYPOINTS

        for k, wp in enumerate(traj.waypoints):
            step = k + 1
            assert math.isclose(wp.position.x, 2.0 + STEP_FORWARD * step, abs_tol=1e-12)
            assert math.isclose(wp.position.y, -1.0 + expected_dy[idx] * step, abs_tol=1e-12)
            assert math.isclose(wp.position.z, 0.5, abs_tol=1e-12)

            # BEV PE must match Z=0 encoding even when ego.position.z = 0.5
            expected_pe = encode_position_2d_bev(wp.position.x, wp.position.y, PE_DIM)
            assert wp.pe.values is not None and expected_pe.values is not None
            assert np.allclose(wp.pe.values, expected_pe.values, atol=1e-12)

    # Arc lengths match analytical lengths
    assert math.isclose(tset.candidates[0].total_length, 16.0, abs_tol=1e-9)
    assert math.isclose(
        tset.candidates[1].total_length,
        NUM_WAYPOINTS * math.hypot(STEP_FORWARD, STEP_LATERAL_SLIGHT),
        abs_tol=1e-9,
    )
    assert math.isclose(
        tset.candidates[2].total_length,
        NUM_WAYPOINTS * math.hypot(STEP_FORWARD, STEP_LATERAL_STRONG),
        abs_tol=1e-9,
    )

    free_trajectory_set(tset)
    assert tset.candidates[0].waypoints[0].pe.values is None
