"""
demo_scenarios.py — Built-in Driving Scenarios (from SpaceDrive-C main.c)

Provides all 8 built-in test scenarios and the pipeline execution helper
matching SpaceDrive-C `--all`.
"""

import sys
from typing import Callable, List, Tuple

from config import (
    DEFAULT_EGO_HEIGHT,
    DEFAULT_EGO_LENGTH,
    DEFAULT_EGO_WIDTH,
    DEFAULT_SAFETY_RADIUS,
)
from input.input_handler import (
    BoundingBox,
    EgoVehicle,
    ObjectType,
    Scene,
    SceneObject,
    Vec3,
    print_scene_summary,
)
from planning.collision import CollisionReport
from planning.trajectory import free_trajectory_set, generate_trajectories, print_trajectory_set
from planning.trajectory_selection import evaluate_all_trajectories, print_collision_report
from spatial.positional_encoding import pe_encode_scene
from spatial.spatial_reasoning import analyse_scene, print_spatial_report


def _default_ego() -> EgoVehicle:
    return EgoVehicle(
        position=Vec3(0.0, 0.0, 0.0),
        heading=0.0,
        bbox=BoundingBox(
            DEFAULT_EGO_LENGTH / 2.0,
            DEFAULT_EGO_WIDTH / 2.0,
            DEFAULT_EGO_HEIGHT / 2.0,
        ),
        safety_radius=DEFAULT_SAFETY_RADIUS,
    )


def build_scenario_empty_road() -> Scene:
    """Scenario 1: Empty Road."""
    return Scene(ego=_default_ego(), objects=[])


def build_scenario_car_ahead() -> Scene:
    """Scenario 2: Vehicle Directly Ahead."""
    return Scene(
        ego=_default_ego(),
        objects=[
            SceneObject(
                ObjectType.OBJ_CAR,
                "Car",
                Vec3(5.0, 0.0, 0.0),
                BoundingBox(2.25, 1.0, 0.75),
                2.25,
                1,
            )
        ],
    )


def build_scenario_obstacle_left() -> Scene:
    """Scenario 3: Obstacle on the Left."""
    return Scene(
        ego=_default_ego(),
        objects=[
            SceneObject(
                ObjectType.OBJ_CONE,
                "Traffic Cone",
                Vec3(4.0, 2.0, 0.0),
                BoundingBox(0.2, 0.2, 0.3),
                0.3,
                0,
            )
        ],
    )


def build_scenario_obstacle_right() -> Scene:
    """Scenario 4: Obstacle on the Right."""
    return Scene(
        ego=_default_ego(),
        objects=[
            SceneObject(
                ObjectType.OBJ_BARRIER,
                "Barrier",
                Vec3(4.0, -2.0, 0.0),
                BoundingBox(1.0, 0.2, 0.5),
                1.0,
                0,
            )
        ],
    )


def build_scenario_multiple_obstacles() -> Scene:
    """Scenario 5: Multiple Surrounding Obstacles."""
    return Scene(
        ego=_default_ego(),
        objects=[
            SceneObject(
                ObjectType.OBJ_CAR,
                "Car 1",
                Vec3(5.0, 0.0, 0.0),
                BoundingBox(2.25, 1.0, 0.75),
                2.25,
                1,
            ),
            SceneObject(
                ObjectType.OBJ_TRUCK,
                "Truck",
                Vec3(8.0, 1.5, 0.0),
                BoundingBox(4.0, 1.2, 1.5),
                4.0,
                1,
            ),
            SceneObject(
                ObjectType.OBJ_CONE,
                "Cone",
                Vec3(3.0, -0.5, 0.0),
                BoundingBox(0.2, 0.2, 0.3),
                0.3,
                0,
            ),
        ],
    )


def build_scenario_pedestrian_crossing() -> Scene:
    """Scenario 6: Pedestrian Crossing Path."""
    return Scene(
        ego=_default_ego(),
        objects=[
            SceneObject(
                ObjectType.OBJ_PEDESTRIAN,
                "Pedestrian 1",
                Vec3(4.0, 0.3, 0.0),
                BoundingBox(0.3, 0.3, 0.9),
                0.5,
                1,
            ),
            SceneObject(
                ObjectType.OBJ_PEDESTRIAN,
                "Pedestrian 2",
                Vec3(6.0, -0.2, 0.0),
                BoundingBox(0.3, 0.3, 0.9),
                0.5,
                1,
            ),
        ],
    )


def build_scenario_all_blocked() -> Scene:
    """Scenario 7: All Candidate Trajectories Blocked."""
    ys = [-3.5, -2.0, -0.5, 1.0, 2.5]
    objs = [
        SceneObject(
            ObjectType.OBJ_CAR,
            "Car",
            Vec3(4.0, y, 0.0),
            BoundingBox(2.25, 1.0, 0.75),
            2.5,
            1,
        )
        for y in ys
    ]
    objs.append(
        SceneObject(
            ObjectType.OBJ_CAR,
            "Car",
            Vec3(8.0, 0.0, 0.0),
            BoundingBox(2.25, 1.0, 0.75),
            2.5,
            1,
        )
    )
    objs.append(
        SceneObject(
            ObjectType.OBJ_CAR,
            "Car",
            Vec3(8.0, 3.5, 0.0),
            BoundingBox(2.25, 1.0, 0.75),
            2.5,
            1,
        )
    )
    return Scene(ego=_default_ego(), objects=objs)


def build_scenario_z_coordinates() -> Scene:
    """Scenario 8: Objects at Different Z Coordinates."""
    return Scene(
        ego=_default_ego(),
        objects=[
            SceneObject(
                ObjectType.OBJ_BARRIER,
                "Overpass",
                Vec3(4.0, 0.0, 5.0),
                BoundingBox(1.0, 0.2, 0.5),
                3.0,
                0,
            ),
            SceneObject(
                ObjectType.OBJ_CONE,
                "Sunken Cone",
                Vec3(3.0, 0.5, -2.0),
                BoundingBox(0.2, 0.2, 0.3),
                0.3,
                0,
            ),
        ],
    )


SCENARIO_BUILDERS: List[Tuple[str, Callable[[], Scene]]] = [
    ("1. Empty Road", build_scenario_empty_road),
    ("2. Vehicle Directly Ahead", build_scenario_car_ahead),
    ("3. Obstacle on the Left", build_scenario_obstacle_left),
    ("4. Obstacle on the Right", build_scenario_obstacle_right),
    ("5. Multiple Surrounding Obstacles", build_scenario_multiple_obstacles),
    ("6. Pedestrian Crossing Path", build_scenario_pedestrian_crossing),
    ("7. All Candidate Trajectories Blocked", build_scenario_all_blocked),
    ("8. Objects at Different Z Coordinates", build_scenario_z_coordinates),
]


def run_scenario(scene: Scene, scenario_name: str, verbose: bool = True) -> CollisionReport:
    """Executes the full SpaceDrive-Py pipeline on a prepared Scene."""
    if verbose:
        print("\n\n=========================================")
        print(f"  SCENARIO: {scenario_name}")
        print("=========================================")
        print_scene_summary(scene)

    spatial = analyse_scene(scene)
    if verbose:
        print_spatial_report(scene, spatial)
        pe_encode_scene(scene)

    tset = generate_trajectories(scene.ego)
    if tset is None:
        print("  [!] Trajectory generation failed.", file=sys.stderr)
        return CollisionReport()

    if verbose:
        print_trajectory_set(tset)

    creport = evaluate_all_trajectories(tset, scene)
    if verbose:
        print_collision_report(creport, tset, scene)

    free_trajectory_set(tset)
    return creport if creport is not None else CollisionReport()


def run_all_scenarios() -> None:
    """Runs all 8 built-in scenarios matching SpaceDrive-C."""
    for name, builder in SCENARIO_BUILDERS:
        scene = builder()
        run_scenario(scene, name, verbose=True)
