"""
test_input.py — Unit tests for input/input_handler.py
"""

import io
import math

from config import DEFAULT_EGO_HEIGHT, DEFAULT_EGO_LENGTH, DEFAULT_EGO_WIDTH, DEFAULT_SAFETY_RADIUS, MAX_OBJECTS
from input.input_handler import (
    BoundingBox,
    ObjectType,
    Vec3,
    default_bbox_for_type,
    get_object_type_name,
    get_scene_demo,
    get_scene_interactive,
    print_scene_summary,
    validate_vec3,
)


def test_object_type_names():
    assert get_object_type_name(ObjectType.OBJ_CAR) == "Car"
    assert get_object_type_name(ObjectType.OBJ_TRUCK) == "Truck"
    assert get_object_type_name(ObjectType.OBJ_BUS) == "Bus"
    assert get_object_type_name(ObjectType.OBJ_PEDESTRIAN) == "Pedestrian"
    assert get_object_type_name(ObjectType.OBJ_CYCLIST) == "Cyclist"
    assert get_object_type_name(ObjectType.OBJ_CONE) == "Traffic Cone"
    assert get_object_type_name(ObjectType.OBJ_BARRIER) == "Barrier"
    assert get_object_type_name(ObjectType.OBJ_UNKNOWN) == "Unknown"


def test_default_bboxes():
    car = default_bbox_for_type(ObjectType.OBJ_CAR)
    assert car == BoundingBox(2.25, 1.0, 0.75)

    truck = default_bbox_for_type(ObjectType.OBJ_TRUCK)
    assert truck == BoundingBox(4.0, 1.2, 1.5)

    cone = default_bbox_for_type(ObjectType.OBJ_CONE)
    assert cone == BoundingBox(0.2, 0.2, 0.3)

    unk = default_bbox_for_type(ObjectType.OBJ_UNKNOWN)
    assert unk == BoundingBox(1.0, 1.0, 1.0)


def test_validate_vec3():
    assert validate_vec3(Vec3(0.0, 0.0, 0.0)) is True
    assert validate_vec3(Vec3(-12.5, 4.2, 1.8)) is True
    assert validate_vec3(Vec3(math.nan, 0.0, 0.0)) is False
    assert validate_vec3(Vec3(0.0, math.inf, 0.0)) is False
    assert validate_vec3(Vec3(0.0, 0.0, -math.inf)) is False


def test_demo_scene_exact_configuration():
    scene = get_scene_demo()
    assert scene.ego.position == Vec3(0.0, 0.0, 0.0)
    assert scene.ego.bbox == BoundingBox(
        DEFAULT_EGO_LENGTH / 2.0,
        DEFAULT_EGO_WIDTH / 2.0,
        DEFAULT_EGO_HEIGHT / 2.0,
    )
    assert scene.ego.safety_radius == DEFAULT_SAFETY_RADIUS
    assert scene.num_objects == 4
    assert scene.objects[0].name == "Car"
    assert scene.objects[0].radius == 0.50
    assert scene.objects[1].name == "Pedestrian"
    assert scene.objects[1].radius == 0.35
    assert scene.objects[2].name == "Traffic Cone"
    assert scene.objects[2].radius == 0.20
    assert scene.objects[3].name == "Truck"
    assert scene.objects[3].radius == 1.0


def test_interactive_valid_input_with_default_safety_radius():
    stream = io.StringIO("1.0\n2.0\n0.0\n\n1\n5\n10.0\n-1.5\n0.0\n")
    scene = get_scene_interactive(stream)
    assert scene is not None
    assert scene.ego.position == Vec3(1.0, 2.0, 0.0)
    assert scene.ego.safety_radius == DEFAULT_SAFETY_RADIUS
    assert scene.num_objects == 1
    assert scene.objects[0].type == ObjectType.OBJ_CONE
    assert scene.objects[0].position == Vec3(10.0, -1.5, 0.0)
    assert scene.objects[0].is_dynamic == 0


def test_interactive_invalid_inputs_retry_and_recover(capsys):
    # Invalid ego X ("abc"), invalid object count ("999", "-1"), invalid type ("9") -> then valid
    stream = io.StringIO(
        "abc\n0.0\n0.0\n0.0\n12.0\n"
        "999\n-1\n1\n"
        "9\n0\n5.0\n0.0\n0.0\n"
    )
    scene = get_scene_interactive(stream)
    captured = capsys.readouterr()
    assert scene is not None
    assert scene.ego.safety_radius == 12.0
    assert scene.num_objects == 1
    assert scene.objects[0].type == ObjectType.OBJ_CAR
    assert "Invalid input" in captured.out
    assert f"between 0 and {MAX_OBJECTS}" in captured.out


def test_interactive_eof_returns_none():
    stream = io.StringIO("0.0\n")
    assert get_scene_interactive(stream) is None


def test_interactive_nan_rejected():
    stream = io.StringIO("nan\n0.0\n0.0\n")
    assert get_scene_interactive(stream) is None


def test_print_scene_summary_output(capsys):
    scene = get_scene_demo()
    print_scene_summary(scene)
    out = capsys.readouterr().out
    assert "[1] ENVIRONMENT INFORMATION" in out
    assert "Total Surrounding Objects: 4" in out
    assert "Pedestrian" in out
