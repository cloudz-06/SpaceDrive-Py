"""
input_handler.py — Environment and Input Module Implementation

SpaceDrive-Py: 3D Spatial Awareness and Autonomous Trajectory Planning in Python
Migrated from SpaceDrive-C (input.h / input.c).

Coordinate convention:
  +X = forward (ahead of ego vehicle)
  -X = backward (behind ego vehicle)
  +Y = left
  -Y = right
   Z = vertical height
"""

from dataclasses import dataclass, field
from enum import IntEnum
import math
import sys
from typing import List, Optional, TextIO

from config import (
    DEFAULT_EGO_HEIGHT,
    DEFAULT_EGO_LENGTH,
    DEFAULT_EGO_WIDTH,
    DEFAULT_SAFETY_RADIUS,
    MAX_NAME_LEN,
    MAX_OBJECTS,
)


class ObjectType(IntEnum):
    """Classifies surrounding objects in the scene."""

    OBJ_CAR = 0
    OBJ_TRUCK = 1
    OBJ_BUS = 2
    OBJ_PEDESTRIAN = 3
    OBJ_CYCLIST = 4
    OBJ_CONE = 5
    OBJ_BARRIER = 6
    OBJ_UNKNOWN = 7


@dataclass
class Vec3:
    """A 3D Cartesian coordinate (meters)."""

    x: float = 0.0  # forward(+) / backward(-)
    y: float = 0.0  # left(+)    / right(-)
    z: float = 0.0  # vertical height


@dataclass
class BoundingBox:
    """Axis-aligned half-extents (meters) used for collision geometry."""

    half_length: float = 0.0  # half-extent along X
    half_width: float = 0.0   # half-extent along Y
    half_height: float = 0.0  # half-extent along Z


@dataclass
class EgoVehicle:
    """The autonomous vehicle whose trajectory we plan."""

    position: Vec3 = field(default_factory=Vec3)
    velocity: Vec3 = field(default_factory=Vec3)
    heading: float = 0.0  # Heading angle in radians (0 = +X)
    bbox: BoundingBox = field(default_factory=BoundingBox)
    safety_radius: float = DEFAULT_SAFETY_RADIUS


@dataclass
class SceneObject:
    """Any object in the driving environment."""

    type: ObjectType = ObjectType.OBJ_UNKNOWN
    name: str = "Unknown"
    position: Vec3 = field(default_factory=Vec3)
    bbox: BoundingBox = field(default_factory=BoundingBox)
    radius: float = 1.0       # Simplified collision envelope radius (m)
    is_dynamic: int = 0       # 1 = moving, 0 = static


@dataclass
class Scene:
    """Full snapshot of the driving environment."""

    ego: EgoVehicle = field(default_factory=EgoVehicle)
    objects: List[SceneObject] = field(default_factory=list)

    @property
    def num_objects(self) -> int:
        """Number of surrounding objects in the scene."""
        return len(self.objects)


_OBJECT_TYPE_NAMES = {
    ObjectType.OBJ_CAR: "Car",
    ObjectType.OBJ_TRUCK: "Truck",
    ObjectType.OBJ_BUS: "Bus",
    ObjectType.OBJ_PEDESTRIAN: "Pedestrian",
    ObjectType.OBJ_CYCLIST: "Cyclist",
    ObjectType.OBJ_CONE: "Traffic Cone",
    ObjectType.OBJ_BARRIER: "Barrier",
    ObjectType.OBJ_UNKNOWN: "Unknown",
}

_DEFAULT_BBOXES = {
    ObjectType.OBJ_CAR: (2.25, 1.0, 0.75),
    ObjectType.OBJ_TRUCK: (4.0, 1.2, 1.5),
    ObjectType.OBJ_BUS: (6.0, 1.3, 1.8),
    ObjectType.OBJ_PEDESTRIAN: (0.3, 0.3, 0.9),
    ObjectType.OBJ_CYCLIST: (0.9, 0.4, 0.9),
    ObjectType.OBJ_CONE: (0.2, 0.2, 0.3),
    ObjectType.OBJ_BARRIER: (1.0, 0.2, 0.5),
}


def get_object_type_name(obj_type: ObjectType) -> str:
    """Returns a human-readable string for an ObjectType enum value."""
    try:
        key = ObjectType(obj_type)
    except ValueError:
        return "Unknown"
    return _OBJECT_TYPE_NAMES.get(key, "Unknown")


def default_bbox_for_type(obj_type: ObjectType) -> BoundingBox:
    """Returns a sensible default BoundingBox based on the object type."""
    try:
        key = ObjectType(obj_type)
    except ValueError:
        return BoundingBox(1.0, 1.0, 1.0)
    dims = _DEFAULT_BBOXES.get(key, (1.0, 1.0, 1.0))
    return BoundingBox(*dims)


def validate_vec3(v: Vec3) -> bool:
    """Returns True if the Vec3 contains finite values, False otherwise."""
    return math.isfinite(v.x) and math.isfinite(v.y) and math.isfinite(v.z)


def _read_double(prompt: str, input_stream: Optional[TextIO] = None) -> Optional[float]:
    """Reads one finite float from stream, retrying on invalid input. Returns None on EOF."""
    stream = input_stream if input_stream is not None else sys.stdin
    while True:
        sys.stdout.write(prompt)
        sys.stdout.flush()
        line = stream.readline()
        if not line:
            return None
        tokens = line.strip().split()
        if tokens:
            try:
                val = float(tokens[0])
                return val
            except ValueError:
                pass
        print("  [!] Invalid input. Please enter a number.")


def _read_int_range(
    prompt: str, lo: int, hi: int, input_stream: Optional[TextIO] = None
) -> Optional[int]:
    """Reads an integer in [lo, hi] from stream. Returns None on EOF."""
    stream = input_stream if input_stream is not None else sys.stdin
    while True:
        sys.stdout.write(prompt)
        sys.stdout.flush()
        line = stream.readline()
        if not line:
            return None
        tokens = line.strip().split()
        if tokens:
            try:
                val = int(tokens[0])
                if lo <= val <= hi:
                    return val
            except ValueError:
                pass
        print(f"  [!] Please enter an integer between {lo} and {hi}.")


def get_scene_interactive(input_stream: Optional[TextIO] = None) -> Optional[Scene]:
    """
    Prompts the user to build a Scene interactively via stdin (or given stream).
    Returns Scene on success, None on EOF or validation error.
    """
    stream = input_stream if input_stream is not None else sys.stdin
    scene = Scene()

    print("\n--- Ego Vehicle Configuration ---")

    ex = _read_double("  Ego X (forward/backward, m) [default 0]: ", stream)
    if ex is None:
        return None
    ey = _read_double("  Ego Y (left/right, m)       [default 0]: ", stream)
    if ey is None:
        return None
    ez = _read_double("  Ego Z (height, m)            [default 0]: ", stream)
    if ez is None:
        return None

    ep = Vec3(ex, ey, ez)
    if not validate_vec3(ep):
        print("  [!] Invalid ego position.")
        return None

    scene.ego = EgoVehicle(
        position=ep,
        heading=0.0,
        bbox=BoundingBox(
            half_length=DEFAULT_EGO_LENGTH / 2.0,
            half_width=DEFAULT_EGO_WIDTH / 2.0,
            half_height=DEFAULT_EGO_HEIGHT / 2.0,
        ),
        safety_radius=DEFAULT_SAFETY_RADIUS,
    )

    # Safety radius (press Enter to retain default 8.0)
    sys.stdout.write(f"  Safety radius (m)             [default {DEFAULT_SAFETY_RADIUS:.1f}]: ")
    sys.stdout.flush()
    sr_line = stream.readline()
    if sr_line:
        tokens = sr_line.strip().split()
        if tokens:
            try:
                tmp = float(tokens[0])
                if tmp > 0.0 and math.isfinite(tmp):
                    scene.ego.safety_radius = tmp
            except ValueError:
                pass

    print("\n--- Surrounding Objects ---")
    n = _read_int_range(f"  Number of objects (0–{MAX_OBJECTS}): ", 0, MAX_OBJECTS, stream)
    if n is None:
        return None

    for i in range(n):
        print(f"\n  Object {i + 1}:")
        print("  Types: 0=Car 1=Truck 2=Bus 3=Pedestrian 4=Cyclist 5=Cone 6=Barrier 7=Unknown")
        t = _read_int_range("  Type: ", 0, 7, stream)
        if t is None:
            return None

        obj_type = ObjectType(t)
        tname = get_object_type_name(obj_type)[: MAX_NAME_LEN - 1]

        ox = _read_double("  X (m): ", stream)
        if ox is None:
            return None
        oy = _read_double("  Y (m): ", stream)
        if oy is None:
            return None
        oz = _read_double("  Z (m): ", stream)
        if oz is None:
            return None

        op = Vec3(ox, oy, oz)
        if not validate_vec3(op):
            print(f"  [!] Invalid position for object {i + 1}.")
            return None

        bbox = default_bbox_for_type(obj_type)
        is_dynamic = 1 if obj_type in (
            ObjectType.OBJ_CAR,
            ObjectType.OBJ_TRUCK,
            ObjectType.OBJ_BUS,
            ObjectType.OBJ_PEDESTRIAN,
            ObjectType.OBJ_CYCLIST,
        ) else 0

        scene.objects.append(
            SceneObject(
                type=obj_type,
                name=tname,
                position=op,
                bbox=bbox,
                radius=bbox.half_width,
                is_dynamic=is_dynamic,
            )
        )

    return scene


def get_scene_demo() -> Scene:
    """
    Returns a Scene populated with the hard-coded SpaceDrive-C demo scenario:
      1. Car directly ahead at (5.0, 0.0, 0.0)
      2. Pedestrian ahead-right at (4.0, -1.0, 0.0)
      3. Traffic Cone left at (3.0, 4.5, 0.0)
      4. Truck behind and left at (-8.0, 1.5, 0.0)
    """
    ego = EgoVehicle(
        position=Vec3(0.0, 0.0, 0.0),
        heading=0.0,
        bbox=BoundingBox(
            half_length=DEFAULT_EGO_LENGTH / 2.0,
            half_width=DEFAULT_EGO_WIDTH / 2.0,
            half_height=DEFAULT_EGO_HEIGHT / 2.0,
        ),
        safety_radius=DEFAULT_SAFETY_RADIUS,
    )

    objects = [
        SceneObject(
            type=ObjectType.OBJ_CAR,
            name="Car",
            position=Vec3(5.0, 0.0, 0.0),
            bbox=default_bbox_for_type(ObjectType.OBJ_CAR),
            radius=0.50,
            is_dynamic=1,
        ),
        SceneObject(
            type=ObjectType.OBJ_PEDESTRIAN,
            name="Pedestrian",
            position=Vec3(4.0, -1.0, 0.0),
            bbox=default_bbox_for_type(ObjectType.OBJ_PEDESTRIAN),
            radius=0.35,
            is_dynamic=1,
        ),
        SceneObject(
            type=ObjectType.OBJ_CONE,
            name="Traffic Cone",
            position=Vec3(3.0, 4.5, 0.0),
            bbox=default_bbox_for_type(ObjectType.OBJ_CONE),
            radius=0.20,
            is_dynamic=0,
        ),
        SceneObject(
            type=ObjectType.OBJ_TRUCK,
            name="Truck",
            position=Vec3(-8.0, 1.5, 0.0),
            bbox=default_bbox_for_type(ObjectType.OBJ_TRUCK),
            radius=1.0,
            is_dynamic=1,
        ),
    ]

    return Scene(ego=ego, objects=objects)


def print_scene_summary(scene: Optional[Scene]) -> None:
    """Prints a formatted table of all scene objects to stdout."""
    if scene is None:
        return

    print("\n[1] ENVIRONMENT INFORMATION")
    print(
        f"  Ego Vehicle Position : ({scene.ego.position.x:.2f}, "
        f"{scene.ego.position.y:.2f}, {scene.ego.position.z:.2f}) m"
    )
    print(f"  Ego Safety Radius    : {scene.ego.safety_radius:.2f} m")
    print(f"  Total Surrounding Objects: {scene.num_objects}")

    if scene.num_objects > 0:
        print(f"\n  {'No.':<4}  {'Type':<14}  {'X (m)':>8}  {'Y (m)':>8}  {'Z (m)':>8}")
        print(f"  {'---':<4}  {'--------------':<14}  {'------':>8}  {'------':>8}  {'------':>8}")
        for i, o in enumerate(scene.objects):
            print(
                f"  {i + 1:<4}  {o.name:<14}  {o.position.x:8.2f}  "
                f"{o.position.y:8.2f}  {o.position.z:8.2f}"
            )
