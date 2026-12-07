"""
input package — Environment data structures and interactive/demo scene builders.
"""

from .input_handler import (
    BoundingBox,
    EgoVehicle,
    ObjectType,
    Scene,
    SceneObject,
    Vec3,
    default_bbox_for_type,
    get_object_type_name,
    get_scene_demo,
    get_scene_interactive,
    print_scene_summary,
    validate_vec3,
)

__all__ = [
    "ObjectType",
    "Vec3",
    "BoundingBox",
    "EgoVehicle",
    "SceneObject",
    "Scene",
    "get_object_type_name",
    "default_bbox_for_type",
    "validate_vec3",
    "get_scene_interactive",
    "get_scene_demo",
    "print_scene_summary",
]
