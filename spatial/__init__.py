"""
spatial package — 3D positional encoding and rule-based spatial reasoning.
"""

from .positional_encoding import (
    PEResult,
    encode_position,
    encode_position_2d_bev,
    pe_encode_scene,
    pe_result_free,
    print_pe_result,
    validate_pe_result,
)
from .spatial_reasoning import (
    Direction,
    ObjectAnalysis,
    SpatialReport,
    analyse_scene,
    classify_direction,
    direction_name,
    print_spatial_report,
    vec3_distance,
    vec3_subtract,
)

__all__ = [
    "PEResult",
    "encode_position",
    "encode_position_2d_bev",
    "pe_result_free",
    "print_pe_result",
    "validate_pe_result",
    "pe_encode_scene",
    "Direction",
    "ObjectAnalysis",
    "SpatialReport",
    "vec3_distance",
    "vec3_subtract",
    "classify_direction",
    "direction_name",
    "analyse_scene",
    "print_spatial_report",
]
