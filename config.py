"""
config.py — SpaceDrive-Py Configuration Constants

Migrated from constants across input.h, positional_encoding.h,
trajectory.h, and collision.h in SpaceDrive-C.

Preserves all compile-time constants, coordinate conventions,
weights, and geometric thresholds identically to the C implementation.
"""

# ------------------------------------------------------------------ #
#  Environment & Vehicle Constants (from input.h)                    #
# ------------------------------------------------------------------ #

MAX_OBJECTS: int = 64
MAX_NAME_LEN: int = 32

# Default vehicle and safety dimensions (meters)
DEFAULT_SAFETY_RADIUS: float = 8.0
DEFAULT_EGO_LENGTH: float = 4.5
DEFAULT_EGO_WIDTH: float = 2.0
DEFAULT_EGO_HEIGHT: float = 1.5
DEFAULT_OBJ_RADIUS: float = 1.0

# ------------------------------------------------------------------ #
#  Positional Encoding Constants (from positional_encoding.h)        #
# ------------------------------------------------------------------ #

# Total encoding vector length (must be a positive multiple of 6)
PE_DIM: int = 48

# Temperature base in Section 3.1 formula: PE_a(p, 2i) = sin(p / 10000^(2i/d_a))
# Preserved at 10000.0 to match SpaceDrive-C positional_encoding.h
PE_BASE: float = 10000.0

# Number of encoding values printed in full scene summaries
PE_PRINT_MAX: int = 12

# ------------------------------------------------------------------ #
#  Trajectory Generation Constants (from trajectory.h)               #
# ------------------------------------------------------------------ #

NUM_CANDIDATES: int = 5
NUM_WAYPOINTS: int = 8

# Longitudinal step between waypoints (m)
STEP_FORWARD: float = 2.0

# Lateral offsets per waypoint step (m)
STEP_LATERAL_SLIGHT: float = 0.7
STEP_LATERAL_STRONG: float = 1.4

# ------------------------------------------------------------------ #
#  Collision Detection & Scoring Constants (from collision.h)        #
# ------------------------------------------------------------------ #

# Additional clearance margin added to geometric radii (m)
COLLISION_MARGIN: float = 0.10

# Scoring weights
W_CLEARANCE: float = 3.0
W_DEVIATION: float = 1.5
W_LENGTH: float = 0.2
W_SMOOTHNESS: float = 1.0

# Sentinel clearance for empty roads (from collision.c)
EMPTY_ROAD_CLEARANCE: float = 999.0
MAX_CLEARANCE_CAP: float = 20.0
