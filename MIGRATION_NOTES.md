# SpaceDrive-C to SpaceDrive-Py Migration Notes & Comparison Report

This document details the complete module-by-module mapping, architectural adjustments, edge-case preservation decisions, and verified numerical comparison results between **SpaceDrive-C** (`spacedrive.exe`) and **SpaceDrive-Py** (`main.py`).

---

## 1. Module & Function Migration Mapping

| Original C File | Original C Symbols | Migrated Python File | Migrated Python Symbols | Notes / Migration Differences |
| :--- | :--- | :--- | :--- | :--- |
| `input.h` | `MAX_OBJECTS`, `MAX_NAME_LEN`, `DEFAULT_*` | `config.py` | `MAX_OBJECTS`, `MAX_NAME_LEN`, `DEFAULT_*` | Centralized into `config.py` alongside other module constants. |
| `input.h` | `ObjectType`, `Vec3`, `BoundingBox`, `EgoVehicle`, `SceneObject`, `Scene` | `input/input_handler.py` | `ObjectType(IntEnum)`, `@dataclass` classes `Vec3`, `BoundingBox`, `EgoVehicle`, `SceneObject`, `Scene` | Fixed `objects[MAX_OBJECTS]` array replaced by typed `List[SceneObject]` with `.num_objects` property. |
| `input.c` | `safe_strlcpy`, `read_double`, `read_int_range`, `get_object_type_name`, `default_bbox_for_type`, `validate_vec3`, `get_scene_interactive`, `get_scene_demo`, `print_scene_summary` | `input/input_handler.py` | `_read_double`, `_read_int_range`, `get_object_type_name`, `default_bbox_for_type`, `validate_vec3`, `get_scene_interactive`, `get_scene_demo`, `print_scene_summary` | Python `str` slicing replaces `safe_strlcpy`; stream injection (`input_stream`) added for clean `pytest` testing. |
| `positional_encoding.h` | `PE_DIM`, `PE_BASE`, `PE_PRINT_MAX`, `PEResult` | `config.py` & `spatial/positional_encoding.py` | `PE_DIM`, `PE_BASE`, `PE_PRINT_MAX`, `PEResult` | `double *values` becomes `Optional[np.ndarray]`. |
| `positional_encoding.c` | `encode_axis`, `encode_position`, `encode_position_2d_bev`, `pe_result_free`, `print_pe_result`, `validate_pe_result`, `pe_encode_scene` | `spatial/positional_encoding.py` | `_encode_axis`, `encode_position`, `encode_position_2d_bev`, `pe_result_free`, `print_pe_result`, `validate_pe_result`, `pe_encode_scene` | `_encode_axis` vectorized using NumPy `np.sin`/`np.cos`/`np.power`; `pe_result_free` clears array reference safely. |
| `spatial_reasoning.h/.c` | `Direction`, `ObjectAnalysis`, `SpatialReport`, `vec3_distance`, `vec3_subtract`, `classify_direction`, `direction_name`, `analyse_scene`, `print_spatial_report` | `spatial/spatial_reasoning.py` | `Direction(IntEnum)`, `ObjectAnalysis`, `SpatialReport`, `vec3_distance`, `vec3_subtract`, `classify_direction`, `direction_name`, `analyse_scene`, `print_spatial_report` | Bubble sort replaced with Python stable `sorted(..., key=...)`, preserving identical tie ordering. |
| `trajectory.h/.c` | `NUM_CANDIDATES`, `NUM_WAYPOINTS`, `STEP_*`, `TrajectoryType`, `Waypoint`, `Trajectory`, `TrajectorySet`, `build_trajectory`, `trajectory_type_label`, `generate_trajectories`, `free_trajectory_set`, `print_trajectory_set` | `config.py` & `planning/trajectory.py` | `TrajectoryType(IntEnum)`, `Waypoint`, `Trajectory`, `TrajectorySet`, `_build_trajectory`, `trajectory_type_label`, `generate_trajectories`, `free_trajectory_set`, `print_trajectory_set` | Exact `STEP_FORWARD = 2.0`, `STEP_LATERAL_SLIGHT = 0.7`, `STEP_LATERAL_STRONG = 1.4` constants preserved. |
| `collision.h/.c` | `COLLISION_MARGIN`, `W_*`, `TrajectoryStatus`, `TrajectoryEval`, `CollisionReport`, `closest_point_on_segment` | `config.py` & `planning/collision.py` | `TrajectoryStatus(IntEnum)`, `TrajectoryEval`, `CollisionReport`, `closest_point_on_segment`, `check_trajectory_collision` | Split cleanly into geometric collision checking (`collision.py`) and scoring/selection (`trajectory_selection.py`) per Python package design. |
| `collision.c` | `score_trajectory`, `evaluate_all_trajectories`, `print_collision_report` | `planning/trajectory_selection.py` | `score_trajectory`, `evaluate_all_trajectories`, `select_best_trajectory`, `print_collision_report` | `planning/__init__.py` re-exports all symbols together. |
| `main.c` | `print_banner`, `print_divider`, `print_footer`, `run_pe_tests`, `run_collision_test`, `run_scenario`, `test_scenario_*`, `main` | `main.py` & `examples/demo_scenarios.py` | `print_banner`, `print_divider`, `print_footer`, `run_pe_tests`, `run_collision_test`, `run_pipeline`, `main`, plus 8 `build_scenario_*` functions | Extracted all 8 scenarios into `examples/demo_scenarios.py` while keeping CLI flags `--demo`, `--tests`, `--all`. |

---

## 2. Preserved Edge Cases & Subtle Implementation Details

1. **Frequency Base (`PE_BASE = 10000.0`)**:
   The original C implementation (`positional_encoding.h`) defines `#define PE_BASE 10000.0`. SpaceDrive-Py retains `PE_BASE = 10000.0` so every generated 48-D PE vector matches C to double precision ($< 10^{-12}$).
2. **Actual Lateral Displacements (`0.7 m` / `1.4 m`)**:
   While the C `README.md` table loosely listed `0.3` and `0.7`, the compiled C code (`trajectory.h`) actually uses `STEP_LATERAL_SLIGHT = 0.7` and `STEP_LATERAL_STRONG = 1.4`. SpaceDrive-Py uses `0.7` and `1.4` to match the authoritative C binary.
3. **Directional Cone Edge Condition (`|ΔX| < 0.01`)**:
   In `spatial_reasoning.c`, `classify_direction` checks `fabs(rel.y) <= cone_thresh || fabs(rel.x) < 0.01`, causing pure lateral points at `rel.x == 0` to return `DIR_AHEAD` rather than `DIR_LEFT`/`DIR_RIGHT`. SpaceDrive-Py preserves this exact condition so directional labels never diverge from C.
4. **Collision Early-Return Ordering**:
   In `collision.c`, `check_trajectory_collision` checks all waypoints then all segments for each object and immediately returns `STATUS_COLLISION_RISK` when `d < threshold`. Consequently, `min_clearance` on a colliding trajectory reflects the first collision encountered rather than a global minimum across later objects/segments. SpaceDrive-Py preserves this exact loop and early-return order.
5. **Interactive Mode Console Pause**:
   `main.py` pauses for Enter at the end only when running interactively on a real TTY (`sys.stdin.isatty()`), avoiding hangs when automated tests or piped scripts feed stdin.

---

## 3. Unavoidable Language / Formatting Differences

- **Product Naming**: Banner and footer display `SPACEDRIVE-PY` / `SpaceDrive-Py` instead of `SPACEDRIVE-C` / `SpaceDrive-C`.
- **Table Header Padding (`ΔX ΔY ΔZ`)**: In C, `printf("%8s", "ΔX")` counts UTF-8 byte length (3 bytes for `ΔX`), padding with 5 spaces, whereas Python `f"{'ΔX':>8}"` counts character length (2 characters), padding with 6 spaces. Numerical data columns below align cleanly to `8.2f`.
- **Memory Management**: `pe_result_free()` and `free_trajectory_set()` clear `PEResult.values = None` and `dim = 0` rather than calling C `free()`, allowing Python GC to reclaim NumPy arrays while retaining C API parity and safe double-free behavior.

---

## 4. Numerical & Functional Validation Results

Both implementations were executed side-by-side (`SpaceDrive-C/spacedrive.exe --all` vs `SpaceDrive-Py/main.py --all`, total output: **1,086 lines** each; plus `--demo` and interactive stdin runs).

| Scenario / Check | C Result (`spacedrive.exe`) | Python Result (`main.py`) | Parity Status |
| :--- | :--- | :--- | :--- |
| Self-Tests (`--tests`) | 17 passed, 0 failed | 17 passed, 0 failed | **Exact Match** |
| Demo Scene (`--demo`) | Selected Path 2 (`Slight Left`), 3 safe, clearance `1.65 m`, score `-36.235` | Selected Path 2 (`Slight Left`), 3 safe, clearance `1.65 m`, score `-36.235` | **Exact Match** |
| Scenario 1: Empty Road | Selected Path 1 (`Straight`), 5 safe, clearance `inf`, score `56.800` | Selected Path 1 (`Straight`), 5 safe, clearance `inf`, score `56.800` | **Exact Match** |
| Scenario 2: Vehicle Directly Ahead | Emergency Stop (`-1`), 0 safe | Emergency Stop (`-1`), 0 safe | **Exact Match** |
| Scenario 3: Obstacle Left | Selected Path 1 (`Straight`), 3 safe, clearance `2.00 m`, score `2.800` | Selected Path 1 (`Straight`), 3 safe, clearance `2.00 m`, score `2.800` | **Exact Match** |
| Scenario 4: Obstacle Right | Selected Path 2 (`Slight Left`), 2 safe, clearance `3.21 m`, score `-31.563` | Selected Path 2 (`Slight Left`), 2 safe, clearance `3.21 m`, score `-31.563` | **Exact Match** |
| Scenario 5: Multiple Obstacles | Emergency Stop (`-1`), 0 safe | Emergency Stop (`-1`), 0 safe | **Exact Match** |
| Scenario 6: Pedestrian Crossing | Selected Path 4 (`Slight Right`), 3 safe, clearance `1.60 m`, score `-36.377` | Selected Path 4 (`Slight Right`), 3 safe, clearance `1.60 m`, score `-36.377` | **Exact Match** |
| Scenario 7: All Blocked | Emergency Stop (`-1`), 0 safe | Emergency Stop (`-1`), 0 safe | **Exact Match** |
| Scenario 8: Different Z Coords | Selected Path 1 (`Straight`), 5 safe, clearance `2.06 m`, score `2.985` | Selected Path 1 (`Straight`), 5 safe, clearance `2.06 m`, score `2.985` | **Exact Match** |
| Interactive Stdin Run | Return code `0`, identical scene/PE/collision/selection lines | Return code `0`, identical scene/PE/collision/selection lines | **Exact Match** |

Out of all **1,086 lines** generated by `--all`, **0 numerical or algorithmic discrepancies** occurred; only the 2 branding lines (`SPACEDRIVE-C` vs `SPACEDRIVE-PY`) and the UTF-8 byte-width table header lines differed.

---

## 5. Known Outstanding Differences / Issues

- None in core functionality or numerical outputs. Both C and Python suites pass cleanly (`17/17` C self-tests, `17/17` Python self-tests, and `31/31` automated `pytest` tests including `test_c_vs_python_full_parity`).
