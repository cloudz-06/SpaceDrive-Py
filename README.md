<div align="center">

# SpaceDrive-Py

### 3D Spatial Awareness & Autonomous Trajectory Planning Using Python

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![NumPy](https://img.shields.io/badge/NumPy-1.24%2B-013243?logo=numpy&logoColor=white)](https://numpy.org/)
[![pytest](https://img.shields.io/badge/Tests-31%20Passed%20(pytest)-2EA44F?logo=pytest&logoColor=white)](#-testing--verification)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Paper](https://img.shields.io/badge/Inspired%20by-SpaceDrive%20(CVPR%202026)-8A2BE2)](#-research-background--scope)

**A clean, modular, NumPy-powered Python implementation of 3D continuous positional encoding, deterministic spatial reasoning, kinematic trajectory planning, and parametric segment-level collision avoidance — migrated from SpaceDrive-C with verified numerical parity.**

[Quick Start](#-quick-start) • [Architecture](#-architecture) • [Interactive Guide](#-interactive-input-guide) • [Mathematics](#-mathematical-formulation) • [Benchmark Scenarios](#-benchmark-scenarios) • [Migration Notes](MIGRATION_NOTES.md)

</div>

---

## Table of Contents

- [Overview](#-overview)
- [Research Background & Scope](#-research-background--scope)
- [Key Features](#-key-features)
- [Architecture](#-architecture)
- [Quick Start](#-quick-start)
- [Interactive Input Guide](#-interactive-input-guide)
- [Mathematical Formulation](#-mathematical-formulation)
- [Project Structure & Modules](#-project-structure--modules)
- [Benchmark Scenarios](#-benchmark-scenarios)
- [Sample Terminal Output](#-sample-terminal-output)
- [Testing & Verification](#-testing--verification)
- [Current Limitations](#-current-limitations)
- [License & Attribution](#-license--attribution)

---

## Overview

**SpaceDrive-Py** simulates an end-to-end 3D-aware autonomous driving decision pipeline on CPU using Python and NumPy. Given the ego vehicle's 3D coordinates and surrounding obstacles in an **ISO 8855 right-handed vehicle frame**, the pipeline:

1. **Models the 3D Environment** with typed obstacle bounding envelopes and configurable safety zones.
2. **Encodes Continuous 3D Coordinates** using the multi-scale **3D Sine-Cosine Positional Encoding** formulation from Section 3.1 of *SpaceDrive* (CVPR 2026).
3. **Performs Deterministic Spatial Reasoning** to compute Euclidean distances, 8-way directional sectors, safety zone alerts, and hazard proximity rankings.
4. **Synthesizes 5 Kinematic Candidate Paths** over a **16 m planning horizon** (8 Bird's-Eye-View waypoints per path), encoding every waypoint with $Z = 0$ BEV PE.
5. **Executes Two-Level Collision Detection** (waypoint checks + continuous parametric line-segment projection) and selects the optimal safe path — or triggers an **Emergency Stop** if all paths are blocked.

---

## Research Background & Scope

> **Paper:** Li et al., *"SpaceDrive: Infusing Spatial Awareness into VLM-based Autonomous Driving"*, **CVPR 2026**.

Standard Vision-Language Models tokenize spatial coordinates digit-by-digit as discrete text (e.g., `"10.1"` vs `"10.2"`), losing geometric continuity. **SpaceDrive** replaces textual coordinates with continuous multi-frequency 3D sine-cosine **Positional Encodings (PE)** superimposed onto visual tokens and regressed as trajectory representations.

### Honest Scope Distinction

| Component | Original SpaceDrive (CVPR 2026) | SpaceDrive-Py (This Repository) |
| :--- | :--- | :--- |
| **3D Positional Encoding (Sec 3.1)** | Continuous 3D sine-cosine vectors | Implemented identically (`PE_DIM = 48`, NumPy) |
| **Scene Input** | Multi-view cameras + UniDepthV2 depth maps | Manual / programmatic 3D coordinates (`Scene`) |
| **Spatial Reasoning** | Qwen2.5-VL + LoRA visual-spatial attention | Deterministic 3D Euclidean + $30^\circ$ sector cone |
| **Trajectory Planner** | Learnable neural PE decoder | 5-path kinematic generator + parametric collision & heuristic scoring |
| **Compute Target** | Multi-GPU cluster (PyTorch) | Lightweight CPU execution (Python + NumPy) |

*Note: This repository does **not** claim to implement Qwen2.5-VL, UniDepthV2, LoRA adapters, or trained neural network weights.*

---

## Key Features

- **Exact 3D Positional Encoding (`PE_DIM = 48`)**: Independent $16$-dimensional multi-scale sine-cosine embeddings for $X$, $Y$, and $Z$, plus planar Bird's-Eye-View (`Z = 0`) encoding for waypoints.
- **8-Way Spatial Hazard Analysis**: Ranks surrounding objects (`Car`, `Truck`, `Bus`, `Pedestrian`, `Cyclist`, `Traffic Cone`, `Barrier`) by 3D distance, labels directional sector (`Ahead`, `Ahead-Left`, `Ahead-Right`, `Behind`, etc.), and flags `⚠ NEAR` threats inside `safety_radius`.
- **Tunneling-Free Segment Collision Checks**: Tests both discrete waypoints and continuous orthogonal projections onto every segment $[\text{WP}_k, \text{WP}_{k+1}]$.
- **Multi-Objective Path Scoring & Fail-Safe Stop**: Balances clearance, lane centering, path length, and directional smoothness; automatically recommends an **Emergency Stop** when zero safe paths exist.
- **Built-in Demo, 8 Scenarios & Interactive CLI**: Includes 17 self-tests, 8 driving scenarios (including vertical 3D overpass separation), and `31` automated `pytest` tests.

---

## Architecture

```mermaid
flowchart TD
    A["3D Scene Input<br/>(Interactive CLI / Demo / Scenario Builders)"] --> B["input/input_handler.py<br/>Vec3, EgoVehicle, SceneObject, Validation"]
    B --> C["spatial/spatial_reasoning.py<br/>3D Euclidean Dist, 30° Cone, Safety Zone, Ranking"]
    B --> D["spatial/positional_encoding.py<br/>48-D 3D Sine-Cosine PE (16 dims/axis)"]
    B --> E["planning/trajectory.py<br/>5 Candidate Paths × 8 BEV Waypoints (Z=0 PE)"]
    E --> F["planning/collision.py<br/>Waypoint + Parametric Segment Projection Checks"]
    F --> G["planning/trajectory_selection.py<br/>Multi-Metric Scoring & Optimal Selection / Emergency Stop"]
```

### Vehicle Coordinate Convention (ISO 8855 Right-Handed Frame)

```text
          +X (Forward / Ahead)
           ▲
           │
 +Y (Left) ◄─── [ EGO (0,0,0) ] ───► -Y (Right)
           │
           ▼
          -X (Backward / Behind)

  +Z = Upward (overpasses, bridges)   |   -Z = Downward (underpasses, dips)
```

---

## Quick Start

### Prerequisites
- **Python 3.11+** (tested on Python 3.11 – 3.14)
- **NumPy** (`>= 1.24.0`)
- **pytest** (`>= 7.0.0`, for automated test suite)

### Installation

```bash
git clone https://github.com/cloudz-06/SpaceDrive-Py.git
cd SpaceDrive-Py
pip install -r requirements.txt
```

### Run Modes

| Command | Mode | Description |
| :--- | :--- | :--- |
| `python main.py --demo` | **Demo Scene** | Runs a 4-object driving scene (Car ahead, Pedestrian ahead-right, Cone left, Truck behind-left) |
| `python main.py --all` | **Full Benchmark** | Runs all 17 built-in self-tests + all 8 autonomous driving scenarios |
| `python main.py --tests` | **Self-Tests** | Runs the 17 built-in PE & collision verification assertions |
| `python main.py` | **Interactive Mode** | Prompts step-by-step for custom Ego and obstacle 3D coordinates |

---

## Interactive Input Guide

When running `python main.py` interactively:

1. **Ego Vehicle Setup**: Enter Ego `X`, `Y`, `Z` in meters (e.g., `0`, `0`, `0`) and **Safety Radius** (press `Enter` to use default `8.0 m`).
2. **Obstacle Count**: Enter number of objects (`0`–`64`).
3. **Each Obstacle**: Select its Type Code (`0=Car`, `1=Truck`, `2=Bus`, `3=Pedestrian`, `4=Cyclist`, `5=Cone`, `6=Barrier`, `7=Unknown`) and enter its `X`, `Y`, `Z` position.

<details>
<summary><b>Click to view a sample interactive input session</b></summary>

```text
--- Ego Vehicle Configuration ---
  Ego X (forward/backward, m) [default 0]: 0
  Ego Y (left/right, m)       [default 0]: 0
  Ego Z (height, m)            [default 0]: 0
  Safety radius (m)             [default 8.0]: 8

--- Surrounding Objects ---
  Number of objects (0–64): 2

  Object 1:
  Types: 0=Car 1=Truck 2=Bus 3=Pedestrian 4=Cyclist 5=Cone 6=Barrier 7=Unknown
  Type: 0
  X (m): 12
  Y (m): 0
  Z (m): 0

  Object 2:
  Types: 0=Car 1=Truck 2=Bus 3=Pedestrian 4=Cyclist 5=Cone 6=Barrier 7=Unknown
  Type: 5
  X (m): 10
  Y (m): 2.5
  Z (m): 0
```

</details>

---

## Mathematical Formulation

### 1. 3D Sine-Cosine Positional Encoding
For coordinate $p$ on axis $a \in \{x, y, z\}$ with $d_a = \text{PE\_DIM}/3 = 16$ dimensions and pair index $i \in \{0, \dots, 7\}$:

$$\text{PE}_a(p, 2i) = \sin\!\left(\frac{p}{10000^{2i / d_a}}\right), \qquad \text{PE}_a(p, 2i+1) = \cos\!\left(\frac{p}{10000^{2i / d_a}}\right)$$

$$\text{PE}(x, y, z) = \bigl[\,\text{PE}_x(x) \;\|\; \text{PE}_y(y) \;\|\; \text{PE}_z(z)\,\bigr] \in [-1, 1]^{48}$$

Planar trajectory waypoints use Bird's-Eye-View encoding $\text{PE}_{\text{BEV}}(x, y) = \text{PE}(x, y, 0)$.

### 2. Candidate Trajectory Kinematics (`16 m` Horizon)
From `ego.position`, 5 candidate paths generate 8 waypoints at `STEP_FORWARD = 2.0 m` longitudinal intervals:

| Path | Maneuver | Lateral Step (`dy_step`) | Final Lateral Offset (`WP8`) | Arc Length |
| :---: | :--- | :---: | :---: | :---: |
| **1** | Straight | `0.0 m` | `0.0 m` | `16.00 m` |
| **2** | Slight Left | `+0.7 m` | `+5.6 m` | `16.95 m` |
| **3** | Strong Left | `+1.4 m` | `+11.2 m` | `19.53 m` |
| **4** | Slight Right | `-0.7 m` | `-5.6 m` | `16.95 m` |
| **5** | Strong Right | `-1.4 m` | `-11.2 m` | `19.53 m` |

### 3. Continuous Segment-Level Collision Check
For obstacle $P$ and segment $[A, B] = [\text{WP}_k, \text{WP}_{k+1}]$:

$$t = \operatorname{clamp}\!\left(\frac{(P - A) \cdot (B - A)}{\|B - A\|^2},\; 0,\; 1\right), \qquad Q = A + t(B - A)$$

Collision is flagged if $\|P - Q\|_2 < r_{\text{ego}} + r_{\text{obj}} + 0.10\text{ m}$ (where $r_{\text{ego}} = 1.0\text{ m}$).

### 4. Multi-Metric Scoring Function (Safe Paths Only)

$$\text{score} = 3.0 \cdot \min(\text{min\_clearance},\, 20.0) - 1.5 \cdot \sum_{k=1}^{8} |y_k| - 0.2 \cdot \text{total\_length} + 1.0 \cdot \text{smoothness}$$

---

## Project Structure & Modules

```text
SpaceDrive-Py/
├── main.py                          # CLI entry point & 17 built-in self-tests
├── config.py                        # Shared physical constants, PE params, and scoring weights
├── input/
│   ├── __init__.py
│   └── input_handler.py             # Vec3, BoundingBox, EgoVehicle, SceneObject, Scene, CLI input
├── spatial/
│   ├── __init__.py
│   ├── positional_encoding.py       # NumPy vectorized 3D & BEV positional encoding
│   └── spatial_reasoning.py         # 3D distance, 8-way directional cone, proximity sorting
├── planning/
│   ├── __init__.py
│   ├── trajectory.py                # 5-path kinematic BEV trajectory synthesis
│   ├── collision.py                 # Waypoint + parametric segment projection collision checks
│   └── trajectory_selection.py      # Multi-metric scoring, selection, and reporting
├── examples/
│   └── demo_scenarios.py            # 8 complete benchmark scenarios
├── tests/
│   ├── conftest.py
│   ├── test_input.py                # Scene construction & input validation tests
│   ├── test_encoding.py             # Mathematical PE invariants & edge-case tests
│   ├── test_spatial.py              # Distance, directional sector, and ranking tests
│   ├── test_trajectory.py           # Waypoint geometry & BEV PE tests
│   └── test_collision.py            # Boundary collision, all 8 scenarios, & C-vs-Python parity
├── requirements.txt
├── LICENSE
├── MIGRATION_NOTES.md               # Complete C-to-Python symbol map & validation report
└── README.md
```

---

## Benchmark Scenarios

All 8 scenarios from `python main.py --all`:

| # | Scenario | Obstacles | Safe Paths | Selected Trajectory | Score / Action |
| :---: | :--- | :--- | :---: | :--- | :--- |
| **1** | **Empty Road** | None | `5 / 5` | **Path 1 — Straight** | `56.800` (`inf` clearance) |
| **2** | **Vehicle Directly Ahead** | Car at `(5.0, 0.0, 0.0)`, $r=2.25$ | `0 / 5` | **Emergency Stop (`-1`)** | All paths blocked |
| **3** | **Obstacle on the Left** | Cone at `(4.0, 2.0, 0.0)`, $r=0.3$ | `3 / 5` | **Path 1 — Straight** | `2.800` (`2.00 m` clearance) |
| **4** | **Obstacle on the Right** | Barrier at `(4.0, -2.0, 0.0)`, $r=1.0$ | `2 / 5` | **Path 2 — Slight Left** | `-31.563` (`3.21 m` clearance) |
| **5** | **Multiple Surrounding Obstacles** | Car + Truck + Cone blocking corridors | `0 / 5` | **Emergency Stop (`-1`)** | All paths blocked |
| **6** | **Pedestrian Crossing Path** | Pedestrians at `(4.0, 0.3)` & `(6.0, -0.2)` | `3 / 5` | **Path 4 — Slight Right** | `-36.377` (`1.60 m` clearance) |
| **7** | **All Candidate Paths Blocked** | 7 Cars spanning road width | `0 / 5` | **Emergency Stop (`-1`)** | All paths blocked |
| **8** | **Different Z Coordinates** | Overpass `Z=+5.0`, Sunken Cone `Z=-2.0` | `5 / 5` | **Path 1 — Straight** | `2.985` (`2.06 m` clearance) |

---

## Sample Terminal Output

Output from `python main.py --demo`:

```text
[2] SPATIAL ANALYSIS
    (Rule-based directional classification from (ΔX,ΔY,ΔZ))
    Coordinate convention: +X=forward, -X=backward, +Y=left, -Y=right

  Rank  Object           Dist(m)        ΔX        ΔY        ΔZ  Direction       Safety  PE(first 4 vals)
  ----  --------------   -------    ------    ------    ------  --------------  ------  ----
  1     Pedestrian          4.12      4.00     -1.00      0.00  Ahead           ⚠ NEAR  [-0.757 -0.654 +0.954 +0.301]
  2     Car                 5.00      5.00      0.00      0.00  Ahead           ⚠ NEAR  [-0.959 +0.284 +1.000 -0.010]
  3     Traffic Cone        5.41      3.00      4.50      0.00  Ahead-Left      ⚠ NEAR  [+0.141 -0.990 +0.813 +0.583]
  4     Truck               8.14     -8.00      1.50      0.00  Behind          OK      [-0.989 -0.146 -0.574 -0.819]

  Objects in safety zone (< 8.0 m): 3
  Closest object: Pedestrian at 4.12 m (Ahead)

[5] COLLISION ANALYSIS
    Threshold = ego_radius + obj_radius + 0.1 m margin
    Segment-level checks performed between every pair of consecutive waypoints.

  Path      Label             Status          Min Clear.  Score
  --------  ----------------  --------------  ----------  -----
  Path 1    Straight          COLLISION RISK      1.00 m  N/A
  Path 2    Slight Left       SAFE                1.65 m  -36.235  ← SELECTED
  Path 3    Strong Left       SAFE                1.97 m  -73.608
  Path 4    Slight Right      COLLISION RISK      0.40 m  N/A
  Path 5    Strong Right      SAFE                1.47 m  -75.082

[6] RECOMMENDED TRAJECTORY
  Selected Path: Path 2 — Slight Left
  Status        : SAFE
  Score         : -36.235
  Min Clearance : 1.65 m
  Total Length  : 16.95 m
```

---

## Testing & Verification

Run the automated `pytest` suite:

```bash
python -m pytest -v
```

- **31/31 tests pass** (`test_input.py`, `test_encoding.py`, `test_spatial.py`, `test_trajectory.py`, `test_collision.py`).
- Includes direct **C-vs-Python numerical parity** verification (`test_c_vs_python_full_parity`) confirming 0 algorithmic discrepancies across all 1,086 lines of output against `SpaceDrive-C`.
- Detailed symbol mappings and edge-case notes are documented in [MIGRATION_NOTES.md](MIGRATION_NOTES.md).

---

## Current Limitations

1. **Manual 3D Input**: Coordinates are entered manually or via scenario builders (no camera, LiDAR, or UniDepthV2 perception).
2. **Static Scene Snapshot**: No temporal rollout or dynamic velocity prediction across time steps.
3. **Planar Waypoint Generation**: Paths keep $Z = \text{ego.z}$ constant (while 3D distance checks still account for vertical obstacle separation).
4. **Heuristic Scoring Only**: Deterministic weighted scoring substitutes for a trained neural PE decoder.
5. **Spherical Collision Proxy**: Clearances use `ego_radius + obj_radius + margin` rather than full oriented bounding-box intersections.

---

## License & Attribution

- Released under the [MIT License](LICENSE).
- Research inspiration: **Li et al.**, *"SpaceDrive: Infusing Spatial Awareness into VLM-based Autonomous Driving"*, **CVPR 2026**.

> **Safety Disclaimer:** SpaceDrive-Py is an educational and research simulation only. It does **not** guarantee real-world driving safety and must not be used to control an actual vehicle.
