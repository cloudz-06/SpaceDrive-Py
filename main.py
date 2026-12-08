"""
main.py — SpaceDrive-Py Entry Point

SpaceDrive-Py: 3D Spatial Awareness and Autonomous Trajectory Planning in Python
Migrated from SpaceDrive-C (main.c).

Usage:
  python main.py           -> interactive input, then full pipeline
  python main.py --demo    -> hard-coded demo scene
  python main.py --tests   -> run built-in self-tests (17 assertions)
  python main.py --all     -> run built-in self-tests + all 8 test scenarios
"""

import argparse
import io
import math
import sys
from typing import List, Optional

from config import DEFAULT_SAFETY_RADIUS, NUM_CANDIDATES, PE_DIM
from examples.demo_scenarios import run_all_scenarios
from input.input_handler import (
    BoundingBox,
    EgoVehicle,
    ObjectType,
    Scene,
    SceneObject,
    Vec3,
    get_scene_demo,
    get_scene_interactive,
    print_scene_summary,
)
from planning.collision import TrajectoryEval, TrajectoryStatus, check_trajectory_collision, closest_point_on_segment
from planning.trajectory import free_trajectory_set, generate_trajectories, print_trajectory_set
from planning.trajectory_selection import evaluate_all_trajectories, print_collision_report
from spatial.positional_encoding import (
    encode_position,
    encode_position_2d_bev,
    pe_encode_scene,
    pe_result_free,
    validate_pe_result,
)
from spatial.spatial_reasoning import analyse_scene, print_spatial_report


# Ensure UTF-8 console output on Windows for symbols like Δ, ⚠, ←, ⛔
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
if hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass


def print_banner() -> None:
    """Prints the application header banner."""
    print("=========================================")
    print("           SPACEDRIVE-PY")
    print("  3D SPATIAL AWARENESS AND PATH PLANNING")
    print("  Inspired by Li et al., CVPR 2026")
    print("=========================================\n")


def print_divider() -> None:
    """Prints a section divider."""
    print("\n-----------------------------------------")


def print_footer() -> None:
    """Prints the application completion footer."""
    print("\n=========================================")
    print("  SpaceDrive-Py  |  Run complete.")
    print("=========================================")


def run_pe_tests() -> int:
    """Verifies the positional encoding module (8 checks matching C self-tests)."""
    print("\n========== SELF-TESTS: Positional Encoding ==========\n")
    passed = 0
    failed = 0

    def check(label: str, cond: bool) -> None:
        nonlocal passed, failed
        if cond:
            print(f"  [PASS] {label}")
            passed += 1
        else:
            print(f"  [FAIL] {label}")
            failed += 1

    # Test 1: PE(0,0,0) -> even slots = 0, odd slots = 1
    pe0 = encode_position(Vec3(0.0, 0.0, 0.0), PE_DIM)
    ok_sin = pe0.values is not None and all(abs(pe0.values[i]) <= 1e-9 for i in range(0, PE_DIM, 2))
    ok_cos = pe0.values is not None and all(abs(pe0.values[i] - 1.0) <= 1e-9 for i in range(1, PE_DIM, 2))
    check("PE(0,0,0): all even slots = sin(0) = 0", ok_sin)
    check("PE(0,0,0): all odd  slots = cos(0) = 1", ok_cos)
    pe_result_free(pe0)

    # Test 2: PE values are all finite
    pe_f = encode_position(Vec3(12.5, -3.7, 1.2), PE_DIM)
    check("PE(12.5,-3.7,1.2): all values finite", validate_pe_result(pe_f))
    pe_result_free(pe_f)

    # Test 3: Identical coordinates -> identical encoding
    p3 = Vec3(7.0, 2.0, 0.5)
    pe1 = encode_position(p3, PE_DIM)
    pe2 = encode_position(p3, PE_DIM)
    identical = (
        pe1.values is not None
        and pe2.values is not None
        and all(abs(pe1.values[i] - pe2.values[i]) <= 1e-12 for i in range(PE_DIM))
    )
    check("Identical coordinates → identical encoding", identical)
    pe_result_free(pe1)
    pe_result_free(pe2)

    # Test 4: PE values bounded in [-1, 1]
    pe_b = encode_position(Vec3(100.0, -200.0, 50.0), PE_DIM)
    bounded = pe_b.values is not None and all(
        -1.0 - 1e-9 <= pe_b.values[i] <= 1.0 + 1e-9 for i in range(PE_DIM)
    )
    check("PE values bounded in [-1, 1]", bounded)
    pe_result_free(pe_b)

    # Test 5: BEV encoding matches Z=0
    bev = encode_position_2d_bev(5.0, 3.0, PE_DIM)
    full = encode_position(Vec3(5.0, 3.0, 0.0), PE_DIM)
    match = (
        bev.values is not None
        and full.values is not None
        and all(abs(bev.values[i] - full.values[i]) <= 1e-12 for i in range(PE_DIM))
    )
    check("BEV encode(x,y) == encode(x,y,0)", match)
    pe_result_free(bev)
    pe_result_free(full)

    # Test 6: Invalid dim returns None values
    pe_bad = encode_position(Vec3(1.0, 1.0, 1.0), 10)
    check("Invalid dim (10) returns NULL values", pe_bad.values is None)
    pe_result_free(pe_bad)

    # Test 7: Double free safety
    pe_df = encode_position(Vec3(3.0, 4.0, 0.0), PE_DIM)
    pe_result_free(pe_df)
    pe_result_free(pe_df)
    check("Double pe_result_free() is safe", True)

    print(f"\n  Results: {passed} passed, {failed} failed.")
    print("======================================================")
    return failed


def run_collision_test() -> int:
    """Verifies collision detection edge cases (9 checks matching C self-tests)."""
    print("\n========== SELF-TESTS: Collision Detection ===========\n")
    passed = 0
    failed = 0

    def ctest(label: str, cond: bool) -> None:
        nonlocal passed, failed
        if cond:
            print(f"  [PASS] {label}")
            passed += 1
        else:
            print(f"  [FAIL] {label}")
            failed += 1

    # Closest point on segment tests
    a, b = Vec3(0, 0, 0), Vec3(10, 0, 0)
    q1 = closest_point_on_segment(a, b, Vec3(5, 3, 0))
    ctest("Closest point mid-segment: X=5", math.fabs(q1.x - 5.0) < 1e-9)
    ctest("Closest point mid-segment: Y=0", math.fabs(q1.y) < 1e-9)

    q2 = closest_point_on_segment(a, b, Vec3(-2, 1, 0))
    ctest("Closest point before A: clamped to A", math.fabs(q2.x) < 1e-9)

    q3 = closest_point_on_segment(a, b, Vec3(15, 2, 0))
    ctest("Closest point after  B: clamped to B", math.fabs(q3.x - 10.0) < 1e-9)

    # Scene with CONE blocking straight path only
    scene_cone = Scene(
        ego=EgoVehicle(
            position=Vec3(0, 0, 0),
            bbox=BoundingBox(2.25, 1.0, 0.75),
            safety_radius=8.0,
        ),
        objects=[
            SceneObject(
                type=ObjectType.OBJ_CONE,
                name="Cone",
                position=Vec3(10.0, 0.0, 0.0),
                bbox=BoundingBox(0.2, 0.2, 0.3),
                radius=0.3,
                is_dynamic=0,
            )
        ],
    )
    tset = generate_trajectories(scene_cone.ego)
    assert tset is not None

    eval_1 = TrajectoryEval(trajectory_id=tset.candidates[0].id)
    st1 = check_trajectory_collision(tset.candidates[0], scene_cone, eval_1)
    ctest("Straight path blocked by cone ahead", st1 == TrajectoryStatus.STATUS_COLLISION_RISK)

    any_safe = any(
        check_trajectory_collision(tset.candidates[i], scene_cone, TrajectoryEval())
        == TrajectoryStatus.STATUS_SAFE
        for i in range(1, NUM_CANDIDATES)
    )
    ctest("At least one lateral path safe when cone is ahead", any_safe)

    rep = evaluate_all_trajectories(tset, scene_cone)
    assert rep is not None
    ctest("Selected path is not the blocked straight", rep.selected_id != 1)
    free_trajectory_set(tset)

    # Empty road test
    scene_empty = Scene(
        ego=EgoVehicle(
            position=Vec3(0, 0, 0),
            bbox=BoundingBox(2.25, 1.0, 0.75),
            safety_radius=8.0,
        ),
        objects=[],
    )
    tset_e = generate_trajectories(scene_empty.ego)
    assert tset_e is not None
    rep_e = evaluate_all_trajectories(tset_e, scene_empty)
    assert rep_e is not None
    ctest("Empty road: all paths safe", rep_e.num_safe == NUM_CANDIDATES)
    ctest("Empty road: straight path selected (highest score)", rep_e.selected_id == 1)
    free_trajectory_set(tset_e)

    print(f"\n  Results: {passed} passed, {failed} failed.")
    print("======================================================")
    return failed


def run_pipeline(scene: Scene) -> int:
    """Runs the full 6-step SpaceDrive-Py pipeline on a Scene."""
    print_divider()
    print_scene_summary(scene)

    print_divider()
    spatial = analyse_scene(scene)
    print_spatial_report(scene, spatial)

    print_divider()
    pe_encode_scene(scene)

    print_divider()
    tset = generate_trajectories(scene.ego)
    if tset is None:
        print("  [!] Trajectory generation failed.", file=sys.stderr)
        return 1
    print_trajectory_set(tset)

    print_divider()
    creport = evaluate_all_trajectories(tset, scene)
    print_collision_report(creport, tset, scene)

    free_trajectory_set(tset)
    print_footer()
    return 0


def _run_image_cli(image_path: str, conf: float) -> int:
    """Runs Week 1 image perception pipeline from CLI and exports outputs."""
    from pathlib import Path
    from perception.depth_estimation import MonocularDepthEstimator
    from perception.image_input import load_image_from_path
    from perception.object_detection import ObjectDetector
    from perception.road_segmentation import RoadLaneAnalyzer
    from utils.export import (
        build_frame_record,
        ensure_output_directories,
        export_json_record,
        save_depth_outputs,
        save_processed_image,
    )
    from utils.visualization import draw_detections

    dirs = ensure_output_directories()
    loaded = load_image_from_path(image_path)
    stem = Path(loaded.metadata.filename).stem

    detector = ObjectDetector()
    det_res = detector.detect(loaded.image_bgr, conf_threshold=conf)
    annotated_bgr = draw_detections(loaded.image_bgr, det_res.detections, show_tracking_id=False)
    save_processed_image(annotated_bgr, dirs["images"] / f"{stem}_detections.png")
    detector.unload_model()

    depth_est = MonocularDepthEstimator()
    depth_res = depth_est.estimate_depth(loaded.image_bgr)
    if depth_res.available and depth_res.depth_normalized is not None and depth_res.depth_colormap_bgr is not None:
        save_depth_outputs(depth_res.depth_colormap_bgr, depth_res.depth_normalized, dirs["depth"], stem)
    depth_est.unload_model()

    road = RoadLaneAnalyzer()
    road_res = road.analyze(loaded.image_bgr)
    if road_res.available and road_res.overlay_bgr is not None:
        save_processed_image(road_res.overlay_bgr, dirs["images"] / f"{stem}_road_lanes.png")
    road.unload_model()

    record = build_frame_record(
        frame_id=0,
        image_width=loaded.metadata.width,
        image_height=loaded.metadata.height,
        detections=det_res.detections,
        depth_info=depth_res.metadata_dict(),
        road_info=road_res.metadata_dict(),
        source_name=loaded.metadata.filename,
    )
    json_path = export_json_record(record, dirs["json"] / f"{stem}_perception.json")
    print(f"Image perception complete: {det_res.count} objects detected.")
    print(f"Depth type: {depth_res.depth_type} | Road note: {road_res.note}")
    print(f"JSON saved to: {json_path}")
    return 0


def _run_video_cli(video_path: str, conf: float, stride: int, max_frames: int) -> int:
    """Runs Week 1 sequential video + ByteTrack pipeline from CLI."""
    from perception.object_tracking import ByteTrackObjectTracker
    from perception.video_processing import process_video

    tracker = ByteTrackObjectTracker()
    res = process_video(
        video_path=video_path,
        tracker=tracker,
        frame_stride=stride,
        max_frames=max_frames,
        conf_threshold=conf,
        save_outputs=True,
    )
    tracker.unload_model()
    print(f"Video processing complete: {res.processed_frames} sampled frames in {res.total_time_sec:.2f}s.")
    print(f"Unique ByteTrack IDs: {res.unique_tracking_ids}")
    print(f"Annotated video: {res.output_video_path}")
    print(f"JSON export: {res.output_json_path}")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entry point matching SpaceDrive-C flags plus Week 1 --image/--video."""
    parser = argparse.ArgumentParser(
        description="SpaceDrive 2.0: 3D Spatial Awareness, Visual Perception, and Trajectory Planning"
    )
    parser.add_argument("--demo", action="store_true", help="Run hard-coded demo scene")
    parser.add_argument("--tests", action="store_true", help="Run built-in self-tests only")
    parser.add_argument("--all", action="store_true", help="Run self-tests and all 8 scenarios")
    parser.add_argument("--image", type=str, default=None, help="Run perception pipeline on an image path")
    parser.add_argument("--video", type=str, default=None, help="Run tracking pipeline on a video path")
    parser.add_argument("--conf", type=float, default=0.35, help="Detection confidence threshold")
    parser.add_argument("--stride", type=int, default=2, help="Video frame stride")
    parser.add_argument("--max-frames", type=int, default=90, help="Max video frames to process")
    args = parser.parse_args(argv)

    print_banner()

    if args.image:
        return _run_image_cli(args.image, args.conf)

    if args.video:
        return _run_video_cli(args.video, args.conf, args.stride, args.max_frames)

    if args.tests:
        pe_fails = run_pe_tests()
        col_fails = run_collision_test()
        print(f"\nTotal test failures: {pe_fails + col_fails}")
        return 1 if (pe_fails + col_fails) > 0 else 0

    if args.all:
        pe_fails = run_pe_tests()
        col_fails = run_collision_test()
        run_all_scenarios()
        print_footer()
        return 1 if (pe_fails + col_fails) > 0 else 0

    if args.demo:
        print("Running demo scene (use --all for all test scenarios).")
        scene = get_scene_demo()
    else:
        print("Mode: Interactive input")
        print("  (run with --demo for a quick demo, --all for all tests)\n")
        scene = get_scene_interactive()
        if scene is None:
            print("  [!] Input failed. Falling back to demo scene.", file=sys.stderr)
            scene = get_scene_demo()

    rc = run_pipeline(scene)

    if not args.demo and not args.tests and not args.all and sys.stdin.isatty():
        try:
            sys.stdout.write("\n  Press Enter to exit...")
            sys.stdout.flush()
            sys.stdin.readline()
        except EOFError:
            pass

    return rc


if __name__ == "__main__":
    raise SystemExit(main())
