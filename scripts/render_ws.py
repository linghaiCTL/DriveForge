#!/usr/bin/env python3
"""Render DriveForge World-Scenario conditioning videos (world-anchored ground grid + 3D boxes + HD map).

Produces multi-camera MP4 videos compatible with ``scripts/infer_bi.py`` and
``scripts/infer_ar.py``. Runs cleanly on CPU without OpenGL/EGL drivers.
"""

import argparse
import json
from pathlib import Path
import numpy as np

from driveforge.world_scenario import render_world_scenario_videos


def _build_synthetic_demo(camera_params: dict, num_frames: int = 31):
    """Build a synthetic highway demo (ego cruise + adjacent SUV) for quick verification."""
    ego_poses = np.zeros((num_frames, 4, 4), dtype=np.float64)
    objects_per_frame = []
    for t in range(num_frames):
        ego_poses[t] = np.eye(4, dtype=np.float64)
        ego_poses[t, 0, 3] = t * 1.6  # 16 m/s forward at 10 Hz
        ego_poses[t, 2, 3] = 1.6      # ego origin height above road
        # Adjacent SUV in right lane pulling ahead smoothly
        suv_tf = np.eye(4, dtype=np.float64)
        suv_tf[0, 3] = 9.0 + t * 2.0
        suv_tf[1, 3] = -3.8
        suv_tf[2, 3] = 0.9
        # Distant lead vehicle in ego lane
        lead_tf = np.eye(4, dtype=np.float64)
        lead_tf[0, 3] = 42.0 + t * 1.7
        lead_tf[1, 3] = 0.0
        lead_tf[2, 3] = 0.8
        objects_per_frame.append([
            {"object_type": "Car", "object_lwh": [4.8, 2.0, 1.8], "object_to_world": suv_tf.tolist()},
            {"object_type": "Car", "object_lwh": [4.5, 1.9, 1.6], "object_to_world": lead_tf.tolist()},
        ])
    return ego_poses, objects_per_frame


def parse_args():
    ap = argparse.ArgumentParser(description="Render DriveForge terrain-aware World-Scenario videos.")
    ap.add_argument("--annotations", type=Path, default=None, help="Path to 3D annotations JSON (ego_poses, camera_params, objects_per_frame, optional hdmap).")
    ap.add_argument("--demo-synthetic", action="store_true", help="Render a synthetic 5-camera demo using examples/pav_sample/scene.json camera calibration.")
    ap.add_argument("--output-dir", type=Path, required=True, help="Output directory for per-camera ws/*.mp4 files.")
    ap.add_argument("--width", type=int, default=1280, help="Output video width (default: 1280).")
    ap.add_argument("--height", type=int, default=720, help="Output video height (default: 720, preserves 16:9).")
    ap.add_argument("--fps", type=int, default=10, help="Output FPS (default: 10).")
    ap.add_argument("--grid-spacing", type=float, default=10.0, help="World-anchored ground grid spacing in meters (default: 10.0).")
    ap.add_argument("--grid-radius", type=float, default=60.0, help="Visible ground grid radius around camera in meters (default: 60.0).")
    ap.add_argument("--ground-offset", type=float, default=None, help="Optional explicit ego-to-ground Z offset in meters.")
    ap.add_argument("--no-grid", action="store_true", help="Disable the world-anchored ground grid.")
    ap.add_argument("--hdmap-palette", choices=["default", "pav"], default="default", help="HD-map color palette.")
    return ap.parse_args()


def main():
    args = parse_args()
    repo_root = Path(__file__).resolve().parent.parent

    if args.demo_synthetic:
        sample_scene = json.loads((repo_root / "examples/pav_sample/scene.json").read_text(encoding="utf-8"))
        camera_params = sample_scene["camera_params"]
        camera_keys = list(camera_params.keys())
        ego_poses, objects_per_frame = _build_synthetic_demo(camera_params, num_frames=31)
        hdmap = None
    else:
        if args.annotations is None:
            raise ValueError("Provide --annotations <scene_3d.json> or pass --demo-synthetic")
        ann = json.loads(args.annotations.read_text(encoding="utf-8"))
        ego_poses = np.asarray(ann["ego_poses"], dtype=np.float64)
        camera_params = ann["camera_params"]
        camera_keys = ann.get("camera_keys") or list(camera_params.keys())
        objects_per_frame = ann.get("objects_per_frame", [[] for _ in range(len(ego_poses))])
        hdmap = ann.get("hdmap")

    saved, diag = render_world_scenario_videos(
        ego_poses=ego_poses,
        camera_params=camera_params,
        camera_keys=camera_keys,
        objects_per_frame=objects_per_frame,
        output_dir=args.output_dir,
        hdmap=hdmap,
        width=args.width,
        height=args.height,
        fps=args.fps,
        grid_spacing_m=args.grid_spacing,
        grid_radius_m=args.grid_radius,
        ground_offset_m=args.ground_offset,
        enable_grid=not args.no_grid,
        hdmap_palette=args.hdmap_palette,
    )
    (args.output_dir / "render_report.json").write_text(json.dumps(diag, indent=2) + "\n", encoding="utf-8")
    print(f"[DriveForge-WS] Rendered {len(saved)} cameras to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
