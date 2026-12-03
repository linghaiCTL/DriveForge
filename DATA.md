# Data & External Model Preparation

DriveForge releases **inference code and pretrained multi-view DiT weights** under the Apache-2.0 license. Third-party foundation components and driving datasets must be obtained directly from their respective upstream providers.

---

## 1. Upstream Auxiliary Components (Required)

DriveForge's DiT checkpoints (~14.0 GB each, pure `BF16` `.safetensors`) share the frozen Wan2.2-TI2V-5B VAE and UMT5-XXL text encoder. Download them into a local `--aux-dir` (e.g. `weights/wan-aux/`):

```bash
python scripts/download_weights.py --models pav_ar --download-aux --out-dir weights --aux-dir weights/wan-aux
```

Expected directory layout for `--aux-dir`:

```text
weights/wan-aux/
├── Wan2.2_VAE.pth
├── models_t5_umt5-xxl-enc-bf16.pth
└── google/
    └── umt5-xxl/
        ├── spiece.model
        ├── tokenizer.json
        └── tokenizer_config.json
```

### Optional: Real-Time Streaming Decoder (`TAEW2.2-Super`)

For low-latency streaming decoding with `DriveForge-PAV-AR` (`--decoder super`), obtain `taew2_2_super.pth` and `taehv.py` from the upstream [TAEHV repository](https://github.com/madebyollin/taehv) and pass `--taew22-weights` (and optionally `--taehv-py`).

---

## 2. Scene Manifest Schema

Both `scripts/infer_bi.py` and `scripts/infer_ar.py` consume a scene `.json` (or `.jsonl` + `--scene-index`) with the following structure:

```json
{
  "name": "example_scene_000",
  "prompt": "Clear afternoon highway driving with light traffic.",
  "videos": {
    "front_wide":  {"path": "rgb/front_wide.mp4",  "frame_indices": [0, 3, 6, "... (101 ints)"]},
    "cross_right": {"path": "rgb/cross_right.mp4", "frame_indices": [0, 3, 6, "..."]},
    "rear_right":  {"path": "rgb/rear_right.mp4",  "frame_indices": [0, 3, 6, "..."]},
    "rear_left":   {"path": "rgb/rear_left.mp4",   "frame_indices": [0, 3, 6, "..."]},
    "cross_left":  {"path": "rgb/cross_left.mp4",  "frame_indices": [0, 3, 6, "..."]}
  },
  "world_scenario": {
    "front_wide":  {"path": "ws/front_wide.mp4",  "frame_indices": [0, 3, 6, "... (101 ints)"]},
    "cross_right": {"path": "ws/cross_right.mp4", "frame_indices": [0, 3, 6, "..."]},
    "rear_right":  {"path": "ws/rear_right.mp4",  "frame_indices": [0, 3, 6, "..."]},
    "rear_left":   {"path": "ws/rear_left.mp4",   "frame_indices": [0, 3, 6, "..."]},
    "cross_left":  {"path": "ws/cross_left.mp4",  "frame_indices": [0, 3, 6, "..."]}
  },
  "camera_params": {
    "front_wide": {
      "camera_model": "ftheta",
      "camera_to_ego": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
      "intrinsics": ["..."]
    }
  }
}
```

Notes:
- **First-frame conditioning only**: During inference, `videos[cam]` is decoded at **frame 0 only** (`first_only=True`); future ground-truth RGB frames are never loaded.
- **World-Scenario conditioning**: `world_scenario[cam]` provides the 101-frame (10 s at 10 Hz) multi-view structural rendering (3D HD map + dynamic agent cuboids) projected into each camera's native projection model.
- **Supported media containers**: Both standard video files (`.mp4`) and `jpeg_tar` (`.tar` archives of per-frame JPEGs, setting `"container": "jpeg_tar"`).
- **Supported camera projection models** (in `driveforge/camera_geometry.py`):
  - `ftheta` — PhysicalAI-AV fisheye cameras (`configs/pav-camera-rig.json`)
  - `pinhole_rectified` — nuScenes rectified pinhole cameras (`configs/nuscenes-camera-rig.json`)
  - `pinhole_brown` — Waymo Open Dataset pinhole + Brown-Conrady distortion (`configs/waymo-camera-rig.json`)

---

## 3. Supported Benchmarks & Camera Presets

| Preset | Dataset | Camera Keys (Order) | Rig Config |
|---|---|---|---|
| `pav_bi` / `pav_ar` | PhysicalAI-AV | `front_wide, cross_right, rear_right, rear_left, cross_left` | `configs/pav-camera-rig.json` |
| `nuscenes_bi` | nuScenes | `CAM_FRONT, CAM_FRONT_RIGHT, CAM_BACK_RIGHT, CAM_BACK_LEFT, CAM_FRONT_LEFT` | `configs/nuscenes-camera-rig.json` |
| `waymo_bi` | Waymo Open Dataset | `pinhole_front, pinhole_front_right, pinhole_side_right, pinhole_side_left, pinhole_front_left` | `configs/waymo-camera-rig.json` |

---

## 4. Custom World-Scenario Rendering (`scripts/render_ws.py`)

Because DriveForge conditions on a custom **terrain-aware, world-anchored ground grid** (10 m spacing, 0.5 m fisheye-safe subdivision, ego-tangent + IDW terrain height field with 1.5 m Gaussian smoothing and 0.025 m anti-z-fighting offset) alongside heading-gradient 3D traffic cuboids, use `scripts/render_ws.py` to render compatible `ws/{cam}.mp4` files from 3D annotations:

```json
{
  "camera_keys": ["front_wide", "cross_right", "rear_right", "rear_left", "cross_left"],
  "ego_poses": ["T x 4 x 4 ego-to-world SE(3) matrices"],
  "camera_params": {
    "front_wide": {
      "camera_model": "ftheta",
      "T_cam_to_ego": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
      "ftheta_intrinsic": ["..."]
    }
  },
  "objects_per_frame": [
    [
      {
        "object_type": "Car",
        "object_lwh": [4.8, 2.0, 1.8],
        "object_to_world": [[1, 0, 0, 12.0], [0, 1, 0, -3.5], [0, 0, 1, 0.9], [0, 0, 0, 1]]
      }
    ]
  ],
  "hdmap": {
    "lanelines": [[[0.0, -1.8, 0.0], [50.0, -1.8, 0.0]]],
    "road_boundaries": [[[0.0, -5.5, 0.0], [50.0, -5.5, 0.0]]]
  }
}
```

The `hdmap` field is optional: when omitted (e.g., for PAV or counterfactual trajectories), the ground grid automatically conforms to the smooth ego tangent-plane terrain estimated from nearby vehicle contacts.
