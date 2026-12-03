#!/usr/bin/env python3
"""DriveForge bidirectional multi-camera video generation CLI (DriveForge-*-Bi)."""

import argparse
import json
import time
from pathlib import Path

import torch

from driveforge import MODEL_PRESETS, generate_bidirectional, load_pipeline
from driveforge.camera_geometry import build_camera_conditions
from driveforge.decoders import decode_latents_native
from driveforge.io import (
    load_frames_from_entry,
    load_scene_manifest,
    save_multiview_videos,
    save_preview_grid,
    save_preview_mp4,
)


def parse_args():
    ap = argparse.ArgumentParser(description="Run DriveForge bidirectional multi-view inference.")
    ap.add_argument(
        "--preset",
        choices=["pav_bi", "nuscenes_bi", "waymo_bi"],
        default="pav_bi",
        help="Dataset/model preset (sets default cameras, rig config, and resolution).",
    )
    ap.add_argument("--checkpoint", type=Path, required=True, help="Path to DriveForge BF16 .safetensors file.")
    ap.add_argument("--aux-dir", type=Path, required=True, help="Directory with Wan2.2_VAE.pth, UMT5-XXL, and tokenizer.")
    ap.add_argument("--scene", type=Path, required=True, help="Path to scene .json or manifest .jsonl.")
    ap.add_argument("--scene-index", type=int, default=0, help="Row index when --scene is a .jsonl or JSON list.")
    ap.add_argument("--data-root", type=Path, default=None, help="Base directory for relative media paths in --scene.")
    ap.add_argument("--output-dir", type=Path, required=True, help="Output directory for generated MP4s and preview.")
    ap.add_argument("--camera-rig-config", type=Path, default=None, help="Override camera rig JSON path.")
    ap.add_argument("--prompt", type=str, default=None, help="Optional text prompt override (e.g., weather/time editing).")
    ap.add_argument("--width", type=int, default=None, help="Output width per camera (default: 1280).")
    ap.add_argument("--height", type=int, default=None, help="Output height per camera (default: 704).")
    ap.add_argument("--num-frames", type=int, default=101, help="Number of frames per camera (default: 101, i.e., 10s @ 10Hz).")
    ap.add_argument("--fps", type=int, default=10, help="Output FPS (default: 10).")
    ap.add_argument("--steps", type=int, default=None, help="Denoising steps (default: 50).")
    ap.add_argument("--cfg-scale", type=float, default=None, help="Classifier-free guidance scale (default: 5.0).")
    ap.add_argument("--sigma-shift", type=float, default=None, help="Flow-matching sigma shift (default: 5.0).")
    ap.add_argument("--seed", type=int, default=42, help="Random seed.")
    ap.add_argument("--attention-backend", type=str, default="sdpa", help="Attention backend (default: sdpa).")
    return ap.parse_args()


def main():
    args = parse_args()
    preset = MODEL_PRESETS[args.preset]
    repo_root = Path(__file__).resolve().parent.parent

    cameras = preset["cameras"]
    display_order = preset["display_order"]
    view_ids = preset["view_ids"]
    width = args.width or preset["width"]
    height = args.height or preset["height"]
    steps = args.steps or preset["steps"]
    cfg_scale = args.cfg_scale if args.cfg_scale is not None else preset["cfg"]
    sigma_shift = args.sigma_shift if args.sigma_shift is not None else preset["sigma_shift"]

    rig_cfg = args.camera_rig_config
    if rig_cfg is None and preset["rig_config"] is not None:
        rig_cfg = repo_root / preset["rig_config"]

    scene = load_scene_manifest(args.scene, args.scene_index)
    data_root = args.data_root or args.scene.parent
    prompt = args.prompt if args.prompt is not None else scene.get("prompt", "")

    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False

    t0 = time.monotonic()
    pipe = load_pipeline(
        checkpoint_path=args.checkpoint,
        aux_dir=args.aux_dir,
        camera_keys=cameras,
        camera_rig_config=rig_cfg,
        causal=False,
        device="cuda",
        attention_backend=args.attention_backend,
    )
    load_s = time.monotonic() - t0
    print(f"[DriveForge-Bi] Loaded {args.checkpoint.name} in {load_s:.1f}s", flush=True)

    sample = dict(
        videos=[
            load_frames_from_entry(scene["videos"][c], data_root, width, height, first_only=True, num_frames=args.num_frames)
            for c in cameras
        ],
        world_scenario=[
            load_frames_from_entry(scene["world_scenario"][c], data_root, width, height, first_only=False, num_frames=args.num_frames)
            for c in cameras
        ],
        sf_firstframe_only=True,
        num_frames_per_view=args.num_frames,
        height=height,
        width=width,
        fps=args.fps,
        prompt=prompt,
        view_indices_selection=torch.tensor(view_ids),
        camera_keys_selection=cameras,
        camera_conditions=build_camera_conditions(scene["camera_params"], cameras, height, width),
        control_context_scale=1.0,
    )

    with torch.inference_mode():
        inputs = pipe.prepare_inputs_multiview(sample, num_conditional_frames_per_view=1, tiled=True)
    del sample

    denoise_t0 = time.monotonic()

    def _progress(values):
        for i, v in enumerate(values):
            yield v
            if i == 0 or (i + 1) % 5 == 0 or (i + 1) == steps:
                print(
                    f"[DriveForge-Bi] Step {i + 1}/{steps} | elapsed={time.monotonic() - denoise_t0:.1f}s",
                    flush=True,
                )

    latent = generate_bidirectional(
        pipe,
        inputs,
        seed=args.seed,
        num_inference_steps=steps,
        cfg_scale=cfg_scale,
        sigma_shift=sigma_shift,
        progress_callback=_progress,
    )
    denoise_s = time.monotonic() - denoise_t0

    decode_t0 = time.monotonic()
    videos = decode_latents_native(pipe, latent, cameras)
    decode_s = time.monotonic() - decode_t0

    args.output_dir.mkdir(parents=True, exist_ok=True)
    saved = save_multiview_videos(videos, args.output_dir, fps=args.fps)
    save_preview_grid(
        videos,
        display_order=display_order,
        out_jpg=args.output_dir / "preview.jpg",
        title=f"DriveForge ({args.preset}) | {width}x{height} | {steps} steps CFG={cfg_scale} | seed={args.seed}",
        fps=args.fps,
    )
    save_preview_mp4(saved, display_order=display_order, out_mp4=args.output_dir / "preview.mp4", fps=args.fps)

    meta = {
        "preset": args.preset,
        "checkpoint": str(args.checkpoint.name),
        "scene": scene.get("name", args.scene.name),
        "prompt": prompt,
        "width": width,
        "height": height,
        "num_frames": args.num_frames,
        "fps": args.fps,
        "steps": steps,
        "cfg_scale": cfg_scale,
        "sigma_shift": sigma_shift,
        "seed": args.seed,
        "load_seconds": round(load_s, 2),
        "denoise_seconds": round(denoise_s, 2),
        "decode_seconds": round(decode_s, 2),
    }
    (args.output_dir / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
    print(f"[DriveForge-Bi] Done! Outputs saved to {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
