#!/usr/bin/env python3
"""DriveForge autoregressive 4-step multi-camera generation CLI (DriveForge-PAV-AR).

Supports both single-GPU execution and multi-GPU Ulysses Sequence Parallelism
via ``torchrun --nproc_per_node=4 scripts/infer_ar.py ...`` as well as optional
TAEW2.2-Super streaming decoding.
"""

import argparse
import json
import os
import time
from pathlib import Path

import torch
import torch.distributed as dist

from driveforge import MODEL_PRESETS, generate_autoregressive, load_pipeline
from driveforge.camera_geometry import build_camera_conditions
from driveforge.decoders import decode_latents_native, decode_latents_taew22_super
from driveforge.io import (
    load_frames_from_entry,
    load_scene_manifest,
    save_multiview_videos,
    save_preview_grid,
    save_preview_mp4,
)
from driveforge.models.modules.sequence_parallel import (
    SequenceParallelContext,
    init_inference_sequence_parallel,
)


def parse_args():
    ap = argparse.ArgumentParser(description="Run DriveForge-PAV-AR 4-step chunk-causal inference.")
    ap.add_argument("--checkpoint", type=Path, required=True, help="Path to DriveForge-PAV-AR BF16 .safetensors file.")
    ap.add_argument("--aux-dir", type=Path, required=True, help="Directory with Wan2.2_VAE.pth, UMT5-XXL, and tokenizer.")
    ap.add_argument("--scene", type=Path, required=True, help="Path to PAV scene .json or manifest .jsonl.")
    ap.add_argument("--scene-index", type=int, default=0, help="Row index when --scene is a .jsonl or JSON list.")
    ap.add_argument("--data-root", type=Path, default=None, help="Base directory for relative media paths in --scene.")
    ap.add_argument("--output-dir", type=Path, required=True, help="Output directory for generated MP4s and preview.")
    ap.add_argument("--prompt", type=str, default=None, help="Optional text prompt override.")
    ap.add_argument("--width", type=int, default=832, help="Output width per camera (default: 832).")
    ap.add_argument("--height", type=int, default=480, help="Output height per camera (default: 480).")
    ap.add_argument("--num-frames", type=int, default=101, help="Number of frames per camera (default: 101).")
    ap.add_argument("--fps", type=int, default=10, help="Output FPS (default: 10).")
    ap.add_argument("--seed", type=int, default=42, help="Random seed.")
    ap.add_argument(
        "--decoder",
        choices=["native", "super", "both"],
        default="native",
        help="Latent decoder: native Wan2.2 VAE, TAEW2.2-Super streaming, or both.",
    )
    ap.add_argument("--taew22-weights", type=Path, default=None, help="Path to taew2_2_super.pth (for --decoder super|both).")
    ap.add_argument("--taehv-py", type=Path, default=None, help="Optional path to upstream taehv.py if not installed.")
    ap.add_argument(
        "--kv-cache-cpu",
        action="store_true",
        help="Offload committed KV cache tensors to CPU RAM to reduce single-GPU VRAM usage.",
    )
    ap.add_argument("--attention-backend", type=str, default="sdpa", help="Attention backend (default: sdpa).")
    return ap.parse_args()


def main():
    args = parse_args()
    if args.kv_cache_cpu:
        os.environ["DRIVEFORGE_KV_CACHE_CPU"] = "1"
    if args.decoder in ("super", "both") and args.taew22_weights is None:
        raise ValueError("--taew22-weights is required when --decoder is 'super' or 'both'")

    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        torch.cuda.set_device(local_rank)
        sp_context = init_inference_sequence_parallel()
    else:
        torch.cuda.set_device(0)
        sp_context = SequenceParallelContext()

    device = torch.device(f"cuda:{local_rank}" if world_size > 1 else "cuda:0")
    is_leader = sp_context.is_leader

    preset = MODEL_PRESETS["pav_ar"]
    cameras = preset["cameras"]
    display_order = preset["display_order"]
    view_ids = preset["view_ids"]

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
        camera_rig_config=None,
        causal=True,
        num_frame_per_block=preset["num_frame_per_block"],
        device=device,
        attention_backend=args.attention_backend,
    )
    pipe.enable_sequence_parallel(sp_context)
    load_s = time.monotonic() - t0
    if is_leader:
        print(f"[DriveForge-AR] Loaded {args.checkpoint.name} (CP={sp_context.size}) in {load_s:.1f}s", flush=True)

    sample = dict(
        videos=[
            load_frames_from_entry(scene["videos"][c], data_root, args.width, args.height, first_only=True, num_frames=args.num_frames)
            for c in cameras
        ],
        world_scenario=[
            load_frames_from_entry(scene["world_scenario"][c], data_root, args.width, args.height, first_only=False, num_frames=args.num_frames)
            for c in cameras
        ],
        sf_firstframe_only=True,
        num_frames_per_view=args.num_frames,
        height=args.height,
        width=args.width,
        fps=args.fps,
        prompt=prompt,
        view_indices_selection=torch.tensor(view_ids),
        camera_keys_selection=cameras,
        camera_conditions=build_camera_conditions(scene["camera_params"], cameras, args.height, args.width),
        control_context_scale=1.0,
    )

    with torch.inference_mode():
        pipe.text_encoder.to(device)
        inputs = pipe.prepare_inputs_multiview(sample, num_conditional_frames_per_view=1, tiled=True)
    del sample

    rollout_t0 = time.monotonic()

    def _on_chunk(done_lat: int, total_lat: int):
        if is_leader:
            print(
                f"[DriveForge-AR] Latent frames {done_lat}/{total_lat} | elapsed={time.monotonic() - rollout_t0:.2f}s",
                flush=True,
            )

    latent = generate_autoregressive(
        pipe,
        inputs,
        seed=args.seed,
        schedule=preset["schedule"],
        num_frame_per_block=preset["num_frame_per_block"],
        sp_context=sp_context,
        chunk_callback=_on_chunk,
    )
    torch.cuda.synchronize()
    rollout_s = time.monotonic() - rollout_t0

    if is_leader:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        timings = {"load_seconds": round(load_s, 2), "rollout_seconds": round(rollout_s, 2)}

        if args.decoder in ("native", "both"):
            dec_t0 = time.monotonic()
            videos_native = decode_latents_native(pipe, latent, cameras)
            timings["native_decode_seconds"] = round(time.monotonic() - dec_t0, 2)
            out_sub = args.output_dir / "native" if args.decoder == "both" else args.output_dir
            saved_native = save_multiview_videos(videos_native, out_sub, fps=args.fps)
            save_preview_grid(
                videos_native,
                display_order=display_order,
                out_jpg=out_sub / "preview.jpg",
                title=f"DriveForge-PAV-AR (Native VAE) | {args.width}x{args.height} 4-step | seed={args.seed}",
                fps=args.fps,
            )
            save_preview_mp4(saved_native, display_order=display_order, out_mp4=out_sub / "preview.mp4", fps=args.fps)

        if args.decoder in ("super", "both"):
            dec_t0 = time.monotonic()
            videos_super = decode_latents_taew22_super(
                latent,
                camera_keys=cameras,
                weights_path=args.taew22_weights,
                taehv_py=args.taehv_py,
                device=device,
            )
            timings["super_decode_seconds"] = round(time.monotonic() - dec_t0, 2)
            out_sub = args.output_dir / "super" if args.decoder == "both" else args.output_dir
            saved_super = save_multiview_videos(videos_super, out_sub, fps=args.fps)
            save_preview_grid(
                videos_super,
                display_order=display_order,
                out_jpg=out_sub / "preview.jpg",
                title=f"DriveForge-PAV-AR (TAEW2.2-Super) | {args.width}x{args.height} 4-step | seed={args.seed}",
                fps=args.fps,
            )
            save_preview_mp4(saved_super, display_order=display_order, out_mp4=out_sub / "preview.mp4", fps=args.fps)

        meta = {
            "preset": "pav_ar",
            "checkpoint": str(args.checkpoint.name),
            "scene": scene.get("name", args.scene.name),
            "prompt": prompt,
            "width": args.width,
            "height": args.height,
            "num_frames": args.num_frames,
            "fps": args.fps,
            "seed": args.seed,
            "decoder": args.decoder,
            "cp_size": sp_context.size,
            **timings,
        }
        (args.output_dir / "metadata.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
        print(f"[DriveForge-AR] Done! Outputs saved to {args.output_dir}", flush=True)

    if dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
