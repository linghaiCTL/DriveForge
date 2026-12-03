#!/usr/bin/env python3
"""Download DriveForge checkpoints and upstream Wan2.2 auxiliary components from Hugging Face."""

import argparse
import hashlib
from pathlib import Path

from huggingface_hub import hf_hub_download, snapshot_download

DRIVEFORGE_REPO = "Magnefic/DriveForge"
WAN_AUX_REPO = "Wan-AI/Wan2.2-TI2V-5B"

CHECKPOINTS = {
    "pav_bi": {
        "filename": "pav_bi/model.safetensors",
        "sha256": "b2b23b9ba83907987528fe9ae68249129d506cdd3ae5e0c092d43094ad8941a3",
    },
    "pav_ar": {
        "filename": "pav_ar/model.safetensors",
        "sha256": "3ea6064122bbba125ffff4242efa839cbac2c90448a963cb4f0898fb9c912b5f",
    },
    "nuscenes_bi": {
        "filename": "nuscenes_bi/model.safetensors",
        "sha256": "c9f995453cc902b0939ff5061787f5c2210f2f877569ae25877ff4cc85323d8b",
    },
    "waymo_bi": {
        "filename": "waymo_bi/model.safetensors",
        "sha256": "ff882e2d386fbce5c0210efa7fb5fbe1591f7ff811eb4815e2689ca430ad44e0",
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(16 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description="Download DriveForge weights and/or upstream Wan2.2 auxiliary assets.")
    ap.add_argument(
        "--models",
        nargs="+",
        choices=[*CHECKPOINTS.keys(), "all"],
        default=["pav_ar"],
        help="Which DriveForge model checkpoints to download.",
    )
    ap.add_argument("--out-dir", type=Path, default=Path("weights"), help="Target directory for DriveForge checkpoints.")
    ap.add_argument("--download-aux", action="store_true", help="Also download Wan2.2 VAE, UMT5-XXL, and tokenizer.")
    ap.add_argument("--aux-dir", type=Path, default=Path("weights/wan-aux"), help="Target directory for Wan2.2 auxiliary files.")
    ap.add_argument("--skip-verify", action="store_true", help="Skip SHA256 verification after download.")
    args = ap.parse_args()

    selected = list(CHECKPOINTS.keys()) if "all" in args.models else args.models
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for key in selected:
        spec = CHECKPOINTS[key]
        print(f"Downloading {DRIVEFORGE_REPO}/{spec['filename']} -> {args.out_dir} ...", flush=True)
        local_path = Path(
            hf_hub_download(
                repo_id=DRIVEFORGE_REPO,
                filename=spec["filename"],
                local_dir=str(args.out_dir),
            )
        )
        if not args.skip_verify:
            digest = sha256_file(local_path)
            if digest != spec["sha256"]:
                raise RuntimeError(f"SHA256 mismatch for {key}: expected {spec['sha256']}, got {digest}")
            print(f"Verified {key} SHA256: {digest[:16]}...", flush=True)

    if args.download_aux:
        args.aux_dir.mkdir(parents=True, exist_ok=True)
        print(f"Downloading Wan2.2 auxiliary components from {WAN_AUX_REPO} -> {args.aux_dir} ...", flush=True)
        snapshot_download(
            repo_id=WAN_AUX_REPO,
            local_dir=str(args.aux_dir),
            allow_patterns=[
                "Wan2.2_VAE.pth",
                "models_t5_umt5-xxl-enc-bf16.pth",
                "google/umt5-xxl/*",
            ],
        )
        print(f"Auxiliary components ready in {args.aux_dir}", flush=True)


if __name__ == "__main__":
    main()
