"""Multi-view latent decoders: native Wan2.2 VAE and optional TAEW2.2-Super streaming."""

import importlib.util
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import torch
from PIL import Image


@torch.inference_mode()
def decode_latents_native(
    pipe,
    latent: torch.Tensor,
    camera_keys: Sequence[str],
    tile_size=(30, 52),
    tile_stride=(15, 26),
) -> Dict[str, List[Image.Image]]:
    """Decode multi-view latents ``[1, C, V * T_lat, H_lat, W_lat]`` with the native Wan2.2 VAE."""
    n_views = len(camera_keys)
    t_lat = latent.shape[2] // n_views
    pipe.vae.to(pipe.device)
    videos: Dict[str, List[Image.Image]] = {}
    for v, cam in enumerate(camera_keys):
        lat_v = latent[:, :, v * t_lat:(v + 1) * t_lat]
        dec = pipe.vae.decode(
            lat_v,
            device=pipe.device,
            tiled=True,
            tile_size=tile_size,
            tile_stride=tile_stride,
        )
        if not torch.isfinite(dec).all():
            raise RuntimeError(f"Non-finite decoded pixels for camera {cam}")
        videos[cam] = pipe.vae_output_to_video(dec[0])
        del dec
    return videos


def _load_taehv_module(taehv_py: Optional[str | Path] = None):
    if taehv_py is None:
        import taehv  # type: ignore
        return taehv
    path = Path(taehv_py)
    if not path.is_file():
        raise FileNotFoundError(f"taehv.py not found: {path}")
    spec = importlib.util.spec_from_file_location("_driveforge_taehv", str(path))
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


@torch.inference_mode()
def decode_latents_taew22_super(
    latent: torch.Tensor,
    camera_keys: Sequence[str],
    weights_path: str | Path,
    taehv_py: Optional[str | Path] = None,
    device: str | torch.device = "cuda",
) -> Dict[str, List[Image.Image]]:
    """Streaming BF16 decode across all 5 views in parallel using TAEW2.2-Super.

    Upstream ``taew2_2_super.pth`` and ``taehv.py`` are external dependencies
    (not bundled in DriveForge); see ``DATA.md`` for download instructions.
    """
    taehv = _load_taehv_module(taehv_py)
    n_views = len(camera_keys)
    t_lat = latent.shape[2] // n_views

    supervae = (
        taehv.TAEHV(str(weights_path))
        .bfloat16()
        .to(device)
        .eval()
        .requires_grad_(False)
    )
    supervae.encoder = torch.nn.Sequential()

    # Reshape [1, C, V*T_lat, H_lat, W_lat] -> [V, T_lat, C, H_lat, W_lat]
    z5 = (
        torch.cat([latent[:, :, v * t_lat : (v + 1) * t_lat] for v in range(n_views)], dim=0)
        .permute(0, 2, 1, 3, 4)
        .contiguous()
        .to(device=device, dtype=torch.bfloat16)
    )

    stream = taehv.StreamingTAEHV(supervae)
    rgb_chunks = []
    for k in range(t_lat):
        y = stream.decode(z5[:, k : k + 1])
        parts = []
        while y is not None:
            if not torch.isfinite(y).all():
                raise RuntimeError(f"Non-finite TAEW2.2-Super output at latent step {k}")
            parts.append(y)
            y = stream.decode()
        rgb_chunks.append(
            (torch.cat(parts, dim=1).float() * 255.0)
            .round()
            .clamp(0, 255)
            .byte()
            .permute(0, 1, 3, 4, 2)
            .cpu()
        )
    arr = torch.cat(rgb_chunks, dim=1).numpy()
    videos: Dict[str, List[Image.Image]] = {}
    for v, cam in enumerate(camera_keys):
        videos[cam] = [Image.fromarray(frame) for frame in arr[v]]
    return videos
