"""Strict loader for DriveForge BF16 multi-view diffusion checkpoints.

Loads a standalone DriveForge safetensors checkpoint together with upstream
Wan2.2 auxiliary components (Wan2.2_VAE.pth, models_t5_umt5-xxl-enc-bf16.pth,
and the google/umt5-xxl tokenizer) with strict parameter verification and zero
uninitialized fallback weights.
"""

from contextlib import contextmanager
from pathlib import Path
import os
from typing import Optional, Sequence

import torch
from safetensors.torch import load_file

from driveforge.models.modules.core import ModelConfig
from driveforge.models.modules.core.vram.initialization import skip_model_initialization
from driveforge.models.wan.wan import _load_model
from driveforge.models.wan.wan_video_dit import WanModel, set_attention_backend
from driveforge.models.wan.wan_video_text_encoder import HuggingfaceTokenizer
from driveforge.models.wan_mv.multiview_wan_cond import MultiViewWanVideoCond
from driveforge.rig_config import load_camera_rig


# Exact Wan2.2-TI2V-5B backbone configuration extended by DriveForge (~7.009B params).
DIT_KWARGS = dict(
    has_image_input=False,
    patch_size=[1, 2, 2],
    in_dim=48,
    dim=3072,
    ffn_dim=14336,
    freq_dim=256,
    text_dim=4096,
    out_dim=48,
    num_heads=24,
    num_layers=30,
    eps=1e-6,
    seperated_timestep=True,
    require_clip_embedding=False,
    require_vae_embedding=False,
    fuse_vae_embedding_in_latents=True,
    vae_downsample_factor=16,
)

EXPECTED_DIT_PARAMS = 7008909946

MODEL_PRESETS = {
    "pav_bi": {
        "cameras": ["front_wide", "cross_right", "rear_right", "rear_left", "cross_left"],
        "display_order": ["cross_left", "front_wide", "cross_right", "rear_left", "rear_right"],
        "view_ids": [0, 1, 2, 4, 5],
        "rig_config": None,  # uses default surround ring (equivalent to pav-camera-rig.json)
        "causal": False,
        "width": 1280,
        "height": 704,
        "steps": 50,
        "cfg": 5.0,
        "sigma_shift": 5.0,
    },
    "pav_ar": {
        "cameras": ["front_wide", "cross_right", "rear_right", "rear_left", "cross_left"],
        "display_order": ["cross_left", "front_wide", "cross_right", "rear_left", "rear_right"],
        "view_ids": [0, 1, 2, 4, 5],
        "rig_config": None,
        "causal": True,
        "width": 832,
        "height": 480,
        "steps": 4,
        "cfg": 1.0,
        "sigma_shift": 1.0,
        "schedule": (1000.0, 750.0, 500.0, 250.0),
        "num_frame_per_block": 3,
    },
    "nuscenes_bi": {
        "cameras": ["CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_RIGHT", "CAM_BACK_LEFT", "CAM_FRONT_LEFT"],
        "display_order": ["CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT", "CAM_BACK_LEFT", "CAM_BACK_RIGHT"],
        "view_ids": [0, 1, 2, 4, 5],
        "rig_config": "configs/nuscenes-camera-rig.json",
        "causal": False,
        "width": 1280,
        "height": 704,
        "steps": 50,
        "cfg": 5.0,
        "sigma_shift": 5.0,
    },
    "waymo_bi": {
        "cameras": ["pinhole_front", "pinhole_front_right", "pinhole_side_right", "pinhole_side_left", "pinhole_front_left"],
        "display_order": ["pinhole_front_left", "pinhole_front", "pinhole_front_right", "pinhole_side_left", "pinhole_side_right"],
        "view_ids": [0, 1, 2, 4, 5],
        "rig_config": "configs/waymo-camera-rig.json",
        "causal": False,
        "width": 1280,
        "height": 704,
        "steps": 50,
        "cfg": 5.0,
        "sigma_shift": 5.0,
    },
}


@contextmanager
def _meta_construction():
    key = "WAN_COND_DISABLE_M2_VALIDATION"
    previous = os.environ.get(key)
    os.environ[key] = "1"
    try:
        with skip_model_initialization():
            yield
    finally:
        if previous is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = previous


def load_pipeline(
    checkpoint_path: str | Path,
    aux_dir: str | Path,
    camera_keys: Sequence[str],
    camera_rig_config: Optional[str | Path] = None,
    causal: bool = False,
    num_frame_per_block: int = 3,
    device: str | torch.device = "cuda",
    attention_backend: str = "sdpa",
) -> MultiViewWanVideoCond:
    """Load a complete DriveForge multi-view pipeline with strict weight verification.

    Args:
        checkpoint_path: Path to a DriveForge BF16 ``.safetensors`` checkpoint.
        aux_dir: Directory containing ``Wan2.2_VAE.pth``,
            ``models_t5_umt5-xxl-enc-bf16.pth``, and ``google/umt5-xxl/``.
        camera_keys: Ordered list of 5 camera keys matching the dataset rig.
        camera_rig_config: Optional JSON camera rig specification (required for
            nuScenes and Waymo; optional for PAV).
        causal: ``True`` for DriveForge-PAV-AR chunk-causal inference; ``False``
            for bidirectional DriveForge-*-Bi checkpoints.
        num_frame_per_block: Latent frames per causal block (default 3).
        device: Target torch device (default ``"cuda"``).
        attention_backend: Attention backend passed to ``set_attention_backend``
            (default ``"sdpa"``).
    """
    aux = Path(aux_dir)
    checkpoint = Path(checkpoint_path)
    t5_path = aux / "models_t5_umt5-xxl-enc-bf16.pth"
    vae_path = aux / "Wan2.2_VAE.pth"
    tokenizer_path = aux / "google" / "umt5-xxl"

    for path in (
        checkpoint,
        t5_path,
        vae_path,
        tokenizer_path / "tokenizer_config.json",
        tokenizer_path / "spiece.model",
    ):
        if not path.is_file():
            raise FileNotFoundError(f"Required model asset not found: {path}")

    set_attention_backend(attention_backend)
    torch_device = torch.device(device)
    dtype = torch.bfloat16
    cameras = [c.strip() for c in camera_keys]
    rig = load_camera_rig(str(camera_rig_config), cameras, 16) if camera_rig_config else {}

    def _load_component(path: Path, expected_name: str):
        cfg = ModelConfig(path=str(path), skip_download=True)
        name, model = _load_model(str(path), dtype, torch_device, cfg)
        if name != expected_name:
            raise RuntimeError(f"Expected {expected_name}, got {name} for {path}")
        return model

    text_encoder = _load_component(t5_path, "wan_video_text_encoder")
    vae = _load_component(vae_path, "wan_video_vae")
    tokenizer = HuggingfaceTokenizer(
        name=str(tokenizer_path),
        seq_len=512,
        clean="whitespace",
        local_files_only=True,
    )

    with _meta_construction():
        base = WanModel(**DIT_KWARGS)
        pipe = MultiViewWanVideoCond(
            base,
            vae,
            text_encoder,
            tokenizer,
            device=torch_device,
            torch_dtype=dtype,
            control_keys=["world_scenario"],
            num_control_branches=1,
            enable_cross_view_attn=True,
            view_condition_mode="georay",
            view_condition_dim=6,
            n_cameras_emb=16,
            cross_view_attn_map=rig.get("cross_view_attn_map") if rig else None,
        )
    del base

    if (
        len(pipe.dit.blocks) != 30
        or len(pipe.dit.control_blocks) != 5
        or len(pipe.dit.cross_view_attn_blocks) != 30
        or pipe.dit.patch_embedding.in_channels != 80
        or pipe.dit.control_embedder.in_channels != 48
    ):
        raise RuntimeError("Constructed DriveForge DiT architecture does not match expected layout")

    state = load_file(str(checkpoint), device="cpu")
    normalized = {}
    for key, value in state.items():
        name = key.removeprefix("wan.dit.")
        if name in normalized:
            raise ValueError(f"Checkpoint key collision after prefix normalization: {name}")
        normalized[name] = value
    if not normalized:
        raise ValueError(f"Empty checkpoint: {checkpoint}")

    incompatible = pipe.dit.load_state_dict(normalized, strict=True, assign=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"Strict checkpoint load failed: {incompatible}")
    del normalized, state

    remaining_meta = [
        name
        for name, tensor in list(pipe.dit.named_parameters()) + list(pipe.dit.named_buffers())
        if tensor.is_meta
    ]
    if remaining_meta:
        raise RuntimeError(f"Unmaterialized meta tensors after load: {remaining_meta}")

    total_params = sum(p.numel() for p in pipe.dit.parameters())
    if total_params != EXPECTED_DIT_PARAMS:
        raise RuntimeError(f"Expected {EXPECTED_DIT_PARAMS} DiT parameters, got {total_params}")

    pipe.dit.to(device=torch_device, dtype=dtype)
    pipe.dit.causal_attention = bool(causal)
    pipe.dit.num_frame_per_block = int(num_frame_per_block)
    pipe.dit._m2_zero_init_validated = True
    pipe.eval()
    pipe.requires_grad_(False)
    return pipe
