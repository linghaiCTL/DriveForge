"""Strict restoration of complete DriveForge multiview DiT checkpoints.

The original ``from_pretrained`` warm-start path remains unchanged. This path
restores all trained control/CV/GeoRay weights and needs no original DiT shards.
VAE, T5 and tokenizer files are still supplied through the usual model directory.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file


def resolve_inference_device(device=None):
    if device is not None:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    npu = getattr(torch, "npu", None)
    if npu is not None and npu.is_available():
        return torch.device("npu", npu.current_device())
    return torch.device("cpu")


def _normalized_keys(keys):
    result = {}
    for key in keys:
        name = key.removeprefix("wan.dit.")
        if name in result:
            raise ValueError(f"Duplicate DiT key after removing wan.dit. prefix: {name}")
        result[name] = key
    return result


def inspect_multiview_checkpoint(checkpoint):
    """Read architecture-defining shapes without loading 14 GB of tensors."""
    with safe_open(str(checkpoint), framework="pt", device="cpu") as f:
        keys = _normalized_keys(f.keys())
        required = {"patch_embedding.weight", "view_embedding.weight", "control_embedder.weight"}
        missing = required - keys.keys()
        if missing:
            raise ValueError(f"Not a complete multiview-control checkpoint; missing {sorted(missing)}")
        patch = f.get_slice(keys["patch_embedding.weight"]).get_shape()
        view = f.get_slice(keys["view_embedding.weight"]).get_shape()
    geo = any(k.startswith("geo_view_conditioner.") for k in keys)
    if len(patch) != 5 or len(view) != 2 or patch[1] != 48 + view[1] + (26 if geo else 0):
        raise ValueError("Checkpoint patch/view/GeoRay channel shapes are inconsistent")
    return dict(view_condition_mode="georay" if geo else "id",
                view_condition_dim=view[1], n_cameras_emb=view[0],
                enable_cross_view_attn=any(k.startswith("cross_view_attn_blocks.") for k in keys),
                patch_input_channels=patch[1], tensors=len(keys))


def load_complete_dit_checkpoint(dit, checkpoint, *, expected_sha256=None):
    """Validate every key/shape/value before assigning the complete state.

    No channel padding, missing-key allowances or adapter reinitialization are
    applied here. Partial/base checkpoints should use the original warm start.
    """
    h = hashlib.sha256()
    with open(checkpoint, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    if expected_sha256 is not None and h.hexdigest() != expected_sha256.lower():
        raise ValueError("Checkpoint SHA256 does not match expected_sha256")
    raw = load_file(str(checkpoint), device="cpu")
    names = _normalized_keys(raw)
    state = {name: raw[key] for name, key in names.items()}
    expected = dit.state_dict()
    missing, unexpected = expected.keys() - state.keys(), state.keys() - expected.keys()
    if missing or unexpected:
        raise ValueError(f"Complete DiT checkpoint required: missing={sorted(missing)[:8]}, "
                         f"unexpected={sorted(unexpected)[:8]}")
    for name, value in state.items():
        if value.shape != expected[name].shape:
            raise ValueError(f"Checkpoint shape mismatch for {name}: {tuple(value.shape)} "
                             f"!= {tuple(expected[name].shape)}")
        if value.is_floating_point():
            flat = value.reshape(-1)
            for offset in range(0, flat.numel(), 8 << 20):
                if not torch.isfinite(flat[offset:offset + (8 << 20)]).all():
                    raise ValueError(f"Non-finite checkpoint tensor: {name}")
    dit.load_state_dict(state, strict=True, assign=True)
    if any(p.is_meta for p in dit.parameters()):
        raise ValueError("Unmaterialized DiT parameter after full restoration")
    # Fresh zero-init equivalence checks do not apply to restored trained towers.
    dit._m2_zero_init_validated = True
    return dict(complete=True, sha256=h.hexdigest(), tensors=len(state), parameters=sum(p.numel() for p in dit.parameters()),
                missing_keys=[], unexpected_keys=[], all_tensors_finite=True)


def _load_auxiliary(model_path, name):
    from ..modules.core import ModelConfig
    from ..modules.core.vram.initialization import skip_model_initialization
    from ..wan.wan import _import_model_class, _resolve_model_config_from_hint

    path = Path(model_path) / name
    if not path.is_file():
        raise FileNotFoundError(path)
    config = _resolve_model_config_from_hint(name, ModelConfig(model_id="Wan-AI/Wan2.2-TI2V-5B"))
    with skip_model_initialization():
        model = _import_model_class(config["model_class"])(**config.get("extra_kwargs", {}))
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if "state_dict_converter" in config:
        state = _import_model_class(config["state_dict_converter"])(state)
    model.load_state_dict(state, strict=True, assign=True)
    model.eval().requires_grad_(False)
    return model


def load_finetuned_multiview_pipeline(model_path, checkpoint, *, device=None,
        torch_dtype=torch.bfloat16, view_condition_mode=None, enable_cross_view_attn=None,
        control_keys=("world_scenario",), cross_view_attn_map=None, expected_sha256=None):
    """Restore a full Wan2.2-TI2V-5B teacher using only local model assets.

    Architecture flags default to checkpoint inspection. Explicit conflicting
    flags are rejected. The existing pipeline class and generation API are used.
    """
    from driveforge.configs import MODEL_CONFIGS
    from ..modules.core.vram.initialization import skip_model_initialization
    from ..wan.wan_video_dit import WanModel
    from ..wan.wan_video_text_encoder import HuggingfaceTokenizer
    from .multiview_wan_cond import MultiViewWanVideoCond

    model_path = Path(model_path)
    tokenizer_path = model_path / "google/umt5-xxl"
    if not tokenizer_path.is_dir():
        raise FileNotFoundError(tokenizer_path)
    layout = inspect_multiview_checkpoint(checkpoint)
    for key, supplied in [("view_condition_mode", view_condition_mode),
                          ("enable_cross_view_attn", enable_cross_view_attn)]:
        if supplied is not None and supplied != layout[key]:
            raise ValueError(f"{key}={supplied!r} conflicts with checkpoint {layout[key]!r}")
    configs = [v["extra_kwargs"] for v in MODEL_CONFIGS
               if v.get("model_name") == "wan_video_dit" and v.get("extra_kwargs", {}).get("dim") == 3072]
    if not configs or any(v != configs[0] for v in configs):
        raise ValueError("Ambiguous registered Wan2.2-TI2V-5B configuration")
    if tuple(control_keys) != ("world_scenario",):
        raise ValueError("This PAV teacher restoration path requires one world_scenario branch")
    target = resolve_inference_device(device)
    old_dtype = torch.get_default_dtype()
    old_check = os.environ.get("WAN_COND_DISABLE_M2_VALIDATION")
    torch.set_default_dtype(torch_dtype)
    os.environ["WAN_COND_DISABLE_M2_VALIDATION"] = "1"
    try:
        with torch.device("cpu"):
            vae = _load_auxiliary(model_path, "Wan2.2_VAE.pth")
            text = _load_auxiliary(model_path, "models_t5_umt5-xxl-enc-bf16.pth")
            tokenizer = HuggingfaceTokenizer(name=str(tokenizer_path), seq_len=512, clean="whitespace")
            with skip_model_initialization():
                base = WanModel(**configs[0])
                pipe = MultiViewWanVideoCond(base, vae, text, tokenizer, device=target,
                    torch_dtype=torch_dtype, control_keys=list(control_keys), num_control_branches=1,
                    view_condition_dim=layout["view_condition_dim"], n_cameras_emb=layout["n_cameras_emb"],
                    view_condition_mode=layout["view_condition_mode"],
                    enable_cross_view_attn=layout["enable_cross_view_attn"],
                    cross_view_attn_map=cross_view_attn_map)
            pipe.checkpoint_load_report = load_complete_dit_checkpoint(
                pipe.dit, checkpoint, expected_sha256=expected_sha256)
    finally:
        torch.set_default_dtype(old_dtype)
        if old_check is None:
            os.environ.pop("WAN_COND_DISABLE_M2_VALIDATION", None)
        else:
            os.environ["WAN_COND_DISABLE_M2_VALIDATION"] = old_check
    pipe.eval().requires_grad_(False)
    pipe.to(device=target, dtype=torch_dtype)
    return pipe
