"""Pure-inference generation routines for DriveForge bidirectional and autoregressive models."""

from types import MappingProxyType
from typing import Callable, Optional, Sequence, Tuple

import torch

from driveforge.models.modules.chunk_causal import chunk_ranges
from driveforge.models.modules.sequence_parallel import SequenceParallelContext


def _slice_views(value, start: int, end: int, views: int, total: int):
    if value is None:
        return None
    if isinstance(value, list):
        return [_slice_views(x, start, end, views, total) for x in value]
    if value.ndim == 5:
        return torch.cat([value[:, :, v * total + start : v * total + end] for v in range(views)], dim=2)
    if value.shape == (1, views * total):
        return value.reshape(1, views, total)[:, :, start:end].reshape(1, -1)
    raise ValueError(f"Unsupported per-view temporal tensor shape: {tuple(value.shape)}")


def _common_kwargs(inputs, start: int = 0, end: Optional[int] = None, history=None, commit=None):
    views = int(inputs.n_views)
    total = inputs.input_latents.shape[2] // views
    if end is None:
        end = total
    return dict(
        context=inputs.context,
        n_views=views,
        view_indices_B_T_latent=_slice_views(inputs.view_indices_B_T_latent, start, end, views, total),
        num_conditional_frames_per_view=inputs.num_conditional_frames_per_view,
        control_latents=_slice_views(inputs.control_latents, start, end, views, total),
        camera_conditions=inputs.camera_conditions,
        control_context_scale=getattr(inputs, "control_context_scale", 1.0),
        frame_start=start,
        kv_history=history,
        kv_commit=commit,
    )


def _pin_conditional_frames(x: torch.Tensor, inputs, start: int, end: int) -> torch.Tensor:
    views = int(inputs.n_views)
    total = inputs.input_latents.shape[2] // views
    first = _slice_views(inputs.first_frame_latents, start, end, views, total)
    slots = torch.arange(start, end, device=x.device)[None, :]
    keep = (slots < inputs.num_conditional_frames_per_view[:, None]).reshape(1, 1, -1, 1, 1)
    return torch.where(keep, first, x)


@torch.inference_mode()
def generate_bidirectional(
    pipe,
    inputs,
    seed: int = 42,
    num_inference_steps: int = 50,
    cfg_scale: float = 5.0,
    sigma_shift: float = 5.0,
    progress_callback: Optional[Callable] = None,
) -> torch.Tensor:
    """Run bidirectional multi-view flow-matching generation (DriveForge-*-Bi).

    Returns generated multi-view latents of shape ``[1, C, V * T_lat, H_lat, W_lat]``.
    """
    pipe.dit.causal_attention = False

    # Pre-encode negative empty prompt once and offload T5 to CPU to save VRAM during denoising.
    pipe.text_encoder.to(pipe.device)
    negative = pipe.encode_prompt("")
    if not torch.isfinite(negative).all():
        raise RuntimeError("Non-finite negative prompt embedding")
    pipe.text_encoder.to("cpu")
    torch.cuda.empty_cache()

    original_encode = pipe.encode_prompt

    def _cached_empty(prompt, *args, **kwargs):
        if prompt == "" and not args and not kwargs:
            return negative
        pipe.text_encoder.to(pipe.device)
        out = original_encode(prompt, *args, **kwargs)
        pipe.text_encoder.to("cpu")
        return out

    pipe.encode_prompt = _cached_empty
    try:
        kwargs = dict(
            seed=seed,
            cfg_scale=cfg_scale,
            num_inference_steps=num_inference_steps,
            sigma_shift=sigma_shift,
            tiled=True,
            return_latents=True,
        )
        if progress_callback is not None:
            kwargs["progress_bar_cmd"] = progress_callback
        latent = pipe.generate_multiview(inputs, **kwargs)
    finally:
        pipe.encode_prompt = original_encode

    if not torch.isfinite(latent).all():
        raise RuntimeError("Non-finite latent output from bidirectional generation")
    return latent


@torch.inference_mode()
def generate_autoregressive(
    pipe,
    inputs,
    seed: int = 42,
    schedule: Sequence[float] = (1000.0, 750.0, 500.0, 250.0),
    num_frame_per_block: int = 3,
    sp_context: Optional[SequenceParallelContext] = None,
    chunk_callback: Optional[Callable[[int, int], None]] = None,
) -> torch.Tensor:
    """Run 4-step chunk-causal autoregressive rollout with KV caching (DriveForge-PAV-AR).

    Supports both single-GPU (``CP=1``) and multi-GPU Ulysses Sequence Parallelism
    when ``sp_context`` is initialized via ``init_inference_sequence_parallel()``.
    Set ``DRIVEFORGE_KV_CACHE_CPU=1`` to keep KV caches on CPU on single GPUs;
    leave unset for GPU-resident real-time streaming.

    Returns generated multi-view latents of shape ``[1, C, V * T_lat, H_lat, W_lat]``.
    """
    if sp_context is None:
        sp_context = getattr(pipe, "sp_context", None) or SequenceParallelContext()
    pipe.enable_sequence_parallel(sp_context)
    pipe.dit.causal_attention = True
    pipe.dit.num_frame_per_block = int(num_frame_per_block)

    # Offload text encoder before rollout to free VRAM for KV cache.
    pipe.text_encoder.to("cpu")
    torch.cuda.empty_cache()

    clean = inputs.input_latents
    views = int(inputs.n_views)
    total = clean.shape[2] // views
    schedule = tuple(float(t) for t in schedule)
    if not schedule:
        raise ValueError("schedule must be non-empty")

    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))

    initial = torch.randn_like(clean)
    history = {}
    generated = [[] for _ in range(views)]
    exit_step = len(schedule) - 1

    for start, end in chunk_ranges(total, num_frame_per_block):
        current = _pin_conditional_frames(
            _slice_views(initial, start, end, views, total), inputs, start, end
        )
        frozen = MappingProxyType(dict(history))

        for j, t in enumerate(schedule):
            ts = torch.tensor([t], device=current.device, dtype=torch.float32)
            pred = pipe.dit(
                latents=current,
                timestep=ts,
                **_common_kwargs(inputs, start, end, history=frozen),
            )
            x0 = _pin_conditional_frames(current - (t / 1000.0) * pred, inputs, start, end)
            if j < exit_step:
                sigma = schedule[j + 1] / 1000.0
                current = _pin_conditional_frames(
                    (1.0 - sigma) * x0 + sigma * torch.randn_like(x0),
                    inputs,
                    start,
                    end,
                )

        # Clean t=0 pass commits ONLY generated/conditional clean frames to the KV cache.
        sink = {}
        pipe.dit(
            latents=x0,
            timestep=torch.zeros(1, device=x0.device, dtype=torch.float32),
            **_common_kwargs(inputs, start, end, history=frozen, commit=sink),
        )
        history = sink
        for v in range(views):
            generated[v].append(x0[:, :, v * (end - start):(v + 1) * (end - start)])
        if chunk_callback is not None:
            chunk_callback(end, total)

    latent = torch.cat([torch.cat(chunks, dim=2) for chunks in generated], dim=2)
    if not torch.isfinite(latent).all():
        raise RuntimeError("Non-finite latent output from autoregressive rollout")
    return latent
