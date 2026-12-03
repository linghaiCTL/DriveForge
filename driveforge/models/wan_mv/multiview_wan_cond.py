"""MultiViewWanVideoCond — multi-view x condition pipeline (cond x mv Phase 1).

``WanVideoCond`` subclass whose DiT is a :class:`MultiViewWanCondModel`.
Consumes Phase 0 ``MultiViewCondDataset`` samples (``dataset/multiview/``) and
produces the V*T-latent-layout inputs expected by the multiview DiT forward.

Layout contract (mirrors the multiview repo):

- ``input_latents``: ``(1, 48, V*T_latent, H/16, W/16)`` — per-view VAE encodes
  concatenated along the time axis;
- ``control_latents``: single-branch mode → ``(1, 48*N, V*T_latent, H, W)``
  (channel concat + 1/sqrt(N) scaling, same as the single-view cond pipeline);
  multi-branch mode → list of ``(1, 48, V*T_latent, H, W)``;
- a condition key missing the whole sample is ``None``; a key missing a single
  view is zero-filled at that view's slot (same "missing condition -> zero
  latent" semantics as the single-view cond pipeline).
"""

import math
import warnings
from dataclasses import dataclass
from typing import List, Optional, Sequence, Union

import torch
from tqdm import tqdm

from ..wan.wan import WanVideo
from ..wan.wan_cond import WanVideoCond
from .multiview_wan_cond_video_dit import MultiViewWanCondModel
from ..modules.sequence_parallel import SequenceParallelContext


@dataclass
class MultiViewWanCondInputs:
    input_latents: torch.Tensor                     # (1, 48, V*T_lat, H, W)
    context: torch.Tensor                           # (1, 512, D) or (1, V*512, D)
    n_views: int
    view_indices_selection: torch.Tensor            # (V,) global view ids
    view_indices_B_T_latent: torch.Tensor           # (1, V*T_lat)
    num_conditional_frames_per_view: torch.Tensor   # (V,)
    num_frames_per_view_latent: int
    control_latents: Optional[Union[torch.Tensor, List[torch.Tensor]]] = None
    control_context_scale: float = 1.0
    first_frame_latents: Optional[torch.Tensor] = None  # sparse (1, 48, V*T_lat, H, W)
    per_view_caption: bool = False
    camera_conditions: Optional[dict] = None


class MultiViewWanVideoCond(WanVideoCond):
    """WanVideoCond with a multiview DiT and per-view condition encoding."""

    def __init__(self, *args, control_keys=None, num_control_branches=1,
                 prompt_dropout_prob=0.2, view_condition_dim=6, n_cameras_emb=16,
                 view_condition_mode="id", enable_cross_view_attn=False, cross_view_attn_map=None,
                 **kwargs):
        # Deliberately skip WanVideoCond.__init__ (it would wrap the DiT in a
        # plain WanCondModel); replicate its setup with the multiview DiT.
        WanVideo.__init__(self, *args, **kwargs)
        self.control_keys = control_keys or ["world_scenario", "lidar"]
        self.num_control_branches = num_control_branches
        self.prompt_dropout_prob = prompt_dropout_prob
        self._empty_prompt_embedding = None
        self.view_condition_dim = view_condition_dim + (26 if view_condition_mode == "georay" else 0)
        self.n_cameras_emb = n_cameras_emb
        vae_z_dim = getattr(
            getattr(self.vae, "model", None), "z_dim",
            getattr(self.vae, "z_dim", self.dit.in_dim)
        )
        self.dit = MultiViewWanCondModel(
            self.dit,
            control_keys=self.control_keys,
            latent_channels=vae_z_dim,
            num_control_branches=num_control_branches,
            view_condition_dim=view_condition_dim,
            n_cameras_emb=n_cameras_emb,
            view_condition_mode=view_condition_mode,
            enable_cross_view_attn=enable_cross_view_attn,
            cross_view_attn_map=cross_view_attn_map,
        )

    @classmethod
    def from_pretrained(
        cls,
        model_configs,
        tokenizer_config=None,
        device="cpu",
        torch_dtype=torch.bfloat16,
        control_keys=None,
        num_control_branches=1,
        prompt_dropout_prob=0.2,
        view_condition_dim=6,
        n_cameras_emb=16,
        view_condition_mode="id",
        enable_cross_view_attn=False,
        cross_view_attn_map=None,
    ):
        """Load base components via WanVideo.from_pretrained, wrap with the
        multiview-cond DiT. Mirrors WanVideoCond.from_pretrained."""
        base_instance = WanVideo.from_pretrained(
            model_configs=model_configs,
            tokenizer_config=tokenizer_config,
            device=device,
            torch_dtype=torch_dtype,
        )
        model = cls(
            base_instance.dit,
            base_instance.vae,
            base_instance.text_encoder,
            base_instance.tokenizer,
            device=device,
            torch_dtype=torch_dtype,
            control_keys=control_keys,
            num_control_branches=num_control_branches,
            prompt_dropout_prob=prompt_dropout_prob,
            view_condition_dim=view_condition_dim,
            n_cameras_emb=n_cameras_emb,
            view_condition_mode=view_condition_mode,
            enable_cross_view_attn=enable_cross_view_attn,
            cross_view_attn_map=cross_view_attn_map,
        )
        model.eval()
        model.requires_grad_(False)
        return model

    # ------------------------------------------------------------------ prompts

    def enable_sequence_parallel(self, context, synchronize_parameters=True):
        if context.enabled and any(p.requires_grad for module in (self.vae, self.text_encoder)
                                   for p in module.parameters()):
            raise ValueError("Sequence parallel input encoding currently requires frozen VAE/text encoders")
        self.sp_context = context
        self.dit.enable_sequence_parallel(context)
        if synchronize_parameters:
            context.synchronize_module(self.dit)

    def _encode_prompts_multiview(self, prompt, n_views: int):
        """Single caption -> (1, 512, D) broadcast; list[str][V] -> (1, V*512, D).

        Per-view captions are concatenated into one long KV that every view
        attends to (same convention as the multiview repo; true per-view text
        routing is follow-up work).
        """
        if isinstance(prompt, str):
            return self.encode_prompt(prompt), False
        if not isinstance(prompt, list):
            raise TypeError(f"prompt must be str or list[str], got {type(prompt)}.")
        if len(prompt) != n_views:
            raise ValueError(f"len(prompt)={len(prompt)} does not match n_views={n_views}.")
        if not all(isinstance(p, str) for p in prompt):
            raise TypeError("per-view prompts must all be str.")
        per_view = [self.encode_prompt(p) for p in prompt]
        return torch.cat(per_view, dim=1), True

    # --------------------------------------------------------------- preparation

    def _normalize_conditional_frames(self, num_conditional_frames_per_view, n_views):
        if isinstance(num_conditional_frames_per_view, int):
            values = [num_conditional_frames_per_view] * n_views
        else:
            values = [int(v) for v in num_conditional_frames_per_view]
        if len(values) != n_views:
            raise ValueError(
                f"num_conditional_frames_per_view has {len(values)} entries, expected {n_views}."
            )
        if any(v < 0 for v in values):
            raise ValueError(
                f"num_conditional_frames_per_view entries must be >= 0, got {values}."
            )
        return torch.tensor(values, dtype=torch.long, device=self.device)

    def _encode_condition_views(self, per_view_frames, per_view_latents, key,
                                tiled, tile_size, tile_stride):
        """Encode one condition key's per-view videos; None view -> zero latent."""
        latents = []
        for v in range(len(per_view_latents)):
            frames = per_view_frames[v]
            if frames is None:
                latents.append(torch.zeros_like(per_view_latents[v]))
            else:
                latents.append(self._encode_single_condition(
                    frames, per_view_latents[v], f"{key}[view{v}]",
                    tiled=tiled, tile_size=tile_size, tile_stride=tile_stride,
                ))
        return latents

    def prepare_inputs_multiview(
        self, data, num_conditional_frames_per_view=1, tiled=False,
        tile_size=(30, 52), tile_stride=(15, 26),
    ):
        """SP leader encodes the sample; all ranks receive identical latent inputs."""
        context = getattr(self, "sp_context", SequenceParallelContext())
        def prepare():
            if isinstance(data, dict) and "__sp_error__" in data:
                raise ValueError(data["__sp_error__"])
            return self._prepare_inputs_multiview_local(
                data, num_conditional_frames_per_view, tiled, tile_size, tile_stride)
        if not context.enabled:
            return prepare()
        values = context.leader_call(lambda: vars(prepare()), self.device)
        return MultiViewWanCondInputs(**values)

    def _prepare_inputs_multiview_local(
        self,
        data: dict,
        num_conditional_frames_per_view: Union[int, Sequence[int]] = 1,
        tiled: bool = False,
        tile_size: tuple = (30, 52),
        tile_stride: tuple = (15, 26),
    ) -> MultiViewWanCondInputs:
        """Consume a MultiViewCondDataset sample, produce DiT inputs.

        Required fields (see ``dataset/multiview/multiview_cond_dataset.py``):
        ``videos`` (list[V][T] PIL), ``prompt`` (str | list[str][V]),
        ``view_indices_selection`` (LongTensor (V,)); each control key is a
        per-view list ([T] PIL | None per view) or None.
        """
        videos = data["videos"]
        if not videos:
            raise ValueError("prepare_inputs_multiview: 'videos' is empty.")
        n_views = len(videos)

        # 1. Per-view VAE encode -> (1, C, V*T_latent, H, W).
        per_view_latents = []
        for v, frames in enumerate(videos):
            if not frames:
                raise ValueError(f"View {v} has 0 frames; check the multiview dataset loader.")
            latent_v = self.encode_video(frames, tiled=tiled, tile_size=tile_size,
                                         tile_stride=tile_stride)
            if data.get("sf_firstframe_only"):
                if len(frames) != 1 or latent_v.shape[2] != 1:
                    raise ValueError("SF conditions must contain exactly one causal RGB latent")
                n_frames = int(data["num_frames_per_view"])
                if n_frames not in (49, 101): raise ValueError("SF first-frame input supports49 or101 frames")
                latent_frames = (n_frames - 1) // 4 + 1
                padded = latent_v.new_zeros((*latent_v.shape[:2], latent_frames, *latent_v.shape[3:]))
                padded[:, :, :1] = latent_v
                latent_v = padded
            per_view_latents.append(latent_v)
        ref_shape = per_view_latents[0].shape
        for v, lat in enumerate(per_view_latents[1:], start=1):
            if lat.shape != ref_shape:
                raise ValueError(
                    f"View {v} latent shape {tuple(lat.shape)} != view 0 {tuple(ref_shape)}."
                )
        T_latent = ref_shape[2]
        input_latents = torch.cat(per_view_latents, dim=2)

        # 2. Text (single broadcast caption or per-view long KV).
        prompt = data.get("prompt", "")
        context, per_view_caption = self._encode_prompts_multiview(prompt, n_views)
        if self.training and self.prompt_dropout_prob > 0:
            # Sample-level prompt dropout (same semantics as the single-view
            # cond pipeline; per-view text dropout is Phase 2 work).
            mask = torch.bernoulli(
                torch.tensor(1.0 - self.prompt_dropout_prob, device=context.device)
            ).to(dtype=context.dtype)
            context = context * mask

        # 3. Per-frame view ids: (1, V*T_latent).
        view_indices_selection = data["view_indices_selection"].to(self.device).long()
        if view_indices_selection.numel() != n_views:
            raise ValueError(
                f"view_indices_selection has {view_indices_selection.numel()} entries, "
                f"expected {n_views}."
            )
        if int(view_indices_selection.min().item()) < 0 or \
                int(view_indices_selection.max().item()) >= self.n_cameras_emb:
            raise ValueError(
                f"view_indices_selection values must be in [0, {self.n_cameras_emb}), "
                f"got {view_indices_selection.tolist()}."
            )
        view_indices_B_T_latent = (
            view_indices_selection.view(n_views, 1)
            .expand(n_views, T_latent)
            .reshape(1, n_views * T_latent)
        )

        # 4. Per-view condition videos -> per-key latents in V*T layout.
        control_keys = self.control_keys
        per_key_latents = []
        for key in control_keys:
            per_view_frames = data.get(key)
            if per_view_frames is None:
                per_key_latents.append(None)
                continue
            if not isinstance(per_view_frames, list) or len(per_view_frames) != n_views:
                raise ValueError(
                    f"Condition '{key}' must be a per-view list of length {n_views} "
                    f"(entries may be None); got {type(per_view_frames)}."
                )
            key_latents = self._encode_condition_views(
                per_view_frames, per_view_latents, key, tiled, tile_size, tile_stride
            )
            for v, lat in enumerate(key_latents):
                if lat.shape != ref_shape:
                    raise ValueError(
                        f"Condition '{key}' view {v} latent shape {tuple(lat.shape)} != "
                        f"main video {tuple(ref_shape)} — check frame count / resolution alignment."
                    )
            per_key_latents.append(torch.cat(key_latents, dim=2))  # (1, 48, V*T, H, W)

        if self.num_control_branches > 1:
            # Multi-branch: list of per-branch (1, 48, V*T, H, W); a missing key
            # is zero-filled from the first valid branch; all-missing -> None
            # (same semantics as WanVideoCond.encode_control_input).
            valid = [l for l in per_key_latents if l is not None]
            if not valid:
                control_latents = None
            else:
                reference = valid[0]
                control_latents = [
                    l if l is not None else torch.zeros_like(reference)
                    for l in per_key_latents
                ]
        else:
            # Single-branch: the control_embedder has a FIXED input width of
            # latent_channels * len(control_keys), so missing keys must be
            # zero-filled (never dropped), and the 1/sqrt(N) normalization uses
            # the full key count — both aligned with the single-view pipeline.
            zero_ref = torch.zeros_like(input_latents)
            filled = [l if l is not None else zero_ref for l in per_key_latents]
            result = torch.cat(filled, dim=1)
            if len(filled) > 1:
                result = result / math.sqrt(len(filled))
            control_latents = result

        # 5. Conditional-frame setup (per-view first k_v frames stay clean).
        num_cond = self._normalize_conditional_frames(num_conditional_frames_per_view, n_views)
        if int(num_cond.max().item()) > T_latent:
            warnings.warn(
                f"num_conditional_frames_per_view max={int(num_cond.max().item())} exceeds "
                f"T_latent={T_latent}; the whole view will be treated as clean (loss mask "
                "must account for this in Phase 2)."
            )
        first_frame_latents = None
        if getattr(self.dit, "fuse_vae_embedding_in_latents", False) and num_cond.sum().item() > 0:
            first_frame_latents = torch.zeros_like(input_latents)
            for v in range(n_views):
                k_v = int(num_cond[v].item())
                if k_v == 0:
                    continue
                start = v * T_latent
                first_frame_latents[:, :, start:start + k_v] = input_latents[
                    :, :, start:start + k_v
                ].detach()

        scale = data.get("control_context_scale")
        return MultiViewWanCondInputs(
            input_latents=input_latents,
            context=context,
            n_views=n_views,
            view_indices_selection=view_indices_selection,
            view_indices_B_T_latent=view_indices_B_T_latent,
            num_conditional_frames_per_view=num_cond,
            num_frames_per_view_latent=int(T_latent),
            control_latents=control_latents,
            control_context_scale=1.0 if scale is None else float(scale),
            first_frame_latents=first_frame_latents,
            per_view_caption=per_view_caption,
            camera_conditions=data.get("camera_conditions"),
        )

    # ------------------------------------------------------------------ forward

    def forward(
        self,
        latents: torch.Tensor,
        timestep: torch.Tensor,
        context: torch.Tensor,
        n_views: int,
        view_indices_B_T_latent: Optional[torch.Tensor] = None,
        num_conditional_frames_per_view: Optional[torch.Tensor] = None,
        y: Optional[torch.Tensor] = None,
        clip_feature: Optional[torch.Tensor] = None,
        control_latents: Optional[Union[torch.Tensor, List[torch.Tensor]]] = None,
        control_context_scale: float = 1.0,
        branch_active_mask: Optional[Union[List[float], torch.Tensor]] = None,
        use_gradient_checkpointing: bool = False,
        use_gradient_checkpointing_offload: bool = False,
        **kwargs,
    ):
        """Multi-view forward delegating to MultiViewWanCondModel."""
        return self.dit(
            latents=latents,
            timestep=timestep,
            context=context,
            n_views=n_views,
            view_indices_B_T_latent=view_indices_B_T_latent,
            num_conditional_frames_per_view=num_conditional_frames_per_view,
            y=y,
            clip_feature=clip_feature,
            control_latents=control_latents,
            control_context_scale=control_context_scale,
            branch_active_mask=branch_active_mask,
            use_gradient_checkpointing=use_gradient_checkpointing,
            use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
            **kwargs,
        )

    # ------------------------------------------------------------------ generate

    @torch.no_grad()
    def generate_multiview(
        self,
        inputs: MultiViewWanCondInputs,
        negative_prompt: str = "",
        seed: Optional[int] = None,
        rand_device: str = "cpu",
        cfg_scale: float = 1.0,
        num_inference_steps: int = 50,
        sigma_shift: float = 10.0,
        tiled: bool = True,
        tile_size: tuple = (30, 52),
        tile_stride: tuple = (15, 26),
        progress_bar_cmd=tqdm,
        control_context_scale: Optional[float] = None,
        return_latents: bool = False,
    ):
        """Multi-view denoise loop (Phase 3). Consumes the prepared inputs and
        returns ``list[V]`` of decoded per-view videos (PIL frame lists).

        Key differences from the single-view ``WanVideo.generate``:

        - noise/latents live in the ``(1, 48, V*T_lat, H, W)`` V*T layout
          (shape taken from ``inputs.input_latents``);
        - per-token timestep is built inside the multiview DiT from
          ``num_conditional_frames_per_view`` — the loop passes the scalar
          timestep unchanged;
        - after every scheduler step the first ``k_v`` latent frames of every
          view are re-pinned from ``inputs.first_frame_latents`` (no-op when
          all ``k_v == 0``);
        - CFG negative context is a single broadcast embedding; the positive
          context may be ``(1, 512, D)`` or per-view ``(1, V*512, D)`` — the
          two forward passes are independent, so KV lengths may differ;
        - decoding is strictly per view: the V*T latent is sliced into V
          ``(1, 48, T_lat, H, W)`` chunks and each is VAE-decoded separately
          (the causal 3D VAE would bleed across view boundaries otherwise).
        """
        self.eval()
        sp_context = getattr(self, "sp_context", SequenceParallelContext())
        if sp_context.enabled:
            inputs = MultiViewWanCondInputs(**sp_context.broadcast(
                vars(inputs) if sp_context.is_leader else None, self.device))
            if not sp_context.is_leader:
                progress_bar_cmd = lambda values: values
        scale = (inputs.control_context_scale if control_context_scale is None
                 else float(control_context_scale))
        self.scheduler.set_timesteps(num_inference_steps, device=self.device,
                                     shift=sigma_shift)

        n_views = inputs.n_views
        t_lat = inputs.num_frames_per_view_latent
        if inputs.input_latents.shape[2] != n_views * t_lat:
            raise ValueError(
                f"input_latents time dim {inputs.input_latents.shape[2]} != "
                f"n_views*t_lat ({n_views}*{t_lat})."
            )
        latents = self.generate_noise(inputs.input_latents.shape, seed=seed,
                                      rand_device=rand_device)
        if sp_context.enabled:
            latents = sp_context.broadcast(latents if sp_context.is_leader else None, self.device)

        def _repin_first_frames(x: torch.Tensor) -> None:
            if inputs.first_frame_latents is None:
                return
            for v in range(n_views):
                # Clamp to the view's own slot: prepare_inputs_multiview only
                # warns on k_v > t_lat, so bound the slice here to avoid
                # bleeding into the next view.
                k_v = min(int(inputs.num_conditional_frames_per_view[v].item()), t_lat)
                if k_v <= 0:
                    continue
                start = v * t_lat
                x[:, :, start:start + k_v] = inputs.first_frame_latents[
                    :, :, start:start + k_v
                ]

        _repin_first_frames(latents)

        context_posi = inputs.context
        context_nega = (sp_context.leader_call(lambda: self.encode_prompt(negative_prompt), self.device)
                        if cfg_scale != 1.0 else None)

        causal = getattr(self.dit, "causal_attention", False)
        from ..modules.chunk_causal import chunk_ranges
        ranges = chunk_ranges(t_lat, getattr(self.dit, "num_frame_per_block", 3)) if causal else ((0, t_lat),)
        for chunk_start, chunk_end in ranges:
          for progress_id, scalar_timestep in enumerate(progress_bar_cmd(self.scheduler.timesteps)):
            timestep = scalar_timestep.unsqueeze(0).to(dtype=torch.float32, device=self.device)
            if causal:
                # Completed history stays clean. Future RGB cannot influence
                # this chunk; the same policy holds in the WS control tower.
                frame_t = timestep.expand(n_views, t_lat).clone()
                frame_t[:, :chunk_start] = 0
                timestep = frame_t.reshape(1, -1)
            noise_pred_posi = self.forward(
                latents=latents,
                timestep=timestep,
                context=context_posi,
                n_views=n_views,
                view_indices_B_T_latent=inputs.view_indices_B_T_latent,
                num_conditional_frames_per_view=inputs.num_conditional_frames_per_view,
                control_latents=inputs.control_latents,
                camera_conditions=inputs.camera_conditions,
                control_context_scale=scale,
            )
            if cfg_scale != 1.0:
                noise_pred_nega = self.forward(
                    latents=latents,
                    timestep=timestep,
                    context=context_nega,
                    n_views=n_views,
                    view_indices_B_T_latent=inputs.view_indices_B_T_latent,
                    num_conditional_frames_per_view=inputs.num_conditional_frames_per_view,
                    control_latents=inputs.control_latents,
                    camera_conditions=inputs.camera_conditions,
                    control_context_scale=scale,
                )
                noise_pred = noise_pred_nega + cfg_scale * (noise_pred_posi - noise_pred_nega)
            else:
                noise_pred = noise_pred_posi
            updated = self.scheduler.step(noise_pred, scalar_timestep, latents)
            if causal:
                for view in range(n_views):
                    begin, end = view*t_lat+chunk_start, view*t_lat+chunk_end
                    latents[:, :, begin:end] = updated[:, :, begin:end]
            else:
                latents = updated
            _repin_first_frames(latents)

        if return_latents:
            return latents
        videos = []
        def decode():
            with self._maybe_grad(self.vae):
                for v in range(n_views):
                    lat_v = latents[:, :, v * t_lat:(v + 1) * t_lat]
                    decoded = self.vae.decode(
                        lat_v, device=self.device, tiled=tiled,
                        tile_size=tile_size, tile_stride=tile_stride,
                    )
                    videos.append(self.vae_output_to_video(decoded[0]))
        # All ranks observe decode failures before entering the next generation.
        sp_context.leader_call(decode, self.device)
        return videos if sp_context.is_leader else None
