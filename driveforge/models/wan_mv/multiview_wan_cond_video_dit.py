"""MultiViewWanCondModel — multi-view controllable video DiT backbone.

Combines:

- ``WanCondModel`` control branch (``driveforge.models.wan.wan_cond_video_dit``):
  zero-init ``ControlEncoderDiTBlock`` tower with residual hint injection;
- Multi-view conditioning: GeoRay camera-geometry + learned view embeddings,
  ``(B*V)`` folding with per-view RoPE, and optional neighbor-ring cross-view
  attention applied after each base DiT block.

Data layout contract:

- ``latents``: ``(1, C, V*T_latent, H_latent, W_latent)`` — V views stacked
  along the time axis, each view occupying a contiguous ``T_latent`` slot.
- ``control_latents``: same ``V*T_latent`` layout for World-Scenario conditioning.
- Output: same layout as ``latents``.
"""

from typing import Dict, List, Optional, Union

from dataclasses import replace
import torch
import torch.nn as nn
from einops import rearrange

from ..wan.wan_cond_video_dit import WanCondModel, _m2_validation_enabled
from ..wan.wan_video_dit import (
    WanModel,
    gradient_checkpoint_forward,
    sinusoidal_embedding_1d,
)
from .multiview_cross_attn import CrossViewAttention
from .geometric_view_conditioner import GeoViewConditioner
from ..modules.sequence_parallel import (
    SequenceParallelContext, SequenceParallelAttentionInfo, TemporalShard,
)
from ..modules.chunk_causal import chunk_ranges


class MultiViewWanCondModel(WanCondModel):
    """WanCondModel extended with view-embedding input and (B*V) folding.

    Construction mirrors ``WanCondModel.__init__`` (reference-takeover of the
    base model + control tower), then:

    - ``patch_embedding`` is replaced by a widened Conv3d
      ``(latent_channels + view_condition_dim) -> dim`` whose first
      ``latent_channels`` input-channel weights are copied from the base and
      whose new channels are zero-initialized;
    - ``view_embedding`` (``nn.Embedding(n_cameras_emb, view_condition_dim)``,
      ``std=0.02``) is created fresh.
    """

    def __init__(
        self,
        base_model: WanModel,
        control_keys: List[str],
        latent_channels: int,
        num_control_branches: int = 1,
        view_condition_dim: int = 6,
        n_cameras_emb: int = 16,
        view_condition_mode: str = "id",
        enable_cross_view_attn: bool = False,
        cross_view_attn_map: Optional[Dict[int, List[int]]] = None,
    ):
        super().__init__(
            base_model=base_model,
            control_keys=control_keys,
            latent_channels=latent_channels,
            num_control_branches=num_control_branches,
        )

        old = self.patch_embedding
        if old.in_channels != latent_channels:
            raise ValueError(
                f"base patch_embedding.in_channels={old.in_channels} != latent_channels="
                f"{latent_channels}; the multiview extension expects to widen exactly the "
                "VAE latent channels (5B: 48)."
            )
        if view_condition_mode not in ("id", "georay"):
            raise ValueError("view_condition_mode must be id or georay")
        if view_condition_mode == "georay" and view_condition_dim != 6:
            raise ValueError("GeoRay retains exactly six legacy ID channels")
        self.view_condition_mode = view_condition_mode
        self.id_condition_dim = int(view_condition_dim)
        self.view_condition_dim = self.id_condition_dim + (26 if view_condition_mode == "georay" else 0)
        self.n_cameras_emb = int(n_cameras_emb)

        # Widened patch embedding: copy base channels, zero-pad view channels.
        new_patch = nn.Conv3d(
            latent_channels + self.view_condition_dim,
            old.out_channels,
            kernel_size=old.kernel_size,
            stride=old.stride,
            padding=old.padding,
            bias=old.bias is not None,
        )
        with torch.no_grad():
            nn.init.zeros_(new_patch.weight)
            new_patch.weight[:, :latent_channels] = old.weight
            if old.bias is not None:
                new_patch.bias.copy_(old.bias)
        self.patch_embedding = new_patch.to(
            dtype=old.weight.dtype, device=old.weight.device
        )

        # View-id embedding: small-noise init (cosmos convention). Absent from
        # single-view checkpoints -> loader reports it as a missing key.
        self.view_embedding = nn.Embedding(self.n_cameras_emb, self.id_condition_dim)
        nn.init.normal_(self.view_embedding.weight, std=0.02)
        self.view_embedding = self.view_embedding.to(
            dtype=old.weight.dtype, device=old.weight.device
        )

        self.geo_view_conditioner = (GeoViewConditioner().to(dtype=old.weight.dtype, device=old.weight.device)
                                     if view_condition_mode == "georay" else None)

        # Phase 4: optional cross-view attention, applied after each base block.
        # Empty ModuleLists when disabled — a stable state_dict identical to
        # Phase 1-3, and ``load_state_dict(strict=False)`` on a CV ckpt reports
        # the CV weights as unexpected keys (fail-fast instead of silently
        # dropping them).
        self.enable_cross_view_attn = bool(enable_cross_view_attn)
        self.cross_view_attn_blocks: nn.ModuleList = nn.ModuleList()
        self.cross_view_attn_norms: nn.ModuleList = nn.ModuleList()
        if self.enable_cross_view_attn:
            num_layers = len(self.blocks)
            num_heads = self.blocks[0].num_heads if num_layers > 0 else 1
            for _ in range(num_layers):
                self.cross_view_attn_blocks.append(
                    CrossViewAttention(
                        dim=self.dim,
                        num_heads=num_heads,
                        cross_view_attn_map=cross_view_attn_map,
                    )
                )
                # Affine LayerNorm (cosmos: elementwise_affine=True).
                self.cross_view_attn_norms.append(
                    nn.LayerNorm(self.dim, elementwise_affine=True, eps=1e-6)
                )
            self.cross_view_attn_blocks = self.cross_view_attn_blocks.to(
                dtype=old.weight.dtype, device=old.weight.device
            )
            self.cross_view_attn_norms = self.cross_view_attn_norms.to(
                dtype=old.weight.dtype, device=old.weight.device
            )

    def zero_init_cross_view_attn(self) -> None:
        """Re-zero ``output_proj`` of every cross-view-attn module (idempotent).

        Called after loading a checkpoint that did not contain CV-attn weights
        (e.g. a Phase 2 ckpt warm-starting a CV-enabled model): the modules are
        already zero-init'd by their own ``__init__``, this is an explicit
        insurance re-zero (mirrors the mv repo's M4 warm-start path).
        """
        for cv in self.cross_view_attn_blocks:
            cv.zero_init_output()

    # ------------------------------------------------------------------ helpers

    def _build_per_token_timestep_multiview(
        self,
        latents: torch.Tensor,
        timestep: torch.Tensor,
        n_views: int,
        num_conditional_frames_per_view: torch.Tensor,
    ) -> torch.Tensor:
        """Per-token timestep for a V*T_latent latent (cosmos FIRST_RANDOM_N).

        For every view ``v``, the first ``k_v`` latent frames are clean
        (timestep=0); the rest hold ``sigma``. Returns a 1-D tensor of length
        ``V * T_latent * (H*W//4)`` — the per-frame token count after
        patch_size=(1,2,2) patchify.
        """
        T_total = latents.shape[2]
        T_latent = T_total // n_views
        if T_total != n_views * T_latent:
            raise ValueError(
                f"Latent time {T_total} is not divisible by n_views={n_views}; "
                "latent must be (1, C, V*T_latent, H, W)."
            )
        h_latent, w_latent = latents.shape[3], latents.shape[4]
        tokens_per_frame = (h_latent * w_latent) // 4

        t_idx = torch.arange(T_latent, device=latents.device).view(1, T_latent)
        k_v = num_conditional_frames_per_view.to(latents.device).view(n_views, 1)
        clean_mask_VT = t_idx < k_v  # (V, T_latent) bool

        clean_mask_full = clean_mask_VT.reshape(n_views * T_latent, 1).expand(
            n_views * T_latent, tokens_per_frame
        )
        # NB: multiply BEFORE any bf16 cast (same as WanCondModel) — converting
        # `timestep` to bf16 first would shift the sinusoidal arguments and break
        # the V=1 equivalence for non-bf16-exact timestep values.
        ts_value = timestep.to(device=latents.device)
        if ts_value.numel() == n_views * T_latent:
            ts_value = ts_value.reshape(n_views * T_latent, 1)
        elif ts_value.numel() != 1:
            raise ValueError("Timestep must be scalar or one value per view/latent frame")
        out = torch.where(
            clean_mask_full,
            torch.zeros_like(clean_mask_full, dtype=latents.dtype),
            torch.ones_like(clean_mask_full, dtype=latents.dtype) * ts_value,
        )
        return out.flatten()

    def _build_view_condition_map(
        self,
        view_indices_B_T_latent: torch.Tensor,
        n_views: int,
        T_latent: int,
        H_latent: int,
        W_latent: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        """Channel-concat view-condition map: (1, view_condition_dim, V*T, H, W)."""
        view_emb = self.view_embedding(view_indices_B_T_latent.to(device))  # (1, V*T, vc)
        view_emb = view_emb.permute(0, 2, 1).unsqueeze(-1).unsqueeze(-1)
        return view_emb.expand(1, -1, n_views * T_latent, H_latent, W_latent).to(dtype)

    # ------------------------------------------------------------------ forward

    def enable_sequence_parallel(self, context):
        if self.patch_size[0] != 1:
            raise ValueError("Temporal sequence parallelism requires temporal patch size 1")
        for block in self.blocks:
            if block.self_attn.num_heads % context.size:
                raise ValueError(f"Attention heads must be divisible by SP={context.size}")
        self.sp_context = context

    def forward(
        self,
        latents: torch.Tensor,
        timestep: torch.Tensor,
        context: torch.Tensor,
        n_views: int,
        view_indices_B_T_latent: Optional[torch.Tensor] = None,
        num_conditional_frames_per_view: Optional[torch.Tensor] = None,
        clip_feature: Optional[torch.Tensor] = None,
        y: Optional[torch.Tensor] = None,
        control_latents: Optional[Union[torch.Tensor, List[torch.Tensor]]] = None,
        control_context_scale: float = 1.0,
        camera_conditions: Optional[dict] = None,
        branch_active_mask: Optional[Union[List[float], torch.Tensor]] = None,
        use_gradient_checkpointing: bool = False,
        use_gradient_checkpointing_offload: bool = False,
        **kwargs,
    ):
        if kwargs.pop("first_frame_token_mask", None) is not None:
            raise NotImplementedError(
                "first_frame_token_mask (single-view mask augmentation) is not "
                "supported in the multiview forward; per-view mask handling is "
                "Phase 2 work."
            )
        if y is not None or clip_feature is not None:
            raise NotImplementedError(
                "y / clip_feature paths are unused by the Wan2.2 TI2V 5B config "
                "(require_vae_embedding=False, has_image_input=False) and are not "
                "supported by the multiview forward."
            )

        frame_start=int(kwargs.pop('frame_start',0))
        kv_history=kwargs.pop('kv_history',None)
        kv_commit=kwargs.pop('kv_commit',None)
        streaming=kv_history is not None or kv_commit is not None
        if frame_start<0 or (frame_start and not streaming):
            raise ValueError('Global frame offset requires streaming history')
        if kv_commit is not None and (torch.is_grad_enabled() or bool((timestep!=0).any())):
            raise ValueError('Only no_grad clean t0 can commit history')
        B, C, T_total, H_latent, W_latent = latents.shape
        if B != 1:
            raise NotImplementedError(
                f"MultiViewWanCondModel.forward assumes batch size 1 (got B={B}); "
                "multiview batches are carried by the view axis."
            )
        T_latent = T_total // n_views
        if T_total != n_views * T_latent:
            raise ValueError(f"latents.shape[2]={T_total} must equal n_views*T_latent.")
        global_t_latent = T_latent
        sp_context = getattr(self, "sp_context", SequenceParallelContext())
        shard = TemporalShard(global_t_latent, sp_context.group) if sp_context.enabled else None

        def split_video(video):
            if shard is None:
                return video
            b, c, _, h, w = video.shape
            return shard.split(video.reshape(b, c, n_views, global_t_latent, h, w), 3).flatten(2, 3)

        # ------------------------------------------------------------------
        # 1) per-token timestep (5B TI2V: seperated_timestep + fused first frame)
        # ------------------------------------------------------------------
        if not (self.seperated_timestep and self.fuse_vae_embedding_in_latents):
            raise NotImplementedError(
                "MultiViewWanCondModel currently targets Wan2.2 TI2V 5B "
                "(seperated_timestep=True, fuse_vae_embedding_in_latents=True)."
            )
        if num_conditional_frames_per_view is None:
            num_conditional_frames_per_view = torch.zeros(
                n_views, dtype=torch.long, device=latents.device
            )
        timestep_per_token = self._build_per_token_timestep_multiview(
            latents, timestep.float(), n_views,
            (num_conditional_frames_per_view-frame_start).clamp_min(0) if streaming else num_conditional_frames_per_view
        )
        if shard is not None:
            timestep_per_token = shard.split(
                timestep_per_token.reshape(n_views, global_t_latent, -1), 1
            ).flatten()
            T_latent = shard.local_frames
        t = self.time_embedding(
            sinusoidal_embedding_1d(self.freq_dim, timestep_per_token)
            .unsqueeze(0)
            .to(latents.dtype)
        )
        # t: (1, V*T_lat*HW/4, dim)
        t_mod = self.time_projection(t).unflatten(2, (6, self.dim))
        # t_mod: (1, V*T_lat*HW/4, 6, dim)

        # ------------------------------------------------------------------
        # 2) text condition
        # ------------------------------------------------------------------
        context_raw = context  # saved for the zero-init validation recurse
        context = self.text_embedding(context)

        # ------------------------------------------------------------------
        # 3) view-embedding channel concat + patchify
        # ------------------------------------------------------------------
        if view_indices_B_T_latent is None:
            view_indices_B_T_latent = (
                torch.arange(n_views, device=latents.device)
                .view(n_views, 1)
                .expand(n_views, global_t_latent)
                .reshape(1, n_views * global_t_latent)
            )
        local_view_ids = view_indices_B_T_latent
        if shard is not None:
            local_view_ids = shard.split(local_view_ids.reshape(1, n_views, global_t_latent), 2).flatten(1)
        view_cond = self._build_view_condition_map(
            local_view_ids, n_views, T_latent, H_latent, W_latent,
            latents.dtype, latents.device,
        )
        if self.geo_view_conditioner is not None:
            if camera_conditions is None:
                raise ValueError("georay requires per-sample camera_conditions in training and inference")
            geo = self.geo_view_conditioner(camera_conditions, n_views, global_t_latent,
                                            H_latent, W_latent, latents.dtype, latents.device)
            view_cond = torch.cat([view_cond, split_video(geo)], dim=1)
        x = torch.cat([split_video(latents), view_cond], dim=1)  # (1, 48+vc, V*T_local, H, W)
        x = self.patchify(x)  # (1, dim, V*T_latent, Hp, Wp)
        Vf, Hp, Wp = x.shape[2:]
        if Vf != n_views * T_latent:
            raise ValueError(
                f"patchify produced f={Vf}, expected n_views*T_latent={n_views * T_latent}."
            )
        x = rearrange(x, "b c f h w -> b (f h w) c").contiguous()

        # ------------------------------------------------------------------
        # 4) fold V into the batch dim: self-attn stays within-view, no mask
        # ------------------------------------------------------------------
        x = rearrange(x, "b (V tl hw) c -> (b V) (tl hw) c", V=n_views, tl=T_latent, hw=Hp * Wp)
        t_mod = rearrange(
            t_mod, "b (V tl hw) c d -> (b V) (tl hw) c d", V=n_views, tl=T_latent, hw=Hp * Wp
        )
        t = rearrange(t, "b (V tl hw) d -> (b V) (tl hw) d", V=n_views, tl=T_latent, hw=Hp * Wp)
        if context.shape[0] != 1:
            raise NotImplementedError("Batch>1 multiview context is not implemented.")
        context_folded = context.expand(n_views, -1, -1)

        # ------------------------------------------------------------------
        # 5) RoPE: single-view grid (f = T_latent), shared by every view
        # ------------------------------------------------------------------
        freqs = torch.cat([
            self.freqs[0][frame_start:frame_start+global_t_latent].view(global_t_latent, 1, 1, -1).expand(global_t_latent, Hp, Wp, -1),
            self.freqs[1][:Hp].view(1, Hp, 1, -1).expand(global_t_latent, Hp, Wp, -1),
            self.freqs[2][:Wp].view(1, 1, Wp, -1).expand(global_t_latent, Hp, Wp, -1),
        ], dim=-1).to(x.device)
        if shard is not None:
            freqs = shard.split(freqs, 0)
        freqs = freqs.reshape(T_latent * Hp * Wp, 1, -1)
        causal = getattr(self, "causal_attention", False)
        ends = tuple(end * Hp * Wp for _, end in chunk_ranges(
            global_t_latent, getattr(self, "num_frame_per_block", 3))) if causal and not streaming else ()
        if shard is not None or causal or streaming:
            freqs = SequenceParallelAttentionInfo(
                freqs, sp_context.group if shard is not None else None,
                global_t_latent * Hp * Wp, ends,
                streaming=streaming,prefix_tokens=frame_start*Hp*Wp,
            )
        def layer_freqs(key):
            if not streaming:return freqs
            return replace(freqs,history=(kv_history or {}).get(key),cache_output=kv_commit,cache_key=key)

        # ------------------------------------------------------------------
        # 6) control branch on folded tensors (per-view by construction)
        # ------------------------------------------------------------------
        hints = [None] * len(self.blocks)
        if control_latents is not None:
            def embed_and_fold(c_latent, embedder):
                c = embedder(split_video(c_latent))
                c = rearrange(c, "b c f h w -> b (f h w) c").contiguous()
                return rearrange(
                    c, "b (V tl hw) c -> (b V) (tl hw) c",
                    V=n_views, tl=T_latent, hw=Hp * Wp,
                )

            if self.num_control_branches > 1:
                assert isinstance(control_latents, list) and len(control_latents) == self.num_control_branches, \
                    f"Multi-branch mode expects list of {self.num_control_branches} tensors, got {type(control_latents)}"
                c_list = [
                    embed_and_fold(control_latents[nc], getattr(self, f"control_embedder_{nc}"))
                    for nc in range(self.num_control_branches)
                ]
                for i in range(len(getattr(self, "control_blocks_0"))):
                    hint_list = []
                    for nc in range(self.num_control_branches):
                        blocks_nc = getattr(self, f"control_blocks_{nc}")
                        x_base = x if i == 0 else None
                        hint_nc, c_list[nc] = gradient_checkpoint_forward(
                            blocks_nc[i],
                            self.training and use_gradient_checkpointing,
                            self.training and use_gradient_checkpointing_offload,
                            c_list[nc],
                            x_base=x_base,
                            context=context_folded,
                            t_mod=t_mod,
                            freqs=layer_freqs(('control',nc,i)),
                        )
                        if branch_active_mask is not None:
                            active = branch_active_mask[nc]
                            if isinstance(active, torch.Tensor):
                                active = active.to(dtype=hint_nc.dtype, device=hint_nc.device)
                            else:
                                active = float(active)
                            hint_nc = hint_nc * active
                        hint_list.append(hint_nc)

                    aggregated_hint = sum(hint_list)
                    if branch_active_mask is not None:
                        active_sum = sum(
                            (m.item() if isinstance(m, torch.Tensor) else float(m))
                            for m in branch_active_mask
                        )
                        if active_sum > 0:
                            aggregated_hint = aggregated_hint / active_sum
                    else:
                        aggregated_hint = aggregated_hint / self.num_control_branches

                    base_idx = i * self.vace_block_every_n
                    if base_idx < len(self.blocks):
                        hints[base_idx] = aggregated_hint
            else:
                c = embed_and_fold(control_latents, self.control_embedder)
                for i, cb in enumerate(self.control_blocks):
                    x_base = x if i == 0 else None
                    hint, c = gradient_checkpoint_forward(
                        cb,
                        self.training and use_gradient_checkpointing,
                        self.training and use_gradient_checkpointing_offload,
                        c,
                        x_base=x_base,
                        context=context_folded,
                        t_mod=t_mod,
                        freqs=layer_freqs(('control',0,i)),
                    )
                    base_idx = i * self.vace_block_every_n
                    if base_idx < len(self.blocks):
                        hints[base_idx] = hint

        # ------------------------------------------------------------------
        # 7) base blocks with hint injection (per-view, folded batch)
        # ------------------------------------------------------------------
        # Phase 4: CV-attn residual after each base block. x is (B*V, L, D) in
        # the folded layout; unfold V for the cross-view module and fold back.
        cv_enabled = len(self.cross_view_attn_blocks) > 0
        if cv_enabled:
            # (1, V) global view ids, taken from the first time slot of each view.
            view_indices_B_V = (
                view_indices_B_T_latent.view(1, n_views, global_t_latent)[..., 0]
                .to(x.device).long()
            )
        for i, block in enumerate(self.blocks):
            hint = hints[i]
            if self.training:
                x = gradient_checkpoint_forward(
                    block,
                    use_gradient_checkpointing,
                    use_gradient_checkpointing_offload,
                    x,
                    context_folded,
                    t_mod,
                    layer_freqs(('base',i)),
                    hint,
                    control_context_scale,
                )
            else:
                x = block(
                    x,
                    context_folded,
                    t_mod,
                    layer_freqs(('base',i)),
                    hint=hint,
                    control_context_scale=control_context_scale,
                )
            if cv_enabled:
                x_B_V_L_D = rearrange(x, "(b V) L d -> b V L d", V=n_views)
                cv_in = self.cross_view_attn_norms[i](x_B_V_L_D)
                if self.training:
                    # Checkpoint the CV-attn compute as well (the mv repo did
                    # not, a major source of its +83% memory) — the LayerNorm
                    # output is small and stays outside as the checkpoint input.
                    cv_out = gradient_checkpoint_forward(
                        self.cross_view_attn_blocks[i],
                        use_gradient_checkpointing,
                        use_gradient_checkpointing_offload,
                        cv_in,
                        view_indices_B_V,
                        T_latent,
                        Hp,
                        Wp,
                    )
                else:
                    cv_out = self.cross_view_attn_blocks[i](
                        cv_in, view_indices_B_V, T_latent, Hp, Wp
                    )
                x = rearrange(x_B_V_L_D + cv_out, "b V L d -> (b V) L d")

        # ------------------------------------------------------------------
        # 8) head + unfold + unpatchify (grid pretends V*T is one long time axis;
        #    patch_size time multiplier is 1, so this is exact)
        # ------------------------------------------------------------------
        x = self.head(x, t)  # (V, T_lat*Hp*Wp, out_dim*1*2*2)
        x = rearrange(
            x, "(b V) (tl hw) c -> b (V tl hw) c", V=n_views, tl=T_latent, hw=Hp * Wp
        ).contiguous()
        out = self.unpatchify(x, (n_views * T_latent, Hp, Wp))
        if shard is not None:
            out = shard.gather(out.reshape(B, out.shape[1], n_views, T_latent, H_latent, W_latent), 3).flatten(2, 3)

        # ------------------------------------------------------------------
        # 9) zero-init equivalence validation (once, mirrors WanCondModel)
        # ------------------------------------------------------------------
        if (
            _m2_validation_enabled()
            and control_latents is not None
            and not self._m2_zero_init_validated
        ):
            if self._control_branch_is_zero_init():
                with torch.no_grad():
                    base_output = self.forward(
                        latents=latents,
                        timestep=timestep,
                        context=context_raw,
                        n_views=n_views,
                        view_indices_B_T_latent=view_indices_B_T_latent,
                        num_conditional_frames_per_view=num_conditional_frames_per_view,
                        clip_feature=clip_feature,
                        y=y,
                        control_latents=None,
                        camera_conditions=camera_conditions,
                        control_context_scale=0.0,
                        use_gradient_checkpointing=False,
                        use_gradient_checkpointing_offload=False,
                    )
                self._m2_validate_forward(
                    output=out,
                    base_output=base_output,
                    control_latents=control_latents,
                    control_context_scale=control_context_scale,
                )
            else:
                self._m2_validate_forward(
                    output=out,
                    base_output=None,
                    control_latents=control_latents,
                    control_context_scale=control_context_scale,
                )
            self._m2_zero_init_validated = True

        return out
