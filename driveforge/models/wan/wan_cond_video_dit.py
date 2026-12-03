import math
import os
from typing import List, Optional, Union

import torch
import torch.nn as nn
from einops import rearrange

from .wan_video_dit import (
    DiTBlock,
    WanModel,
    gradient_checkpoint_forward,
    sinusoidal_embedding_1d,
)


def _m2_validation_enabled():
    return os.environ.get("WAN_COND_DISABLE_M2_VALIDATION", "0") != "1"


def _m2_log_check(name, passed, detail=""):
    if _m2_validation_enabled() and not passed:
        print(f"[M2] FAIL: {name} {detail}")


class ControlEncoderDiTBlock(nn.Module):
    """Control branch DiTBlock with zero-init before/after projections.

    Architecture (per Cosmos Transfer2.5 VACE):
        c = c + before_proj(x_base)   (only block 0, zero-init)
        c = DiTBlock(c, context, t_mod, freqs)
        hint = after_proj(c)          (zero-init)

    Returns:
        hint: tensor of shape (b, seq, dim) to inject into base branch.
        c:    updated control feature for next control block.
    """

    def __init__(
        self,
        has_image_input: bool,
        dim: int,
        num_heads: int,
        ffn_dim: int,
        eps: float = 1e-6,
        is_first: bool = False,
    ):
        super().__init__()
        self.dim = dim
        self.is_first = is_first

        self.dit_block = DiTBlock(
            has_image_input=has_image_input,
            dim=dim,
            num_heads=num_heads,
            ffn_dim=ffn_dim,
            eps=eps,
        )

        if is_first:
            self.before_proj = nn.Linear(dim, dim)
            nn.init.zeros_(self.before_proj.weight)
            nn.init.zeros_(self.before_proj.bias)

        self.after_proj = nn.Linear(dim, dim)
        nn.init.zeros_(self.after_proj.weight)
        nn.init.zeros_(self.after_proj.bias)

    def forward(
        self,
        c: torch.Tensor,
        x_base: Optional[torch.Tensor] = None,
        context: Optional[torch.Tensor] = None,
        t_mod: Optional[torch.Tensor] = None,
        freqs: Optional[torch.Tensor] = None,
    ):
        if self.is_first and x_base is not None:
            c = c + self.before_proj(x_base)
        c = self.dit_block(c, context, t_mod, freqs)
        hint = self.after_proj(c)
        return hint, c


class WanCondModel(WanModel):
    """WanModel extended with Control Block branch (VACE-style).

    Supports both single-branch (channel-concat) and multi-branch
    (num_control_branches > 1, one branch per condition) modes.

    Spaced strategy: every N base blocks share one control block.
    Default N=7 for 40-layer Wan2.2 5B -> 6 control blocks.
    """

    def __init__(
        self,
        base_model: WanModel,
        control_keys: List[str],
        latent_channels: int,
        num_control_branches: int = 1,
    ):
        # Inherit all submodules / parameters / buffers from base_model
        # without re-initializing them.  We do NOT call WanModel.__init__;
        # instead we register the existing submodules into a fresh Module.
        nn.Module.__init__(self)

        # Register existing submodules by reference (safe: does not mutate base_model)
        for name, module in base_model.named_children():
            self.add_module(name, module)

        # Copy scalar / tensor attributes required by forward logic
        _attrs = [
            "dim",
            "in_dim",
            "freq_dim",
            "has_image_input",
            "patch_size",
            "seperated_timestep",
            "require_vae_embedding",
            "require_clip_embedding",
            "fuse_vae_embedding_in_latents",
            "sequence_parallel_group",
            "has_image_pos_emb",
            "has_ref_conv",
            "control_adapter",
        ]
        for attr in _attrs:
            if hasattr(base_model, attr):
                setattr(self, attr, getattr(base_model, attr))

        # freq tensor tuple is not in named_children, copy explicitly
        if hasattr(base_model, "freqs"):
            self.freqs = base_model.freqs

        self.control_keys = control_keys
        self.num_conditions = len(control_keys)
        self.latent_channels = latent_channels
        self.num_control_branches = num_control_branches

        # ------------------------------------------------------------------
        # control_blocks: spaced strategy (every 7 base blocks -> 1 control)
        # Aligns with Cosmos Transfer2.5: "inserting one after every seven blocks
        # in the main branch, integrating conditioning information more gradually."
        # ------------------------------------------------------------------
        self.vace_block_every_n = 7
        num_control_blocks = (
            len(self.blocks) + self.vace_block_every_n - 1
        ) // self.vace_block_every_n

        first_block = self.blocks[0]

        if num_control_branches > 1:
            assert len(control_keys) == num_control_branches, \
                f"num_control_branches={num_control_branches} must match len(control_keys)={len(control_keys)}"

            # Each branch has independent control_embedder and control_blocks
            for nc in range(num_control_branches):
                embedder = nn.Conv3d(
                    self.latent_channels,  # single condition channel count
                    self.dim,
                    kernel_size=self.patch_size,
                    stride=self.patch_size,
                )
                # Explicit init for control_embedder (matching Cosmos PatchEmbed style)
                with torch.no_grad():
                    std = 1.0 / math.sqrt(self.dim)
                    nn.init.trunc_normal_(
                        embedder.weight,
                        std=std,
                        a=-3 * std,
                        b=3 * std,
                    )
                    if embedder.bias is not None:
                        nn.init.zeros_(embedder.bias)
                setattr(self, f"control_embedder_{nc}", embedder)

                blocks = nn.ModuleList([
                    ControlEncoderDiTBlock(
                        has_image_input=self.has_image_input,
                        dim=self.dim,
                        num_heads=first_block.self_attn.num_heads,
                        ffn_dim=first_block.ffn[0].out_features,
                        eps=first_block.norm1.eps,
                        is_first=(i == 0),
                    )
                    for i in range(num_control_blocks)
                ])
                setattr(self, f"control_blocks_{nc}", blocks)

            # Multi-branch hint fusion: average of active branch hints.
            # No learnable fusion layer (parameter-free). The averaged hint is later
            # injected into the base branch inside DiTBlock as x = x + hint * control_context_scale.
            # Zero-init equivalence is preserved because each branch's after_proj is
            # zero-init -> every hint_i == 0 at training start -> average == 0.
        else:
            # Single-branch: channel-concat all conditions
            self.control_embedder = nn.Conv3d(
                self.latent_channels * self.num_conditions,
                self.dim,
                kernel_size=self.patch_size,
                stride=self.patch_size,
            )
            with torch.no_grad():
                std = 1.0 / math.sqrt(self.dim)
                nn.init.trunc_normal_(
                    self.control_embedder.weight,
                    std=std,
                    a=-3 * std,
                    b=3 * std,
                )
                if self.control_embedder.bias is not None:
                    nn.init.zeros_(self.control_embedder.bias)

            self.control_blocks = nn.ModuleList([
                ControlEncoderDiTBlock(
                    has_image_input=self.has_image_input,
                    dim=self.dim,
                    num_heads=first_block.self_attn.num_heads,
                    ffn_dim=first_block.ffn[0].out_features,
                    eps=first_block.norm1.eps,
                    is_first=(i == 0),
                )
                for i in range(num_control_blocks)
            ])

        # Copy base block weights to control blocks
        self.copy_base_weights_to_control()

        # Sync dtype/device of newly created modules to base model
        base_dtype = base_model.patch_embedding.weight.dtype
        base_device = base_model.patch_embedding.weight.device
        if num_control_branches > 1:
            for nc in range(num_control_branches):
                getattr(self, f"control_embedder_{nc}").to(dtype=base_dtype, device=base_device)
                for cb in getattr(self, f"control_blocks_{nc}"):
                    cb.to(dtype=base_dtype, device=base_device)
        else:
            self.control_embedder = self.control_embedder.to(dtype=base_dtype, device=base_device)
            for cb in self.control_blocks:
                cb.to(dtype=base_dtype, device=base_device)

        # Structural sanity checks
        self._m2_validate_structure()

        # Forward validation flag: only run zero-init equivalence once
        self._m2_zero_init_validated = False

    def copy_base_weights_to_control(self):
        """Copy self_attn / cross_attn / ffn from spaced base blocks.

        Supports both single-branch and multi-branch modes.
        """
        num_branches = getattr(self, "num_control_branches", 1)
        for nc in range(num_branches):
            blocks = getattr(
                self,
                f"control_blocks_{nc}" if num_branches > 1 else "control_blocks",
            )
            copied_pairs = []
            for cb_id in range(len(blocks)):
                base_id = cb_id * self.vace_block_every_n
                if base_id >= len(self.blocks):
                    continue
                base_block = self.blocks[base_id]
                ctrl_block = blocks[cb_id]

                ctrl_block.dit_block.self_attn.load_state_dict(
                    base_block.self_attn.state_dict()
                )
                ctrl_block.dit_block.cross_attn.load_state_dict(
                    base_block.cross_attn.state_dict()
                )
                ctrl_block.dit_block.ffn.load_state_dict(
                    base_block.ffn.state_dict()
                )
                copied_pairs.append((cb_id, base_id))

            _m2_log_check(
                f"copy_base_weights branch_{nc}" if num_branches > 1 else "copy_base_weights",
                len(copied_pairs) == len(blocks),
                f"copied {len(copied_pairs)}/{len(blocks)} blocks",
            )

            if _m2_validation_enabled() and len(copied_pairs) != len(blocks):
                raise ValueError(
                    f"M2: copy_base_weights failed for branch {nc}: {len(copied_pairs)}/"
                    f"{len(blocks)}"
                )

    def _m2_validate_structure(self):
        """Structural sanity checks run once at __init__."""
        if not _m2_validation_enabled():
            return

        num_branches = getattr(self, "num_control_branches", 1)
        expected_cb = (
            len(self.blocks) + self.vace_block_every_n - 1
        ) // self.vace_block_every_n

        if num_branches > 1:
            # 1) Each branch has correct number of control blocks
            for nc in range(num_branches):
                blocks = getattr(self, f"control_blocks_{nc}")
                ok = len(blocks) == expected_cb
                _m2_log_check(
                    f"structure control_blocks_{nc} length",
                    ok,
                    f"{len(blocks)} == {expected_cb}",
                )
                if not ok:
                    raise ValueError(f"M2: control_blocks_{nc} length mismatch")

            # 2) Each branch embedder input channels == single condition channels
            for nc in range(num_branches):
                embedder = getattr(self, f"control_embedder_{nc}")
                ok = embedder.in_channels == self.latent_channels
                _m2_log_check(
                    f"structure control_embedder_{nc} channels",
                    ok,
                    f"{embedder.in_channels} == {self.latent_channels}",
                )
                if not ok:
                    raise ValueError(f"M2: control_embedder_{nc}.in_channels mismatch")

            # 3) Zero-init of before_proj / after_proj for all branches
            #    (multi-branch fusion is direct sum, no hint_proj to validate)
            for nc in range(num_branches):
                blocks = getattr(self, f"control_blocks_{nc}")
                if blocks[0].is_first:
                    w_sum = blocks[0].before_proj.weight.sum().item()
                    b_sum = blocks[0].before_proj.bias.sum().item()
                    ok = w_sum == 0.0 and b_sum == 0.0
                    _m2_log_check(
                        f"zero-init before_proj branch_{nc}",
                        ok,
                        f"w_sum={w_sum:.6f} b_sum={b_sum:.6f}",
                    )
                    if not ok:
                        raise ValueError(f"M2: before_proj branch_{nc} not zero-init")
                for i, cb in enumerate(blocks):
                    w_sum = cb.after_proj.weight.sum().item()
                    b_sum = cb.after_proj.bias.sum().item()
                    ok = w_sum == 0.0 and b_sum == 0.0
                    _m2_log_check(f"zero-init after_proj branch_{nc}[{i}]", ok)
                    if not ok:
                        raise ValueError(f"M2: after_proj branch_{nc}[{i}] not zero-init")
        else:
            # Single-branch validations (original)
            # 1) control_blocks length
            ok = len(self.control_blocks) == expected_cb
            _m2_log_check(
                "structure control_blocks length",
                ok,
                f"{len(self.control_blocks)} == {expected_cb}",
            )
            if not ok:
                raise ValueError("M2: control_blocks length mismatch")

            # 2) control_embedder input channels
            expected_in_ch = self.latent_channels * self.num_conditions
            ok = self.control_embedder.in_channels == expected_in_ch
            _m2_log_check(
                "structure control_embedder channels",
                ok,
                f"{self.control_embedder.in_channels} == {expected_in_ch} "
                f"(latent_channels={self.latent_channels}, N={self.num_conditions})",
            )
            if not ok:
                raise ValueError("M2: control_embedder.in_channels mismatch")

            # 3) Kernel / stride match base patch_embedding
            ok = (
                self.control_embedder.kernel_size
                == self.patch_embedding.kernel_size
                and self.control_embedder.stride == self.patch_embedding.stride
            )
            _m2_log_check("structure embedder kernel/stride", ok)
            if not ok:
                raise ValueError("M2: control_embedder kernel/stride mismatch")

            # 4) Zero-init of before_proj (block 0 only)
            if self.control_blocks[0].is_first:
                w_sum = self.control_blocks[0].before_proj.weight.sum().item()
                b_sum = self.control_blocks[0].before_proj.bias.sum().item()
                ok = w_sum == 0.0 and b_sum == 0.0
                _m2_log_check(
                    "zero-init before_proj",
                    ok,
                    f"w_sum={w_sum:.6f} b_sum={b_sum:.6f}",
                )
                if not ok:
                    raise ValueError("M2: before_proj not zero-init")

            # 5) Zero-init of after_proj (all blocks)
            for i, cb in enumerate(self.control_blocks):
                w_sum = cb.after_proj.weight.sum().item()
                b_sum = cb.after_proj.bias.sum().item()
                ok = w_sum == 0.0 and b_sum == 0.0
                _m2_log_check(f"zero-init after_proj[{i}]", ok)
                if not ok:
                    raise ValueError(f"M2: after_proj[{i}] not zero-init")

    def _control_branch_is_zero_init(self):
        """True iff every branch's after_proj (and before_proj) weights are all zero.

        Zero-init equivalence (control output == base output) ONLY holds in this
        fresh state. After loading trained / warm-start checkpoints (e.g. Stage 2
        assembly of single-branch ckpts), after_proj is non-zero ON PURPOSE, so the
        control branch is expected to perturb the output and the equivalence check
        must be skipped.
        """
        num_branches = getattr(self, "num_control_branches", 1)
        for nc in range(num_branches):
            blocks = getattr(
                self,
                f"control_blocks_{nc}" if num_branches > 1 else "control_blocks",
            )
            for cb in blocks:
                if (
                    cb.after_proj.weight.abs().sum().item() != 0.0
                    or cb.after_proj.bias.abs().sum().item() != 0.0
                ):
                    return False
                if getattr(cb, "is_first", False) and hasattr(cb, "before_proj"):
                    if (
                        cb.before_proj.weight.abs().sum().item() != 0.0
                        or cb.before_proj.bias.abs().sum().item() != 0.0
                    ):
                        return False
        return True

    def _m2_validate_forward(
        self,
        output: torch.Tensor,
        base_output: Optional[torch.Tensor],
        control_latents: Optional[torch.Tensor],
        control_context_scale: float,
    ):
        """Forward-pass validations.

        Core guarantee (fresh zero-init only): because before_proj / after_proj are
        zero-init, the control branch produces hint == 0 regardless of
        control_latents content or control_context_scale value, so the output is
        identical to the base model.

        This guarantee does NOT hold once trained / warm-start weights are loaded
        (after_proj becomes non-zero on purpose). In that case the equivalence
        assertion is skipped — see `_control_branch_is_zero_init`.
        """
        if not _m2_validation_enabled():
            return

        # Zero-init equivalence: only meaningful while the control branch is still at
        # zero-init. When warm-started/trained (after_proj != 0), the control branch
        # SHOULD perturb the output, so skip the assertion instead of crashing.
        if control_latents is not None:
            if not self._control_branch_is_zero_init():
                _m2_log_check("zero-init equivalence", True)  # no-op; passed by design
                print(
                    "[M2] SKIP: control branch has non-zero (trained/warm-started) "
                    "after_proj; zero-init equivalence not expected."
                )
            elif base_output is not None:
                mse = ((output - base_output) ** 2).mean().item()
                ok = mse < 1e-5
                _m2_log_check(
                    "zero-init equivalence",
                    ok,
                    f"MSE={mse:.2e} (scale={control_context_scale})",
                )
                if not ok:
                    raise ValueError(
                        f"M2: zero-init equivalence failed at scale="
                        f"{control_context_scale}, MSE={mse:.2e}"
                    )

        # Output must be 5-D latent
        _m2_log_check(
            "output shape",
            output.ndim == 5,
            str(tuple(output.shape)),
        )

    def forward(
        self,
        latents: torch.Tensor,
        timestep: torch.Tensor,
        context: torch.Tensor,
        clip_feature: Optional[torch.Tensor] = None,
        y: Optional[torch.Tensor] = None,
        control_latents: Optional[Union[torch.Tensor, List[torch.Tensor]]] = None,
        control_context_scale: float = 1.0,
        branch_active_mask: Optional[Union[List[float], torch.Tensor]] = None,
        use_gradient_checkpointing: bool = False,
        use_gradient_checkpointing_offload: bool = False,
        **kwargs,
    ):
        # ------------------------------------------------------------------
        # 1) time embedding  (mirrors WanVideo.forward logic)
        # ------------------------------------------------------------------
        if self.seperated_timestep and self.fuse_vae_embedding_in_latents:
            spatial_tokens = latents.shape[3] * latents.shape[4] // 4
            first_frame_token_mask = kwargs.pop("first_frame_token_mask", None)
            timestep_expanded = torch.cat([
                torch.zeros(
                    (1, spatial_tokens),
                    dtype=latents.dtype,
                    device=latents.device,
                ),
                torch.ones(
                    (latents.shape[2] - 1, spatial_tokens),
                    dtype=latents.dtype,
                    device=latents.device,
                ) * timestep,
            ], dim=0)
            # Cond injection: masked first-frame tokens should use the actual diffusion
            # timestep instead of the hard-coded 0 (clean-frame prior).
            if first_frame_token_mask is not None:
                if first_frame_token_mask.shape[0] == spatial_tokens:
                    timestep_expanded[0, first_frame_token_mask] = timestep
                else:
                    print(
                        f"[WARN] first_frame_token_mask shape {first_frame_token_mask.shape} "
                        f"does not match spatial_tokens {spatial_tokens}; ignoring."
                    )
            timestep_expanded = timestep_expanded.flatten()
            t = self.time_embedding(
                sinusoidal_embedding_1d(self.freq_dim, timestep_expanded)
                .unsqueeze(0)
                .to(latents.dtype)
            )
            t_mod = self.time_projection(t).unflatten(2, (6, self.dim))
        else:
            t = self.time_embedding(
                sinusoidal_embedding_1d(self.freq_dim, timestep)
                .to(latents.dtype)
            )
            t_mod = self.time_projection(t).unflatten(1, (6, self.dim))

        # ------------------------------------------------------------------
        # 2) text & image condition
        # ------------------------------------------------------------------
        context_raw = context  # save raw for zero-init validation recurse
        context = self.text_embedding(context)
        x = latents
        if y is not None and self.require_vae_embedding:
            x = torch.cat([x, y], dim=1)
        if self.has_image_input and clip_feature is not None:
            clip_embdding = self.img_emb(clip_feature)
            context = torch.cat([clip_embdding, context], dim=1)

        # ------------------------------------------------------------------
        # 3) patchify base latent -> (b, seq, dim)
        # ------------------------------------------------------------------
        x = self.patchify(x)
        f, h, w = x.shape[2:]
        x = rearrange(x, "b c f h w -> b (f h w) c").contiguous()

        # ------------------------------------------------------------------
        # 4) RoPE frequencies
        # ------------------------------------------------------------------
        freqs = torch.cat([
            self.freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
            self.freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            self.freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1),
        ], dim=-1).reshape(f * h * w, 1, -1).to(x.device)

        # ------------------------------------------------------------------
        # 5) control branch: generate hints
        # ------------------------------------------------------------------
        hints = [None] * len(self.blocks)
        if control_latents is not None:
            if self.num_control_branches > 1:
                # Multi-branch: control_latents is a list of per-condition tensors
                assert isinstance(control_latents, list) and len(control_latents) == self.num_control_branches, \
                    f"Multi-branch mode expects list of {self.num_control_branches} tensors, got {type(control_latents)}"
                c_list = []
                for nc in range(self.num_control_branches):
                    c = getattr(self, f"control_embedder_{nc}")(control_latents[nc])
                    c = rearrange(c, "b c f h w -> b (f h w) c").contiguous()
                    c_list.append(c)

                for i in range(len(getattr(self, "control_blocks_0"))):
                    hint_list = []
                    for nc in range(self.num_control_branches):
                        blocks_nc = getattr(self, f"control_blocks_{nc}")
                        x_base = x if i == 0 else None
                        hint_nc, c_list[nc] = blocks_nc[i](
                            c_list[nc],
                            x_base=x_base,
                            context=context,
                            t_mod=t_mod,
                            freqs=freqs,
                        )
                        # Apply branch active mask if provided (e.g. single-condition
                        # inference: set missing branch mask to 0 to hard-disable it).
                        if branch_active_mask is not None:
                            active = branch_active_mask[nc]
                            if isinstance(active, torch.Tensor):
                                active = active.to(dtype=hint_nc.dtype, device=hint_nc.device)
                            else:
                                active = float(active)
                            hint_nc = hint_nc * active
                        hint_list.append(hint_nc)

                    # Aggregate: average over active branch hints.
                    # When a branch_active_mask is provided, divide by the number of
                    # active branches so the total control strength does not grow
                    # with the number of conditions. If no mask is given, assume all
                    # branches are active and divide by num_control_branches.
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
                # Single-branch: control_latents is a concat tensor (backward compat)
                c = self.control_embedder(control_latents)
                c = rearrange(c, "b c f h w -> b (f h w) c").contiguous()

                for i, cb in enumerate(self.control_blocks):
                    x_base = x if i == 0 else None
                    hint, c = cb(
                        c,
                        x_base=x_base,
                        context=context,
                        t_mod=t_mod,
                        freqs=freqs,
                    )
                    base_idx = i * self.vace_block_every_n
                    if base_idx < len(self.blocks):
                        hints[base_idx] = hint

        # ------------------------------------------------------------------
        # 6) base blocks with optional hint injection
        # ------------------------------------------------------------------
        for i, block in enumerate(self.blocks):
            hint = hints[i]
            if self.training:
                x = gradient_checkpoint_forward(
                    block,
                    use_gradient_checkpointing,
                    use_gradient_checkpointing_offload,
                    x,
                    context,
                    t_mod,
                    freqs,
                    hint,
                    control_context_scale,
                )
            else:
                x = block(
                    x,
                    context,
                    t_mod,
                    freqs,
                    hint=hint,
                    control_context_scale=control_context_scale,
                )

        # ------------------------------------------------------------------
        # 7) head & unpatchify
        # ------------------------------------------------------------------
        x = self.head(x, t)
        out = self.unpatchify(x, (f, h, w))

        # ---- Forward validation (zero-init equivalence) ----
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
                        clip_feature=clip_feature,
                        y=y,
                        control_latents=None,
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
                # Warm-started / trained: control branch is meant to perturb output,
                # so skip the (now-invalid) equivalence check and the base recompute.
                self._m2_validate_forward(
                    output=out,
                    base_output=None,
                    control_latents=control_latents,
                    control_context_scale=control_context_scale,
                )
            self._m2_zero_init_validated = True

        return out
