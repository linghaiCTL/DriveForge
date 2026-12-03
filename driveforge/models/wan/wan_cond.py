import math
import os
import random
from typing import Dict, List, Optional, Union

import torch
from PIL import Image

from .wan import WanVideo, WanVideoInputs
from .wan_cond_video_dit import WanCondModel
def _m1_validation_enabled() -> bool:
    return os.environ.get("WAN_COND_M1_VALIDATION", "0") == "1"


class WanVideoCond(WanVideo):
    """WanVideo with condition injection support.

    Supports both single-branch (channel-concat) and multi-branch
    (num_control_branches > 1, one branch per condition) modes.
    """

    def __init__(self, *args, control_keys=None, num_control_branches=1, prompt_dropout_prob=0.2, **kwargs):
        super().__init__(*args, **kwargs)
        self.control_keys = control_keys or ["world_scenario", "lidar"]
        self.num_control_branches = num_control_branches
        self.prompt_dropout_prob = prompt_dropout_prob
        # Pre-compute empty prompt embedding for dropout (lazy init)
        self._empty_prompt_embedding = None
        # VAE z_dim is the actual channel count of encoded latents (not in_dim)
        vae_z_dim = getattr(
            getattr(self.vae, "model", None), "z_dim",
            getattr(self.vae, "z_dim", self.dit.in_dim)
        )
        # Replace base Dit with WanCondModel (control branch)
        self.dit = WanCondModel(
            self.dit,
            control_keys=self.control_keys,
            latent_channels=vae_z_dim,
            num_control_branches=num_control_branches,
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
    ):
        """Load a WanVideo base model and wrap it into WanVideoCond.

        This overrides WanVideo.from_pretrained to accept control_keys and
        return a WanVideoCond instance with control branch initialized.
        """
        # Load base components via WanVideo.from_pretrained
        base_instance = WanVideo.from_pretrained(
            model_configs=model_configs,
            tokenizer_config=tokenizer_config,
            device=device,
            torch_dtype=torch_dtype,
        )
        # Build WanVideoCond from loaded components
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
        )
        model.eval()
        model.requires_grad_(False)
        return model

    def forward(
        self,
        latents: torch.Tensor,
        timestep: torch.Tensor,
        context: torch.Tensor,
        y: Optional[torch.Tensor] = None,
        clip_feature: Optional[torch.Tensor] = None,
        control_latents: Optional[torch.Tensor] = None,
        control_context_scale: float = 1.0,
        branch_active_mask: Optional[Union[List[float], torch.Tensor]] = None,
        use_gradient_checkpointing: bool = False,
        use_gradient_checkpointing_offload: bool = False,
        **kwargs,
    ):
        """Forward pass delegating to WanCondModel with control_latents."""
        return self.dit(
            latents=latents,
            timestep=timestep,
            context=context,
            y=y,
            clip_feature=clip_feature,
            control_latents=control_latents,
            control_context_scale=control_context_scale,
            branch_active_mask=branch_active_mask,
            use_gradient_checkpointing=use_gradient_checkpointing,
            use_gradient_checkpointing_offload=use_gradient_checkpointing_offload,
            **kwargs,
        )

    def _m1_log_check(self, name, passed, detail=""):
        if _m1_validation_enabled() and not passed:
            print(f"[M1] FAIL: {name} {detail}")

    def _encode_single_condition(self, control_video, video_latents, key,
                                 tiled=False, tile_size=(30, 52), tile_stride=(15, 26)):
        """Encode a single condition video into latents."""
        if control_video is None or len(control_video) == 0:
            if video_latents is None:
                self._m1_log_check(f"zero latent [{key}]", True, "video_latents is None, returning None")
                return None
            zero_latent = torch.zeros_like(video_latents)
            is_zero = zero_latent.sum().item() == 0
            self._m1_log_check(f"zero latent [{key}]", is_zero, f"sum={zero_latent.sum().item()}")
            if not is_zero:
                raise ValueError(f"M1: zero latent must be all zeros [{key}]")
            return zero_latent

        control_tensor = self.preprocess_video(control_video)
        if _m1_validation_enabled():
            in_range = control_tensor.min() >= -1.0 and control_tensor.max() <= 1.0
            self._m1_log_check(f"preprocess range [{key}]", in_range,
                               f"[{control_tensor.min():.4f}, {control_tensor.max():.4f}]")
            if not in_range:
                raise ValueError(
                    f"M1: preprocess_video output range must be in [-1, 1] [{key}], "
                    f"got [{control_tensor.min():.4f}, {control_tensor.max():.4f}]"
                )

        with self._maybe_grad(self.vae):
            latents = self.vae.encode(
                control_tensor,
                device=self.device,
                tiled=tiled,
                tile_size=tile_size,
                tile_stride=tile_stride,
            )
        latents = latents.to(dtype=self.torch_dtype, device=self.device)

        if _m1_validation_enabled():
            no_nan = not torch.isnan(latents).any()
            no_inf = not torch.isinf(latents).any()
            self._m1_log_check(f"nan check [{key}]", no_nan)
            self._m1_log_check(f"inf check [{key}]", no_inf)
            if not no_nan:
                raise ValueError(f"M1: control_latents contains nan [{key}]")
            if not no_inf:
                raise ValueError(f"M1: control_latents contains inf [{key}]")

        return latents

    def encode_control_input(self, control_videos, video_latents=None,
                             control_keys=None,
                             tiled=False, tile_size=(30, 52), tile_stride=(15, 26)):
        """Encode condition videos into latents. Supports dict of multiple conditions or single list.

        Args:
            control_videos: Dict[str, List[Image]] for multi-condition, or List[Image] for backward-compat.
            video_latents: Reference latent for zero-fallback shape.
            control_keys: Ordered list of condition keys. Defaults to self.control_keys.
            tiled: VAE tiled encoding flag.
            tile_size: VAE tile size.
            tile_stride: VAE tile stride.

        Returns:
            Concatenated latent tensor of shape (b, 48 * N, t//4, h//8, w//8), or None.
        """
        # Backward-compat: wrap single list into dict
        if isinstance(control_videos, list):
            ck = control_keys or self.control_keys[:1]
            control_videos = {ck[0]: control_videos}

        control_keys = control_keys or getattr(self, 'control_keys', ["world_scenario", "lidar"])
        latents_list = []
        has_any = False

        for key in control_keys:
            video = control_videos.get(key) if isinstance(control_videos, dict) else None
            if video is not None and len(video) > 0:
                has_any = True
                latent = self._encode_single_condition(
                    video, video_latents, key,
                    tiled=tiled, tile_size=tile_size, tile_stride=tile_stride,
                )
                latents_list.append(latent)
            else:
                if video_latents is not None:
                    zero_latent = torch.zeros_like(video_latents)
                    self._m1_log_check(f"zero latent [{key}]", True, "missing condition, using zeros")
                    latents_list.append(zero_latent)
                else:
                    self._m1_log_check(f"zero latent [{key}]", True, "video_latents is None, skipping")
                    latents_list.append(None)

        # Filter None (when video_latents is None and condition missing)
        valid_latents = [l for l in latents_list if l is not None]
        if not valid_latents:
            return None

        # Validate all condition latents have same spatial shape
        if _m1_validation_enabled():
            base_shape = valid_latents[0].shape
            for i, l in enumerate(valid_latents):
                shape_ok = l.shape == base_shape
                self._m1_log_check(f"latent shape [{control_keys[i]}]", shape_ok,
                                   f"{l.shape} == {base_shape}")
                if not shape_ok:
                    raise ValueError(
                        f"M1: condition latent shape mismatch [{control_keys[i]}]: {l.shape} != {base_shape}")

        # Multi-branch mode: return list of per-condition latents
        if self.num_control_branches > 1:
            # For missing conditions (None in latents_list), fill with zeros
            # inferred from the first valid latent shape
            reference_latent = valid_latents[0]
            for i in range(len(latents_list)):
                if latents_list[i] is None:
                    latents_list[i] = torch.zeros_like(reference_latent)
                    self._m1_log_check(f"zero latent [{control_keys[i]}]", True, "inferred from valid latent")
            if _m1_validation_enabled():
                for i, l in enumerate(latents_list):
                    spatial_ok = l.shape[2:] == reference_latent.shape[2:]
                    self._m1_log_check(f"spatial shape [{control_keys[i]}]", spatial_ok)
            return latents_list  # list of (b, 48, t, h, w)

        # Single-branch mode: channel concat all conditions
        result = torch.cat(valid_latents, dim=1)

        # Numerical stability: when multiple conditions are concatenated,
        # scale by 1/sqrt(N) so that the total energy does not grow linearly
        # with the number of conditions. This mimics the "sum cap" behavior
        # in Cosmos Transfer2.5 (max_control_weight_sum = 1.0).
        num_valid = len(valid_latents)
        if num_valid > 1:
            result = result / math.sqrt(num_valid)

        if _m1_validation_enabled():
            concat_ok = result.shape[1] == 48 * len(valid_latents)
            self._m1_log_check("channel concat", concat_ok,
                               f"result={result.shape[1]} expected={48 * len(valid_latents)}")
            if not concat_ok:
                raise ValueError(
                    f"M1: concat channel mismatch: {result.shape[1]} != {48 * len(valid_latents)}")

            if video_latents is not None:
                spatial_ok = result.shape[2:] == video_latents.shape[2:]
                self._m1_log_check("spatial shape", spatial_ok,
                                   f"result={result.shape[2:]} video={video_latents.shape[2:]}")

        return result

    def prepare_inputs(self, data, tiled=False, tile_size=(30, 52), tile_stride=(15, 26)):
        video = data["video"]
        height, width, num_frames = video[0].size[1], video[0].size[0], len(video)
        image = data.get("input_image", video[0])
        # Defensive: dataset layer may pass a file path string for input_image
        if isinstance(image, str):
            from PIL import Image
            image = Image.open(image).convert("RGB")
        video_latents = self.encode_video(video, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride)

        # cond injection: collect all control_keys conditions
        control_keys = getattr(self, 'control_keys', ["world_scenario", "lidar"])
        control_videos = {}
        for key in control_keys:
            if key in data and data[key] is not None:
                control_videos[key] = data[key]
                # frame-level validation
                if _m1_validation_enabled():
                    frames = data[key]
                    assert len(frames) == num_frames, \
                        f"M1: condition [{key}] frames ({len(frames)}) != video frames ({num_frames})"
                    for i in (0, len(frames) // 2, -1):
                        assert frames[i].size == video[i].size, \
                            f"M1: condition [{key}] frame {i} size {frames[i].size} != video frame size {video[i].size}"

        control_latents = self.encode_control_input(
            control_videos,
            video_latents=video_latents,
            control_keys=control_keys,
            tiled=tiled,
            tile_size=tile_size,
            tile_stride=tile_stride,
        )

        if _m1_validation_enabled():
            if control_latents is None:
                has_cond = any(v is not None and len(v) > 0 for v in control_videos.values())
                self._m1_log_check("None latent consistency", not has_cond)
                if has_cond:
                    raise ValueError("M1: control_latents is None but condition videos exist")

        # Prompt selection: training randomly picks one length; eval/validation uses medium.
        if "captions_short" in data and "captions_medium" in data and "captions_long" in data:
            if self.training:
                # Randomly select one of the three caption lengths for each sample.
                # If the chosen length is empty, fall back to the generic prompt field.
                key = random.choice(["captions_short", "captions_medium", "captions_long"])
                prompt = data.get(key) or data.get("prompt", "")
            else:
                prompt = data.get("captions_medium", data.get("prompt", ""))
        else:
            prompt = data.get("prompt", "")

        # Prompt dropout (conditioner level, aligns with Cosmos Transfer2.5)
        # Applied only during training; eval() mode keeps full prompt.
        context = self.encode_prompt(prompt)
        if self.training and self.prompt_dropout_prob > 0:
            b = context.shape[0]
            mask = torch.bernoulli(
                (1.0 - self.prompt_dropout_prob) * torch.ones(b, 1, 1, device=context.device)
            ).to(dtype=context.dtype)
            context = context * mask

        return WanVideoInputs(
            input_latents=video_latents,
            context=context,
            y=self.build_image_condition(image, num_frames, height, width, tiled, tile_size, tile_stride),
            first_frame_latents=self.encode_fused_first_frame(image, height, width, tiled, tile_size, tile_stride),
            control_latents=control_latents,
            control_context_scale=data.get("control_context_scale", 1.0),
        )

    @torch.no_grad()
    def generate(self, control_latents=None, control_context_scale=1.0,
                 control_video=None, control_videos=None, return_latents=False,
                 branch_active_mask=None, **kwargs):
        height = kwargs.get("height")
        width = kwargs.get("width")

        # Backward-compat: wrap single control_video into dict
        if control_videos is None and control_video is not None:
            control_videos = {self.control_keys[0]: control_video}

        # resize condition frames to match target resolution
        if control_videos is not None and height is not None and width is not None:
            target_size = (width, height)
            for key, video in control_videos.items():
                if video is not None:
                    control_videos[key] = [
                        f if f.size == target_size else f.resize(target_size)
                        for f in video
                    ]

        # lazy encode control_videos if control_latents not provided
        latents_from_encode = False
        if control_latents is None and control_videos is not None:
            control_latents = self.encode_control_input(control_videos)
            latents_from_encode = True

        # Auto-build branch active mask from control_videos dict for multi-branch:
        # present keys -> 1.0, missing keys -> 0.0. Allows single-condition inference
        # to hard-disable the missing branch instead of relying on zero-latent semantics.
        if branch_active_mask is None and self.num_control_branches > 1 and control_videos is not None:
            branch_active_mask = [
                1.0 if (key in control_videos and control_videos[key] is not None and len(control_videos[key]) > 0) else 0.0
                for key in self.control_keys
            ]
            # Only print when at least one branch is disabled (single-condition case)
            if any(m == 0.0 for m in branch_active_mask):
                print(f"[CONTROL MASK] branch_active_mask={branch_active_mask} (keys={self.control_keys})")

        # Only validate nan/inf for externally-supplied latents
        if _m1_validation_enabled() and control_latents is not None and not latents_from_encode:
            no_nan = not torch.isnan(control_latents).any()
            no_inf = not torch.isinf(control_latents).any()
            self._m1_log_check("generate nan check", no_nan)
            self._m1_log_check("generate inf check", no_inf)
            if not no_nan:
                raise ValueError("M1: externally-supplied control_latents contains nan")
            if not no_inf:
                raise ValueError("M1: externally-supplied control_latents contains inf")

        kwargs.pop("control_latents", None)
        kwargs.pop("control_context_scale", None)
        kwargs.pop("control_video", None)
        kwargs.pop("control_videos", None)
        kwargs.pop("return_latents", None)
        kwargs.pop("branch_active_mask", None)
        return super().generate(
            control_latents=control_latents,
            control_context_scale=control_context_scale,
            return_latents=return_latents,
            branch_active_mask=branch_active_mask,
            **kwargs,
        )
