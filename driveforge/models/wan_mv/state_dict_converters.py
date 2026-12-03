"""State-dict adapters that warm-start MultiViewWanCondModel from a single-view
(cond) checkpoint (cond x mv integration, Phase 1).

The only architectural delta on the loadable weights is ``patch_embedding.weight``:
single-view shape ``(dim, base_in_dim, *patch_size)`` becomes
``(dim, base_in_dim + view_condition_dim, *patch_size)`` after concatenating the
view-condition channels. We zero-pad the extra channels so the multi-view DiT,
whatever the view embedding contains, behaves identically to the single-view DiT
at step 0 (the standard warm-start trick, mirrored from cosmos-predict2.5 and the
multiview repo's converter).

Control-branch weights (``control_embedder*`` / ``control_blocks*``) pass through
unchanged, so a *trained* single-view cond checkpoint warm-starts the control
tower as well. ``view_embedding.weight`` is absent from single-view checkpoints;
the loader reports it under "missing keys" and the ``nn.init.normal_(std=0.02)``
default in ``MultiViewWanCondModel.__init__`` provides the small-noise init.

The converter is idempotent. For GeoRay it accepts 48ch (single-view),
54ch (legacy MV ID) and 80ch (ID + geometry), padding only the missing channels.
"""

import torch

from ..modules.utils.state_dict_converters.wan_video_dit import (
    WanVideoDiTStateDictConverter,
)


class MultiViewWanCondDiTStateDictConverter:
    """Callable wrapper around the single-view DiT converter.

    The class form (vs a bare function) captures ``view_condition_dim`` at
    construction time; pass the instance directly to
    ``load_model(..., state_dict_converter=...)`` or call it on a raw
    state dict.
    """

    def __init__(self, view_condition_dim: int = 6, base_in_dim: int = 48):
        if view_condition_dim < 0:
            raise ValueError(f"view_condition_dim must be >= 0, got {view_condition_dim}.")
        self.view_condition_dim = int(view_condition_dim)
        self.base_in_dim = int(base_in_dim)

    def __call__(self, state_dict):
        state_dict = WanVideoDiTStateDictConverter(state_dict)

        if self.view_condition_dim == 0:
            return state_dict

        key = "patch_embedding.weight"
        if key not in state_dict:
            return state_dict

        w = state_dict[key]
        if w.dim() != 5:
            raise ValueError(
                f"Expected patch_embedding.weight to be a 5D Conv3d weight; "
                f"got shape {tuple(w.shape)}."
            )

        target_in = self.base_in_dim + self.view_condition_dim
        in_ch = w.shape[1]
        if in_ch == target_in:
            # Already a multiview-cond ckpt; nothing to pad (idempotent no-op).
            return state_dict
        if in_ch not in (self.base_in_dim, self.base_in_dim + 6) or in_ch > target_in:
            raise ValueError(
                f"patch_embedding.weight has in_channels={in_ch}, but the multiview-cond "
                f"DiT expects {self.base_in_dim} (single-view) or {target_in} (extended). "
                "Did you pass the wrong ckpt?"
            )

        pad_shape = (w.shape[0], target_in - in_ch, w.shape[2], w.shape[3], w.shape[4])
        pad = torch.zeros(pad_shape, dtype=w.dtype, device=w.device)
        state_dict[key] = torch.cat([w, pad], dim=1)
        return state_dict
