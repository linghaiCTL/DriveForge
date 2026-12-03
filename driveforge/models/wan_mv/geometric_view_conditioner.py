"""GeoViewConditioner — camera-geometry → patch-embedding conditioning channels.

Produces the spatial Plücker ray / camera-global geometry conditioning channels
(default ``out_dim=26``) concatenated alongside the learned per-camera embedding::

    ray_in   = concat(ray_d_ego, ray_m_ego, valid_mask)   # (V, H, W, 7)
    geo_extra = forward(...)                               # (B, 26, V*T_latent, H, W)

Only the new patch input channels are zero initialized. The geometry output
is normally initialized so gradients can enter the new branch after warm start.

The conditioner is intentionally cheap (two small per-cell MLPs implemented as
1×1 convs + a broadcast global branch) — the heavy lifting stays in the DiT.
"""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn


class GeoViewConditioner(nn.Module):
    def __init__(
        self,
        ray_in_dim: int = 7,
        camera_global_dim: int = 16,
        ray_hidden_dim: int = 64,
        global_hidden_dim: int = 64,
        out_dim: int = 26,
        zero_init_output: bool = False,
    ):
        super().__init__()
        self.ray_in_dim = ray_in_dim
        self.camera_global_dim = camera_global_dim
        self.out_dim = out_dim

        # Per-cell ray branch: 1x1 convs over the (ray_in_dim) channel grid.
        self.ray_mlp = nn.Sequential(
            nn.Conv2d(ray_in_dim, ray_hidden_dim, kernel_size=1),
            nn.SiLU(),
            nn.Conv2d(ray_hidden_dim, ray_hidden_dim, kernel_size=1),
            nn.SiLU(),
        )
        # Per-camera global branch: MLP producing a per-view bias broadcast over HW.
        self.global_mlp = nn.Sequential(
            nn.Linear(camera_global_dim, global_hidden_dim),
            nn.SiLU(),
            nn.Linear(global_hidden_dim, ray_hidden_dim),
        )
        # Fuse ray feature + broadcast global feature → out_dim.
        self.out_proj = nn.Conv2d(ray_hidden_dim, out_dim, kernel_size=1)

        if zero_init_output:
            raise ValueError("Do not zero both the geometry output and its patch input weights")
            nn.init.zeros_(self.out_proj.weight)
            if self.out_proj.bias is not None:
                nn.init.zeros_(self.out_proj.bias)

    def zero_init_output_layer(self) -> None:
        """Re-zero the output projection (idempotent warm-start helper)."""
        nn.init.zeros_(self.out_proj.weight)
        if self.out_proj.bias is not None:
            nn.init.zeros_(self.out_proj.bias)

    @staticmethod
    def _ray_input(camera_conditions: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Build the ``(V, H, W, 7)`` ray input tensor from a conditions dict."""
        ray_d = camera_conditions["ray_d_ego"]      # (V, H, W, 3)
        ray_m = camera_conditions["ray_m_ego"]      # (V, H, W, 3)
        valid = camera_conditions["valid_mask"]     # (V, H, W)
        return torch.cat([ray_d, ray_m, valid.unsqueeze(-1)], dim=-1)  # (V, H, W, 7)

    def forward(
        self,
        camera_conditions: Dict[str, torch.Tensor],
        n_views: int,
        t_latent: int,
        h_latent: int,
        w_latent: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        """Produce ``(B=1, out_dim, V*T_latent, H_latent, W_latent)`` geo channels.

        The per-cell ray feature is constant across the ``T_latent`` time axis
        (rays are time-invariant for a fixed rig), so we compute the ``(V, ...)``
        feature once and expand along time.
        """
        if camera_conditions["ray_d_ego"].shape != (n_views, h_latent, w_latent, 3):
            raise ValueError("Geometry shape does not match VAE latent grid")
        ray_in = self._ray_input(camera_conditions).to(device=device, dtype=torch.float32)
        # (V, H, W, 7) -> (V, 7, H, W)
        ray_in = ray_in.permute(0, 3, 1, 2).contiguous()
        if ray_in.shape[-2:] != (h_latent, w_latent):
            ray_in = torch.nn.functional.interpolate(
                ray_in, size=(h_latent, w_latent), mode="nearest"
            )

        ray_feat = self.ray_mlp(ray_in.to(self._param_dtype()))  # (V, ray_hidden, H, W)

        camera_global = camera_conditions["camera_global"].to(
            device=device, dtype=self._param_dtype()
        )  # (V, C_global)
        global_feat = self.global_mlp(camera_global)  # (V, ray_hidden)
        ray_feat = ray_feat + global_feat[:, :, None, None]

        geo = self.out_proj(ray_feat) * camera_conditions["valid_mask"].to(
            device=device, dtype=ray_feat.dtype)[:, None]

        # (V, out_dim, H, W) -> (out_dim, V, H, W) -> expand over T_latent.
        geo = geo.permute(1, 0, 2, 3).contiguous()                   # (out_dim, V, H, W)
        geo = geo.unsqueeze(2).expand(self.out_dim, n_views, t_latent, h_latent, w_latent)
        # -> (1, out_dim, V*T_latent, H, W)
        geo = geo.reshape(self.out_dim, n_views * t_latent, h_latent, w_latent).unsqueeze(0)
        return geo.to(dtype)

    def _param_dtype(self) -> torch.dtype:
        return self.out_proj.weight.dtype

    def make_zero_geo(
        self,
        n_views: int,
        t_latent: int,
        h_latent: int,
        w_latent: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        """Zero-geometry fallback (camera_conditions is None). Shape matches
        :meth:`forward` output: ``(1, out_dim, V*T_latent, H, W)``."""
        return torch.zeros(
            1, self.out_dim, n_views * t_latent, h_latent, w_latent,
            dtype=dtype, device=device,
        )
