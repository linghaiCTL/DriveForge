"""Cross-view attention module for multi-view Wan2.2 (cond x mv Phase 4).

Ported from ``DriveForge/models/wan_mv/multiview_cross_attn.py`` (M4),
which itself mirrors cosmos-predict2.5 ``CrossViewAttention``
(``cosmos_predict2/_src/predict2_multiview/networks/multiview_cross_dit.py``),
adapted to DriveForge's:

- single-Conv3d backbone (no transformer-engine dependency);
- ``B (V·T) H W`` tensor convention;
- bf16 / SDPA attention path used by the rest of the Wan DiT.

The module is plain PyTorch (no flash_attn / TE) so that:
1. NPU + CPU paths work without extra deps;
2. The mask-based attention is portable;
3. The output_proj zero-init guarantee is straightforward to inspect.

Insertion point in DriveForge
------------------------------------
Cosmos inserts CV-attn *inside* each DiTBlock (between self-attn and
text-cross-attn). The mv repo inserted it *between* DiTBlocks at the pipeline
level. In merge the base-block loop lives inside
``MultiViewWanCondModel.forward`` (``multiview_wan_cond_video_dit.py``), so the
CV-attn residual is applied there, right after each base ``DiTBlock`` (whose
exit already performed the control-hint injection). Residual semantics are
equivalent in all three placements: the existing ``DiTBlock`` ends with an FFN
residual, and CV-attn is itself a residual `x = x + cv_attn(LN(x))`. This
leaves ``models/wan/wan_video_dit.py:DiTBlock`` 100% untouched.

Output_proj zero-init means at step 0:

    x_after = x_before + 0 * (...) = x_before

so Phase 1-3 ckpts (no CV-attn) warm-start into a CV-enabled model and produce
numerically identical outputs at step 0.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import torch
from ..modules.device_ops import scaled_dot_product_attention
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


# DriveForge's stable 7-camera global ids:
# 0 front_wide, 1 cross_right, 2 rear_right, 3 rear, 4 rear_left,
# 5 cross_left, 6 front_tele. The physical surround ring excludes the
# telephoto camera; it is co-located with front_wide and only attends there.
_SURROUND_VIEW_RING = (0, 1, 2, 3, 4, 5)
_FRONT_WIDE_VIEW_ID = 0
_FRONT_TELE_VIEW_ID = 6


def build_full_cross_view_attn_map(n_views: int) -> Dict[int, List[int]]:
    """Build a fully-connected adjacency map (every view attends every other view).

    Kept as an explicit opt-in helper for ablations/backward compatibility.
    The default ``CrossViewAttention(cross_view_attn_map=None)`` path now uses
    runtime left/right adjacent views instead of full mesh.
    """
    return {i: [j for j in range(n_views) if j != i] for i in range(n_views)}


def build_adjacent_cross_view_attn_map(n_views: int) -> Dict[int, List[int]]:
    """Build a circular left/right-neighbour adjacency map.

    This is a position-based helper for contiguous view ids. The default
    ``CrossViewAttention(cross_view_attn_map=None)`` path uses DriveForge's
    global camera ids and skips absent cameras at runtime.
    """
    if n_views < 0:
        raise ValueError(f"n_views must be non-negative, got {n_views}.")
    if n_views <= 1:
        return {i: [] for i in range(n_views)}
    if n_views == 2:
        return {0: [1], 1: [0]}
    return {
        i: [((i - 1) % n_views), ((i + 1) % n_views)]
        for i in range(n_views)
    }


class CrossViewAttention(nn.Module):
    """Cross-view attention layer.

    Conceptually: each view is a query; for each query view, the keys/values
    come from its neighbours. By default those neighbours are the left/right
    adjacent views on DriveForge's canonical surround-camera ring, computed
    from the current sample's global view ids; callers can still pass an
    explicit ``cross_view_attn_map`` for a fixed cosmos-style camera graph.
    All views in a sample reside on the same rank so there is no inter-rank
    communication needed.

    Pipeline (written for the ``(B·V) (T·H·W) D`` layout that
    ``MultiViewWanCondModel.forward`` produces):

    Input : ``x_B_V_L_D``  shape ``(B, V, L, D)`` where ``L = T_lat·Hp·Wp``.
    1.  move T into batch (per-frame cross-view): ``b v (t hw) d -> (b t) v hw d``;
        cross-view attention is per spatial time slot.
    2.  q / k / v projections; gather neighbours via runtime left/right
        adjacency or an explicit global view-id map.
    3.  SDPA with a key-padding-style mask to drop non-neighbours.
    4.  output_proj (zero-init) → residual.

    The shapes inside this module:
      x_B_V_THW_D : (B, V, T_lat·Hp·Wp, D)
      x_BT_V_HW_D : (B·T_lat, V, Hp·Wp, D)
      q,k,v       : (B·T_lat·V, Hp·Wp, D)  — query side
      kv_neigh    : (B·T_lat·V, max_neighbors·Hp·Wp, D)
      mask        : (B·T_lat·V, 1, 1, max_neighbors·Hp·Wp) bool

    Notes
    -----
    - We pass ``num_heads`` not ``head_dim`` (consistent with the rest of
      Wan DiT). Head split happens inside SDPA path.
    - We do NOT zero-init q/k/v — only ``output_proj``. This is what cosmos
      does. Reason: q/k/v that start at exactly zero would have collapsed
      gradients on bf16 + RMSNorm, and the zero output_proj already gives us
      the step-0 identity guarantee.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int,
        cross_view_attn_map: Optional[Dict[int, List[int]]] = None,
        n_cameras: int = 0,
        eps: float = 1e-6,
    ):
        """
        Parameters
        ----------
        n_cameras
            Retained for backward-compatible construction. The default
            ``cross_view_attn_map=None`` path derives neighbours from the
            runtime global view ids, so no eager ``n_cameras`` adjacency table
            is needed. If an explicit map is supplied, it is interpreted as a
            global view-id graph and missing neighbours are masked out at
            runtime.
        """
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(
                f"CrossViewAttention: dim={dim} must be divisible by num_heads={num_heads}."
            )
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.eps = eps

        del n_cameras
        self.use_runtime_adjacent_attn = cross_view_attn_map is None
        if cross_view_attn_map is None:
            cross_view_attn_map = {}
        self.cross_view_attn_map = cross_view_attn_map
        self.max_neighbors = (
            max((len(v) for v in cross_view_attn_map.values()), default=0)
            if cross_view_attn_map
            else 0
        )

        # Projection layers. RMSNorm matches the rest of Wan's attention
        # blocks; LayerNorm before this module is applied externally
        # (see ``cross_view_attn_norms`` in ``MultiViewWanCondModel``).
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)
        self.norm_q = _make_rmsnorm(dim, eps=eps)
        self.norm_k = _make_rmsnorm(dim, eps=eps)

        # Buffers: filled lazily on the first forward (to land on the right device).
        self._neighbor_indices: Optional[torch.Tensor] = None
        self._neighbor_mask: Optional[torch.Tensor] = None

        # output_proj zero-init — the Phase 4 warm-start guarantee.
        self.zero_init_output()

    # ------------------------------------------------------------------ helpers

    def zero_init_output(self) -> None:
        """Zero-initialize ``self.o`` so the layer outputs zero at step 0.

        Called from ``__init__``. Also called by
        :func:`MultiViewWanCondModel.zero_init_cross_view_attn` after loading
        a non-CV ckpt, to overwrite any random init.
        """
        nn.init.zeros_(self.o.weight)
        if self.o.bias is not None:
            nn.init.zeros_(self.o.bias)

    def _ensure_adjacency(self, required_view_ids: torch.Tensor, device: torch.device) -> None:
        """Build (and cache) ``neighbor_indices`` / ``neighbor_mask`` tensors.

        Explicit maps are keyed by global view ids, so they may be sparse
        (e.g. a Waymo 5-camera subset under a 7-camera global id space). We
        only require that every query view id in the current batch has an entry
        in the map; neighbour ids not present in the current batch are dropped
        by the runtime ``present`` mask.
        """
        required_view_ids = required_view_ids.detach().to(device).long()
        unique_required = sorted(set(required_view_ids.flatten().tolist()))
        if self.cross_view_attn_map:
            missing = [i for i in unique_required if i not in self.cross_view_attn_map]
        else:
            missing = []
        if missing:
            raise ValueError(
                f"CrossViewAttention: cross_view_attn_map is missing current view id(s) "
                f"{missing}; got keys {sorted(self.cross_view_attn_map)}."
            )

        required_max = max(unique_required, default=-1)
        map_max = max(self.cross_view_attn_map, default=-1)
        neigh_max = max(
            (max(neigh) for neigh in self.cross_view_attn_map.values() if neigh),
            default=-1,
        )
        n_total = max(required_max, map_max, neigh_max) + 1
        if (
            self._neighbor_indices is not None
            and self._neighbor_indices.device == device
            and self._neighbor_indices.shape[0] >= n_total
        ):
            return

        idx = torch.zeros((n_total, self.max_neighbors), dtype=torch.long, device=device)
        msk = torch.zeros((n_total, self.max_neighbors), dtype=torch.bool, device=device)
        for i, neigh in self.cross_view_attn_map.items():
            for j, n in enumerate(neigh):
                idx[i, j] = n
                msk[i, j] = True
        self._neighbor_indices = idx
        self._neighbor_mask = msk

    def _runtime_adjacent_positions(
        self,
        view_indices_BT_V: torch.Tensor,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return left/right neighbour tensor positions for the current cameras.

        For known DriveForge camera ids we use the physical surround ring
        ``front_wide -> cross_right -> rear_right -> rear -> rear_left ->
        cross_left -> front_wide`` and skip cameras absent in the current
        sample. This is what makes Waymo's 5-camera subset ``[0, 1, 2, 4, 5]``
        connect ``rear_right`` directly to ``rear_left``.

        Unknown future ids fall back to tensor-order neighbours so appended
        cameras still have a usable bounded sparse graph until a proper
        geometry map is supplied.
        """
        BT, n_views = view_indices_BT_V.shape
        if n_views <= 1:
            empty = torch.empty((BT, n_views, 0), dtype=torch.long, device=device)
            return empty, torch.empty_like(empty, dtype=torch.bool)

        gather_pos = torch.zeros((BT, n_views, 2), dtype=torch.long, device=device)
        present = torch.zeros((BT, n_views, 2), dtype=torch.bool, device=device)

        # Fallback for unknown/appended camera ids: current tensor-order ring.
        if n_views == 2:
            fallback_pos = torch.tensor([[1, 1], [0, 0]], dtype=torch.long, device=device)
            fallback_present = torch.tensor([[True, False], [True, False]], dtype=torch.bool, device=device)
        else:
            view_pos = torch.arange(n_views, dtype=torch.long, device=device)
            fallback_pos = torch.stack(((view_pos - 1) % n_views, (view_pos + 1) % n_views), dim=-1)
            fallback_present = torch.ones((n_views, 2), dtype=torch.bool, device=device)
        gather_pos.copy_(fallback_pos.unsqueeze(0).expand(BT, -1, -1))
        present.copy_(fallback_present.unsqueeze(0).expand(BT, -1, -1))

        ring = torch.tensor(_SURROUND_VIEW_RING, dtype=torch.long, device=device)
        ring_len = len(_SURROUND_VIEW_RING)
        ids_eq_ring = view_indices_BT_V.unsqueeze(-1) == ring.view(1, 1, ring_len)
        is_ring_view = ids_eq_ring.any(dim=-1)
        ring_pos_for_view = ids_eq_ring.long().argmax(dim=-1)

        present_ring = ids_eq_ring.any(dim=1)
        pos_for_ring = torch.full((BT, ring_len), -1, dtype=torch.long, device=device)
        arange_v = torch.arange(n_views, dtype=torch.long, device=device).view(1, n_views).expand(BT, -1)
        for ring_idx in range(ring_len):
            match = ring_pos_for_view.eq(ring_idx) & is_ring_view
            pos_for_ring[:, ring_idx] = torch.where(
                match.any(dim=1),
                torch.where(match, arange_v, torch.zeros_like(arange_v)).amax(dim=1),
                torch.full((BT,), -1, dtype=torch.long, device=device),
            )

        prev_pos = torch.full((BT, n_views), -1, dtype=torch.long, device=device)
        next_pos = torch.full((BT, n_views), -1, dtype=torch.long, device=device)
        for offset in range(1, ring_len):
            prev_ring = (ring_pos_for_view - offset) % ring_len
            next_ring = (ring_pos_for_view + offset) % ring_len

            prev_candidate_present = present_ring.gather(1, prev_ring)
            next_candidate_present = present_ring.gather(1, next_ring)
            prev_candidate_pos = pos_for_ring.gather(1, prev_ring)
            next_candidate_pos = pos_for_ring.gather(1, next_ring)

            fill_prev = is_ring_view & prev_pos.eq(-1) & prev_candidate_present
            fill_next = is_ring_view & next_pos.eq(-1) & next_candidate_present
            prev_pos = torch.where(fill_prev, prev_candidate_pos, prev_pos)
            next_pos = torch.where(fill_next, next_candidate_pos, next_pos)

        ring_prev_present = is_ring_view & prev_pos.ne(-1)
        ring_next_present = is_ring_view & next_pos.ne(-1) & next_pos.ne(prev_pos)
        gather_pos[..., 0] = torch.where(is_ring_view, prev_pos.clamp(min=0), gather_pos[..., 0])
        gather_pos[..., 1] = torch.where(is_ring_view, next_pos.clamp(min=0), gather_pos[..., 1])
        present[..., 0] = torch.where(is_ring_view, ring_prev_present, present[..., 0])
        present[..., 1] = torch.where(is_ring_view, ring_next_present, present[..., 1])

        is_front_tele = view_indices_BT_V.eq(_FRONT_TELE_VIEW_ID)
        front_tele_present = is_front_tele.any(dim=1)
        front_tele_pos = is_front_tele.long().argmax(dim=1)
        front_wide_match = view_indices_BT_V.eq(_FRONT_WIDE_VIEW_ID)
        front_wide_present = front_wide_match.any(dim=1)
        front_wide_pos = front_wide_match.long().argmax(dim=1)

        has_front_tele_for_front = front_wide_match & front_tele_present.view(BT, 1)
        front_tele_pos_for_front = front_tele_pos.view(BT, 1).expand(-1, n_views)
        fill_front_slot0 = has_front_tele_for_front & (~present[..., 0])
        fill_front_slot1 = has_front_tele_for_front & present[..., 0] & (~present[..., 1])
        gather_pos[..., 0] = torch.where(fill_front_slot0, front_tele_pos_for_front, gather_pos[..., 0])
        gather_pos[..., 1] = torch.where(fill_front_slot1, front_tele_pos_for_front, gather_pos[..., 1])
        present[..., 0] = torch.where(fill_front_slot0, torch.ones_like(present[..., 0]), present[..., 0])
        present[..., 1] = torch.where(fill_front_slot1, torch.ones_like(present[..., 1]), present[..., 1])

        tele_front_pos = front_wide_pos.view(BT, 1).expand(-1, n_views)
        tele_front_present = is_front_tele & front_wide_present.view(BT, 1)
        gather_pos[..., 0] = torch.where(is_front_tele, tele_front_pos, gather_pos[..., 0])
        gather_pos[..., 1] = torch.where(
            is_front_tele, torch.zeros_like(gather_pos[..., 1]), gather_pos[..., 1]
        )
        present[..., 0] = torch.where(is_front_tele, tele_front_present, present[..., 0])
        present[..., 1] = torch.where(is_front_tele, torch.zeros_like(present[..., 1]), present[..., 1])

        return gather_pos, present

    def _score_query_chunk(self, x, positions, present, row_start, row_end):
        """One independent (time, query-camera) batch, scoring only.

        No keys or spatial tokens are split. This preserves the attention
        softmax domain and mask; only independent query batch rows are batched
        separately. Locals die on return before the next neighbour gather.
        """
        BT, V, HW, D = x.shape
        rows = torch.arange(row_start, row_end, device=x.device)
        bt = rows.div(V, rounding_mode='floor')
        views = rows.remainder(V)
        pos = positions[bt, views]
        neighbours = x[bt[:, None], pos]
        q_in = x[bt, views]
        kv_in = neighbours.reshape(row_end - row_start, -1, D)
        q = self.norm_q(self.q(q_in))
        k = self.norm_k(self.k(kv_in))
        value = self.v(kv_in)
        mask = present[bt, views].repeat_interleave(HW, dim=-1)
        any_valid = mask.any(dim=-1, keepdim=True)
        attn_mask = mask[:, None, None, :]
        if (~any_valid).any():
            attn_mask = attn_mask.clone()
            attn_mask[(~any_valid).view(-1)] = True
        H, Hd = self.num_heads, self.head_dim
        q = rearrange(q, 'b s (h d) -> b h s d', h=H, d=Hd)
        k = rearrange(k, 'b s (h d) -> b h s d', h=H, d=Hd)
        value = rearrange(value, 'b s (h d) -> b h s d', h=H, d=Hd)
        out = scaled_dot_product_attention(q, k, value, attn_mask=attn_mask)
        out = rearrange(out, 'b h s d -> b s (h d)')
        if (~any_valid).any():
            out = out.clone()
            out[(~any_valid).view(-1)] = 0
        # Match the existing path, including output-projection bias for rows
        # without neighbours. Do not zero rows again after this projection.
        return self.o(out)

    def _score_query_chunks(self, x, positions, present, chunk_rows):
        if torch.is_grad_enabled():
            raise RuntimeError('Query-chunk path is detached scoring only')
        if x.dtype != torch.float32 or any(
            p.dtype != torch.float32 or p.requires_grad or p.grad is not None
            for p in self.parameters()
        ):
            raise RuntimeError('Query-chunk path requires frozen FP32 scorer')
        BT, V, HW, D = x.shape
        output = torch.empty((BT * V, HW, D), dtype=x.dtype, device=x.device)
        for start in range(0, BT * V, chunk_rows):
            end = min(start + chunk_rows, BT * V)
            chunk = self._score_query_chunk(x, positions, present, start, end)
            output[start:end].copy_(chunk)
            del chunk
        return output.reshape(BT, V, HW, D)

    # ------------------------------------------------------------------ forward

    def forward(
        self,
        x_B_V_L_D: torch.Tensor,
        view_indices_B_V: torch.Tensor,
        T_latent: int,
        Hp: int,
        Wp: int,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        x_B_V_L_D
            ``(B, V, T_latent·Hp·Wp, D)`` — already LayerNorm'd by the caller.
        view_indices_B_V
            ``(B, V)`` long tensor — the global view id of each row in V.
            We use these to look up ``neighbor_indices``.
        T_latent, Hp, Wp
            Shape factors so we can split L into ``(T_latent, Hp·Wp)``.

        Returns
        -------
        Tensor of the same shape as the input. After ``output_proj`` zero-init
        this is an all-zero tensor on the very first step.
        """
        B, V, L, D = x_B_V_L_D.shape
        if L != T_latent * Hp * Wp:
            raise ValueError(
                f"CrossViewAttention: L={L} != T_latent*Hp*Wp={T_latent * Hp * Wp}."
            )
        device = x_B_V_L_D.device
        view_indices_B_V = view_indices_B_V.to(device).long()

        # --- (1) move T into batch so cross-view attn is per-frame -----------
        x_BT_V_HW_D = rearrange(
            x_B_V_L_D, "b v (t hw) d -> (b t) v hw d", t=T_latent, hw=Hp * Wp
        )
        BT, V_, HW, _ = x_BT_V_HW_D.shape
        # view_indices repeat over the new T-in-batch axis
        view_indices_BT_V = view_indices_B_V.repeat_interleave(T_latent, dim=0)

        # --- (2) gather per-query neighbour features -------------------------
        if self.use_runtime_adjacent_attn:
            # Default path: compute a bounded left/right neighbour graph from
            # the current global view ids. Missing cameras are skipped, so
            # subsets and curriculum samples remain connected by adjacency.
            gather_pos, present = self._runtime_adjacent_positions(view_indices_BT_V, device)
        else:
            self._ensure_adjacency(view_indices_B_V, device)
            # neighbor_indices : (n_total, max_neighbors)
            # We index by global view id -> get neighbour global view ids.
            neighbor_global_ids = self._neighbor_indices[view_indices_BT_V]  # (BT, V, max_nb)
            # ``neighbor_mask_for_views``: which neighbour slots are real for this view.
            neighbor_valid = self._neighbor_mask[view_indices_BT_V]  # (BT, V, max_nb)

            # Build view_id -> tensor_pos within this sample.
            n_total = self._neighbor_indices.shape[0]
            view_to_pos = torch.full(
                (BT, n_total), -1, dtype=torch.long, device=device
            )
            b_idx = torch.arange(BT, device=device).unsqueeze(1).expand(-1, V_)
            view_to_pos[b_idx, view_indices_BT_V] = (
                torch.arange(V_, device=device).unsqueeze(0).expand(BT, -1)
            )

            # tensor_pos for each (BT, V, max_nb)
            gather_pos = view_to_pos[
                torch.arange(BT, device=device).view(BT, 1, 1), neighbor_global_ids
            ]  # (BT, V, max_nb), -1 means "neighbour view absent in this sample"

            # The neighbour is "present" iff (a) the global id is in the valid mask
            # for this view, AND (b) it's actually in the current batch's V slice.
            present = neighbor_valid & (gather_pos != -1)  # (BT, V, max_nb) bool

        if present.shape[-1] == 0:
            return torch.zeros_like(x_B_V_L_D)

        # Clamp gather_pos so the gather is legal; we'll mask the bogus
        # entries out at attention time.
        clamped_pos = gather_pos.clamp(min=0)
        score_chunk_rows = getattr(self, '_score_query_chunk_rows', 0)
        if score_chunk_rows:
            if type(score_chunk_rows) is not int or score_chunk_rows < 1:
                raise ValueError('Invalid score query chunk row budget')
            output = self._score_query_chunks(
                x_BT_V_HW_D, clamped_pos, present, score_chunk_rows
            )
            return rearrange(
                output, '(b t) v hw d -> b v (t hw) d', t=T_latent
            )
        # neighbour features: (BT, V, max_nb, HW, D)
        # Use advanced indexing: x_BT_V_HW_D[batch_idx, gather_pos, ...] →
        # gather pulls from the V dim.
        neighbor_features = x_BT_V_HW_D[
            torch.arange(BT, device=device).view(BT, 1, 1, 1, 1),
            clamped_pos.unsqueeze(-1).unsqueeze(-1),
            torch.arange(HW, device=device).view(1, 1, 1, HW, 1),
            torch.arange(D, device=device).view(1, 1, 1, 1, D),
        ]  # (BT, V, max_nb, HW, D)

        # --- (3) project q / kv ---------------------------------------------
        q_in = rearrange(x_BT_V_HW_D, "bt v hw d -> (bt v) hw d")
        kv_in = rearrange(neighbor_features, "bt v nb hw d -> (bt v) (nb hw) d")
        q = self.norm_q(self.q(q_in))
        k = self.norm_k(self.k(kv_in))
        v = self.v(kv_in)

        # --- (4) SDPA with key-padding mask ---------------------------------
        # mask_kv shape: (BT*V, max_nb*HW) bool — True = keep
        mask_kv = present.repeat_interleave(HW, dim=-1)  # (BT, V, max_nb*HW)
        mask_kv = rearrange(mask_kv, "bt v l -> (bt v) l")

        # Reshape for multi-head SDPA: (B, n_heads, S, head_dim)
        H = self.num_heads
        Hd = self.head_dim
        q = rearrange(q, "b s (h d) -> b h s d", h=H, d=Hd)
        k = rearrange(k, "b s (h d) -> b h s d", h=H, d=Hd)
        v_ = rearrange(v, "b s (h d) -> b h s d", h=H, d=Hd)

        # SDPA expects the mask to be broadcastable to (B, H, S_q, S_kv).
        # We have a key-padding-style mask of shape (B, S_kv); broadcast with
        # ``True`` everywhere on S_q.
        attn_mask = mask_kv.view(mask_kv.shape[0], 1, 1, mask_kv.shape[1])

        # If a query has *no* valid neighbours, SDPA + attn_mask would NaN
        # (softmax over -inf row). We catch that edge case and zero the
        # query's output: a fully-isolated view contributes nothing here and
        # nothing flows back through the residual either. This is rare for the
        # runtime-adjacent path when V>=2, but explicit sparse maps can isolate
        # a view after absent neighbours are masked out.
        any_valid = mask_kv.any(dim=-1, keepdim=True)  # (BV, 1)
        if (~any_valid).any():
            # Replace fully-empty masks with all-True so SDPA returns 0 grad,
            # then zero out those query rows after the fact.
            attn_mask = attn_mask.clone()
            no_valid = (~any_valid).view(-1)
            attn_mask[no_valid] = True

        out = scaled_dot_product_attention(q, k, v_, attn_mask=attn_mask)
        out = rearrange(out, "b h s d -> b s (h d)")  # (BV, HW, D)

        if (~any_valid).any():
            no_valid = (~any_valid).view(-1)  # (BV,) bool
            out = out.clone()
            out[no_valid] = 0

        out = self.o(out)
        # --- (5) reshape back to (B, V, L, D) -------------------------------
        out = rearrange(out, "(bt v) hw d -> bt v hw d", v=V_)
        out = rearrange(out, "(b t) v hw d -> b v (t hw) d", t=T_latent)
        return out


# ---------------------------------------------------------------------- helpers


def _make_rmsnorm(dim: int, eps: float = 1e-6) -> nn.Module:
    """Build an RMSNorm consistent with the rest of Wan's attention layers.

    We re-use ``models.wan.wan_video_dit.RMSNorm`` so that the NPU-fused
    rms_norm path (when available) is automatically picked up — same as
    SelfAttention/CrossAttention.
    """
    from ..wan.wan_video_dit import RMSNorm  # lazy to avoid circular import
    return RMSNorm(dim, eps=eps)
