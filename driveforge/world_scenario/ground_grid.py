"""Terrain-aware world-anchored ground grid generator for DriveForge World-Scenario conditioning.

Constructs a static, world-fixed 3D ground grid anchored to the initial ego pose so
ground lines remain geometrically locked to the road surface across camera motion,
slopes, and multi-view viewpoints.
"""

from typing import Dict, Iterable, List, Optional, Sequence, Tuple
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree


def estimate_ground_offset(
    ego_poses: np.ndarray,
    objects_per_frame: Optional[Sequence[Sequence[dict]]] = None,
    max_radius_m: float = 15.0,
) -> Tuple[float, int]:
    """Estimate vertical ego-origin-to-road offset (in ego Z) from nearby vehicle box bottoms.

    Args:
        ego_poses: ``(T, 4, 4)`` ego-to-world SE(3) matrices.
        objects_per_frame: Optional per-frame list of 3D box dicts with keys
            ``object_type``, ``object_to_world`` (4x4), and ``object_lwh`` ([L, W, H]).
        max_radius_m: Horizontal radius around ego to collect vehicle ground contacts.

    Returns:
        ``(median_ground_z_in_ego, num_observations)``. Falls back to ``(0.0, 0)``.
    """
    if not objects_per_frame:
        return 0.0, 0

    vehicle_types = {"Car", "Truck", "automobile", "bus", "heavy_truck", "other_vehicle"}
    values: List[float] = []
    for fid, objs in enumerate(objects_per_frame):
        if fid >= len(ego_poses):
            break
        inv_ego = np.linalg.inv(np.asarray(ego_poses[fid], dtype=np.float64))
        for obj in objs:
            if obj.get("object_type") not in vehicle_types:
                continue
            tr = np.asarray(obj["object_to_world"], dtype=np.float64)
            lwh = np.asarray(obj["object_lwh"], dtype=np.float64)
            bottom_world = tr[:3, 3] - tr[:3, 2] * (0.5 * lwh[2])
            p_ego = inv_ego[:3, :3] @ bottom_world + inv_ego[:3, 3]
            if np.hypot(p_ego[0], p_ego[1]) < max_radius_m:
                values.append(float(p_ego[2]))

    if not values:
        return 0.0, 0
    return float(np.median(values)), len(values)


def build_world_ground_grid(
    ego_poses: np.ndarray,
    map_points: Optional[np.ndarray] = None,
    objects_per_frame: Optional[Sequence[Sequence[dict]]] = None,
    ground_offset_m: Optional[float] = None,
    spacing_m: float = 10.0,
    radius_m: float = 60.0,
    sample_step_m: float = 0.5,
    smooth_sigma_m: float = 1.5,
    vertical_offset_m: float = -0.025,
    max_height_jump_m: float = 0.30,
) -> Tuple[np.ndarray, Dict]:
    """Build world-fixed terrain-conforming ground grid line segments.

    Each grid line is sampled at ``sample_step_m`` (default 0.5 m) so lines curve
    smoothly under wide-FOV fisheye projection and conform cleanly to road elevation
    changes. A single shared height field ensures longitudinal and lateral grid axes
    meet at identical elevations at every intersection.

    Args:
        ego_poses: ``(T, 4, 4)`` ego-to-world transformation matrices.
        map_points: Optional ``(M, 3)`` static 3D HD-map points (lanes, boundaries,
            crosswalks) for inverse-distance-weighted terrain elevation refinement.
            When omitted, falls back cleanly to the ego tangent-plane prior.
        objects_per_frame: Optional per-frame 3D object lists used to auto-estimate
            ``ground_offset_m`` when not explicitly provided.
        ground_offset_m: Explicit vertical offset from ego origin to road surface
            (meters in ego Z). If ``None``, estimated from nearby vehicles (or 0.0).
        spacing_m: Grid cell spacing in meters (default 10.0 m).
        radius_m: Lateral/longitudinal padding around the ego trajectory (default 60.0 m).
        sample_step_m: Segment subdivision length in meters (default 0.5 m).
        smooth_sigma_m: Gaussian elevation smoothing sigma in meters (default 1.5 m).
        vertical_offset_m: Small downward offset to avoid z-fighting with lane markings.
        max_height_jump_m: Suppress segments whose vertical step exceeds this threshold.

    Returns:
        ``(segments, diagnostics)`` where ``segments`` has shape ``(S, 2, 3)`` in world
        coordinates and ``diagnostics`` summarizes grid bounds and terrain statistics.
    """
    ego = np.asarray(ego_poses, dtype=np.float64)
    if ego.ndim != 3 or ego.shape[1:] != (4, 4) or len(ego) == 0:
        raise ValueError(f"ego_poses must have shape (T, 4, 4), got {ego.shape}")

    anchor = ego[0, :3, 3]
    fwd = ego[0, :2, 0]
    fwd_norm = float(np.linalg.norm(fwd))
    fwd = fwd / fwd_norm if fwd_norm > 1e-8 else np.array([1.0, 0.0], dtype=np.float64)
    lat = np.array([-fwd[1], fwd[0]], dtype=np.float64)
    axes = np.stack([fwd, lat], axis=0)  # (2, 2)

    pos = ego[:, :3, 3]
    local_uv = (pos[:, :2] - anchor[:2]) @ axes.T
    lo = np.floor((local_uv.min(axis=0) - radius_m - spacing_m) / spacing_m) * spacing_m
    hi = np.ceil((local_uv.max(axis=0) + radius_m + spacing_m) / spacing_m) * spacing_m

    if ground_offset_m is None:
        offset, n_obs = estimate_ground_offset(ego, objects_per_frame)
    else:
        offset, n_obs = float(ground_offset_m), 0

    ego_tree = cKDTree(pos[:, :2])
    has_map = map_points is not None and len(map_points) > 0
    if has_map:
        pts = np.asarray(map_points, dtype=np.float64).reshape(-1, 3)
        map_tree = cKDTree(pts[:, :2])
        k_nn = min(12, len(pts))
    else:
        pts = None
        map_tree = None
        k_nn = 0

    diag = {
        "queries": 0,
        "map_supported": 0,
        "ground_offset_m": offset,
        "offset_observations": n_obs,
        "spacing_m": spacing_m,
        "radius_m": radius_m,
        "sample_step_m": sample_step_m,
        "xy_bounds_local_m": [lo.tolist(), hi.tolist()],
    }

    def _eval_height(xy: np.ndarray) -> np.ndarray:
        _, idx = ego_tree.query(xy)
        e = ego[idx]
        up = e[:, :3, 2]
        upz = np.maximum(up[:, 2], 0.2)
        prior = e[:, 2, 3] + offset / upz - ((xy - e[:, :2, 3]) * up[:, :2]).sum(axis=1) / upz
        diag["queries"] += len(xy)
        if not has_map:
            return prior + vertical_offset_m

        ds, ix = map_tree.query(xy, k=k_nn)
        if k_nn == 1:
            ds = ds[:, None]
            ix = ix[:, None]
        valid = (ds < 15.0) & (np.abs(pts[ix, 2] - prior[:, None]) < 2.0)
        weights = np.where(valid, 1.0 / np.maximum(ds, 0.25) ** 2, 0.0)
        sw = weights.sum(axis=1)
        h = np.where(sw > 0.0, (pts[ix, 2] * weights).sum(axis=1) / np.maximum(sw, 1e-12), prior)
        diag["map_supported"] += int((sw > 0.0).sum())
        return h + vertical_offset_m

    us = np.arange(lo[0], hi[0] + 0.5 * sample_step_m, sample_step_m)
    vs = np.arange(lo[1], hi[1] + 0.5 * sample_step_m, sample_step_m)
    uu, vv = np.meshgrid(us, vs, indexing="ij")
    uv = np.column_stack([uu.ravel(), vv.ravel()])
    xy = anchor[:2] + uv @ axes

    raw_h = np.concatenate(
        [_eval_height(xy[i : i + 10000]) for i in range(0, len(xy), 10000)]
    ).reshape(uu.shape)
    sigma_cells = smooth_sigma_m / sample_step_m
    smooth_h = gaussian_filter(raw_h, sigma=sigma_cells, mode="nearest") if sigma_cells > 0 else raw_h
    xyz = np.stack([xy[:, 0].reshape(uu.shape), xy[:, 1].reshape(uu.shape), smooth_h], axis=-1)

    stride = max(1, int(round(spacing_m / sample_step_m)))
    seg_chunks: List[np.ndarray] = []
    for i in range(0, len(us), stride):
        seg_chunks.append(np.stack([xyz[i, :-1], xyz[i, 1:]], axis=1))
    for j in range(0, len(vs), stride):
        seg_chunks.append(np.stack([xyz[:-1, j], xyz[1:, j]], axis=1))

    segments = np.concatenate(seg_chunks, axis=0)
    jumps = np.abs(segments[:, 1, 2] - segments[:, 0, 2])
    diag["max_height_step_m"] = float(jumps.max()) if len(jumps) else 0.0
    diag["suppressed_steep_segments"] = int((jumps > max_height_jump_m).sum())
    segments = segments[jumps <= max_height_jump_m]
    diag["segment_count"] = int(len(segments))
    return segments.astype(np.float64), diag
