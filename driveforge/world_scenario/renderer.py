"""Pure-NumPy depth-buffered World-Scenario renderer (no OpenGL/EGL driver required).

Renders DriveForge's terrain-aware world-anchored ground grid, 3D heading-gradient
traffic bounding boxes with crisp wireframe edges, and optional HD-map polylines
into multi-camera MP4 videos ready for ``scripts/infer_bi.py`` and ``scripts/infer_ar.py``.
"""

from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from driveforge.world_scenario.ground_grid import build_world_ground_grid
from driveforge.world_scenario.palette import (
    BBOX_EDGE_COLOR,
    BBOX_EDGE_WIDTH,
    GROUND_GRID_COLOR,
    GROUND_GRID_LINE_WIDTH,
    HDMAP_COLORS_DEFAULT,
    HDMAP_COLORS_PAV,
    bbox_vertex_colors,
)
from driveforge.world_scenario.projection import CameraProjector, clip_segments_near_plane


# 6 cuboid faces decomposed into 12 triangles (CCW outward).
_CUBOID_TRIANGLES = (
    (0, 1, 2), (0, 2, 3),  # top (+Z)
    (4, 6, 5), (4, 7, 6),  # bottom (-Z)
    (0, 4, 5), (0, 5, 1),  # front (+X)
    (2, 6, 7), (2, 7, 3),  # rear (-X)
    (0, 3, 7), (0, 7, 4),  # left (+Y)
    (1, 5, 6), (1, 6, 2),  # right (-Y)
)

_CUBOID_EDGES = (
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
)


def build_cuboid_corners(lwh: Sequence[float], object_to_world: np.ndarray) -> np.ndarray:
    """Return ``(8, 3)`` world-space corners of a 3D bounding box."""
    lx, ly, lz = float(lwh[0]) * 0.5, float(lwh[1]) * 0.5, float(lwh[2]) * 0.5
    local = np.array(
        [
            [+lx, +ly, +lz],  # 0: front-left-top
            [+lx, -ly, +lz],  # 1: front-right-top
            [-lx, -ly, +lz],  # 2: rear-right-top
            [-lx, +ly, +lz],  # 3: rear-left-top
            [+lx, +ly, -lz],  # 4: front-left-bottom
            [+lx, -ly, -lz],  # 5: front-right-bottom
            [-lx, -ly, -lz],  # 6: rear-right-bottom
            [-lx, +ly, -lz],  # 7: rear-left-bottom
        ],
        dtype=np.float64,
    )
    tf = np.asarray(object_to_world, dtype=np.float64)
    return local @ tf[:3, :3].T + tf[:3, 3]


class DepthBufferCanvas:
    """Software z-buffered Gouraud-shaded triangle + depth-attenuated line rasterizer."""

    def __init__(self, width: int, height: int, depth_max: float = 200.0):
        self.width = int(width)
        self.height = int(height)
        self.depth_max = float(depth_max)
        self.rgb = np.zeros((self.height, self.width, 3), dtype=np.float32)
        self.zbuf = np.full((self.height, self.width), np.inf, dtype=np.float32)

    def _depth_scale(self, z: np.ndarray | float) -> np.ndarray | float:
        return np.clip(1.0 - z / self.depth_max, 0.0, 1.0)

    def draw_triangle(
        self,
        p0: np.ndarray,
        p1: np.ndarray,
        p2: np.ndarray,
        c0: np.ndarray,
        c1: np.ndarray,
        c2: np.ndarray,
        depth_gradient: bool = True,
    ) -> None:
        """Rasterize a single 2D-projected triangle ``p=(u, v, z)`` with per-vertex colors."""
        if not (np.isfinite(p0).all() and np.isfinite(p1).all() and np.isfinite(p2).all()):
            return
        min_x = max(0, int(np.floor(min(p0[0], p1[0], p2[0]))))
        max_x = min(self.width - 1, int(np.ceil(max(p0[0], p1[0], p2[0]))))
        min_y = max(0, int(np.floor(min(p0[1], p1[1], p2[1]))))
        max_y = min(self.height - 1, int(np.ceil(max(p0[1], p1[1], p2[1]))))
        if min_x > max_x or min_y > max_y:
            return

        x0, y0, z0 = float(p0[0]), float(p0[1]), float(p0[2])
        x1, y1, z1 = float(p1[0]), float(p1[1]), float(p1[2])
        x2, y2, z2 = float(p2[0]), float(p2[1]), float(p2[2])

        denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(denom) < 1e-6:
            return
        inv_denom = 1.0 / denom

        xs = np.arange(min_x, max_x + 1, dtype=np.float32) + 0.5
        ys = np.arange(min_y, max_y + 1, dtype=np.float32) + 0.5
        gx, gy = np.meshgrid(xs, ys)

        w0 = ((y1 - y2) * (gx - x2) + (x2 - x1) * (gy - y2)) * inv_denom
        w1 = ((y2 - y0) * (gx - x2) + (x0 - x2) * (gy - y2)) * inv_denom
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not np.any(inside):
            return

        # Perspective-correct interpolation using 1/z.
        iz0, iz1, iz2 = 1.0 / max(z0, 1e-4), 1.0 / max(z1, 1e-4), 1.0 / max(z2, 1e-4)
        pw0 = w0[inside] * iz0
        pw1 = w1[inside] * iz1
        pw2 = w2[inside] * iz2
        inv_z = pw0 + pw1 + pw2
        z_pix = 1.0 / np.maximum(inv_z, 1e-8)

        sub_z = self.zbuf[min_y : max_y + 1, min_x : max_x + 1]
        closer = z_pix < sub_z[inside]
        if not np.any(closer):
            return

        # Interpolate vertex colors
        k0 = (pw0[closer] / inv_z[closer])[:, None]
        k1 = (pw1[closer] / inv_z[closer])[:, None]
        k2 = (pw2[closer] / inv_z[closer])[:, None]
        col = k0 * c0 + k1 * c1 + k2 * c2
        if depth_gradient:
            col = col * self._depth_scale(z_pix[closer])[:, None]

        iy, ix = np.nonzero(inside)
        iy = iy[closer] + min_y
        ix = ix[closer] + min_x
        self.zbuf[iy, ix] = z_pix[closer]
        self.rgb[iy, ix] = col

    def draw_segments(
        self,
        p0: np.ndarray,
        p1: np.ndarray,
        base_color: np.ndarray,
        line_width: float = 1.8,
        depth_gradient: bool = True,
        z_bias: float = 0.0,
    ) -> None:
        """Rasterize ``(M, 3)`` projected 2D+depth line segments ``[u, v, z]`` with z-buffering."""
        if len(p0) == 0:
            return
        color = np.asarray(base_color, dtype=np.float32)
        W, H = self.width, self.height

        # Filter out-of-frame or non-finite segments quickly.
        valid = (
            np.isfinite(p0).all(axis=1)
            & np.isfinite(p1).all(axis=1)
            & (p0[:, 2] > 0.25)
            & (p1[:, 2] > 0.25)
            & (p0[:, 2] < self.depth_max)
            & (p1[:, 2] < self.depth_max)
        )
        p0 = p0[valid]
        p1 = p1[valid]
        if len(p0) == 0:
            return

        margin = line_width + 4.0
        in_box = (
            (np.maximum(p0[:, 0], p1[:, 0]) >= -margin)
            & (np.minimum(p0[:, 0], p1[:, 0]) <= W + margin)
            & (np.maximum(p0[:, 1], p1[:, 1]) >= -margin)
            & (np.minimum(p0[:, 1], p1[:, 1]) <= H + margin)
        )
        p0 = p0[in_box]
        p1 = p1[in_box]
        if len(p0) == 0:
            return

        radius = max(0, int(round((line_width - 1.0) * 0.5)))
        offsets = [(dx, dy) for dy in range(-radius, radius + 1) for dx in range(-radius, radius + 1)]

        for a, b in zip(p0, p1):
            dx = float(b[0] - a[0])
            dy = float(b[1] - a[1])
            steps = max(1, int(np.ceil(max(abs(dx), abs(dy)))))
            if steps > 4000:
                continue
            t = np.linspace(0.0, 1.0, steps + 1, dtype=np.float32)
            xs = np.rint(a[0] + dx * t).astype(np.int32)
            ys = np.rint(a[1] + dy * t).astype(np.int32)
            zs = (a[2] + (b[2] - a[2]) * t) - z_bias
            scale = self._depth_scale(zs) if depth_gradient else np.ones_like(zs)

            for ox, oy in offsets:
                px = xs + ox
                py = ys + oy
                ok = (px >= 0) & (px < W) & (py >= 0) & (py < H)
                if not np.any(ok):
                    continue
                px, py, pz, ps = px[ok], py[ok], zs[ok], scale[ok]
                closer = pz < self.zbuf[py, px]
                if not np.any(closer):
                    continue
                px, py, pz, ps = px[closer], py[closer], pz[closer], ps[closer]
                self.zbuf[py, px] = pz
                self.rgb[py, px] = ps[:, None] * color[None, :]

    def to_uint8(self) -> np.ndarray:
        return np.clip(np.rint(self.rgb * 255.0), 0, 255).astype(np.uint8)


def render_world_scenario_frame(
    camera_to_world: np.ndarray,
    projector: CameraProjector,
    grid_segments: Optional[np.ndarray] = None,
    objects: Optional[Sequence[dict]] = None,
    hdmap: Optional[Dict[str, Sequence[np.ndarray]]] = None,
    hdmap_palette: str = "default",
    grid_radius_m: float = 60.0,
    depth_max: float = 200.0,
) -> np.ndarray:
    """Render a single ``(H, W, 3)`` uint8 DriveForge World-Scenario frame."""
    canvas = DepthBufferCanvas(projector.target_width, projector.target_height, depth_max=depth_max)
    cam_pose = np.asarray(camera_to_world, dtype=np.float64)
    cam_pos = cam_pose[:3, 3]

    # 1. World-anchored terrain ground grid
    if grid_segments is not None and len(grid_segments) > 0:
        mids = grid_segments.mean(axis=1)
        near_mask = np.linalg.norm(mids[:, :2] - cam_pos[:2], axis=1) < grid_radius_m
        seg_vis = grid_segments[near_mask]
        if len(seg_vis) > 0:
            p0_cam = projector.world_to_camera(seg_vis[:, 0], cam_pose)
            p1_cam = projector.world_to_camera(seg_vis[:, 1], cam_pose)
            p0_cam, p1_cam = clip_segments_near_plane(p0_cam, p1_cam, near_z=0.25)
            if len(p0_cam) > 0:
                q0 = projector.project_camera_points(p0_cam)
                q1 = projector.project_camera_points(p1_cam)
                canvas.draw_segments(
                    q0, q1, base_color=GROUND_GRID_COLOR, line_width=GROUND_GRID_LINE_WIDTH, depth_gradient=True
                )

    # 2. Optional HD-map polylines (lanes, lanelines, road_boundaries, crosswalks, etc.)
    if hdmap:
        pal = HDMAP_COLORS_PAV if hdmap_palette == "pav" else HDMAP_COLORS_DEFAULT
        for kind, polylines in hdmap.items():
            rgb = np.asarray(pal.get(kind, (180, 180, 180)), dtype=np.float32) / 255.0
            lw = 2.5 if kind in ("road_boundaries", "lanelines") else 1.8
            seg_a, seg_b = [], []
            for pl in polylines:
                arr = np.asarray(pl, dtype=np.float64)
                if len(arr) >= 2:
                    seg_a.append(arr[:-1])
                    seg_b.append(arr[1:])
            if not seg_a:
                continue
            a_cam = projector.world_to_camera(np.concatenate(seg_a, axis=0), cam_pose)
            b_cam = projector.world_to_camera(np.concatenate(seg_b, axis=0), cam_pose)
            a_cam, b_cam = clip_segments_near_plane(a_cam, b_cam, near_z=0.25)
            if len(a_cam) > 0:
                canvas.draw_segments(
                    projector.project_camera_points(a_cam),
                    projector.project_camera_points(b_cam),
                    base_color=rgb,
                    line_width=lw,
                    depth_gradient=True,
                )

    # 3. Dynamic 3D traffic bounding boxes (solid Gouraud heading gradient + bright edges)
    if objects:
        for obj in objects:
            lwh = np.asarray(obj["object_lwh"], dtype=np.float64)
            if not np.isfinite(lwh).all() or np.any(lwh <= 0) or np.any(lwh > 50.0):
                continue
            tf = np.asarray(obj["object_to_world"], dtype=np.float64)
            corners_world = build_cuboid_corners(lwh, tf)
            corners_cam = projector.world_to_camera(corners_world, cam_pose)
            if np.all(corners_cam[:, 2] <= 0.25) or np.all(corners_cam[:, 2] >= depth_max):
                continue

            vcolors = bbox_vertex_colors(str(obj.get("object_type", "Car")))
            # If all 8 corners are in front of the near plane, project directly.
            if np.all(corners_cam[:, 2] > 0.25):
                proj = projector.project_camera_points(corners_cam)
                for i0, i1, i2 in _CUBOID_TRIANGLES:
                    canvas.draw_triangle(
                        proj[i0], proj[i1], proj[i2],
                        vcolors[i0], vcolors[i1], vcolors[i2],
                        depth_gradient=True,
                    )
                ea = np.stack([proj[i] for i, _ in _CUBOID_EDGES], axis=0)
                eb = np.stack([proj[j] for _, j in _CUBOID_EDGES], axis=0)
                canvas.draw_segments(
                    ea, eb, base_color=BBOX_EDGE_COLOR, line_width=BBOX_EDGE_WIDTH, depth_gradient=True, z_bias=0.05
                )
            else:
                # Near-plane clip for partially behind-camera boxes (edges + visible triangles).
                ea_c = np.stack([corners_cam[i] for i, _ in _CUBOID_EDGES], axis=0)
                eb_c = np.stack([corners_cam[j] for _, j in _CUBOID_EDGES], axis=0)
                ea_c, eb_c = clip_segments_near_plane(ea_c, eb_c, near_z=0.25)
                if len(ea_c) > 0:
                    canvas.draw_segments(
                        projector.project_camera_points(ea_c),
                        projector.project_camera_points(eb_c),
                        base_color=BBOX_EDGE_COLOR,
                        line_width=BBOX_EDGE_WIDTH,
                        depth_gradient=True,
                        z_bias=0.05,
                    )

    return canvas.to_uint8()


def render_world_scenario_videos(
    ego_poses: np.ndarray,
    camera_params: Dict[str, dict],
    camera_keys: Sequence[str],
    objects_per_frame: Sequence[Sequence[dict]],
    output_dir: str | Path,
    hdmap: Optional[Dict[str, Sequence[np.ndarray]]] = None,
    width: int = 1280,
    height: int = 720,
    fps: int = 10,
    grid_spacing_m: float = 10.0,
    grid_radius_m: float = 60.0,
    ground_offset_m: Optional[float] = None,
    enable_grid: bool = True,
    hdmap_palette: str = "default",
) -> Tuple[Dict[str, Path], Dict]:
    """Render synchronized multi-camera DriveForge World-Scenario MP4s from 3D annotations."""
    import imageio.v2 as imageio

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    ego = np.asarray(ego_poses, dtype=np.float64)

    map_points = None
    if hdmap:
        chunks = [
            np.asarray(pl, dtype=np.float64)
            for pls in hdmap.values()
            for pl in pls
            if len(pl) > 0
        ]
        if chunks:
            map_points = np.concatenate(chunks, axis=0)

    if enable_grid:
        grid_segments, grid_diag = build_world_ground_grid(
            ego,
            map_points=map_points,
            objects_per_frame=objects_per_frame,
            ground_offset_m=ground_offset_m,
            spacing_m=grid_spacing_m,
            radius_m=grid_radius_m,
        )
    else:
        grid_segments, grid_diag = None, {"enabled": False}

    saved: Dict[str, Path] = {}
    for cam in camera_keys:
        cparam = camera_params[cam]
        t_cam_to_ego = np.asarray(cparam["T_cam_to_ego"], dtype=np.float64)
        projector = CameraProjector(cparam, target_width=width, target_height=height)
        mp4_path = out / f"{cam}.mp4"
        writer = imageio.get_writer(
            str(mp4_path),
            fps=fps,
            codec="libx264",
            ffmpeg_params=["-crf", "18", "-preset", "veryfast", "-movflags", "+faststart"],
            pixelformat="yuv420p",
            macro_block_size=1,
        )
        try:
            for fid in range(len(ego)):
                cam_to_world = ego[fid] @ t_cam_to_ego
                objs = objects_per_frame[fid] if fid < len(objects_per_frame) else ()
                frame = render_world_scenario_frame(
                    camera_to_world=cam_to_world,
                    projector=projector,
                    grid_segments=grid_segments,
                    objects=objs,
                    hdmap=hdmap,
                    hdmap_palette=hdmap_palette,
                    grid_radius_m=grid_radius_m,
                )
                writer.append_data(frame)
        finally:
            writer.close()
        saved[cam] = mp4_path

    return saved, grid_diag
