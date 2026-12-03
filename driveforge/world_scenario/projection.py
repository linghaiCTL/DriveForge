"""Native 3D-to-2D camera projection for f-theta fisheye, rectified pinhole, and Brown pinhole models."""

from typing import Tuple
import numpy as np


def _poly_eval(coeffs: np.ndarray, x: np.ndarray) -> np.ndarray:
    out = np.zeros_like(x, dtype=np.float64)
    for c in coeffs[::-1]:
        out = out * x + c
    return out


def _poly_deriv(coeffs: np.ndarray, x: np.ndarray) -> np.ndarray:
    if len(coeffs) <= 1:
        return np.zeros_like(x, dtype=np.float64)
    d_coeffs = coeffs[1:] * np.arange(1, len(coeffs), dtype=np.float64)
    return _poly_eval(d_coeffs, x)


def _invert_backward_poly_to_r(theta: np.ndarray, bw_coeffs: np.ndarray, max_r: float) -> np.ndarray:
    """Invert backward f-theta polynomial ``theta = sum_k c_k r^k`` to ``r(theta)`` via Newton steps."""
    # Linear initial guess using c1 (fallback to focal scale if tiny).
    c1 = float(bw_coeffs[1]) if len(bw_coeffs) > 1 and abs(bw_coeffs[1]) > 1e-12 else (1.0 / max(max_r, 1.0))
    r = np.clip(theta / c1, 0.0, max_r * 2.0)
    for _ in range(8):
        f = _poly_eval(bw_coeffs, r) - theta
        df = _poly_deriv(bw_coeffs, r)
        step = np.where(np.abs(df) > 1e-12, f / np.where(np.abs(df) > 1e-12, df, 1.0), 0.0)
        r = np.clip(r - step, 0.0, max_r * 2.5)
    return r


class CameraProjector:
    """Project 3D world points into target image pixel coordinates ``(u, v, depth)``.

    Matches the camera parameter conventions in ``driveforge/camera_geometry.py``
    so rendered World-Scenario videos align pixel-for-pixel with GeoRay embeddings.
    """

    def __init__(self, camera_param: dict, target_width: int, target_height: int):
        self.param = camera_param
        self.model = str(camera_param["camera_model"])
        self.target_width = int(target_width)
        self.target_height = int(target_height)

        if self.model == "ftheta":
            k = np.asarray(camera_param["ftheta_intrinsic"], dtype=np.float64)
            # Layout: [cx, cy, raw_w, raw_h, bw_0..bw_4, is_bw_poly, linear_c, linear_d, linear_e, max_angle]
            self.cx, self.cy, self.raw_w, self.raw_h = float(k[0]), float(k[1]), float(k[2]), float(k[3])
            self.bw_poly = k[4:9]
            self.max_angle = float(k[13]) if len(k) > 13 and k[13] > 0 else np.deg2rad(110.0)
        elif self.model in ("pinhole_rectified", "pinhole_brown", "pinhole"):
            k = np.asarray(camera_param["pinhole_intrinsic"], dtype=np.float64)
            self.fx, self.fy, self.cx, self.cy = float(k[0]), float(k[1]), float(k[2]), float(k[3])
            cal = camera_param.get("calibration_size") or camera_param.get("image_size")
            if cal is None:
                raise ValueError("Pinhole camera requires calibration_size or image_size")
            self.raw_h, self.raw_w = float(cal[0]), float(cal[1])
            dist = np.asarray(camera_param.get("distortion", [0, 0, 0, 0, 0]), dtype=np.float64)
            self.dist = np.pad(dist, (0, max(0, 5 - len(dist))))[:5]
        else:
            raise ValueError(f"Unsupported camera_model: {self.model}")

        # Aspect-preserving resize + center crop transform from native calibration to target resolution.
        self.scale = max(self.target_width / self.raw_w, self.target_height / self.raw_h)
        scaled_w = round(self.raw_w * self.scale)
        scaled_h = round(self.raw_h * self.scale)
        self.crop_left = round((scaled_w - self.target_width) / 2.0)
        self.crop_top = round((scaled_h - self.target_height) / 2.0)

    def world_to_camera(self, points_world: np.ndarray, cam_to_world: np.ndarray) -> np.ndarray:
        """Transform ``(N, 3)`` world coordinates into OpenCV camera frame ``(+X right, +Y down, +Z forward)``."""
        inv = np.linalg.inv(np.asarray(cam_to_world, dtype=np.float64))
        pts = np.asarray(points_world, dtype=np.float64)
        return pts @ inv[:3, :3].T + inv[:3, 3]

    def project_camera_points(self, pts_cam: np.ndarray) -> np.ndarray:
        """Project ``(N, 3)`` camera-frame points to ``(N, 3)`` array ``[u, v, z]`` in target pixels."""
        x = pts_cam[:, 0]
        y = pts_cam[:, 1]
        z = pts_cam[:, 2]
        safe_z = np.where(np.abs(z) > 1e-6, z, 1e-6)

        if self.model == "ftheta":
            rho = np.hypot(x, y)
            theta = np.arctan2(rho, safe_z)
            max_r = np.hypot(self.raw_w, self.raw_h)
            r = _invert_backward_poly_to_r(np.clip(theta, 0.0, self.max_angle), self.bw_poly, max_r)
            inv_rho = np.where(rho > 1e-8, r / np.where(rho > 1e-8, rho, 1.0), 0.0)
            raw_u = self.cx + x * inv_rho
            raw_v = self.cy + y * inv_rho
            valid = (z > 0.0) & (theta <= self.max_angle)
            raw_u = np.where(valid, raw_u, np.nan)
            raw_v = np.where(valid, raw_v, np.nan)
        elif self.model == "pinhole_brown":
            xn = x / safe_z
            yn = y / safe_z
            r2 = xn * xn + yn * yn
            k1, k2, p1, p2, k3 = self.dist
            radial = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
            xd = xn * radial + 2.0 * p1 * xn * yn + p2 * (r2 + 2.0 * xn * xn)
            yd = yn * radial + p1 * (r2 + 2.0 * yn * yn) + 2.0 * p2 * xn * yn
            raw_u = self.fx * xd + self.cx
            raw_v = self.fy * yd + self.cy
            raw_u = np.where(z > 0.0, raw_u, np.nan)
            raw_v = np.where(z > 0.0, raw_v, np.nan)
        else:
            raw_u = self.fx * (x / safe_z) + self.cx
            raw_v = self.fy * (y / safe_z) + self.cy
            raw_u = np.where(z > 0.0, raw_u, np.nan)
            raw_v = np.where(z > 0.0, raw_v, np.nan)

        u = raw_u * self.scale - self.crop_left
        v = raw_v * self.scale - self.crop_top
        return np.stack([u, v, z], axis=-1)

    def project_world_points(self, points_world: np.ndarray, cam_to_world: np.ndarray) -> np.ndarray:
        """Project ``(N, 3)`` world points directly to ``(N, 3)`` ``[u, v, depth]``."""
        return self.project_camera_points(self.world_to_camera(points_world, cam_to_world))


def clip_segments_near_plane(
    p0_cam: np.ndarray, p1_cam: np.ndarray, near_z: float = 0.25
) -> Tuple[np.ndarray, np.ndarray]:
    """Clip 3D camera-frame line segments against ``z >= near_z``."""
    z0 = p0_cam[:, 2]
    z1 = p1_cam[:, 2]
    keep = (z0 >= near_z) | (z1 >= near_z)
    a = p0_cam[keep].copy()
    b = p1_cam[keep].copy()
    if len(a) == 0:
        return a, b
    a_behind = a[:, 2] < near_z
    if np.any(a_behind):
        t = (near_z - a[a_behind, 2]) / np.maximum(b[a_behind, 2] - a[a_behind, 2], 1e-8)
        a[a_behind] = a[a_behind] + t[:, None] * (b[a_behind] - a[a_behind])
    b_behind = b[:, 2] < near_z
    if np.any(b_behind):
        t = (near_z - b[b_behind, 2]) / np.maximum(a[b_behind, 2] - b[b_behind, 2], 1e-8)
        b[b_behind] = b[b_behind] + t[:, None] * (a[b_behind] - b[b_behind])
    return a, b
