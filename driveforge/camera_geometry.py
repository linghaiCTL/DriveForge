"""Static F-theta or calibrated Brown pinhole rig geometry in RGB crop coordinates.

Coordinates: camera x right/y down/z forward; extrinsics map camera to rig,
translation in metres. The backward polynomial maps pixel radius to radians.
No ground-truth future ego motion is used. All geometry is built in float64
and exported in float32, before model mixed precision.
"""
import numpy as np
import torch


def brown_distort(xy, coefficients):
    """Waymo/OpenCV Brown order k1,k2,p1,p2,k3, on normalized coordinates."""
    xy = np.asarray(xy, dtype=np.float64)
    k1, k2, p1, p2, k3 = np.asarray(coefficients, dtype=np.float64)
    x, y = xy[..., 0], xy[..., 1]
    r2 = x*x + y*y
    radial = 1 + r2*(k1 + r2*(k2 + r2*k3))
    return np.stack([x*radial + 2*p1*x*y + p2*(r2 + 2*x*x),
                     y*radial + p1*(r2 + 2*y*y) + 2*p2*x*y], axis=-1)


def pinhole_rays(pixels, intrinsic):
    """Invert native distortion before constructing camera OpenCV unit directions.

    Require all nine native calibration values. Missing distortion is not zero.
    Newton inversion uses float64 and rejects non-converged or singular mappings.
    """
    k = np.asarray(intrinsic, dtype=np.float64)
    pixels = np.asarray(pixels, dtype=np.float64)
    if k.shape != (9,) or not np.isfinite(k).all() or min(k[:2]) <= 0:
        raise ValueError('Expected finite fx,fy,cx,cy,k1,k2,p1,p2,k3 calibration')
    if pixels.shape[-1] != 2 or not np.isfinite(pixels).all():
        raise ValueError('Expected finite pixel coordinates with last dimension 2')
    target = (pixels - k[2:4]) / k[:2]
    xy = target.copy()
    k1, k2, p1, p2, k3 = k[4:]
    for _ in range(30):
        residual = brown_distort(xy, k[4:]) - target
        if np.max(np.abs(residual), initial=0) < 1e-12:
            break
        x, y = xy[..., 0], xy[..., 1]
        r2 = x*x + y*y
        radial = 1 + r2*(k1 + r2*(k2 + r2*k3))
        derivative = k1 + 2*k2*r2 + 3*k3*r2*r2
        dx, dy = 2*x*derivative, 2*y*derivative
        a = radial + x*dx + 2*p1*y + 6*p2*x
        b = x*dy + 2*p1*x + 2*p2*y
        c = y*dx + 2*p1*x + 2*p2*y
        d = radial + y*dy + 6*p1*y + 2*p2*x
        det = a*d - b*c
        if not np.isfinite(det).all() or np.any(det <= 1e-12):
            raise ValueError('Singular or folded Brown camera mapping')
        ex, ey = residual[..., 0], residual[..., 1]
        xy -= np.stack([(d*ex-b*ey)/det, (a*ey-c*ex)/det], axis=-1)
    residual = brown_distort(xy, k[4:]) - target
    if not np.isfinite(xy).all() or np.max(np.abs(residual)*k[:2], initial=0) > 1e-4:
        raise ValueError('Brown inverse projection did not converge within 0.0001 pixel')
    rays = np.concatenate([xy, np.ones_like(xy[..., :1])], axis=-1)
    return rays / np.linalg.norm(rays, axis=-1, keepdims=True)


def approximate_pinhole_rays(pixels, intrinsic):
    """Explicit approximation from four measured RDS values; distortion unknown.

    This has no Brown coefficients. Callers must label this projection policy,
    rather than passing fabricated zero distortion to calibrated Brown code.
    """
    k = np.asarray(intrinsic, dtype=np.float64)
    pixels = np.asarray(pixels, dtype=np.float64)
    if k.shape != (4,) or not np.isfinite(k).all() or min(k[:2]) <= 0:
        raise ValueError('Approximate pinhole needs four finite measured fx,fy,cx,cy')
    if pixels.shape[-1] != 2 or not np.isfinite(pixels).all():
        raise ValueError('Expected finite pixel coordinates with last dimension 2')
    xy = (pixels - k[2:4]) / k[:2]
    rays = np.concatenate([xy, np.ones_like(xy[..., :1])], axis=-1)
    return rays / np.linalg.norm(rays, axis=-1, keepdims=True)


def ftheta_rays(pixels, intrinsic):
    k = np.asarray(intrinsic, dtype=np.float64)
    if k.shape != (14,) or not np.isfinite(k).all() or k[10] != 1:
        raise ValueError('Expected finite 14-value backward-polynomial F-theta calibration')
    if min(k[2:4]) <= 0:
        raise ValueError('Invalid calibration image size')
    c, d, e = k[11:14]
    a = np.array([[c, d], [e, 1.]])
    if abs(np.linalg.det(a)) < 1e-8:
        raise ValueError('Singular F-theta affine matrix')
    xy = (np.asarray(pixels) - k[:2]) @ np.linalg.inv(a).T
    r = np.linalg.norm(xy, axis=-1)
    angle = np.polynomial.polynomial.polyval(r, k[4:10])
    ray = np.concatenate([xy * (np.sin(angle) / np.maximum(r, 1e-12))[..., None],
                          np.cos(angle)[..., None]], axis=-1)
    ray[r < 1e-12] = [0, 0, 1]
    if not np.isfinite(ray).all() or np.any(angle < -1e-6) or np.any(angle >= np.pi):
        raise ValueError('Invalid F-theta angle/ray in requested image region')
    return ray


def build_camera_conditions(params, camera_keys, height, width, stride=16):
    if min(height, width) <= 0 or height % (stride * 2) or width % (stride * 2):
        raise ValueError('Wan VAE + DiT require positive dimensions divisible by 32, e.g. height=704, width=1280; no spatial padding is applied')
    output = {k: [] for k in ('ray_d_ego', 'ray_m_ego', 'valid_mask', 'camera_global')}
    for camera in camera_keys:
        if camera not in params:
            raise ValueError(f'Missing camera calibration: {camera}')
        p = params[camera]
        model = p.get('camera_model')
        if model == 'ftheta':
            k = np.asarray(p['ftheta_intrinsic'], dtype=np.float64)
            raw_w, raw_h = k[2:4]
            principal = k[:2]
            ray_function, model_id = ftheta_rays, 3.
        elif model == 'pinhole_rectified':
            if p.get('distortion_policy') != 'dataset_undistorted_rectified':
                raise ValueError('Rectified camera model requires explicit native dataset policy')
            k = np.asarray(p['pinhole_intrinsic'], dtype=np.float64)
            raw_h, raw_w = p['calibration_size']
            principal = k[2:4]
            ray_function, model_id = approximate_pinhole_rays, 1.
        elif model == 'pinhole_brown':
            k = np.asarray(p['pinhole_intrinsic'], dtype=np.float64)
            raw_h, raw_w = p['calibration_size']
            principal = k[2:4]
            ray_function, model_id = pinhole_rays, 1.
        elif model == 'pinhole_approximate':
            if p.get('distortion_policy') != 'unknown_ignored' or p.get('distortion_measured') is not False:
                raise ValueError(f'Approximate projection must explicitly label unknown distortion: {camera}')
            k = np.asarray(p['pinhole_intrinsic'], dtype=np.float64)
            raw_h, raw_w = p['calibration_size']
            principal = k[2:4]
            ray_function, model_id = approximate_pinhole_rays, 1.
        else:
            raise ValueError(f'Unsupported camera model for {camera}: {model}')
        if not np.isfinite([raw_w, raw_h]).all() or min(raw_w, raw_h) <= 0:
            raise ValueError(f'Invalid calibration image size: {camera}')
        transform = np.asarray(p['T_cam_to_ego'], dtype=np.float64)
        if transform.shape != (4, 4) or not np.isfinite(transform).all():
            raise ValueError(f'Invalid camera transform: {camera}')
        rot, origin = transform[:3, :3], transform[:3, 3]
        if not np.allclose(transform[3], [0, 0, 0, 1], atol=1e-6) or not np.allclose(rot.T @ rot, np.eye(3), atol=1e-4) or np.linalg.det(rot) < .999:
            raise ValueError(f'Non-rigid camera transform: {camera}')
        # Match torchvision resize(round()) + center_crop(round()) exactly.
        src_h, src_w = p.get('image_size', [raw_h, raw_w])
        if not np.isfinite([src_h, src_w]).all() or min(src_h, src_w) <= 0:
            raise ValueError(f'Invalid decoded image size: {camera}')
        scale = max(width / src_w, height / src_h)
        resized_w, resized_h = round(src_w * scale), round(src_h * scale)
        crop_x, crop_y = round((resized_w - width) / 2), round((resized_h - height) / 2)
        yy, xx = np.meshgrid((np.arange(height // stride) + .5) * stride - .5,
                             (np.arange(width // stride) + .5) * stride - .5, indexing='ij')
        # Pixel-centre mapping through actual decoded resolution, then raw calibration.
        px = (xx + crop_x + .5) * raw_w / resized_w - .5
        py = (yy + crop_y + .5) * raw_h / resized_h - .5
        rays = ray_function(np.stack([px, py], axis=-1), k) @ rot.T
        rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
        moment = np.cross(origin, rays)
        valid = np.ones((height // stride, width // stride), dtype=np.float32)
        # 16 global values: origin3, forward3, up3, normalized principal point2,
        # four boundary ray angles, model id1 (F-theta=3, Brown pinhole=1).
        cx, cy = principal
        border = np.array([[0, cy], [raw_w-1, cy], [cx, 0], [cx, raw_h-1]])
        angles = np.arccos(np.clip(ray_function(border, k)[:, 2], -1, 1))
        glob = np.r_[origin, rot[:, 2], -rot[:, 1], principal/[raw_w, raw_h], angles, model_id]
        for key, value in zip(output, (rays, moment, valid, glob)):
            output[key].append(np.asarray(value, dtype=np.float32))
    return {k: torch.from_numpy(np.stack(v)) for k, v in output.items()}
