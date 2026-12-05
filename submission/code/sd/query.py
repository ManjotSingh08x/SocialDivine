"""One UAV frame -> north-up image on the ground, in memory.

Same math as pipeline/preprocessor/query_image_preprocessor.py (undistort,
2-98 % stretch, NED rays with R = Rz(yaw) Ry(pitch) Rx(roll) and the
nominal nadir mount, flat ground at AGL = alt), without files or pandas.
Ground truth is never read.
"""
import math
from functools import lru_cache

import cv2
import numpy as np

from . import settings

R_BODY_FROM_CAM = np.array([[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]])
PREVIEW_PX = settings.TILE_PX


def fnum(meta, key, default=0.0):
    v = meta.get(key, "")
    try:
        x = float(v) if v not in ("", None) else default
        return x if math.isfinite(x) else default
    except (TypeError, ValueError):
        return default


def body_to_ned(yaw_deg, pitch_deg, roll_deg):
    y, p, r = np.deg2rad([yaw_deg, pitch_deg, roll_deg])
    cy, sy, cp, sp, cr, sr = np.cos(y), np.sin(y), np.cos(p), np.sin(p), np.cos(r), np.sin(r)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    return Rz @ Ry @ Rx


@lru_cache(maxsize=8)
def _undistort_maps(K_t, dist_t, w, h):
    K, dist = np.array(K_t).reshape(3, 3), np.array(dist_t)
    map_x, map_y = cv2.initUndistortRectifyMap(K, dist, np.eye(3), K, (w, h), cv2.CV_32FC1)
    cover = cv2.remap(np.ones((h, w), np.float32), map_x, map_y, cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    mask = cover >= 1 - 1e-6
    mask.flags.writeable = False
    return map_x, map_y, mask


def read_frame(path):
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise ValueError(f"cannot read {path}")
    if raw.ndim == 3:
        raw = raw[..., 0]
    if raw.dtype == np.uint8:
        return raw.astype(np.float32) * 257
    return raw.astype(np.float32)


def north_up(norm, valid, K, R, agl_m, gsd=None, max_px=settings.QUERY_MAX_PX):
    h, w = valid.shape
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    rays = np.stack((u, v, np.ones_like(u)), -1).astype(np.float64) @ np.linalg.inv(K).T
    rays /= np.linalg.norm(rays, axis=-1, keepdims=True)
    rays = (rays @ R.T).astype(np.float32)  # float32 as in the team's preprocessor (same extents, same grid)
    down = rays[..., 2]
    # Clip extreme near-horizon rays (> ~81.4 deg off-nadir) so wide-FOV / oblique views do not
    # blow up the north-up ground bounding box to tens of km and squash usable ground into a smear.
    g = valid & (down > 0.15)
    if g.sum() < 100:
        g = valid & (down > 0.05)
    if g.sum() < 100:
        g = valid & (down > 1e-3)
    if g.sum() < 100:
        raise ValueError("camera does not see the ground")
    n_off = rays[..., 0][g] * agl_m / down[g]
    e_off = rays[..., 1][g] * agl_m / down[g]
    n_min, n_max, e_min, e_max = n_off.min(), n_off.max(), e_off.min(), e_off.max()

    gsd = gsd or agl_m / K[0, 0]
    wo, ho = math.ceil((e_max - e_min) / gsd), math.ceil((n_max - n_min) / gsd)
    if max(wo, ho) > max_px:
        gsd *= max(wo, ho) / max_px
        wo, ho = math.ceil((e_max - e_min) / gsd), math.ceil((n_max - n_min) / gsd)
    E, N = np.meshgrid(e_min + (np.arange(wo) + 0.5) * gsd, n_max - (np.arange(ho) + 0.5) * gsd)
    d_cam = np.stack((N, E, np.full_like(N, agl_m)), -1) @ R
    x, y, z = d_cam[..., 0], d_cam[..., 1], d_cam[..., 2]
    front = z > 1e-6
    zs = np.where(front, z, 1.0)
    map_u = (K[0, 0] * x / zs + K[0, 2]).astype(np.float32)
    map_v = (K[1, 1] * y / zs + K[1, 2]).astype(np.float32)
    img = cv2.remap(norm, map_u, map_v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    cov = cv2.remap(valid.astype(np.float32), map_u, map_v, cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    mask = (cov >= 1 - 1e-6) & front
    img[~mask] = 0
    return img, mask, {
        "gsd": float(gsd), "shape": (ho, wo),
        "extent_m": (float(e_min), float(e_max), float(n_min), float(n_max)),  # east/north from the nadir
        "uav_px": (float(-e_min / gsd - 0.5), float(n_max / gsd - 0.5)),       # nadir pixel (x, y)
    }


def prepare(meta, image_path):
    """North-up query for one metadata row (dict of strings). Returns a dict, see keys below."""
    raw = read_frame(image_path)
    h, w = raw.shape
    K = np.array([[fnum(meta, "cam_fx"), 0, fnum(meta, "cam_cx")],
                  [0, fnum(meta, "cam_fy"), fnum(meta, "cam_cy")], [0, 0, 1]])
    dist = np.array([fnum(meta, k) for k in ("cam_k1", "cam_k2", "cam_p1", "cam_p2", "cam_k3")])
    map_x, map_y, valid = _undistort_maps(tuple(K.ravel()), tuple(dist), w, h)
    und = cv2.remap(raw, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    valid = valid & np.isfinite(und)
    if not valid.any():
        raise ValueError("no valid finite pixels")
    lo, hi = np.percentile(und[valid], settings.QUERY_PERCENTILES)
    norm = np.zeros_like(und)
    if hi > lo:
        norm[valid] = np.clip((und[valid] - lo) / (hi - lo), 0, 1)
    R = body_to_ned(fnum(meta, "yaw"), fnum(meta, "pitch"), fnum(meta, "roll")) @ R_BODY_FROM_CAM
    agl = fnum(meta, "alt")
    if not math.isfinite(agl) or agl <= 1:
        raise ValueError(f"unusable altitude {agl}")
    img, mask, info = north_up(norm, valid, K, R, agl)

    # DINOv3 input: whole north-up image stretched to a square (as the team's preprocessor saves it)
    u8 = np.rint(img * 255).astype(np.uint8)
    ho, wo = u8.shape
    interp = cv2.INTER_AREA if min(ho, wo) >= PREVIEW_PX else cv2.INTER_LINEAR
    preview = cv2.resize(u8, (PREVIEW_PX, PREVIEW_PX), interpolation=interp)
    preview_valid = cv2.resize(mask.astype(np.uint8), (PREVIEW_PX, PREVIEW_PX), interpolation=cv2.INTER_NEAREST) > 0
    g = info["gsd"]
    preview_gsd = math.sqrt((wo * g / PREVIEW_PX) * (ho * g / PREVIEW_PX))
    e_min, e_max, n_min, n_max = info["extent_m"]
    return {"image": img, "valid": mask, "info": info, "preview": preview, "preview_valid": preview_valid,
            "preview_gsd": preview_gsd,
            # footprint centre relative to the nadir: retrieval finds the footprint, not the UAV
            "centre_offset_m": ((e_min + e_max) / 2, (n_min + n_max) / 2),
            "agl": agl,
            # undistorted raw frame, its valid mask and K: the T-tier schedules (sd/ttiers.py) build their other
            # restorations (flat-field + CLAHE / DDE) from them; unused otherwise
            "und": und, "und_valid": valid, "K": K}
