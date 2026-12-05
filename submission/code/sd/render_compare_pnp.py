# Vendored from fine_ret_cascade_integration/render_compare_pnp.py (0f1532d, sha256 5a31ef11...).
# Only change: "from pnp_pose import" -> "from .pnp_pose import" (package import; tests/test_ttiers.py checks the rest).
#!/usr/bin/env python3
"""Vectorized Fixed-Point Satellite-on-DEM Perspective Projection + Spatially Stratified Free-Z MAP-PnP (T8/T9/T10).

Zero 3D mesh overhead (~10-35 ms CPU), exact WGS84 ellipsoidal tangent-plane projection (< 1 mm match
to cre/vendor/geo.py), datum-free (`takeoff_dem_m=None` default), and 100% altitude-agnostic.
"""
from __future__ import annotations

import math
from typing import Any, Optional, Tuple

import cv2
import numpy as np
from scipy.optimize import least_squares

from .pnp_pose import (
    DemSampler,
    PnPResult,
    R_BODY_FROM_CAM,
    body_to_ned,
    ned_to_ypr_deg,
)

_WGS84_A = 6378137.0
_WGS84_F = 1.0 / 298.257223563
_WGS84_E2 = _WGS84_F * (2.0 - _WGS84_F)


def wgs84_radii(lat_deg: float) -> Tuple[float, float]:
    """Exact WGS84 (meridional M, prime-vertical N) radii of curvature at lat_deg."""
    sl = math.sin(math.radians(lat_deg))
    w = 1.0 - _WGS84_E2 * sl * sl
    return _WGS84_A * (1.0 - _WGS84_E2) / (w ** 1.5), _WGS84_A / math.sqrt(w)


def wgs84_local_to_latlon(east_m: float, north_m: float, lat0: float, lon0: float) -> Tuple[float, float]:
    """Local tangent-plane (east_m, north_m) -> WGS84 (lat, lon) matching cre/vendor/geo.py to < 1 mm."""
    M, N = wgs84_radii(lat0)
    lat = lat0 + math.degrees(north_m / M)
    lon = lon0 + math.degrees(east_m / (N * math.cos(math.radians(lat0))))
    return lat, lon


def wgs84_latlon_to_local(lat: float, lon: float, lat0: float, lon0: float) -> Tuple[float, float]:
    """WGS84 (lat, lon) -> local tangent-plane (east_m, north_m) matching cre/vendor/geo.py to < 1 mm."""
    M, N = wgs84_radii(lat0)
    north_m = math.radians(lat - lat0) * M
    east_m = math.radians(lon - lon0) * N * math.cos(math.radians(lat0))
    return east_m, north_m


def scale_intrinsics(K: np.ndarray, up: float, sy: Optional[float] = None) -> np.ndarray:
    """Exact OpenCV cv2.resize pixel-center intrinsics scaling (supports anisotropic exact sx, sy)."""
    sx = float(up)
    sy_use = sx if sy is None else float(sy)
    K_u = np.array(K, dtype=np.float64).copy()
    K_u[0, 0] *= sx
    K_u[1, 1] *= sy_use
    K_u[0, 2] = (K_u[0, 2] + 0.5) * sx - 0.5
    K_u[1, 2] = (K_u[1, 2] + 0.5) * sy_use - 0.5
    return K_u


def render_dem_perspective(
    sat_img: np.ndarray,
    sat_valid: np.ndarray,
    g_m: float,
    lat_c: float,
    lon_c: float,
    K: np.ndarray,
    w_sensor: int,
    h_sensor: int,
    R_cam2ned: np.ndarray,
    C_ned: np.ndarray,
    dem: DemSampler,
    z_ref_asl: float,
    up: float = 1.5,
    n_iters: int = 5,
    max_render_px: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project satellite orthophoto + 3D DEM into camera perspective view via vectorized ray-DEM intersection.

    Returns:
      I_render : float32 (H_r, W_r) in [0, 1]
      M_render : bool    (H_r, W_r)
      P_ned    : float32 (H_r, W_r, 3) exact 3D NED ground coordinates (N, E, D) per rendered pixel
    """
    eff_up = float(up)
    if max_render_px is not None and max_render_px > 0:
        long_s = float(max(w_sensor, h_sensor))
        if long_s * eff_up > float(max_render_px):
            eff_up = float(max_render_px) / max(1.0, long_s)
    W_r = max(16, int(round(w_sensor * eff_up)))
    H_r = max(16, int(round(h_sensor * eff_up)))
    sx = float(W_r) / float(max(1, w_sensor))
    sy = float(H_r) / float(max(1, h_sensor))
    K_u = scale_intrinsics(K, sx, sy)
    fx, fy, cx, cy = float(K_u[0, 0]), float(K_u[1, 1]), float(K_u[0, 2]), float(K_u[1, 2])
    N_c, E_c, D_c = float(C_ned[0]), float(C_ned[1]), float(C_ned[2])

    M_rad, N_rad = wgs84_radii(lat_c)
    deg_per_m_lat = 180.0 / (math.pi * M_rad)
    deg_per_m_lon = 180.0 / (math.pi * N_rad * math.cos(math.radians(lat_c)))

    stride = 8
    W_c = max(32, W_r // stride)
    H_c = max(32, H_r // stride)
    uc = (np.arange(W_c, dtype=np.float64) + 0.5) * (float(W_r) / float(W_c)) - 0.5
    vc = (np.arange(H_c, dtype=np.float64) + 0.5) * (float(H_r) / float(H_c)) - 0.5
    ug_c, vg_c = np.meshgrid(uc, vc)
    rxc = (ug_c - cx) / fx
    ryc = (vg_c - cy) / fy
    dNc = rxc * R_cam2ned[0, 0] + ryc * R_cam2ned[0, 1] + R_cam2ned[0, 2]
    dEc = rxc * R_cam2ned[1, 0] + ryc * R_cam2ned[1, 1] + R_cam2ned[1, 2]
    dDc = rxc * R_cam2ned[2, 0] + ryc * R_cam2ned[2, 1] + R_cam2ned[2, 2]
    dDc_safe = np.where(dDc > 0.05, dDc, 1.0)

    D_gc = np.zeros((H_c, W_c), dtype=np.float64)
    for _ in range(n_iters):
        lam_c = np.maximum(1.0, (D_gc - D_c) / dDc_safe)
        N_gc = N_c + lam_c * dNc
        E_gc = E_c + lam_c * dEc
        lats_c = lat_c + N_gc * deg_per_m_lat
        lons_c = lon_c + E_gc * deg_per_m_lon
        z_gc = dem.sample(lats_c.ravel(), lons_c.ravel()).reshape(H_c, W_c)
        D_gc = -(z_gc - float(z_ref_asl))

    D_g = cv2.resize(D_gc.astype(np.float32), (W_r, H_r), interpolation=cv2.INTER_LINEAR)
    rx = ((np.arange(W_r, dtype=np.float32) - np.float32(cx)) / np.float32(fx))[None, :]
    ry = ((np.arange(H_r, dtype=np.float32) - np.float32(cy)) / np.float32(fy))[:, None]
    R32 = R_cam2ned.astype(np.float32)
    dN = rx * R32[0, 0] + ry * R32[0, 1] + R32[0, 2]
    dE = rx * R32[1, 0] + ry * R32[1, 1] + R32[1, 2]
    dD = rx * R32[2, 0] + ry * R32[2, 1] + R32[2, 2]

    front = dD > np.float32(0.05)
    dD_safe = np.where(front, dD, np.float32(1.0))
    lam = np.maximum(np.float32(1.0), (D_g - np.float32(D_c)) / dD_safe)
    N_g = np.float32(N_c) + lam * dN
    E_g = np.float32(E_c) + lam * dE

    hc, wc = sat_img.shape[:2]
    inv_g = np.float32(1.0 / float(g_m))
    map_x = E_g * inv_g + np.float32(wc * 0.5 - 0.5)
    map_y = np.float32(hc * 0.5 - 0.5) - N_g * inv_g

    I_render = cv2.remap(sat_img.astype(np.float32), map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    cov = cv2.remap(sat_valid.astype(np.float32), map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
    M_render = (cov >= 0.99) & front
    I_render[~M_render] = 0.0
    P_ned = np.stack([N_g, E_g, D_g], axis=-1)
    return I_render, M_render, P_ned


def bilinear_sample_3d(P_ned: np.ndarray, pts_xy: np.ndarray) -> np.ndarray:
    """Sub-pixel bilinear lookup of 3D world coordinates P_ned(H, W, 3) at (x, y) pixel coords."""
    H, W, _ = P_ned.shape
    x = np.clip(pts_xy[:, 0].astype(np.float64), 0.0, W - 1.000001)
    y = np.clip(pts_xy[:, 1].astype(np.float64), 0.0, H - 1.000001)
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    x1 = np.minimum(x0 + 1, W - 1)
    y1 = np.minimum(y0 + 1, H - 1)
    dx = (x - x0)[:, None]
    dy = (y - y0)[:, None]
    return (
        (1.0 - dy) * (1.0 - dx) * P_ned[y0, x0]
        + (1.0 - dy) * dx * P_ned[y0, x1]
        + dy * (1.0 - dx) * P_ned[y1, x0]
        + dy * dx * P_ned[y1, x1]
    )


def spatially_stratify_indices(
    uv: np.ndarray,
    scores: Optional[np.ndarray],
    w: int,
    h: int,
    grid_n: int = 12,
    max_per_cell: int = 12,
) -> np.ndarray:
    """Stratified spatial subsampling across image grid cells to balance geometric leverage."""
    n = len(uv)
    if n == 0 or max_per_cell <= 0 or grid_n <= 0:
        return np.arange(n, dtype=np.int64)
    order = np.argsort(-scores) if scores is not None else np.arange(n)
    gx = np.clip((uv[order, 0] / max(1.0, float(w)) * grid_n).astype(np.int32), 0, grid_n - 1)
    gy = np.clip((uv[order, 1] / max(1.0, float(h)) * grid_n).astype(np.int32), 0, grid_n - 1)
    cell_cnt = np.zeros(grid_n * grid_n, dtype=np.int32)
    keep = []
    for idx, c in zip(order, gy * grid_n + gx):
        if cell_cnt[c] < max_per_cell:
            cell_cnt[c] += 1
            keep.append(int(idx))
    return np.asarray(keep, dtype=np.int64)


def solve_dem_map_pnp(
    obj_ned: np.ndarray,
    uv_und: np.ndarray,
    K: np.ndarray,
    lat_c: float,
    lon_c: float,
    z_ref_asl: float,
    homog_lat: float,
    homog_lon: float,
    yaw_imu_deg: float,
    pitch_imu_deg: float,
    roll_imu_deg: float,
    alt_agl_meta_m: float,
    takeoff_dem_m: Optional[float] = None,
    boresight_pitch_deg: float = 0.0,
    boresight_roll_deg: float = 0.0,
    inv_sigma_tilt_px_per_rad: float = 600.0,
    yaw_prior_ratio: float = 0.1,
    ransac_reproj_px: float = 2.0,
    loss_f_scale: float = 1.0,
    max_reproj_med_px: float = 2.5,
    max_alt_rel_diff: float = 0.35,
    max_rot_diff_deg: float = 15.0,
    max_yaw_diff_deg: Optional[float] = None,
    max_shift_m: float = 200.0,
    max_shift_rel_alt: float = 0.0,
    min_inliers: int = 15,
    init_R_cam2ned: Optional[np.ndarray] = None,
    init_C_ned: Optional[np.ndarray] = None,
    two_step_det: bool = False,
    two_step_inl_px: float = 2.5,
    strat_scores: Optional[np.ndarray] = None,
    strat_w: int = 0,
    strat_h: int = 0,
    strat_grid: int = 0,
    strat_cap: int = 0,
    return_inliers_uv: bool = False,
) -> Any:
    """Datum-free, WGS84-exact 6-DoF Free-Z Huber MAP-PnP with optional 2-step spatial stratification."""
    obj = np.asarray(obj_ned, dtype=np.float64).reshape(-1, 3)
    uv = np.asarray(uv_und, dtype=np.float64).reshape(-1, 2)

    def _fallback(reason: str) -> Any:
        res_fb = PnPResult(
            ok=False, used_pnp=False, reason=reason,
            est_lat=homog_lat, est_lon=homog_lon,
            cam_n_m=float("nan"), cam_e_m=float("nan"),
            cam_agl_m=float(alt_agl_meta_m), z_cam_asl_m=float("nan"),
            yaw_pnp_deg=yaw_imu_deg, pitch_pnp_deg=pitch_imu_deg, roll_pnp_deg=roll_imu_deg,
            reproj_med_px=float("nan"), reproj_mean_px=float("nan"),
            n_pnp_inliers=0, shift_vs_homog_m=0.0, rot_diff_deg=0.0,
        )
        return (res_fb, np.zeros((0, 2), dtype=np.float64)) if return_inliers_uv else res_fb

    if len(obj) < max(6, min_inliers):
        return _fallback("too_few_points")

    e_h, n_h = wgs84_latlon_to_local(homog_lat, homog_lon, lat_c, lon_c)
    agl_loc = max(
        20.0,
        float(alt_agl_meta_m) + (float(takeoff_dem_m) - float(z_ref_asl) if takeoff_dem_m is not None else 0.0),
    )

    R_cam2ned_prior = body_to_ned(
        yaw_imu_deg, pitch_imu_deg + float(boresight_pitch_deg), roll_imu_deg + float(boresight_roll_deg)
    ) @ R_BODY_FROM_CAM

    if init_R_cam2ned is not None and init_C_ned is not None:
        R_cw_init = np.asarray(init_R_cam2ned, dtype=np.float64).T
        C_init = np.asarray(init_C_ned, dtype=np.float64).reshape(3)
    else:
        R_cw_init = R_cam2ned_prior.T
        C_init = np.array([n_h, e_h, -agl_loc], dtype=np.float64)

    rvec_init, _ = cv2.Rodrigues(R_cw_init)
    tvec_init = (-R_cw_init @ C_init).reshape(3, 1)

    cv2.setRNGSeed(0)
    r_px_use = max(4.0, float(ransac_reproj_px)) if two_step_det else float(ransac_reproj_px)
    try:
        ok_r, rvec_r, tvec_r, inl_idx = cv2.solvePnPRansac(
            obj, uv, K, None,
            rvec=rvec_init.copy(), tvec=tvec_init.copy(), useExtrinsicGuess=True,
            iterationsCount=500, reprojectionError=r_px_use,
            confidence=0.999, flags=cv2.SOLVEPNP_ITERATIVE,
        )
    except cv2.error:
        ok_r, inl_idx = False, None

    if not ok_r or inl_idx is None or len(inl_idx) < min_inliers:
        return _fallback("pnp_ransac_failed")

    inl = inl_idx.ravel()
    obj_in, uv_in = obj[inl], uv[inl]
    n_inl = int(len(obj_in))
    R_cw0, _ = cv2.Rodrigues(rvec_r)
    C0 = (-R_cw0.T @ tvec_r).reshape(3)
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    inv_st = float(inv_sigma_tilt_px_per_rad)
    inv_sy = inv_st * float(yaw_prior_ratio)

    def _residuals(x: np.ndarray) -> np.ndarray:
        dR, _ = cv2.Rodrigues(x[:3])
        R_cw = dR @ R_cw0
        C = x[3:6]
        Xc = (obj_in - C[None, :]) @ R_cw.T
        z = np.where(Xc[:, 2] > 1.0, Xc[:, 2], 1.0)
        res = np.empty(2 * n_inl + 3, dtype=np.float64)
        res[0:2 * n_inl:2] = fx * (Xc[:, 0] / z) + cx - uv_in[:, 0]
        res[1:2 * n_inl:2] = fy * (Xc[:, 1] / z) + cy - uv_in[:, 1]
        if inv_st > 0.0:
            w_ned, _ = cv2.Rodrigues(R_cw.T @ R_cam2ned_prior.T)
            w_ned = w_ned.reshape(3)
            res[2 * n_inl] = w_ned[0] * inv_st
            res[2 * n_inl + 1] = w_ned[1] * inv_st
            res[2 * n_inl + 2] = w_ned[2] * inv_sy
        else:
            res[2 * n_inl:] = 0.0
        return res

    try:
        sol = least_squares(
            _residuals, np.array([0.0, 0.0, 0.0, C0[0], C0[1], C0[2]], dtype=np.float64),
            loss="huber", f_scale=float(loss_f_scale), max_nfev=80,
        )
    except (ValueError, RuntimeError, np.linalg.LinAlgError):
        return _fallback("lsq1_failed")
    dR, _ = cv2.Rodrigues(sol.x[:3])
    R_cw_opt = dR @ R_cw0
    C_opt = sol.x[3:6]

    if two_step_det:
        Xc_all = (obj - C_opt[None, :]) @ R_cw_opt.T
        z_all = np.where(Xc_all[:, 2] > 1.0, Xc_all[:, 2], 1.0)
        e_all = np.hypot(fx * (Xc_all[:, 0] / z_all) + cx - uv[:, 0], fy * (Xc_all[:, 1] / z_all) + cy - uv[:, 1])
        clean = (Xc_all[:, 2] > 1.0) & (e_all <= float(two_step_inl_px))
        if int(clean.sum()) >= min_inliers:
            obj_in, uv_in = obj[clean], uv[clean]
            if strat_grid > 0 and strat_cap > 0 and strat_w > 0 and strat_h > 0:
                sc_c = strat_scores[clean] if strat_scores is not None else None
                kp = spatially_stratify_indices(uv_in, sc_c, strat_w, strat_h, grid_n=strat_grid, max_per_cell=strat_cap)
                obj_in, uv_in = obj_in[kp], uv_in[kp]
            n_inl = int(len(obj_in))
            R_cw0, C0 = R_cw_opt, C_opt
            try:
                sol2 = least_squares(
                    _residuals, np.array([0.0, 0.0, 0.0, C0[0], C0[1], C0[2]], dtype=np.float64),
                    loss="huber", f_scale=float(loss_f_scale), max_nfev=80,
                )
            except (ValueError, RuntimeError, np.linalg.LinAlgError):
                return _fallback("lsq2_failed")
            dR2, _ = cv2.Rodrigues(sol2.x[:3])
            R_cw_opt = dR2 @ R_cw0
            C_opt = sol2.x[3:6]

    Xc = (obj_in - C_opt[None, :]) @ R_cw_opt.T
    z = np.where(Xc[:, 2] > 1.0, Xc[:, 2], 1.0)
    errs_px = np.hypot(fx * (Xc[:, 0] / z) + cx - uv_in[:, 0], fy * (Xc[:, 1] / z) + cy - uv_in[:, 1])
    med_px = float(np.median(errs_px))
    mean_px = float(np.mean(errs_px))

    cam_n, cam_e, cam_d = float(C_opt[0]), float(C_opt[1]), float(C_opt[2])
    cam_agl = -cam_d
    z_cam_asl = float(z_ref_asl) + cam_agl
    lat_pnp, lon_pnp = wgs84_local_to_latlon(cam_e, cam_n, lat_c, lon_c)

    R_cam2ned_opt = R_cw_opt.T
    R_body2ned_opt = R_cam2ned_opt @ R_BODY_FROM_CAM.T
    R_body2ned_prior = R_cam2ned_prior @ R_BODY_FROM_CAM.T
    yaw_p, pitch_p, roll_p = ned_to_ypr_deg(R_body2ned_opt)
    tr = float(np.clip((np.trace(R_cam2ned_opt @ R_cam2ned_prior.T) - 1.0) / 2.0, -1.0, 1.0))
    rot_diff = math.degrees(math.acos(tr))
    tilt_cos = float(np.clip(np.dot(R_body2ned_opt[:, 2], R_body2ned_prior[:, 2]), -1.0, 1.0))
    tilt_diff = math.degrees(math.acos(tilt_cos))
    yaw_diff = abs(((yaw_p - float(yaw_imu_deg) + 180.0) % 360.0) - 180.0)
    shift_m = math.hypot(cam_n - n_h, cam_e - e_h)
    alt_rel = abs(cam_agl - agl_loc) / max(agl_loc, 1.0)
    eff_max_shift = max(float(max_shift_m), float(max_shift_rel_alt) * agl_loc)

    reason, used = "ok", True
    if not (math.isfinite(lat_pnp) and math.isfinite(lon_pnp) and math.isfinite(cam_agl) and cam_agl > 10.0):
        used, reason = False, "nonfinite_or_below_ground"
    elif not (med_px <= max_reproj_med_px):
        used, reason = False, f"reproj_med={med_px:.2f}>{max_reproj_med_px}"
    elif not (alt_rel <= max_alt_rel_diff):
        used, reason = False, f"alt_rel={alt_rel:.2f}>{max_alt_rel_diff}"
    elif max_yaw_diff_deg is not None and not (tilt_diff <= max_rot_diff_deg and yaw_diff <= max_yaw_diff_deg):
        used, reason = False, f"tilt={tilt_diff:.1f}>{max_rot_diff_deg}|yaw={yaw_diff:.1f}>{max_yaw_diff_deg}"
    elif max_yaw_diff_deg is None and not (rot_diff <= max_rot_diff_deg):
        used, reason = False, f"rot_diff={rot_diff:.1f}>{max_rot_diff_deg}"
    elif not (shift_m <= eff_max_shift):
        used, reason = False, f"shift_m={shift_m:.1f}>{eff_max_shift:.1f}"

    res_out = PnPResult(
        ok=True, used_pnp=used, reason=reason,
        est_lat=lat_pnp if used else homog_lat,
        est_lon=lon_pnp if used else homog_lon,
        cam_n_m=cam_n, cam_e_m=cam_e, cam_agl_m=cam_agl, z_cam_asl_m=z_cam_asl,
        yaw_pnp_deg=yaw_p, pitch_pnp_deg=pitch_p, roll_pnp_deg=roll_p,
        reproj_med_px=med_px, reproj_mean_px=mean_px, n_pnp_inliers=n_inl,
        shift_vs_homog_m=shift_m, rot_diff_deg=rot_diff,
        tilt_diff_deg=tilt_diff, yaw_diff_deg=yaw_diff,
    )
    if return_inliers_uv:
        uv_ret = uv_in if used else np.zeros((0, 2), dtype=np.float64)
        return res_out, uv_ret
    return res_out
