#!/usr/bin/env python3
"""Calibrated 6-DoF PnP + DEM pose solver for fine_ret_cascade_integration.

Recovers camera 3D position (N, E, D) and orientation (R_cam2ned) directly in local NED
from verified 2D north-up match correspondences and an open-source GeoTIFF DEM
(e.g. Copernicus GLO-30), analytically inverting the IMU north-up warp back to exact
undistorted thermal sensor pixels so IMU pitch/roll/yaw/alt errors cancel out completely.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Tuple

import cv2
import numpy as np
from scipy.optimize import least_squares

R_BODY_FROM_CAM = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def body_to_ned(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    """Identical to cre.vendor.query.body_to_ned: R = Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
    y, p, r = np.deg2rad([yaw_deg, pitch_deg, roll_deg])
    cy, sy, cp, sp, cr, sr = math.cos(y), math.sin(y), math.cos(p), math.sin(p), math.cos(r), math.sin(r)
    Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    Ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    return Rz @ Ry @ Rx


def ned_to_ypr_deg(R_body2ned: np.ndarray) -> Tuple[float, float, float]:
    """Invert Rz(yaw) @ Ry(pitch) @ Rx(roll) -> (yaw_deg, pitch_deg, roll_deg)."""
    sp = float(np.clip(-R_body2ned[2, 0], -1.0, 1.0))
    pitch = math.asin(sp)
    roll = math.atan2(R_body2ned[2, 1], R_body2ned[2, 2])
    yaw = math.atan2(R_body2ned[1, 0], R_body2ned[0, 0])
    return math.degrees(yaw) % 360.0, math.degrees(pitch), math.degrees(roll)


def _ang_diff_deg(a: float, b: float) -> float:
    return ((a - b + 180.0) % 360.0) - 180.0


def _local_to_latlon(east_m: float, north_m: float, lat0: float, lon0: float) -> Tuple[float, float]:
    """Matches cre.vendor.geo.local_to_latlon (equirectangular / WGS84 tangent plane)."""
    R_EARTH = 6378137.0
    lat = lat0 + math.degrees(north_m / R_EARTH)
    lon = lon0 + math.degrees(east_m / (R_EARTH * math.cos(math.radians(lat0))))
    return lat, lon


def _latlon_to_local(lat: float, lon: float, lat0: float, lon0: float) -> Tuple[float, float]:
    R_EARTH = 6378137.0
    north_m = math.radians(lat - lat0) * R_EARTH
    east_m = math.radians(lon - lon0) * R_EARTH * math.cos(math.radians(lat0))
    return east_m, north_m


class DemSampler:
    """Fast in-memory bilinear GeoTIFF DEM sampler (EPSG:4326, e.g. Copernicus GLO-30)."""

    def __init__(self, tif_path: str | Path, bbox: Optional[Tuple[float, float, float, float]] = None):
        import rasterio
        from rasterio.windows import from_bounds

        self.path = Path(tif_path)
        with rasterio.open(self.path) as ds:
            if bbox is not None:
                lon_min, lat_min, lon_max, lat_max = bbox
                win = from_bounds(lon_min, lat_min, lon_max, lat_max, ds.transform)
                self.arr = ds.read(1, window=win).astype(np.float64)
                self.transform = ds.window_transform(win)
            else:
                self.arr = ds.read(1).astype(np.float64)
                self.transform = ds.transform
            self.nodata = ds.nodata
        self.inv_transform = ~self.transform
        self.h, self.w = self.arr.shape
        if self.nodata is not None and np.isfinite(self.nodata):
            bad = self.arr == float(self.nodata)
            if bad.any():
                self.arr[bad] = float(np.nanmedian(self.arr[~bad]))

    def sample(self, lats: np.ndarray | float, lons: np.ndarray | float) -> np.ndarray:
        """Bilinearly interpolate elevation (meters ASL) at (lats, lons)."""
        lat_a = np.asarray(lats, dtype=np.float64)
        lon_a = np.asarray(lons, dtype=np.float64)
        scalar = lat_a.ndim == 0 and lon_a.ndim == 0
        lat_f = np.atleast_1d(lat_a)
        lon_f = np.atleast_1d(lon_a)

        # rasterio affine maps pixel corners: pixel center is (col + 0.5, row + 0.5)
        # so continuous 0-indexed array coordinates are (col - 0.5, row - 0.5).
        a, b, c, d, e, f = self.inv_transform[:6]
        col = a * lon_f + b * lat_f + c - 0.5
        row = d * lon_f + e * lat_f + f - 0.5

        col = np.clip(col, 0.0, self.w - 1.000001)
        row = np.clip(row, 0.0, self.h - 1.000001)
        c0 = np.floor(col).astype(np.int64)
        r0 = np.floor(row).astype(np.int64)
        c1 = np.minimum(c0 + 1, self.w - 1)
        r1 = np.minimum(r0 + 1, self.h - 1)
        dc = col - c0
        dr = row - r0

        z = (
            (1.0 - dr) * (1.0 - dc) * self.arr[r0, c0]
            + (1.0 - dr) * dc * self.arr[r0, c1]
            + dr * (1.0 - dc) * self.arr[r1, c0]
            + dr * dc * self.arr[r1, c1]
        )
        return float(z[0]) if scalar else z


def northup_match_to_undistorted_uv(
    p0_match: np.ndarray,
    query_info: Mapping[str, Any],
    rw: int,
    rh: int,
    K: np.ndarray,
    R_cam2ned_nom: np.ndarray,
    agl_nom_m: float,
) -> np.ndarray:
    """Analytically invert query.north_up() + geometry.resize_query() -> exact undistorted sensor (u, v).

    Because query.north_up() sampled the undistorted thermal image using (R_cam2ned_nom, agl_nom_m),
    inverting with the EXACT same nominal pose recovers the true undistorted sensor pixel (u, v)
    with zero dependence on IMU pitch/roll/yaw/alt errors.
    """
    p0 = np.asarray(p0_match, dtype=np.float64).reshape(-1, 2)
    ho, wo = int(query_info["shape"][0]), int(query_info["shape"][1])
    gq = float(query_info["gsd"])
    e_min, _e_max, _n_min, n_max = [float(v) for v in query_info["extent_m"]]

    sx = float(rw) / float(wo)
    sy = float(rh) / float(ho)
    xq = (p0[:, 0] + 0.5) / sx - 0.5
    yq = (p0[:, 1] + 0.5) / sy - 0.5

    E_nom = e_min + (xq + 0.5) * gq
    N_nom = n_max - (yq + 0.5) * gq
    D_nom = np.full_like(E_nom, float(agl_nom_m))

    # Matches query.py line 78: d_cam = [N, E, D] @ R_cam2ned_nom
    d_cam = np.stack((N_nom, E_nom, D_nom), axis=-1) @ R_cam2ned_nom
    z = np.where(d_cam[:, 2] > 1e-6, d_cam[:, 2], 1e-6)
    u = K[0, 0] * (d_cam[:, 0] / z) + K[0, 2]
    v = K[1, 1] * (d_cam[:, 1] / z) + K[1, 2]
    return np.stack((u, v), axis=-1)


def crop_px_to_local_ned(
    p1_crop: np.ndarray,
    g_m: float,
    wc: int,
    hc: int,
    lat_c: float,
    lon_c: float,
    dem: Optional[DemSampler] = None,
    geo_mod: Any = None,
) -> Tuple[np.ndarray, float]:
    """Map matched satellite crop pixels p1 -> 3D local NED world points [N, E, D] centered at (lat_c, lon_c, z_ref)."""
    p1 = np.asarray(p1_crop, dtype=np.float64).reshape(-1, 2)
    east = (p1[:, 0] + 0.5 - wc / 2.0) * float(g_m)
    north = (hc / 2.0 - p1[:, 1] - 0.5) * float(g_m)

    if dem is None:
        z_ref = 0.0
        down = np.zeros_like(east)
    else:
        if geo_mod is not None:
            lats, lons = geo_mod.local_to_latlon(east, north, lat_c, lon_c)
        else:
            R_EARTH = 6378137.0
            lats = lat_c + np.degrees(north / R_EARTH)
            lons = lon_c + np.degrees(east / (R_EARTH * math.cos(math.radians(lat_c))))
        z_ref = float(dem.sample(lat_c, lon_c))
        z_pts = np.asarray(dem.sample(lats, lons), dtype=np.float64)
        down = -(z_pts - z_ref)  # NED: Down is positive

    return np.stack((north, east, down), axis=-1), z_ref


@dataclass
class PnPResult:
    ok: bool
    used_pnp: bool
    reason: str
    est_lat: float
    est_lon: float
    cam_n_m: float
    cam_e_m: float
    cam_agl_m: float
    z_cam_asl_m: float
    yaw_pnp_deg: float
    pitch_pnp_deg: float
    roll_pnp_deg: float
    reproj_med_px: float
    reproj_mean_px: float
    n_pnp_inliers: int
    shift_vs_homog_m: float
    rot_diff_deg: float


def _reproj_errors(obj_pts: np.ndarray, img_pts: np.ndarray, K: np.ndarray, rvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
    proj, _ = cv2.projectPoints(obj_pts, rvec, tvec, K, None)
    proj = proj.reshape(-1, 2)
    return np.linalg.norm(proj - img_pts, axis=-1)


def solve_pnp_pose(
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
    takeoff_dem_m: float = 191.0,
    mode: str = "map_pnp",
    ransac_reproj_px: float = 2.0,
    huber_px: float = 1.0,
    sigma_z_m: float = 30.0,
    sigma_tilt_deg: float = 8.0,
    sigma_yaw_deg: float = 15.0,
    max_reproj_med_px: float = 2.5,
    max_alt_rel_diff: float = 0.25,
    max_rot_diff_deg: float = 20.0,
    max_shift_m: float = 250.0,
    min_inliers: int = 15,
    geo_mod: Any = None,
) -> PnPResult:
    """Solve 6-DoF camera pose from 2D undistorted sensor pixels & 3D NED ground points.

    Modes:
      - 'pnp_lm'   : OpenCV solvePnPRansac + solvePnPRefineLM (unconstrained 6-DoF)
      - 'map_pnp'  : Robust Huber LM with optional soft baro-altitude & IMU attitude priors
      - 'fixed_z'  : 5-DoF MAP-PnP fixing camera altitude to baro+DEM (tests tilt correction without Z drift)
    """
    obj = np.asarray(obj_ned, dtype=np.float64).reshape(-1, 3)
    uv = np.asarray(uv_und, dtype=np.float64).reshape(-1, 2)

    def _fallback(reason: str) -> PnPResult:
        return PnPResult(
            ok=False, used_pnp=False, reason=reason,
            est_lat=homog_lat, est_lon=homog_lon,
            cam_n_m=float("nan"), cam_e_m=float("nan"),
            cam_agl_m=float(alt_agl_meta_m), z_cam_asl_m=float("nan"),
            yaw_pnp_deg=yaw_imu_deg, pitch_pnp_deg=pitch_imu_deg, roll_pnp_deg=roll_imu_deg,
            reproj_med_px=float("nan"), reproj_mean_px=float("nan"),
            n_pnp_inliers=0, shift_vs_homog_m=0.0, rot_diff_deg=0.0,
        )

    if len(obj) < max(6, min_inliers):
        return _fallback("too_few_points")

    # Initial guess from homography nadir + IMU orientation + baro/DEM altitude
    if geo_mod is not None:
        e_h, n_h = _latlon_to_local(homog_lat, homog_lon, lat_c, lon_c)
    else:
        e_h, n_h = _latlon_to_local(homog_lat, homog_lon, lat_c, lon_c)

    z_baro_asl = float(alt_agl_meta_m) + float(takeoff_dem_m)
    agl_baro_local = max(20.0, z_baro_asl - float(z_ref_asl)) if z_ref_asl > 0.0 else float(alt_agl_meta_m)
    C_init = np.array([n_h, e_h, -agl_baro_local], dtype=np.float64)
    R_cam2ned_imu = body_to_ned(yaw_imu_deg, pitch_imu_deg, roll_imu_deg) @ R_BODY_FROM_CAM
    R_cw_init = R_cam2ned_imu.T
    rvec_init, _ = cv2.Rodrigues(R_cw_init)
    tvec_init = (-R_cw_init @ C_init).reshape(3, 1)

    # Step 1: Robust outlier pruning in 3D via solvePnPRansac (initialized from extrinsic guess)
    try:
        ok_r, rvec_r, tvec_r, inl_idx = cv2.solvePnPRansac(
            obj, uv, K, None,
            rvec=rvec_init.copy(), tvec=tvec_init.copy(), useExtrinsicGuess=True,
            iterationsCount=500, reprojectionError=float(ransac_reproj_px),
            confidence=0.999, flags=cv2.SOLVEPNP_ITERATIVE,
        )
    except cv2.error:
        ok_r, inl_idx = False, None

    if not ok_r or inl_idx is None or len(inl_idx) < min_inliers:
        # Fallback: prune by reprojection error from initial guess and run ITERATIVE
        e0 = _reproj_errors(obj, uv, K, rvec_init, tvec_init)
        keep = e0 < max(5.0, float(np.median(e0)) * 2.5)
        if int(keep.sum()) < min_inliers:
            return _fallback("pnp_ransac_failed")
        inl_mask = keep
        rvec_cur, tvec_cur = rvec_init.copy(), tvec_init.copy()
    else:
        inl_mask = np.zeros(len(obj), dtype=bool)
        inl_mask[inl_idx.ravel()] = True
        rvec_cur, tvec_cur = rvec_r.astype(np.float64), tvec_r.astype(np.float64)

    obj_in = obj[inl_mask]
    uv_in = uv[inl_mask]
    n_inl = int(len(obj_in))

    # Step 2: Refine according to mode
    if mode == "pnp_lm":
        try:
            rvec_opt, tvec_opt = cv2.solvePnPRefineLM(
                obj_in, uv_in, K, None, rvec_cur.copy(), tvec_cur.copy()
            )
        except cv2.error:
            rvec_opt, tvec_opt = rvec_cur, tvec_cur
    elif mode in ("map_pnp", "fixed_z"):
        # Parameterize as delta rotation (3-vector in camera frame) + camera center C_ned (3-vector)
        R_cw0, _ = cv2.Rodrigues(rvec_cur)
        C0 = (-R_cw0.T @ tvec_cur).reshape(3)
        fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
        inv_sig_z = 0.0 if (sigma_z_m is None or sigma_z_m <= 0 or not math.isfinite(sigma_z_m)) else 1.0 / float(sigma_z_m)
        inv_sig_tilt = 0.0 if (sigma_tilt_deg is None or sigma_tilt_deg <= 0 or not math.isfinite(sigma_tilt_deg)) else 1.0 / math.radians(float(sigma_tilt_deg))
        inv_sig_yaw = 0.0 if (sigma_yaw_deg is None or sigma_yaw_deg <= 0 or not math.isfinite(sigma_yaw_deg)) else 1.0 / math.radians(float(sigma_yaw_deg))
        # Relative weight for priors in pixel-equivalent units (scaled by sqrt(n_inl / 50) gently or kept physical at 1 px)
        fix_z = (mode == "fixed_z")

        def _unpack(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            dR, _ = cv2.Rodrigues(x[:3])
            R_cw = dR @ R_cw0
            if fix_z:
                C = np.array([x[3], x[4], -agl_baro_local], dtype=np.float64)
            else:
                C = x[3:6]
            return R_cw, C

        def _residuals(x: np.ndarray) -> np.ndarray:
            R_cw, C = _unpack(x)
            Xc = (obj_in - C[None, :]) @ R_cw.T
            z = np.where(Xc[:, 2] > 1.0, Xc[:, 2], 1.0)
            u_p = fx * (Xc[:, 0] / z) + cx
            v_p = fy * (Xc[:, 1] / z) + cy
            res = np.empty(2 * n_inl + 4, dtype=np.float64)
            res[0:2 * n_inl:2] = (u_p - uv_in[:, 0]) / max(huber_px, 1e-3)
            res[1:2 * n_inl:2] = (v_p - uv_in[:, 1]) / max(huber_px, 1e-3)
            # Soft baro/DEM altitude prior
            res[2 * n_inl] = (C[2] - (-agl_baro_local)) * inv_sig_z if (not fix_z and inv_sig_z > 0) else 0.0
            # Soft IMU rotation prior (axis-angle between R_cam2ned and R_cam2ned_imu in NED axes)
            if inv_sig_tilt > 0 or inv_sig_yaw > 0:
                R_rel = R_cw.T @ R_cam2ned_imu.T  # rotation error in NED frame
                w_ned, _ = cv2.Rodrigues(R_rel)
                w_ned = w_ned.reshape(3)
                res[2 * n_inl + 1] = w_ned[0] * inv_sig_tilt
                res[2 * n_inl + 2] = w_ned[1] * inv_sig_tilt
                res[2 * n_inl + 3] = w_ned[2] * inv_sig_yaw
            else:
                res[2 * n_inl + 1:2 * n_inl + 4] = 0.0
            return res

        x0 = np.array([0.0, 0.0, 0.0, C0[0], C0[1]], dtype=np.float64) if fix_z else np.array([0.0, 0.0, 0.0, C0[0], C0[1], C0[2]], dtype=np.float64)
        sol = least_squares(_residuals, x0, loss="huber", f_scale=1.5, max_nfev=80)
        R_cw_opt, C_opt = _unpack(sol.x)
        rvec_opt, _ = cv2.Rodrigues(R_cw_opt)
        tvec_opt = (-R_cw_opt @ C_opt).reshape(3, 1)
    else:
        raise ValueError(f"Unknown PnP mode: {mode}")

    R_cw_opt, _ = cv2.Rodrigues(rvec_opt)
    C_ned = (-R_cw_opt.T @ tvec_opt).reshape(3)
    cam_n, cam_e, cam_d = float(C_ned[0]), float(C_ned[1]), float(C_ned[2])
    cam_agl = -cam_d
    z_cam_asl = float(z_ref_asl) + cam_agl

    if geo_mod is not None:
        lat_pnp, lon_pnp = geo_mod.local_to_latlon(cam_e, cam_n, lat_c, lon_c)
        lat_pnp, lon_pnp = float(lat_pnp), float(lon_pnp)
    else:
        lat_pnp, lon_pnp = _local_to_latlon(cam_e, cam_n, lat_c, lon_c)

    errs_px = _reproj_errors(obj_in, uv_in, K, rvec_opt, tvec_opt)
    med_px = float(np.median(errs_px))
    mean_px = float(np.mean(errs_px))

    R_cam2ned_opt = R_cw_opt.T
    R_body2ned_opt = R_cam2ned_opt @ R_BODY_FROM_CAM.T
    yaw_p, pitch_p, roll_p = ned_to_ypr_deg(R_body2ned_opt)
    R_rel = R_cam2ned_opt @ R_cam2ned_imu.T
    tr = float(np.clip((np.trace(R_rel) - 1.0) / 2.0, -1.0, 1.0))
    rot_diff = math.degrees(math.acos(tr))

    shift_m = math.hypot(cam_n - n_h, cam_e - e_h)
    alt_rel = abs(cam_agl - agl_baro_local) / max(agl_baro_local, 1.0)

    # Sanity gates
    reason = "ok"
    used = True
    if not (math.isfinite(lat_pnp) and math.isfinite(lon_pnp) and cam_agl > 10.0):
        used, reason = False, "nonfinite_or_below_ground"
    elif med_px > max_reproj_med_px:
        used, reason = False, f"reproj_med={med_px:.2f}>{max_reproj_med_px}"
    elif alt_rel > max_alt_rel_diff:
        used, reason = False, f"alt_rel={alt_rel:.2f}>{max_alt_rel_diff}"
    elif rot_diff > max_rot_diff_deg:
        used, reason = False, f"rot_diff={rot_diff:.1f}>{max_rot_diff_deg}"
    elif shift_m > max_shift_m:
        used, reason = False, f"shift_m={shift_m:.1f}>{max_shift_m}"

    return PnPResult(
        ok=True,
        used_pnp=used,
        reason=reason,
        est_lat=lat_pnp if used else homog_lat,
        est_lon=lon_pnp if used else homog_lon,
        cam_n_m=cam_n,
        cam_e_m=cam_e,
        cam_agl_m=cam_agl,
        z_cam_asl_m=z_cam_asl,
        yaw_pnp_deg=yaw_p,
        pitch_pnp_deg=pitch_p,
        roll_pnp_deg=roll_p,
        reproj_med_px=med_px,
        reproj_mean_px=mean_px,
        n_pnp_inliers=n_inl,
        shift_vs_homog_m=shift_m,
        rot_diff_deg=rot_diff,
    )


def solve_boresight_map_pnp(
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
    takeoff_dem_m: float = 191.0,
    boresight_pitch_deg: float = 0.0,
    boresight_roll_deg: float = 0.0,
    inv_sigma_tilt_px_per_rad: float = 1500.0,
    yaw_prior_ratio: float = 0.1,
    ransac_reproj_px: float = 2.0,
    huber_f_scale: float = 1.5,
    max_reproj_med_px: float = 2.5,
    max_alt_rel_diff: float = 0.25,
    max_rot_diff_deg: float = 15.0,
    max_shift_m: float = 200.0,
    min_inliers: int = 15,
    geo_mod: Any = None,
) -> PnPResult:
    """T7 Free-Z 6-DoF MAP-PnP with self-supervised hardware boresight + Copernicus DEM.

    Leaves camera Z (altitude) completely free (avoiding barometric altitude bias) while
    regularizing camera tilt gently around the boresight-corrected IMU attitude
    `body_to_ned(yaw, pitch + boresight_pitch_deg, roll + boresight_roll_deg)`, eliminating
    high-altitude / low-tilt perspective degeneracy while preserving full 6-DoF accuracy on
    low-altitude and oblique frames.
    """
    obj = np.asarray(obj_ned, dtype=np.float64).reshape(-1, 3)
    uv = np.asarray(uv_und, dtype=np.float64).reshape(-1, 2)

    def _fallback(reason: str) -> PnPResult:
        return PnPResult(
            ok=False, used_pnp=False, reason=reason,
            est_lat=homog_lat, est_lon=homog_lon,
            cam_n_m=float("nan"), cam_e_m=float("nan"),
            cam_agl_m=float(alt_agl_meta_m), z_cam_asl_m=float("nan"),
            yaw_pnp_deg=yaw_imu_deg, pitch_pnp_deg=pitch_imu_deg, roll_pnp_deg=roll_imu_deg,
            reproj_med_px=float("nan"), reproj_mean_px=float("nan"),
            n_pnp_inliers=0, shift_vs_homog_m=0.0, rot_diff_deg=0.0,
        )

    if len(obj) < max(6, min_inliers):
        return _fallback("too_few_points")

    e_h, n_h = _latlon_to_local(homog_lat, homog_lon, lat_c, lon_c)
    z_baro_asl = float(alt_agl_meta_m) + float(takeoff_dem_m)
    agl_loc = max(20.0, z_baro_asl - float(z_ref_asl)) if z_ref_asl > 0.0 else float(alt_agl_meta_m)
    C_init = np.array([n_h, e_h, -agl_loc], dtype=np.float64)

    R_cam2ned_prior = body_to_ned(
        yaw_imu_deg, pitch_imu_deg + float(boresight_pitch_deg), roll_imu_deg + float(boresight_roll_deg)
    ) @ R_BODY_FROM_CAM
    R_cw_init = R_cam2ned_prior.T
    rvec_init, _ = cv2.Rodrigues(R_cw_init)
    tvec_init = (-R_cw_init @ C_init).reshape(3, 1)

    try:
        ok_r, rvec_r, tvec_r, inl_idx = cv2.solvePnPRansac(
            obj, uv, K, None,
            rvec=rvec_init.copy(), tvec=tvec_init.copy(), useExtrinsicGuess=True,
            iterationsCount=500, reprojectionError=float(ransac_reproj_px),
            confidence=0.999, flags=cv2.SOLVEPNP_ITERATIVE,
        )
    except cv2.error:
        ok_r, inl_idx = False, None

    if not ok_r or inl_idx is None or len(inl_idx) < min_inliers:
        return _fallback("pnp_ransac_failed")

    inl = inl_idx.ravel()
    obj_in = obj[inl]
    uv_in = uv[inl]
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

    x0 = np.array([0.0, 0.0, 0.0, C0[0], C0[1], C0[2]], dtype=np.float64)
    sol = least_squares(_residuals, x0, loss="huber", f_scale=float(huber_f_scale), max_nfev=80)
    dR, _ = cv2.Rodrigues(sol.x[:3])
    R_cw_opt = dR @ R_cw0
    C_opt = sol.x[3:6]

    Xc = (obj_in - C_opt[None, :]) @ R_cw_opt.T
    z = np.where(Xc[:, 2] > 1.0, Xc[:, 2], 1.0)
    errs_px = np.hypot(fx * (Xc[:, 0] / z) + cx - uv_in[:, 0], fy * (Xc[:, 1] / z) + cy - uv_in[:, 1])
    med_px = float(np.median(errs_px))
    mean_px = float(np.mean(errs_px))

    cam_n, cam_e, cam_d = float(C_opt[0]), float(C_opt[1]), float(C_opt[2])
    cam_agl = -cam_d
    z_cam_asl = float(z_ref_asl) + cam_agl

    if geo_mod is not None:
        lat_pnp, lon_pnp = geo_mod.local_to_latlon(cam_e, cam_n, lat_c, lon_c)
        lat_pnp, lon_pnp = float(lat_pnp), float(lon_pnp)
    else:
        lat_pnp, lon_pnp = _local_to_latlon(cam_e, cam_n, lat_c, lon_c)

    R_cam2ned_opt = R_cw_opt.T
    R_body2ned_opt = R_cam2ned_opt @ R_BODY_FROM_CAM.T
    yaw_p, pitch_p, roll_p = ned_to_ypr_deg(R_body2ned_opt)
    tr = float(np.clip((np.trace(R_cam2ned_opt @ R_cam2ned_prior.T) - 1.0) / 2.0, -1.0, 1.0))
    rot_diff = math.degrees(math.acos(tr))
    shift_m = math.hypot(cam_n - n_h, cam_e - e_h)
    alt_rel = abs(cam_agl - agl_loc) / max(agl_loc, 1.0)

    reason = "ok"
    used = True
    if not (math.isfinite(lat_pnp) and math.isfinite(lon_pnp) and cam_agl > 10.0):
        used, reason = False, "nonfinite_or_below_ground"
    elif med_px > max_reproj_med_px:
        used, reason = False, f"reproj_med={med_px:.2f}>{max_reproj_med_px}"
    elif alt_rel > max_alt_rel_diff:
        used, reason = False, f"alt_rel={alt_rel:.2f}>{max_alt_rel_diff}"
    elif rot_diff > max_rot_diff_deg:
        used, reason = False, f"rot_diff={rot_diff:.1f}>{max_rot_diff_deg}"
    elif shift_m > max_shift_m:
        used, reason = False, f"shift_m={shift_m:.1f}>{max_shift_m}"

    return PnPResult(
        ok=True, used_pnp=used, reason=reason,
        est_lat=lat_pnp if used else homog_lat,
        est_lon=lon_pnp if used else homog_lon,
        cam_n_m=cam_n, cam_e_m=cam_e, cam_agl_m=cam_agl, z_cam_asl_m=z_cam_asl,
        yaw_pnp_deg=yaw_p, pitch_pnp_deg=pitch_p, roll_pnp_deg=roll_p,
        reproj_med_px=med_px, reproj_mean_px=mean_px, n_pnp_inliers=n_inl,
        shift_vs_homog_m=shift_m, rot_diff_deg=rot_diff,
    )
