"""Calibrated 6-DoF PnP + DEM pose solver.

Recovers camera 3D position (N, E, D) and orientation (R_cam2ned) directly in local NED
from verified 2D north-up match correspondences and a GeoTIFF DEM (e.g. Copernicus GLO-30),
analytically inverting the IMU north-up warp back to undistorted thermal sensor pixels.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Tuple

import numpy as np

R_BODY_FROM_CAM = np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def body_to_ned(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    """Body-to-NED rotation matrix: R = Rz(yaw) @ Ry(pitch) @ Rx(roll)."""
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


class DemSampler:
    """Fast in-memory bilinear GeoTIFF DEM sampler supporting EPSG:4326 and projected CRSs (e.g. UTM)."""

    def __init__(self, tif_path: str | Path, bbox: Optional[Tuple[float, float, float, float]] = None):
        import rasterio
        from rasterio.warp import transform_bounds
        from rasterio.windows import from_bounds

        self.path = Path(tif_path)
        with rasterio.open(self.path) as ds:
            self.crs = ds.crs
            self._is_wgs84 = (
                self.crs is None
                or (self.crs.is_geographic and self.crs.to_epsg() == 4326)
            )
            if bbox is not None:
                lon_min, lat_min, lon_max, lat_max = bbox
                if not self._is_wgs84:
                    bx0, by0, bx1, by1 = transform_bounds("EPSG:4326", self.crs, lon_min, lat_min, lon_max, lat_max, densify_pts=11)
                    win = from_bounds(bx0, by0, bx1, by1, ds.transform)
                else:
                    win = from_bounds(lon_min, lat_min, lon_max, lat_max, ds.transform)
                self.arr = ds.read(1, window=win, boundless=True).astype(np.float32)
                self.transform = ds.window_transform(win)
                wb = rasterio.windows.bounds(win, ds.transform)
                self.bounds = (
                    tuple(float(v) for v in transform_bounds(self.crs, "EPSG:4326", *wb, densify_pts=11))
                    if not self._is_wgs84
                    else tuple(float(v) for v in wb)
                )
            else:
                self.arr = ds.read(1).astype(np.float32)
                self.transform = ds.transform
                self.bounds = (
                    tuple(float(v) for v in transform_bounds(self.crs, "EPSG:4326", *ds.bounds, densify_pts=11))
                    if not self._is_wgs84
                    else tuple(float(v) for v in ds.bounds)
                )
            self.nodata = ds.nodata
        try:
            from .hostmem import drop_file_cache
            drop_file_cache([str(self.path)])
        except Exception:
            pass
        self.inv_transform = ~self.transform
        self.h, self.w = self.arr.shape
        bad = ~np.isfinite(self.arr)
        if self.nodata is not None and np.isfinite(self.nodata):
            bad |= self.arr == float(self.nodata)
        if bad.any():
            fill = float(np.nanmedian(self.arr[~bad])) if (~bad).any() else 0.0
            self.arr[bad] = fill

    def sample(self, lats: np.ndarray | float, lons: np.ndarray | float) -> np.ndarray:
        """Bilinearly interpolate elevation (meters ASL) at WGS84 (lats, lons)."""
        lat_a = np.asarray(lats, dtype=np.float64)
        lon_a = np.asarray(lons, dtype=np.float64)
        scalar = lat_a.ndim == 0 and lon_a.ndim == 0
        lat_f = np.atleast_1d(lat_a)
        lon_f = np.atleast_1d(lon_a)

        if self._is_wgs84:
            xs, ys = lon_f, lat_f
        else:
            from . import geo
            xs, ys = geo.latlon_to_crs(lat_f, lon_f, self.crs)
            xs = np.atleast_1d(np.asarray(xs, dtype=np.float64))
            ys = np.atleast_1d(np.asarray(ys, dtype=np.float64))

        # rasterio affine maps pixel corners: pixel center is (col + 0.5, row + 0.5)
        # so continuous 0-indexed array coordinates are (col - 0.5, row - 0.5).
        a, b, c, d, e, f = self.inv_transform[:6]
        col = a * xs + b * ys + c - 0.5
        row = d * xs + e * ys + f - 0.5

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
    tilt_diff_deg: float = 0.0
    yaw_diff_deg: float = 0.0
