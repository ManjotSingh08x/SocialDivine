"""Geometry core for synthetic UAV thermal frames rendered from satellite EO.

Camera model is the one the scored pipeline uses (submission/code/sd/query.py, team kit metadata schema):
  R_ned_from_cam = Rz(yaw) Ry(pitch) Rx(roll) @ R_BODY_FROM_CAM   (FRD body, nominal nadir mount)
  flat ground at AGL = alt below the UAV, OpenCV pinhole + k1 k2 p1 p2 k3 distortion.
A raw (distorted) frame pixel is mapped to a ground point (metres east/north of the UAV) and then to the
map CRS through the same azimuthal-equidistant local frame as cre/vendor/geo.py, so grid convergence of
UTM is handled exactly (it is ~1.1 deg at Pokhran: 20 m over 1 km if ignored).
"""
import csv
import math
import os
from dataclasses import dataclass, field

import cv2
import numpy as np
import rasterio
from pyproj import CRS, Transformer
from rasterio.enums import Resampling
from rasterio.warp import transform_bounds
from rasterio.windows import Window

WGS84 = CRS.from_epsg(4326)
_A, _F = 6378137.0, 1 / 298.257223563
_E2 = _F * (2 - _F)
R_BODY_FROM_CAM = np.array([[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]])


# ---------------------------------------------------------------- geodesy (same maths as cre/vendor/geo.py)
def _radii(lat0):
    sl = math.sin(math.radians(lat0))
    w = 1 - _E2 * sl * sl
    return _A * (1 - _E2) / w ** 1.5, _A / math.sqrt(w)


def local_to_latlon(east, north, lat0, lon0):
    M, N = _radii(lat0)
    x = np.asarray(east, np.float64) / N
    y = np.asarray(north, np.float64) / M
    c = np.hypot(x, y)
    p0 = math.radians(lat0)
    sc, cc = np.sin(c), np.cos(c)
    with np.errstate(invalid="ignore", divide="ignore"):
        lat = np.arcsin(np.clip(cc * math.sin(p0) + np.where(c > 0, y * sc * math.cos(p0) / c, 0), -1, 1))
        lon = math.radians(lon0) + np.arctan2(x * sc, c * math.cos(p0) * cc - y * math.sin(p0) * sc)
    return np.degrees(lat), np.degrees(lon)


def haversine_m(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6371008.8 * np.arcsin(np.sqrt(a))


# ---------------------------------------------------------------- scoring (team kit harness/score.py)
def gsd_score(alt, fx):
    return max(alt, 100.0) / fx


def sigma_m(alt, fx):
    return math.hypot(8.0, 3.0 * gsd_score(alt, fx))


ALT_BANDS = [(0, 300), (300, 1000), (1000, 2000), (2000, 1e9)]


def alt_band(alt):
    for lo, hi in ALT_BANDS:
        if alt < hi:
            return f"{lo}-{hi}" if hi < 1e8 else f">={lo}"


# ---------------------------------------------------------------- camera
@dataclass
class Camera:
    fx: float
    fy: float
    cx: float
    cy: float
    dist: tuple = (0, 0, 0, 0, 0)   # k1 k2 p1 p2 k3 (OpenCV order)
    w: int = 320
    h: int = 256

    @property
    def K(self):
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1.0]])

    @classmethod
    def from_meta(cls, m, w=320, h=256):
        f = lambda k: float(m.get(k) or 0)
        return cls(f("cam_fx"), f("cam_fy"), f("cam_cx"), f("cam_cy"),
                   (f("cam_k1"), f("cam_k2"), f("cam_p1"), f("cam_p2"), f("cam_k3")), w, h)

    def rays_cam(self, ss=1):
        """Unit camera rays for the raw (distorted) pixel grid, supersampled ss x ss. (h*ss, w*ss, 3)."""
        u = (np.arange(self.w * ss) + 0.5) / ss - 0.5
        v = (np.arange(self.h * ss) + 0.5) / ss - 0.5
        uu, vv = np.meshgrid(u, v)
        pts = np.stack([uu, vv], -1).reshape(-1, 1, 2).astype(np.float64)
        und = cv2.undistortPointsIter(pts, self.K, np.array(self.dist), None, None,
                                      (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 40, 1e-9))
        xy = und.reshape(self.h * ss, self.w * ss, 2)
        r = np.concatenate([xy, np.ones_like(xy[..., :1])], -1)
        return r / np.linalg.norm(r, axis=-1, keepdims=True)


def body_to_ned(yaw, pitch, roll):
    y, p, r = np.deg2rad([yaw, pitch, roll])
    cy, sy, cp, sp, cr, sr = np.cos(y), np.sin(y), np.cos(p), np.sin(p), np.cos(r), np.sin(r)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    return Rz @ Ry @ Rx


def ground_offsets(cam, yaw, pitch, roll, agl, ss=1):
    """(east, north, valid) in metres from the UAV nadir for every (supersampled) raw pixel."""
    R = body_to_ned(yaw, pitch, roll) @ R_BODY_FROM_CAM
    d = cam.rays_cam(ss) @ R.T
    down = d[..., 2]
    valid = down > 0.05            # rays within ~87 deg of nadir hit flat ground
    t = np.where(valid, agl / np.maximum(down, 1e-6), 0)
    return d[..., 1] * t, d[..., 0] * t, valid


# ---------------------------------------------------------------- satellite mosaic
@dataclass
class Scene:
    path: str
    date: str
    ds: object = field(repr=False, default=None)


class SatMosaic:
    """Cartosat-3 PAN scenes (uint16, one band, UTM). Newest scene wins where they overlap."""

    def __init__(self, root, overview_dir=None):
        overview_dir = overview_dir or os.environ.get("ST_OVERVIEWS")
        idx = os.path.join(root, "scenes_index.csv")
        rows = list(csv.DictReader(open(idx)))
        from datetime import datetime
        rows.sort(key=lambda r: datetime.strptime(r["date_of_pass"], "%d-%b-%Y"), reverse=True)
        self.scenes = []
        for r in rows:
            p = os.path.join(root, r["folder"], r["product_id"], "BAND.tif")
            ds = rasterio.open(p)
            s = Scene(p, r["date_of_pass"], ds)
            s.nodata = ds.nodata if ds.nodata is not None else 0
            s.bounds_ll = transform_bounds(ds.crs, WGS84, *ds.bounds, densify_pts=21)
            s.inv = ~ds.transform
            s.to_crs = Transformer.from_crs(WGS84, ds.crs, always_xy=True)
            # decimation factor -> (dataset, inverse transform, nodata); 1 = native
            s.levels = {1: (ds, s.inv, s.nodata)}
            for f in (4, 16):
                p_ov = os.path.join(overview_dir, f"{r['product_id']}_x{f}.tif") if overview_dir else ""
                if p_ov and os.path.isfile(p_ov):
                    o = rasterio.open(p_ov)
                    s.levels[f] = (o, ~o.transform, 0)
            self.scenes.append(s)
        self.crs = self.scenes[0].ds.crs
        self.res = abs(self.scenes[0].ds.transform.a)

    def covers(self, lat, lon):
        return [s for s in self.scenes if s.bounds_ll[0] < lon < s.bounds_ll[2] and s.bounds_ll[1] < lat < s.bounds_ll[3]]

    def sample_latlon(self, lat, lon, src_px_per_out):
        """Sample raw DN (float32) at arrays lat/lon. src_px_per_out = native pixels per output sample
        (used to pick a decimated read so the output is not aliased). Returns (dn, valid, scene_dates)."""
        out = np.zeros(lat.shape, np.float32)
        valid = np.zeros(lat.shape, bool)
        used = []
        q = max(1, int(math.floor(src_px_per_out)))
        for s in self.scenes:
            need = ~valid
            if not need.any():
                break
            x, y = s.to_crs.transform(lon[need], lat[need])
            f = max(k for k in s.levels if k <= q)
            ds, inv, nodata = s.levels[f]
            qf = max(1, q // f)
            col, row = inv * (np.asarray(x), np.asarray(y))
            c0, r0 = int(math.floor(np.nanmin(col))) - 2, int(math.floor(np.nanmin(row))) - 2
            c1, r1 = int(math.ceil(np.nanmax(col))) + 3, int(math.ceil(np.nanmax(row))) + 3
            c0, r0 = max(c0, 0), max(r0, 0)
            c1, r1 = min(c1, ds.width), min(r1, ds.height)
            if c1 <= c0 or r1 <= r0:
                continue
            oh, ow = max(1, -(-(r1 - r0) // qf)), max(1, -(-(c1 - c0) // qf))
            win = ds.read(1, window=Window(c0, r0, c1 - c0, r1 - r0), out_shape=(oh, ow),
                          resampling=Resampling.average if qf > 1 else Resampling.nearest).astype(np.float32)
            ok = (win != nodata).astype(np.float32)
            sx, sy = (c1 - c0) / ow, (r1 - r0) / oh
            # cv2.remap needs every side < 32767: lay the sample list out as (rows, 4096)
            nn = col.size
            pad = (-nn) % 4096
            mx = np.pad(((col - c0) / sx - 0.5).astype(np.float32), (0, pad), constant_values=-9).reshape(-1, 4096)
            my = np.pad(((row - r0) / sy - 0.5).astype(np.float32), (0, pad), constant_values=-9).reshape(-1, 4096)
            v = cv2.remap(win, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0).ravel()[:nn]
            cov = cv2.remap(ok, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0).ravel()[:nn]
            good = cov > 0.999
            if good.any():
                idx = np.flatnonzero(need)[good]
                out.flat[idx] = v[good]
                valid.flat[idx] = True
                used.append(s.date)
        return out, valid, used


# ---------------------------------------------------------------- renderers
def render_camera_dn(mosaic, cam, lat, lon, agl, yaw, pitch, roll, ss=3):
    """Satellite DN as the UAV camera would see it (raw distorted grid, cam.h x cam.w).
    Supersampled ss x ss then area-averaged: the box filter of the detector pixel."""
    e, n, ok = ground_offsets(cam, yaw, pitch, roll, agl, ss)
    la, lo = local_to_latlon(np.where(ok, e, 0), np.where(ok, n, 0), lat, lon)
    # ground size of one supersample at the image centre -> native pixels per sample
    gsd_c = agl / cam.fx / ss
    dn, valid, used = mosaic.sample_latlon(la, lo, gsd_c / mosaic.res)
    valid &= ok
    dn = cv2.resize(dn * valid, (cam.w, cam.h), interpolation=cv2.INTER_AREA)
    cov = cv2.resize(valid.astype(np.float32), (cam.w, cam.h), interpolation=cv2.INTER_AREA)
    dn = np.where(cov > 0, dn / np.maximum(cov, 1e-6), 0)
    return dn.astype(np.float32), cov > 0.999, used, (e, n, ok)


def render_northup_dn(mosaic, lat, lon, gsd, w, h):
    """North-up satellite crop, pixel (u, v) at east=(u+0.5-w/2)*gsd, north=(h/2-v-0.5)*gsd of (lat, lon).
    Same grid convention as sd/mapsrc.py."""
    u = (np.arange(w) + 0.5 - w / 2) * gsd
    v = (h / 2 - np.arange(h) - 0.5) * gsd
    E, N = np.meshgrid(u, v)
    la, lo = local_to_latlon(E, N, lat, lon)
    dn, valid, used = mosaic.sample_latlon(la, lo, gsd / mosaic.res)
    return dn, valid, used


def stretch(img, valid, p=(2, 98)):
    out = np.zeros(img.shape, np.float32)
    if valid.sum() < 10:
        return out
    lo, hi = np.percentile(img[valid], p)
    if hi > lo:
        out[valid] = np.clip((img[valid] - lo) / (hi - lo), 0, 1)
    return out
