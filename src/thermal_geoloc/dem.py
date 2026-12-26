"""Multi-tile DEM loader & sampler for 3D perspective verification and PnP (index['dem'] + fallback).

Reads `index.get("dem", [])` written by preprocessing (1+ Copernicus GLO-30 / SRTM tiles covering
an arbitrary region). Falls back cleanly to `fallback_path` (either a single GeoTIFF or a directory
of GeoTIFF DEM tiles), and to FlatDem (0 m) with a warning when no DEM file exists.
"""
import glob
import os

import numpy as np


class FlatDem:
    """0 m flat-ground fallback with the same .sample(lats, lons) API as DemSampler."""
    is_flat = True

    def sample(self, lats, lons):
        a = np.zeros(np.broadcast(np.asarray(lats), np.asarray(lons)).shape)
        return float(a) if a.ndim == 0 else a


def dem_bounds(dem):
    """Geographic (lon_min, lat_min, lon_max, lat_max) covered by a DemSampler or MultiDemSampler, or None."""
    if dem is None or getattr(dem, "is_flat", False):
        return None
    b = getattr(dem, "bounds", None)
    if b is not None:
        return tuple(float(x) for x in b)
    tr = getattr(dem, "transform", None)
    w, h = getattr(dem, "w", None), getattr(dem, "h", None)
    if tr is None or w is None or h is None:
        return None
    a, b_, c, d, e, f = tr[:6]
    corners = ((0, 0), (w, 0), (0, h), (w, h))
    lons = [a * col + b_ * row + c for col, row in corners]
    lats = [d * col + e * row + f for col, row in corners]
    return (min(lons), min(lats), max(lons), max(lats))


def dem_contains(dem, lat, lon, bounds=None):
    """True if (lat, lon) lies inside any tile covered by `dem`."""
    if dem is None or getattr(dem, "is_flat", False):
        return False
    if hasattr(dem, "contains"):
        return bool(dem.contains(lat, lon))
    b = bounds if bounds is not None else dem_bounds(dem)
    if b is None:
        return True   # custom test mock without transform/bounds
    lon_min, lat_min, lon_max, lat_max = b
    return bool(lat_min <= lat <= lat_max and lon_min <= lon <= lon_max)


class MultiDemSampler:
    """Mosaic of 1+ DemSampler tiles supporting scalar and vectorized (lats, lons) queries across tile borders."""

    def __init__(self, samplers):
        if not samplers:
            raise ValueError("MultiDemSampler requires at least one DemSampler")
        self.tiles = []
        for s in samplers:
            b = dem_bounds(s)
            if b is None:
                raise ValueError("DemSampler missing transform/w/h bounds")
            self.tiles.append((s, b))
        self.bounds = (
            min(b[0] for _, b in self.tiles),
            min(b[1] for _, b in self.tiles),
            max(b[2] for _, b in self.tiles),
            max(b[3] for _, b in self.tiles),
        )
        self._centers = np.array(
            [((b[1] + b[3]) * 0.5, (b[0] + b[2]) * 0.5) for _, b in self.tiles], dtype=np.float64
        )

    def contains(self, lat, lon):
        return any(b[1] <= lat <= b[3] and b[0] <= lon <= b[2] for _, b in self.tiles)

    def _nearest_idx(self, lat, lon):
        d2 = (self._centers[:, 0] - lat) ** 2 + (self._centers[:, 1] - lon) ** 2
        return int(np.argmin(d2))

    def sample(self, lats, lons):
        if len(self.tiles) == 1:
            return self.tiles[0][0].sample(lats, lons)
        lat_a = np.asarray(lats, dtype=np.float64)
        lon_a = np.asarray(lons, dtype=np.float64)
        if lat_a.ndim == 0 and lon_a.ndim == 0:
            la, lo = float(lat_a), float(lon_a)
            for s, (w, s_, e, n) in self.tiles:
                if s_ <= la <= n and w <= lo <= e:
                    return float(s.sample(la, lo))
            return float(self.tiles[self._nearest_idx(la, lo)][0].sample(la, lo))
        lat_b, lon_b = np.broadcast_arrays(lat_a, lon_a)
        lat_f = lat_b.ravel()
        lon_f = lon_b.ravel()
        out = np.empty(lat_f.shape, dtype=np.float64)
        covered = np.zeros(lat_f.shape, dtype=bool)
        for s, (w, s_, e, n) in self.tiles:
            m = (~covered) & (lon_f >= w) & (lon_f <= e) & (lat_f >= s_) & (lat_f <= n)
            if m.any():
                out[m] = s.sample(lat_f[m], lon_f[m])
                covered |= m
                if covered.all():
                    break
        if not covered.all():
            rem = np.flatnonzero(~covered)
            d2 = ((lat_f[rem, None] - self._centers[None, :, 0]) ** 2
                  + (lon_f[rem, None] - self._centers[None, :, 1]) ** 2)
            nearest = np.argmin(d2, axis=1)
            for ti in np.unique(nearest):
                idx = rem[nearest == ti]
                out[idx] = self.tiles[int(ti)][0].sample(lat_f[idx], lon_f[idx])
        return out.reshape(lat_b.shape)


def _resolve_index_dem_paths(index, preprocess_dir):
    entries = (index or {}).get("dem") or []
    paths = []
    for entry in entries:
        rel = entry.get("file") if isinstance(entry, dict) else str(entry)
        if not rel:
            continue
        p = rel if os.path.isabs(rel) else (os.path.join(preprocess_dir, rel) if preprocess_dir else rel)
        if os.path.isfile(p):
            paths.append(p)
    return paths


def load_dem_from_index(index, preprocess_dir, fallback_path, bbox=None, log=print, prefix="DEM"):
    """Load DEM tile(s) from index['dem'] (full tiles) if present, else fallback_path (with optional bbox).

    Returns (dem_obj, source) where source is 'index' | 'fallback' | 'missing'.
    """
    from .pnp_pose import DemSampler

    idx_paths = _resolve_index_dem_paths(index, preprocess_dir)
    if idx_paths:
        samplers = [DemSampler(p, bbox=None) for p in idx_paths]
        dem = samplers[0] if len(samplers) == 1 else MultiDemSampler(samplers)
        b = dem_bounds(dem)
        bstr = f", lon=[{b[0]:.4f}, {b[2]:.4f}] lat=[{b[1]:.4f}, {b[3]:.4f}]" if b else ""
        names = ", ".join(os.path.basename(p) for p in idx_paths)
        log(f"{prefix}: DEM from index ({len(samplers)} tile(s): {names}){bstr}")
        return dem, "index"

    if fallback_path and os.path.isfile(fallback_path):
        dem = DemSampler(fallback_path, bbox=bbox)
        b = dem_bounds(dem)
        bstr = f", lon=[{b[0]:.4f}, {b[2]:.4f}] lat=[{b[1]:.4f}, {b[3]:.4f}]" if b else ""
        log(f"{prefix}: DEM {os.path.basename(fallback_path)} {dem.arr.shape}{bstr}")
        return dem, "fallback"

    if fallback_path and os.path.isdir(fallback_path):
        dir_paths = sorted(
            p for ext in ("*.tif", "*.tiff", "*.TIF", "*.TIFF")
            for p in glob.glob(os.path.join(fallback_path, ext))
            if os.path.isfile(p)
        )
        if dir_paths:
            samplers = [DemSampler(p, bbox=bbox if len(dir_paths) == 1 else None) for p in dir_paths]
            dem = samplers[0] if len(samplers) == 1 else MultiDemSampler(samplers)
            b = dem_bounds(dem)
            bstr = f", lon=[{b[0]:.4f}, {b[2]:.4f}] lat=[{b[1]:.4f}, {b[3]:.4f}]" if b else ""
            names = ", ".join(os.path.basename(p) for p in dir_paths)
            log(f"{prefix}: DEM from dir ({len(samplers)} tile(s): {names}){bstr}")
            return dem, "fallback"

    log(f"WARNING: {prefix}: DEM file not found ({fallback_path}); falling back to flat ground at 0 m "
        f"(any takeoff_dem_m datum will be disabled)")
    return FlatDem(), "missing"
