# Copied from submission/code/sd/build.py at commit e104fb3; keep the maths identical.
"""Map-side helpers of submission/code/sd/build.py: find_maps, sampled_stretch, build_pyramid, tile_centres.

Only the functions the benchmark needs (run() and the torch encoder are not copied).
"""
import glob
import os
import time

import numpy as np
import rasterio
from rasterio.windows import Window

from . import geo, settings

MAP_EXTS = (".tif", ".tiff", ".TIF", ".TIFF", ".jp2", ".vrt")


def find_maps(map_dir):
    out = []
    for p in sorted(glob.glob(os.path.join(map_dir, "**", "*"), recursive=True)):
        if os.path.isfile(p) and p.endswith(MAP_EXTS):
            try:
                with rasterio.open(p) as ds:
                    if ds.crs is not None:
                        out.append(os.path.relpath(p, map_dir))
            except rasterio.errors.RasterioIOError:
                pass
    return out


def sampled_stretch(ds, bands, nodata, grid=8, win=512):
    """Percentile stretch from a fixed grid x grid of win x win windows (cheap on huge maps)."""
    vals = []
    for r in np.linspace(0, max(0, ds.height - win), grid).astype(int):
        for c in np.linspace(0, max(0, ds.width - win), grid).astype(int):
            d = ds.read(bands, window=Window(int(c), int(r), min(win, ds.width), min(win, ds.height)))
            d = d.astype(np.float64)
            m = d[0] != (nodata if nodata is not None else 0)
            vals.append(d.mean(0)[m][::4])
    v = np.concatenate(vals)
    if v.size == 0:
        raise ValueError(f"{ds.name}: no valid pixels in the stretch sample")
    lo, hi = np.percentile(v, settings.STRETCH_PERCENTILES)
    return float(lo), float(hi if hi > lo else lo + 1)


def build_pyramid(ds, bands, nodata, stretch, out_prefix, log, strip=1024, chunk=8192):
    """uint8 pyramid levels for settings.PYRAMID_FACTORS, pooled from native with nodata weights."""
    factors = [f for f in settings.PYRAMID_FACTORS if min(ds.width, ds.height) // f >= 16]
    fmax = max(settings.PYRAMID_FACTORS)
    assert strip % fmax == 0 and chunk % fmax == 0
    lo, hi = stretch
    arrays = {f: np.lib.format.open_memmap(f"{out_prefix}_d{f}.npy", mode="w+", dtype=np.uint8,
                                           shape=(-(-ds.height // f), -(-ds.width // f))) for f in factors}
    t = time.time()
    for r0 in range(0, ds.height, strip):
        rh = min(strip, ds.height - r0)
        for c0 in range(0, ds.width, chunk):
            cw = min(chunk, ds.width - c0)
            d = ds.read(bands, window=Window(c0, r0, cw, rh)).astype(np.float32)
            m = (d[0] != (nodata if nodata is not None else 0)).astype(np.float32)
            v = np.clip((d.mean(0) - lo) / (hi - lo), 0, 1) * m
            ph, pw = -(-rh // fmax) * fmax, -(-cw // fmax) * fmax
            v = np.pad(v, ((0, ph - rh), (0, pw - cw)))
            m = np.pad(m, ((0, ph - rh), (0, pw - cw)))
            for f in factors:
                sv = v.reshape(ph // f, f, pw // f, f).sum((1, 3))
                sm = m.reshape(ph // f, f, pw // f, f).sum((1, 3))
                code = np.where(sm >= f * f / 2, 1 + np.rint(254 * sv / np.maximum(sm, 1)), 0).astype(np.uint8)
                a = arrays[f]
                rr, cc = r0 // f, c0 // f
                hh, ww = min(code.shape[0], a.shape[0] - rr), min(code.shape[1], a.shape[1] - cc)
                a[rr:rr + hh, cc:cc + ww] = code[:hh, :ww]
        if (r0 // strip) % 8 == 0:
            log(f"  pyramid rows {r0 + rh}/{ds.height} ({time.time() - t:.0f} s)")
    for a in arrays.values():
        a.flush()
    return {str(f): os.path.basename(f"{out_prefix}_d{f}.npy") for f in factors}


def tile_centres(maps, gsd):
    """Fixed lat/lon grid with stride = TILE_STRIDE_FRACTION * tile size, inside any map's bounds."""
    w = min(m.bounds_wgs84[0] for m in maps)
    s = min(m.bounds_wgs84[1] for m in maps)
    e = max(m.bounds_wgs84[2] for m in maps)
    n = max(m.bounds_wgs84[3] for m in maps)
    lat_ref = (s + n) / 2
    m_lat, m_lon = geo.m_per_deg(lat_ref)
    step = settings.TILE_STRIDE_FRACTION * settings.TILE_PX * gsd
    lats = np.arange(n, s, -step / m_lat)
    lons = np.arange(w, e, step / m_lon)
    out = []
    for la in lats:
        for lo in lons:
            if any(m.bounds_wgs84[0] <= lo <= m.bounds_wgs84[2] and m.bounds_wgs84[1] <= la <= m.bounds_wgs84[3]
                   for m in maps):
                out.append((la, lo))
    return out
