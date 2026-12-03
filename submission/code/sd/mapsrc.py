"""Satellite map access: one north-up, metric grid for every crop.

`MapSet.render(lat0, lon0, gsd, w, h)` returns a (h, w) float32 image in
[0, 1] and a validity mask. Pixel (u, v) of the result sits at
east = (u + 0.5 - w/2) * gsd, north = (h/2 - v - 0.5) * gsd metres from
(lat0, lon0). Row 0 is the north edge. This is the same grid convention as
the north-up query (sd/query.py), so the two images can be matched
directly and a pixel of the crop converts to WGS84 exactly.

Reading: fine crops come from the GeoTIFF itself (decimated by at most
MAX_NATIVE_DECIMATION). Coarser crops come from the uint8 pyramid that
code/preprocess writes, because a decimated read of a 0.3 m GeoTIFF
without overviews touches every source pixel.
"""
import json
import math
import os

import cv2
import numpy as np
import rasterio
from rasterio.enums import ColorInterp, Resampling
from rasterio.warp import transform_bounds
from rasterio.windows import Window

from . import diag, geo, settings

CTRL = 17  # control points per axis for the crop -> map pixel mapping


def grey_bands(ds):
    """1-based band indexes averaged into one grey channel."""
    if ds.count == 1:
        return [1]
    ci = {c: i + 1 for i, c in enumerate(ds.colorinterp)}
    if all(c in ci for c in (ColorInterp.red, ColorInterp.green, ColorInterp.blue)):
        return [ci[ColorInterp.red], ci[ColorInterp.green], ci[ColorInterp.blue]]
    return [1, 2, 3]


def _interp_weights(n, lo=0, hi=None):
    """(hi-lo, CTRL) linear-interpolation weights of output samples lo..hi-1 of linspace(0, CTRL-1, n)."""
    hi = n if hi is None else hi
    xs = np.linspace(0, CTRL - 1, n)[lo:hi]
    x0 = np.minimum(xs.astype(int), CTRL - 2)
    fx = xs - x0
    A = np.zeros((len(xs), CTRL))
    A[np.arange(len(xs)), x0] = 1 - fx
    A[np.arange(len(xs)), x0 + 1] = fx
    return A


def _interp_grid(g, h, w, rows=(0, None), cols=(0, None)):
    """Bilinear upsampling of a (CTRL, CTRL) grid sampled at linspace(0, w-1) x linspace(0, h-1); optionally only
    the output window rows[0]:rows[1] x cols[0]:cols[1]. Separable: Ay @ g @ Ax.T (float64, as the direct form)."""
    return (_interp_weights(h, *rows) @ np.asarray(g, np.float64) @ _interp_weights(w, *cols).T).astype(np.float32)


_U8_LUT = np.concatenate([[0.0], (np.arange(1, 256) - 1) / 254]).astype(np.float32)   # pyramid uint8 -> [0, 1]


class MapSource:
    """One GeoTIFF of /data/map plus its stretch and (optional) pyramid."""

    def __init__(self, path, stretch=None, pyramid=None, pyramid_in_ram=None):
        self.path = path
        self.pyramid_paths = dict(pyramid or {})
        self.ds = rasterio.open(path)
        self.bands = grey_bands(self.ds)
        self.nodata = self.ds.nodata
        self.crs = self.ds.crs
        self.inv = ~self.ds.transform
        w, s, e, n = transform_bounds(self.crs, geo.WGS84, *self.ds.bounds, densify_pts=21)
        self.bounds_wgs84 = (w, s, e, n)
        self.stretch = stretch or compute_stretch(self.ds, self.bands, self.nodata)
        use_ram = settings.PYRAMID_IN_RAM if pyramid_in_ram is None else bool(pyramid_in_ram)
        self.pyramid = {}  # factor -> (H/f, W/f) uint8 (np.memmap, or in RAM); 0 = no data, 1..255 = 0..1
        for f, p in (pyramid or {}).items():
            if os.path.isfile(p):
                if use_ram:
                    # the same bytes, read once at start-up: a render never waits on a page fault into the file
                    # (Orin: single NVMe reads stalled 20-24 s inside the pyramid memmap, sd/hostmem.py)
                    self.pyramid[int(f)] = np.load(p)
                    from .hostmem import drop_file_cache
                    drop_file_cache([p])                 # the copy in RAM replaces the page-cache copy
                else:
                    self.pyramid[int(f)] = np.load(p, mmap_mode="r")

    # -- reading -----------------------------------------------------------
    def _native(self, c0, r0, c1, r1, q):
        """Grey float [0,1] + valid of native window [c0,c1) x [r0,r1), decimated by integer q."""
        win = Window(c0, r0, c1 - c0, r1 - r0)
        oh, ow = max(1, math.ceil((r1 - r0) / q)), max(1, math.ceil((c1 - c0) / q))
        data = self.ds.read(self.bands, window=win, out_shape=(len(self.bands), oh, ow),
                            resampling=Resampling.average if q > 1 else Resampling.nearest).astype(np.float32)
        valid = data[0] != (self.nodata if self.nodata is not None else 0)
        grey = data.mean(axis=0)
        lo, hi = self.stretch
        img = np.clip((grey - lo) / (hi - lo), 0, 1)
        img[~valid] = 0
        return img, valid, (c1 - c0) / ow, (r1 - r0) / oh

    def render(self, lat0, lon0, gsd, w, h):
        """Crop (h, w) at gsd m/px centred on (lat0, lon0); (None, None) if it misses this map."""
        u = np.linspace(0, w - 1, CTRL)
        v = np.linspace(0, h - 1, CTRL)
        uu, vv = np.meshgrid(u, v)
        east = (uu + 0.5 - w / 2) * gsd
        north = (h / 2 - vv - 0.5) * gsd
        x, y = geo.local_to_crs(east, north, lat0, lon0, self.crs)
        col, row = self.inv * (np.asarray(x), np.asarray(y))  # continuous, pixel centre at k + 0.5
        cmin, cmax, rmin, rmax = col.min(), col.max(), row.min(), row.max()
        if cmax < 0 or rmax < 0 or cmin > self.ds.width or rmin > self.ds.height:
            return None, None
        # native source pixels per output pixel
        s = max(float(np.hypot(col[0, -1] - col[0, 0], row[0, -1] - row[0, 0])) / max(w - 1, 1), 1e-9)
        c0, r0 = max(0, int(math.floor(cmin)) - 2), max(0, int(math.floor(rmin)) - 2)
        c1, r1 = min(self.ds.width, int(math.ceil(cmax)) + 3), min(self.ds.height, int(math.ceil(rmax)) + 3)
        if c1 <= c0 or r1 <= r0:
            return None, None
        factors = [f for f in self.pyramid if f <= s]
        if s > settings.MAX_NATIVE_DECIMATION + 1 and factors:
            f = max(factors)
            p = self.pyramid[f]
            pc0, pr0 = c0 // f, r0 // f
            pc1, pr1 = min(p.shape[1], -(-c1 // f)), min(p.shape[0], -(-r1 // f))
            block = np.asarray(p[pr0:pr1, pc0:pc1])
            src = _U8_LUT[block]
            valid = block > 0
            mx = (col / f - pc0 - 0.5)
            my = (row / f - pr0 - 0.5)
        else:
            q = int(min(settings.MAX_NATIVE_DECIMATION, max(1, math.floor(s))))
            with diag.Read("gdal", (os.path.basename(os.path.dirname(self.path)), c1 - c0, r1 - r0, q)):
                src, valid, sx, sy = self._native(c0, r0, c1, r1, q)
            mx = (col - c0) / sx - 0.5
            my = (row - r0) / sy - 0.5
        # only the output window this file can cover: control points that land inside the source block, plus one
        # control cell around them (the mapping is smooth between control points); the rest stays 0 / invalid.
        # A control point counts as inside when it is within one control cell (in source pixels) of the block, so
        # every output pixel that samples the block lies in a cell with an inside corner.
        sh, sw = src.shape
        cell = 2 + max(float(np.abs(np.diff(mx, axis=1)).max()), float(np.abs(np.diff(my, axis=0)).max()),
                       float(np.abs(np.diff(mx, axis=0)).max()), float(np.abs(np.diff(my, axis=1)).max()))
        inside = (mx > -cell) & (mx < sw + cell) & (my > -cell) & (my < sh + cell)
        img = np.zeros((h, w), np.float32)
        cov_ok = np.zeros((h, w), bool)
        if not inside.any():
            return img, cov_ok
        ii, jj = np.nonzero(inside)
        cu, cv_ = np.linspace(0, w - 1, CTRL), np.linspace(0, h - 1, CTRL)
        u0 = int(math.floor(cu[max(jj.min() - 1, 0)]))
        u1 = int(math.ceil(cu[min(jj.max() + 1, CTRL - 1)])) + 1
        v0 = int(math.floor(cv_[max(ii.min() - 1, 0)]))
        v1 = int(math.ceil(cv_[min(ii.max() + 1, CTRL - 1)])) + 1
        map_x = _interp_grid(mx, h, w, (v0, v1), (u0, u1))
        map_y = _interp_grid(my, h, w, (v0, v1), (u0, u1))
        img[v0:v1, u0:u1] = cv2.remap(src, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                                      borderValue=0)
        cov = cv2.remap(valid.astype(np.float32), map_x, map_y, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        cov_ok[v0:v1, u0:u1] = cov >= 0.999
        return img, cov_ok


class MapSet:
    """All map files. Crops that cross files are filled from the next file where the first has no data."""

    def __init__(self, sources):
        self.sources = sources

    def drop_page_cache(self):
        """Drop the map files' pages from the kernel's page cache (sd/hostmem.py, MAP_PAGECACHE_DROP)."""
        from .hostmem import drop_file_cache
        drop_file_cache([s.path for s in self.sources])

    def clone(self):
        """The same maps through new dataset handles (a rasterio handle must not be shared between threads); the
        read-only pyramid memmaps are shared, not re-opened (file descriptors). Renders are identical to this set's."""
        out = []
        for s in self.sources:
            c = MapSource(s.path, s.stretch)
            c.pyramid, c.pyramid_paths = s.pyramid, s.pyramid_paths
            out.append(c)
        return MapSet(out)

    @classmethod
    def from_index(cls, index, map_dir=None, preprocess_dir=None):
        import sys
        map_dir = map_dir or settings.MAP_DIR
        preprocess_dir = preprocess_dir or settings.PREPROCESS_DIR
        pyrs = [{f: os.path.join(preprocess_dir, p) for f, p in m.get("pyramid", {}).items()} for m in index["maps"]]
        use_ram = bool(settings.PYRAMID_IN_RAM)
        cap_mb = settings.PYRAMID_IN_RAM_MAX_MB
        if use_ram and cap_mb is not None:
            total_bytes = sum(os.path.getsize(p) for pyr in pyrs for p in pyr.values() if os.path.isfile(p))
            if total_bytes > cap_mb * 1024 * 1024:
                use_ram = False
                print(f"WARNING: map pyramid total {total_bytes / (1024 * 1024):.0f} MiB exceeds "
                      f"PYRAMID_IN_RAM_MAX_MB ({cap_mb} MiB); using mmap_mode='r'", file=sys.stderr, flush=True)
        out = []
        for m, pyr in zip(index["maps"], pyrs):
            out.append(MapSource(os.path.join(map_dir, m["file"]), tuple(m["stretch"]), pyr, pyramid_in_ram=use_ram))
        return cls(out)

    def render(self, lat0, lon0, gsd, w, h):
        with diag.Read("render", (round(float(gsd), 3), w, h)):
            return self._render(lat0, lon0, gsd, w, h)

    def _render(self, lat0, lon0, gsd, w, h):
        img = np.zeros((h, w), np.float32)
        valid = np.zeros((h, w), bool)
        half_m = 0.5 * math.hypot(w, h) * gsd
        m_lat, m_lon = geo.m_per_deg(lat0)
        dlat, dlon = half_m / m_lat, half_m / m_lon
        for src in self.sources:
            bw, bs, be, bn = src.bounds_wgs84
            if lon0 + dlon < bw or lon0 - dlon > be or lat0 + dlat < bs or lat0 - dlat > bn:
                continue
            i, m = src.render(lat0, lon0, gsd, w, h)
            if i is None:
                continue
            take = m & ~valid
            img[take] = i[take]
            valid |= take
            if valid.all():
                break
        return img, valid


def compute_stretch(ds, bands, nodata, percentiles=None):
    """Global (lo, hi) of the grey channel from a <= 4096 px decimated read."""
    lo_p, hi_p = percentiles or settings.STRETCH_PERCENTILES
    scale = min(1.0, 4096 / max(ds.width, ds.height))
    oh, ow = max(1, int(ds.height * scale)), max(1, int(ds.width * scale))
    small = ds.read(bands, out_shape=(len(bands), oh, ow), resampling=Resampling.nearest).astype(np.float64)
    valid = small[0] != (nodata if nodata is not None else 0)
    grey = small.mean(axis=0)[valid]
    if grey.size == 0:
        raise ValueError(f"{ds.name}: no valid pixels")
    lo, hi = np.percentile(grey, [lo_p, hi_p])
    return float(lo), float(hi if hi > lo else lo + 1)


def load_index(preprocess_dir=None):
    with open(os.path.join(preprocess_dir or settings.PREPROCESS_DIR, "index.json")) as f:
        return json.load(f)
