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
from collections import OrderedDict
from collections.abc import Mapping
import json
import math
import mmap
import os
import threading

import cv2
import numpy as np
import rasterio
from rasterio.enums import ColorInterp, Resampling
from rasterio.warp import transform_bounds
from rasterio.windows import Window

from . import diag, geo, settings

CTRL = 17  # control points per axis for the crop -> map pixel mapping


def grey_bands(ds):
    """1-based band indexes averaged into one grey channel (handles 1-band, 2-band Gray+Alpha, RGB, and multispectral)."""
    if ds.count == 1:
        return [1]
    ci = {c: i + 1 for i, c in enumerate(ds.colorinterp)}
    if all(c in ci for c in (ColorInterp.red, ColorInterp.green, ColorInterp.blue)):
        return [ci[ColorInterp.red], ci[ColorInterp.green], ci[ColorInterp.blue]]
    if ds.count == 2:
        if len(ds.colorinterp) >= 2 and ds.colorinterp[1] in (ColorInterp.alpha, ColorInterp.undefined):
            return [1]
        return [1, 2]
    return list(range(1, min(ds.count, 3) + 1))


def alpha_band(ds):
    """1-based index of an explicit alpha band if present, else None."""
    for i, c in enumerate(ds.colorinterp, 1):
        if c == ColorInterp.alpha:
            return i
    return None


class _DatasetLRU:
    """Per-MapSet (per-thread) bounded LRU of open rasterio handles to prevent EMFILE on >= 85-scene maps."""

    def __init__(self, max_open=32):
        self.max_open = max(1, int(max_open))
        self._handles = OrderedDict()

    def get(self, path):
        ds = self._handles.get(path)
        if ds is not None and not ds.closed:
            self._handles.move_to_end(path)
            return ds
        ds = rasterio.open(path)
        self._handles[path] = ds
        self._handles.move_to_end(path)
        while len(self._handles) > self.max_open:
            _, old = self._handles.popitem(last=False)
            try:
                old.close()
            except Exception:
                pass
        return ds

    def close_all(self):
        for ds in self._handles.values():
            try:
                ds.close()
            except Exception:
                pass
        self._handles.clear()


class _PyramidLRU:
    """Bounded LRU of memmapped uint8 pyramid .npy arrays to prevent EMFILE on >= 115-scene (10,000 km2) maps."""

    def __init__(self, max_open=128):
        self.max_open = max(1, int(max_open))
        self._lock = threading.Lock()
        self._maps = OrderedDict()

    def get(self, path):
        with self._lock:
            arr = self._maps.get(path)
            if arr is not None:
                self._maps.move_to_end(path)
                return arr
            arr = np.load(path, mmap_mode="r")
            self._maps[path] = arr
            self._maps.move_to_end(path)
            while len(self._maps) > self.max_open:
                _, old = self._maps.popitem(last=False)
                mm = getattr(old, "_mmap", None)
                if mm is not None:
                    try:
                        mm.close()
                    except Exception:
                        pass
            return arr

    def madvise_dontneed(self):
        dropped = 0
        with self._lock:
            for arr in self._maps.values():
                mm = getattr(arr, "_mmap", None)
                if mm is not None:
                    try:
                        mm.madvise(mmap.MADV_DONTNEED)
                        dropped += 1
                    except (OSError, AttributeError, ValueError):
                        pass
        return dropped

    def close_all(self):
        with self._lock:
            for arr in self._maps.values():
                mm = getattr(arr, "_mmap", None)
                if mm is not None:
                    try:
                        mm.close()
                    except Exception:
                        pass
            self._maps.clear()


class _LazyPyramid(Mapping):
    """Dict-like factor -> np.memmap view backed by a bounded _PyramidLRU (0 open FDs until accessed)."""

    def __init__(self, factor_paths, lru):
        self._paths = {int(f): p for f, p in factor_paths.items()}
        self._lru = lru

    def __getitem__(self, factor):
        return self._lru.get(self._paths[int(factor)])

    def __iter__(self):
        return iter(self._paths)

    def __len__(self):
        return len(self._paths)

    def __contains__(self, factor):
        try:
            return int(factor) in self._paths
        except (TypeError, ValueError):
            return False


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


_EMPTY = object()   # MapSource._plan: the crop overlaps this map but no output pixel samples it

_U8_LUT = np.concatenate([[0.0], (np.arange(1, 256) - 1) / 254]).astype(np.float32)   # pyramid uint8 -> [0, 1]


class MapSource:
    """One GeoTIFF of /data/map plus its stretch and (optional) pyramid.

    GeoTIFF handles are opened lazily through an optional per-MapSet LRU (`_lru`) so multi-scene 10,000 km2 maps
    never exhaust Linux's default `ulimit -n = 1024` across concurrent render threads.
    """

    def __init__(self, path, stretch=None, pyramid=None, pyramid_in_ram=None, _lru=None, _meta=None, _pyr_lru=None):
        self.path = path
        self.pyramid_paths = dict(pyramid or {})
        self._lru = _lru
        self._pyr_lru = _pyr_lru
        self._own_ds = None
        if _meta is not None:
            (self.width, self.height, self.bands, self.alpha_idx, self.nodata,
             self.crs, self.inv, self.bounds_wgs84, self.stretch) = _meta
        else:
            with rasterio.open(path) as ds:
                self.width = int(ds.width)
                self.height = int(ds.height)
                self.bands = grey_bands(ds)
                self.alpha_idx = alpha_band(ds)
                self.nodata = ds.nodata
                self.crs = ds.crs
                self.inv = ~ds.transform
                w, s, e, n = transform_bounds(self.crs, geo.WGS84, *ds.bounds, densify_pts=21)
                self.bounds_wgs84 = (w, s, e, n)
                self.stretch = stretch or compute_stretch(ds, self.bands, self.nodata, alpha_idx=self.alpha_idx)
        use_ram = settings.PYRAMID_IN_RAM if pyramid_in_ram is None else bool(pyramid_in_ram)
        self.pyramid_in_ram = use_ram
        valid_pyr = {int(f): p for f, p in (pyramid or {}).items() if os.path.isfile(p)}
        self._valid_pyramid_paths = valid_pyr
        if use_ram:
            self.pyramid = {}  # factor -> (H/f, W/f) uint8 in RAM; 0 = no data, 1..255 = 0..1
            for f, p in valid_pyr.items():
                # the same bytes, read once at start-up: a render never waits on a page fault into the file
                # (Orin: single NVMe reads stalled 20-24 s inside the pyramid memmap, sd/hostmem.py)
                self.pyramid[f] = np.load(p)
                from .hostmem import drop_file_cache
                drop_file_cache([p])                 # the copy in RAM replaces the page-cache copy
        else:
            if self._pyr_lru is None:
                self._pyr_lru = _PyramidLRU()
            self.pyramid = _LazyPyramid(valid_pyr, self._pyr_lru)

    @property
    def ds(self):
        if self._lru is not None:
            return self._lru.get(self.path)
        if self._own_ds is None or self._own_ds.closed:
            self._own_ds = rasterio.open(self.path)
        return self._own_ds

    def _meta_tuple(self):
        return (self.width, self.height, self.bands, self.alpha_idx, self.nodata,
                self.crs, self.inv, self.bounds_wgs84, self.stretch)

    # -- reading -----------------------------------------------------------
    def _native(self, c0, r0, c1, r1, q):
        """Grey float [0,1] + valid of native window [c0,c1) x [r0,r1), decimated by integer q."""
        ds = self.ds
        win = Window(c0, r0, c1 - c0, r1 - r0)
        oh, ow = max(1, math.ceil((r1 - r0) / q)), max(1, math.ceil((c1 - c0) / q))
        resamp = Resampling.average if q > 1 else Resampling.nearest
        data = ds.read(self.bands, window=win, out_shape=(len(self.bands), oh, ow), resampling=resamp).astype(np.float32)
        valid = np.isfinite(data[0])
        if self.nodata is not None:
            if np.isfinite(self.nodata):
                valid &= data[0] != float(self.nodata)
        elif self.alpha_idx is not None:
            a = ds.read(self.alpha_idx, window=win, out_shape=(oh, ow), resampling=Resampling.nearest)
            valid &= a > 0
        else:
            valid &= data[0] != 0
        grey = data[0] if len(self.bands) == 1 else data.mean(axis=0)
        lo, hi = self.stretch
        img = np.clip((grey - lo) / (hi - lo), 0, 1)
        img[~valid] = 0
        return img, valid, (c1 - c0) / ow, (r1 - r0) / oh

    def render(self, lat0, lon0, gsd, w, h):
        """Crop (h, w) at gsd m/px centred on (lat0, lon0); (None, None) if it misses this map."""
        plan = self._plan(lat0, lon0, gsd, w, h)
        if plan is None:
            return None, None
        img = np.zeros((h, w), np.float32)
        cov_ok = np.zeros((h, w), bool)
        if plan is _EMPTY:
            return img, cov_ok
        raster, mx, my, (v0, v1), (u0, u1) = plan
        if raster[0] == "u8":
            src, valid = _U8_LUT[raster[1]], raster[1] > 0
        else:
            src, valid = raster[1], raster[2]
        map_x = _interp_grid(mx, h, w, (v0, v1), (u0, u1))
        map_y = _interp_grid(my, h, w, (v0, v1), (u0, u1))
        img[v0:v1, u0:u1] = cv2.remap(src, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                                      borderValue=0)
        cov = cv2.remap(valid.astype(np.float32), map_x, map_y, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        cov_ok[v0:v1, u0:u1] = cov >= 0.999
        return img, cov_ok

    def _plan(self, lat0, lon0, gsd, w, h):
        """render()'s geometry and source raster, shared with MapSet.render_gpu: None if the crop misses this map,
        _EMPTY if no output pixel samples it, else (raster, mx, my, (v0, v1), (u0, u1)): raster ("u8", pyramid block)
        or ("f32", src, valid) from the GeoTIFF; mx, my the (CTRL, CTRL) source-pixel grid; the output window."""
        u = np.linspace(0, w - 1, CTRL)
        v = np.linspace(0, h - 1, CTRL)
        uu, vv = np.meshgrid(u, v)
        east = (uu + 0.5 - w / 2) * gsd
        north = (h / 2 - vv - 0.5) * gsd
        x, y = geo.local_to_crs(east, north, lat0, lon0, self.crs)
        col, row = self.inv * (np.asarray(x), np.asarray(y))  # continuous, pixel centre at k + 0.5
        cmin, cmax, rmin, rmax = col.min(), col.max(), row.min(), row.max()
        if cmax < 0 or rmax < 0 or cmin > self.width or rmin > self.height:
            return None
        # native source pixels per output pixel
        s = max(float(np.hypot(col[0, -1] - col[0, 0], row[0, -1] - row[0, 0])) / max(w - 1, 1), 1e-9)
        c0, r0 = max(0, int(math.floor(cmin)) - 2), max(0, int(math.floor(rmin)) - 2)
        c1, r1 = min(self.width, int(math.ceil(cmax)) + 3), min(self.height, int(math.ceil(rmax)) + 3)
        if c1 <= c0 or r1 <= r0:
            return None
        factors = [f for f in self.pyramid if f <= s]
        if s > settings.MAX_NATIVE_DECIMATION + 1 and factors:
            f = max(factors)
            p = self.pyramid[f]
            pc0, pr0 = c0 // f, r0 // f
            pc1, pr1 = min(p.shape[1], -(-c1 // f)), min(p.shape[0], -(-r1 // f))
            block = np.asarray(p[pr0:pr1, pc0:pc1])
            raster = ("u8", block)
            mx = (col / f - pc0 - 0.5)
            my = (row / f - pr0 - 0.5)
        else:
            q = int(min(settings.MAX_NATIVE_DECIMATION, max(1, math.floor(s))))
            with diag.Read("gdal", (os.path.basename(os.path.dirname(self.path)), c1 - c0, r1 - r0, q)):
                src, valid, sx, sy = self._native(c0, r0, c1, r1, q)
            raster = ("f32", src, valid)
            mx = (col - c0) / sx - 0.5
            my = (row - r0) / sy - 0.5
        # only the output window this file can cover: control points that land inside the source block, plus one
        # control cell around them (the mapping is smooth between control points); the rest stays 0 / invalid.
        # A control point counts as inside when it is within one control cell (in source pixels) of the block, so
        # every output pixel that samples the block lies in a cell with an inside corner.
        sh, sw = raster[1].shape
        cell = 2 + max(float(np.abs(np.diff(mx, axis=1)).max()), float(np.abs(np.diff(my, axis=0)).max()),
                       float(np.abs(np.diff(mx, axis=0)).max()), float(np.abs(np.diff(my, axis=1)).max()))
        inside = (mx > -cell) & (mx < sw + cell) & (my > -cell) & (my < sh + cell)
        if not inside.any():
            return _EMPTY
        ii, jj = np.nonzero(inside)
        cu, cv_ = np.linspace(0, w - 1, CTRL), np.linspace(0, h - 1, CTRL)
        u0 = int(math.floor(cu[max(jj.min() - 1, 0)]))
        u1 = int(math.ceil(cu[min(jj.max() + 1, CTRL - 1)])) + 1
        v0 = int(math.floor(cv_[max(ii.min() - 1, 0)]))
        v1 = int(math.ceil(cv_[min(ii.max() + 1, CTRL - 1)])) + 1
        return raster, mx, my, (v0, v1), (u0, u1)


class MapSet:
    """All map files. Crops that cross files are filled from the next file where the first has no data."""

    def __init__(self, sources, max_open_files=32, _lru=None, _pyr_lru=None):
        self.sources = sources
        if _lru is None:
            existing = next((s._lru for s in self.sources if s._lru is not None), None)
            _lru = existing if existing is not None else _DatasetLRU(max_open=max_open_files)
        self._lru = _lru
        if _pyr_lru is None:
            existing_p = next((s._pyr_lru for s in self.sources if s._pyr_lru is not None), None)
            _pyr_lru = existing_p if existing_p is not None else _PyramidLRU()
        self._pyr_lru = _pyr_lru
        for s in self.sources:
            if s._lru is None:
                s._lru = self._lru
            if not getattr(s, "pyramid_in_ram", False) and s._pyr_lru is None:
                s._pyr_lru = self._pyr_lru

    def drop_page_cache(self):
        """Drop the map files' pages from the kernel's page cache (sd/hostmem.py, MAP_PAGECACHE_DROP)."""
        from .hostmem import drop_file_cache
        drop_file_cache([s.path for s in self.sources])

    def madvise_drop_pyramids(self):
        """Unmap clean PTEs of any open pyramid memmaps before posix_fadvise so Linux actually reclaims pages."""
        return self._pyr_lru.madvise_dontneed() if self._pyr_lru is not None else 0

    def mmap_pyramid_paths(self):
        """Paths of all memmapped (not RAM-loaded) pyramid .npy files across all sources."""
        out = []
        for s in self.sources:
            if not getattr(s, "pyramid_in_ram", False):
                for p in s.pyramid_paths.values():
                    if os.path.isfile(p):
                        out.append(p)
        return out

    def clone(self):
        """The same maps through a fresh thread-private dataset + pyramid LRU (rasterio handles and evictable
        memmap LRUs must not be mutated across threads); RAM-loaded pyramids and cached scene metadata are shared."""
        lru = _DatasetLRU(max_open=self._lru.max_open)
        pyr_lru = _PyramidLRU(max_open=min(64, self._pyr_lru.max_open if self._pyr_lru else 64))
        out = []
        for s in self.sources:
            c = MapSource(s.path, s.stretch, pyramid_in_ram=s.pyramid_in_ram, _lru=lru, _meta=s._meta_tuple(),
                          _pyr_lru=pyr_lru)
            c.pyramid_paths = s.pyramid_paths
            c._valid_pyramid_paths = getattr(s, "_valid_pyramid_paths", {})
            if s.pyramid_in_ram:
                c.pyramid = s.pyramid
            else:
                c.pyramid = _LazyPyramid(c._valid_pyramid_paths, pyr_lru)
            out.append(c)
        return MapSet(out, max_open_files=self._lru.max_open, _lru=lru, _pyr_lru=pyr_lru)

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
        max_open = int(getattr(settings, "MAP_MAX_OPEN_FILES", 32))
        max_pyr_open = int(getattr(settings, "PYRAMID_MAX_OPEN_FILES", 128))
        lru = _DatasetLRU(max_open=max_open)
        pyr_lru = _PyramidLRU(max_open=max_pyr_open)
        out = []
        for m, pyr in zip(index["maps"], pyrs):
            out.append(MapSource(os.path.join(map_dir, m["file"]), tuple(m["stretch"]), pyr,
                                 pyramid_in_ram=use_ram, _lru=lru, _pyr_lru=pyr_lru))
        return cls(out, max_open_files=max_open, _lru=lru, _pyr_lru=pyr_lru)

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

    def render_gpu(self, lat0, lon0, gsd, w, h, device):
        """render() on the GPU (sd/kernels render_window, settings.KERNELS["render"]): (img float32 (h, w), valid bool
        (h, w)) as CUDA tensors, bit-identical to render() (tests/test_kernels_render.py). Per map file only the
        17 x 17 geometry and T = Ay @ grid (the same numpy product as _interp_grid's first) run on the CPU."""
        with diag.Read("render", (round(float(gsd), 3), w, h)):
            return self._render_gpu(lat0, lon0, gsd, w, h, device)

    def _render_gpu(self, lat0, lon0, gsd, w, h, device):
        import torch
        from . import kernels
        ops = kernels.load()
        lut, tab = _gpu_tables(device)
        img = torch.zeros((h, w), dtype=torch.float32, device=device)
        valid = torch.zeros((h, w), dtype=torch.bool, device=device)
        half_m = 0.5 * math.hypot(w, h) * gsd
        m_lat, m_lon = geo.m_per_deg(lat0)
        dlat, dlon = half_m / m_lat, half_m / m_lon
        t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(device)  # noqa: E731
        for src in self.sources:
            bw, bs, be, bn = src.bounds_wgs84
            if lon0 + dlon < bw or lon0 - dlon > be or lat0 + dlat < bs or lat0 - dlat > bn:
                continue
            plan = src._plan(lat0, lon0, gsd, w, h)
            if plan is None or plan is _EMPTY:       # render(): None, or all-invalid -> takes nothing
                continue
            raster, mx, my, (v0, v1), (u0, u1) = plan
            Ay = _interp_weights(h, v0, v1)
            k0, aw, _ = _interp_cols(w, u0, u1)
            Tx = Ay @ np.asarray(mx, np.float64)
            Ty = Ay @ np.asarray(my, np.float64)
            if raster[0] == "u8":
                s_t, v_t = t(raster[1]), None
            else:
                s_t, v_t = t(np.asarray(raster[1], np.float32)), t(np.asarray(raster[2], np.uint8))
            ops.render_window(t(Tx), t(Ty), t(k0), t(aw), s_t, v_t, lut, tab, img, valid, v0, u0,
                              RENDER_IMODE, RENDER_RMODE, None)
        return img, valid


# sd/kernels/csrc/render.cu rounding modes, chosen by experiment (tests/test_kernels_render.py, inside
# team4389:mid2-scipy, OpenCV 4.10 aarch64, 20 map-file windows of 6 real DSMAC discs): every interpolation mode
# reproduces _interp_grid on 100 % of pixels; only rmode 2, fma(S3,w3, fma(S2,w2, fma(S0,w0, S1*w1))), reproduces
# cv2.remap's image on 100 % (the others 80-96 %); the validity remap matches under every mode (exact products).
RENDER_IMODE = 0
RENDER_RMODE = 2


def _interp_cols(n, lo=0, hi=None):
    """_interp_weights(n, lo, hi)'s two non-zero columns per row: (k0 int32 (m,), weights float64 (m, 2)), the
    same expressions (x0 = min(int(x), CTRL - 2); weights 1 - fx at k0, fx at k0 + 1)."""
    A = _interp_weights(n, lo, hi)
    hi = n if hi is None else hi
    x0 = np.minimum(np.linspace(0, CTRL - 1, n)[lo:hi].astype(int), CTRL - 2)
    r = np.arange(len(x0))
    return x0.astype(np.int32), np.stack([A[r, x0], A[r, x0 + 1]], 1), A


_GPU_TABLES = {}
_GPU_TABLES_LOCK = threading.Lock()


def _gpu_tables(device):
    """(LUT uint8 -> [0, 1], OpenCV's 32 x 32 bilinear weight table) on `device`. The table is OpenCV's
    initInterTab2D(INTER_LINEAR) for float: (1 - fy, fy) x (1 - fx, fx), f = i / 32 (all exact in float32)."""
    import torch
    key = str(device)
    tbl = _GPU_TABLES.get(key)
    if tbl is not None:
        return tbl
    with _GPU_TABLES_LOCK:
        tbl = _GPU_TABLES.get(key)
        if tbl is None:
            f = np.arange(32, dtype=np.float32) * np.float32(1 / 32)
            c = np.stack([np.float32(1) - f, f], 1)                                   # (32, 2)
            tab = (c[:, None, :, None] * c[None, :, None, :]).astype(np.float32)      # (fy, fx, ky, kx)
            tbl = (torch.from_numpy(_U8_LUT.copy()).to(device), torch.from_numpy(tab.reshape(-1)).to(device))
            _GPU_TABLES[key] = tbl
    return tbl


def compute_stretch(ds, bands, nodata, percentiles=None, alpha_idx=None):
    """Global (lo, hi) of the grey channel from a <= 4096 px decimated read."""
    lo_p, hi_p = percentiles or settings.STRETCH_PERCENTILES
    scale = min(1.0, 4096 / max(ds.width, ds.height))
    oh, ow = max(1, int(ds.height * scale)), max(1, int(ds.width * scale))
    small = ds.read(bands, out_shape=(len(bands), oh, ow), resampling=Resampling.nearest).astype(np.float64)
    valid = np.isfinite(small[0])
    if nodata is not None:
        if np.isfinite(nodata):
            valid &= small[0] != float(nodata)
    elif alpha_idx is not None:
        a = ds.read(alpha_idx, out_shape=(oh, ow), resampling=Resampling.nearest)
        valid &= a > 0
    else:
        valid &= small[0] != 0
    grey = small.mean(axis=0)[valid]
    if grey.size == 0:
        raise ValueError(f"{ds.name}: no valid pixels")
    lo, hi = np.percentile(grey, [lo_p, hi_p])
    return float(lo), float(hi if hi > lo else lo + 1)


def load_index(preprocess_dir=None):
    with open(os.path.join(preprocess_dir or settings.PREPROCESS_DIR, "index.json")) as f:
        return json.load(f)
