"""Standalone parallel raster operations, geodesy, and MapSet reader.

Zero dependency on mid-term submission/code/:
  - DEM auto-separation (excludes DEMs from satellite indexing, copies into <out_dir>/dem/)
  - Parallel lossless tiled 256x256 DEFLATE copy (1024-row strips, low per-worker RAM)
  - Parallel 2-step hierarchical uint8 overview pyramid (d4..d256 default; optional d2)
  - Self-contained north-up metric MapSource / MapSet renderer for tile extraction
"""
from __future__ import annotations

import glob
import json
import math
import multiprocessing as mp
import os
import re
import shutil
import threading
import time
from collections import OrderedDict
from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache

import cv2
import numpy as np
import rasterio
from pyproj import CRS, Transformer
from rasterio.enums import ColorInterp, Resampling
from rasterio.warp import transform_bounds
from rasterio.windows import Window

MAP_EXTS = (".tif", ".tiff", ".TIF", ".TIFF", ".jp2", ".vrt")
DEFAULT_PYRAMID_FACTORS = (4, 8, 16, 32, 64, 128, 256)
STRETCH_PERCENTILES = (2.0, 98.0)
MAX_NATIVE_DECIMATION = 3
CTRL = 17

WGS84 = CRS.from_epsg(4326)
_A, _F = 6378137.0, 1.0 / 298.257223563
_E2 = _F * (2.0 - _F)
_TLS = threading.local()
_U8_LUT = np.concatenate([[0.0], (np.arange(1, 256) - 1) / 254.0]).astype(np.float32)
_DEM_NAME_RE = re.compile(
    r"(?:^|[_\-/])(dem|dsm|dtm|glo30|srtm|copernicus_dsm|alos|aw3d|aster|nasadem|elev|elevation)(?:[_\-.]|$)",
    re.IGNORECASE,
)


# ---- geodesy -------------------------------------------------------------------------------------

def m_per_deg(lat_deg):
    """(metres per degree lat, metres per degree lon) on WGS84 at lat_deg."""
    s = math.sin(math.radians(lat_deg))
    w = 1.0 - _E2 * s * s
    m_lat = math.pi / 180.0 * _A * (1.0 - _E2) / (w ** 1.5)
    m_lon = math.pi / 180.0 * _A * math.cos(math.radians(lat_deg)) / math.sqrt(w)
    return m_lat, m_lon


def _radii(lat0):
    sl = math.sin(math.radians(lat0))
    w = 1.0 - _E2 * sl * sl
    return _A * (1.0 - _E2) / (w ** 1.5), _A / math.sqrt(w)


def local_to_latlon(east, north, lat0, lon0):
    """Azimuthal-equidistant local metres (east, north) -> WGS84 (lat, lon) degrees."""
    M, N = _radii(lat0)
    x = np.asarray(east, np.float64) / N
    y = np.asarray(north, np.float64) / M
    c = np.hypot(x, y)
    p0 = math.radians(lat0)
    sc, cc = np.sin(c), np.cos(c)
    with np.errstate(invalid="ignore", divide="ignore"):
        lat = np.arcsin(np.clip(cc * math.sin(p0) + np.where(c > 0, y * sc * math.cos(p0) / c, 0.0), -1.0, 1.0))
        lon = math.radians(lon0) + np.arctan2(x * sc, c * math.cos(p0) * cc - y * math.sin(p0) * sc)
    lat, lon = np.degrees(lat), np.degrees(lon)
    if np.ndim(east) == 0 and np.ndim(north) == 0:
        return float(lat), float(lon)
    return lat, lon


def local_to_crs(east, north, lat0, lon0, crs):
    cache = getattr(_TLS, "transformers", None)
    if cache is None:
        cache = _TLS.transformers = {}
    key = (WGS84.srs, CRS(crs).srs)
    tf = cache.get(key)
    if tf is None:
        tf = cache[key] = Transformer.from_crs(WGS84, CRS(crs), always_xy=True)
    lat, lon = local_to_latlon(east, north, lat0, lon0)
    return tf.transform(lon, lat)


# ---- map reader (standalone MapSource / MapSet) --------------------------------------------------

def grey_bands(ds):
    """1-based band indexes averaged into one grey channel (handles 1-band, 2-band Gray+Alpha, RGB, multispectral)."""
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


@lru_cache(maxsize=64)
def _interp_weights(n, lo=0, hi=None):
    hi = n if hi is None else hi
    xs = np.linspace(0, CTRL - 1, n)[lo:hi]
    x0 = np.minimum(xs.astype(int), CTRL - 2)
    fx = xs - x0
    A = np.zeros((len(xs), CTRL))
    A[np.arange(len(xs)), x0] = 1.0 - fx
    A[np.arange(len(xs)), x0 + 1] = fx
    return A


def _interp_grid(g, h, w, rows=(0, None), cols=(0, None)):
    return (_interp_weights(h, *rows) @ np.asarray(g, np.float64) @ _interp_weights(w, *cols).T).astype(np.float32)


class _DatasetLRU:
    """Bounded per-process LRU of open rasterio handles to avoid EMFILE on large multi-scene maps."""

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
    """Bounded LRU of memmapped uint8 pyramid .npy arrays to prevent EMFILE on >= 115-scene maps."""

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
    """Dict-like factor -> np.memmap view backed by _PyramidLRU (0 open FDs until accessed)."""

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


class MapSource:
    """One GeoTIFF plus its global stretch and optional uint8 pyramid memmaps (lazy LRU handle)."""

    def __init__(self, path, stretch, pyramid=None, _lru=None, _pyr_lru=None):
        self.path = path
        self._lru = _lru
        self._pyr_lru = _pyr_lru
        self._own_ds = None
        with rasterio.open(path) as ds:
            self.width = int(ds.width)
            self.height = int(ds.height)
            self.bands = grey_bands(ds)
            self.alpha_idx = alpha_band(ds)
            self.nodata = ds.nodata
            self.crs = ds.crs
            self.inv = ~ds.transform
            self.bounds_wgs84 = tuple(transform_bounds(self.crs, WGS84, *ds.bounds, densify_pts=21))
        self.stretch = tuple(stretch)
        valid_pyr = {int(f): p for f, p in (pyramid or {}).items() if os.path.isfile(p)}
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

    def _native(self, c0, r0, c1, r1, q):
        ds = self.ds
        win = Window(c0, r0, c1 - c0, r1 - r0)
        oh, ow = max(1, math.ceil((r1 - r0) / q)), max(1, math.ceil((c1 - c0) / q))
        data = ds.read(
            self.bands,
            window=win,
            out_shape=(len(self.bands), oh, ow),
            resampling=Resampling.average if q > 1 else Resampling.nearest,
        ).astype(np.float32)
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
        img = np.clip((grey - lo) / (hi - lo), 0.0, 1.0)
        img[~valid] = 0.0
        return img, valid, (c1 - c0) / ow, (r1 - r0) / oh

    def render(self, lat0, lon0, gsd, w, h):
        u = np.linspace(0, w - 1, CTRL)
        v = np.linspace(0, h - 1, CTRL)
        uu, vv = np.meshgrid(u, v)
        east = (uu + 0.5 - w / 2.0) * gsd
        north = (h / 2.0 - vv - 0.5) * gsd
        x, y = local_to_crs(east, north, lat0, lon0, self.crs)
        col, row = self.inv * (np.asarray(x), np.asarray(y))
        cmin, cmax, rmin, rmax = col.min(), col.max(), row.min(), row.max()
        if cmax < 0 or rmax < 0 or cmin > self.width or rmin > self.height:
            return None, None
        s = max(float(np.hypot(col[0, -1] - col[0, 0], row[0, -1] - row[0, 0])) / max(w - 1, 1), 1e-9)
        c0, r0 = max(0, int(math.floor(cmin)) - 2), max(0, int(math.floor(rmin)) - 2)
        c1, r1 = min(self.width, int(math.ceil(cmax)) + 3), min(self.height, int(math.ceil(rmax)) + 3)
        if c1 <= c0 or r1 <= r0:
            return None, None
        factors = [f for f in self.pyramid if f <= s]
        if s > MAX_NATIVE_DECIMATION + 1 and factors:
            f = max(factors)
            p = self.pyramid[f]
            pc0, pr0 = c0 // f, r0 // f
            pc1, pr1 = min(p.shape[1], -(-c1 // f)), min(p.shape[0], -(-r1 // f))
            block = np.asarray(p[pr0:pr1, pc0:pc1])
            src = _U8_LUT[block]
            valid = block > 0
            mx = col / f - pc0 - 0.5
            my = row / f - pr0 - 0.5
        else:
            q = int(min(MAX_NATIVE_DECIMATION, max(1, math.floor(s))))
            src, valid, sx, sy = self._native(c0, r0, c1, r1, q)
            mx = (col - c0) / sx - 0.5
            my = (row - r0) / sy - 0.5

        sh, sw = src.shape
        cell = 2.0 + max(
            float(np.abs(np.diff(mx, axis=1)).max()),
            float(np.abs(np.diff(my, axis=0)).max()),
            float(np.abs(np.diff(mx, axis=0)).max()),
            float(np.abs(np.diff(my, axis=1)).max()),
        )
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
        img[v0:v1, u0:u1] = cv2.remap(src, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        cov = cv2.remap(
            valid.astype(np.float32), map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0
        )
        cov_ok[v0:v1, u0:u1] = cov >= 0.999
        return img, cov_ok


class MapSet:
    """Collection of MapSource rasters with north-up metric rendering across scene seams."""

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
            if s._pyr_lru is None:
                s._pyr_lru = self._pyr_lru

    @classmethod
    def from_index(cls, index, map_dir, preprocess_dir, max_open_files=32, max_pyr_open=128):
        lru = _DatasetLRU(max_open=max_open_files)
        pyr_lru = _PyramidLRU(max_open=max_pyr_open)
        out = []
        for m in index["maps"]:
            pyr = {f: os.path.join(preprocess_dir, p) for f, p in m.get("pyramid", {}).items()}
            out.append(MapSource(os.path.join(map_dir, m["file"]), m["stretch"], pyr, _lru=lru, _pyr_lru=pyr_lru))
        return cls(out, max_open_files=max_open_files, _lru=lru, _pyr_lru=pyr_lru)

    def render(self, lat0, lon0, gsd, w, h):
        img = np.zeros((h, w), np.float32)
        valid = np.zeros((h, w), bool)
        half_m = 0.5 * math.hypot(w, h) * gsd
        m_lat, m_lon = m_per_deg(lat0)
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


# ---- OS page cache, discovery, DEM copy, DEFLATE copy, 2-step pyramid ----------------------------

def drop_page_cache(*paths):
    """Best-effort Linux page-cache eviction so large raster/memmap writes do not hoard RAM."""
    for p in paths:
        try:
            fd = os.open(p, os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
        except (OSError, AttributeError):
            pass


def is_dem_raster(path, ds):
    """Heuristic distinguishing elevation DEM rasters (EPSG:4326 or projected, float or int16) from imagery."""
    if _DEM_NAME_RE.search(os.path.basename(path)):
        return True
    tags_s = " ".join(f"{k}={v}" for k, v in (ds.tags() or {}).items())
    if tags_s and _DEM_NAME_RE.search(tags_s):
        return True
    if ds.count == 1 and ds.dtypes[0] in ("int16", "float32", "float64") and ds.crs is not None:
        rx, ry = abs(ds.res[0]), abs(ds.res[1])
        if ds.crs.is_geographic and 1e-4 <= rx <= 5e-3 and 1e-4 <= ry <= 5e-3:
            return True
        if ds.crs.is_projected and 10.0 <= rx <= 500.0 and 10.0 <= ry <= 500.0:
            return True
    return False


_SCENE_DATE_RE = re.compile(r"(?:^|[_\-/])(20\d{6})(?:[_\-/.]|$)")


def _load_scenes_index_dates(raw_dir):
    """Optional folder -> YYYYMMDD int from raw_dir/scenes_index.csv (e.g. Cartosat '16-Mar-2024')."""
    import csv
    from datetime import datetime
    p = os.path.join(raw_dir, "scenes_index.csv")
    if not os.path.isfile(p):
        return {}
    out = {}
    try:
        with open(p, newline="") as f:
            for row in csv.DictReader(f):
                folder = (row.get("folder") or "").strip()
                dt_s = (row.get("date_of_pass") or row.get("date") or "").strip()
                if not folder or not dt_s:
                    continue
                for fmt in ("%d-%b-%Y", "%Y-%m-%d", "%Y%m%d", "%d/%m/%Y"):
                    try:
                        out[folder] = int(datetime.strptime(dt_s, fmt).strftime("%Y%m%d"))
                        break
                    except ValueError:
                        pass
    except Exception:
        return {}
    return out


def _scene_sort_key(rel_path, folder_dates=None):
    """Order newer satellite scenes first (from YYYYMMDD in path or scenes_index.csv); alphabetical otherwise."""
    m = _SCENE_DATE_RE.search(rel_path)
    if m:
        return (-int(m.group(1)), rel_path)
    if folder_dates:
        top = rel_path.replace("\\", "/").split("/", 1)[0]
        if top in folder_dates:
            return (-folder_dates[top], rel_path)
    return (0, rel_path)


def discover_rasters(raw_dir, dem_dir=None):
    """Return (sat_rel_paths, dem_abs_paths) under raw_dir (+ optional dem_dir).
    Satellite scenes with YYYYMMDD dates (or scenes_index.csv) are ordered newest-first so fresher imagery wins overlaps."""
    sat_files, dem_files = [], []
    seen_dem = set()
    for p in sorted(glob.glob(os.path.join(raw_dir, "**", "*"), recursive=True)):
        if not (os.path.isfile(p) and p.endswith(MAP_EXTS)):
            continue
        try:
            with rasterio.open(p) as ds:
                if ds.crs is None:
                    continue
                if is_dem_raster(p, ds):
                    ap = os.path.abspath(p)
                    if ap not in seen_dem:
                        dem_files.append(ap)
                        seen_dem.add(ap)
                else:
                    sat_files.append(os.path.relpath(p, raw_dir))
        except rasterio.errors.RasterioIOError:
            pass
    folder_dates = _load_scenes_index_dates(raw_dir)
    sat_files.sort(key=lambda r: _scene_sort_key(r, folder_dates))

    if dem_dir and os.path.isdir(dem_dir):
        for p in sorted(glob.glob(os.path.join(dem_dir, "**", "*"), recursive=True)):
            if not (os.path.isfile(p) and p.endswith(MAP_EXTS)):
                continue
            try:
                with rasterio.open(p) as ds:
                    if ds.crs is None:
                        continue
                    ap = os.path.abspath(p)
                    if ap not in seen_dem:
                        dem_files.append(ap)
                        seen_dem.add(ap)
            except rasterio.errors.RasterioIOError:
                pass
    return sat_files, dem_files


def copy_dems(dem_files, dem_out_dir, log=print):
    """Copy DEM tiles into <out_dir>/dem/ and return index metadata entries."""
    if not dem_files:
        return []
    os.makedirs(dem_out_dir, exist_ok=True)
    entries = []
    for src in dem_files:
        name = os.path.basename(src)
        dst = os.path.join(dem_out_dir, name)
        if not (os.path.isfile(dst) and os.path.getsize(dst) == os.path.getsize(src)):
            tmp = dst + ".part"
            shutil.copy2(src, tmp)
            os.replace(tmp, dst)
        with rasterio.open(dst) as ds:
            bounds = list(transform_bounds(ds.crs, WGS84, *ds.bounds, densify_pts=11))
            entries.append({
                "file": os.path.join("dem", name),
                "shape": [int(ds.height), int(ds.width)],
                "crs": str(ds.crs),
                "bounds_wgs84": [round(float(x), 6) for x in bounds],
                "size_bytes": int(os.path.getsize(dst)),
            })
        log(f"  DEM {name}: {os.path.getsize(dst) / 2**20:.1f} MiB")
    return entries


def _copy_one_raster(job):
    """Lossless tiled 256x256 DEFLATE copy using 1024-row strips to cap per-worker RAM (~450 MB)."""
    src, dst, strip_rows = job
    os.environ["GDAL_CACHEMAX"] = "256"
    t = time.time()
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.isfile(dst):
        try:
            with rasterio.open(src) as s, rasterio.open(dst) as d:
                if (d.width, d.height, d.count, d.dtypes) == (s.width, s.height, s.count, s.dtypes):
                    return os.path.basename(dst), 0.0, os.path.getsize(src), os.path.getsize(dst), True
        except rasterio.errors.RasterioIOError:
            pass
    part = dst + ".part"
    with rasterio.open(src) as s:
        p = s.profile.copy()
        pred = 3 if np.issubdtype(np.dtype(s.dtypes[0]), np.floating) else 2
        p.update(
            driver="GTiff",
            tiled=True,
            blockxsize=256,
            blockysize=256,
            compress="deflate",
            predictor=pred,
            zlevel=6,
            BIGTIFF="YES",
        )
        with rasterio.open(part, "w", **p) as d:
            for r in range(0, s.height, strip_rows):
                w = Window(0, r, s.width, min(strip_rows, s.height - r))
                d.write(s.read(window=w), window=w)
    os.replace(part, dst)
    drop_page_cache(src, dst)
    return os.path.basename(dst), time.time() - t, os.path.getsize(src), os.path.getsize(dst), False


def copy_rasters(sat_files, raw_dir, map_out_dir, workers=8, strip_rows=1024, log=print):
    """Parallel lossless DEFLATE copy of every satellite raster into map_out_dir."""
    jobs = [
        (os.path.join(raw_dir, rel), os.path.join(map_out_dir, os.path.splitext(rel)[0] + ".tif"), strip_rows)
        for rel in sat_files
    ]
    n_workers = max(1, min(len(jobs), int(workers), os.cpu_count() or 1))
    t = time.time()
    raw_tot, comp_tot = 0, 0
    with ProcessPoolExecutor(n_workers, mp_context=mp.get_context("spawn")) as ex:
        for name, dt, a, b, skipped in ex.map(_copy_one_raster, jobs):
            raw_tot += a
            comp_tot += b
            tag = "skipped (valid)" if skipped else f"{dt:.0f} s"
            ratio = a / max(b, 1)
            log(f"  map copy {name}: {a / 2**30:.2f} -> {b / 2**30:.2f} GiB ({ratio:.2f}x, {tag})")
    log(
        f"map copy: {len(jobs)} raster(s), {raw_tot / 2**30:.2f} -> {comp_tot / 2**30:.2f} GiB "
        f"({raw_tot / max(comp_tot, 1):.2f}x) in {time.time() - t:.0f} s"
    )
    return [os.path.splitext(rel)[0] + ".tif" for rel in sat_files]


def sampled_stretch(ds, bands, nodata, grid=8, win=512, alpha_idx=None):
    """2-98 % global stretch sampled across an 8x8 grid of 512x512 windows (with full-scene decimated fallback)."""
    a_idx = alpha_band(ds) if alpha_idx is None else alpha_idx

    def _valid(d, w=None, oh_ow=None):
        m = np.isfinite(d[0])
        if nodata is not None:
            if np.isfinite(nodata):
                m &= d[0] != float(nodata)
        elif a_idx is not None:
            kw = {"window": w} if w is not None else {}
            if oh_ow is not None:
                kw["out_shape"] = oh_ow
                kw["resampling"] = Resampling.nearest
            m &= ds.read(a_idx, **kw) > 0
        else:
            m &= d[0] != 0
        return m

    vals = []
    for r in np.linspace(0, max(0, ds.height - win), grid).astype(int):
        for c in np.linspace(0, max(0, ds.width - win), grid).astype(int):
            w = Window(int(c), int(r), min(win, ds.width), min(win, ds.height))
            d = ds.read(bands, window=w).astype(np.float64)
            m = _valid(d, w=w)
            if m.any():
                vals.append(d.mean(0)[m][::4])
    v = np.concatenate(vals) if vals else np.empty(0, dtype=np.float64)
    if v.size < 1000:
        # Thin rotated swaths can miss the 8x8 sample grid: fall back to a <= 4096 px decimated full-scene read.
        scale = min(1.0, 4096.0 / max(1, max(ds.width, ds.height)))
        oh, ow = max(1, int(ds.height * scale)), max(1, int(ds.width * scale))
        d = ds.read(bands, out_shape=(len(bands), oh, ow), resampling=Resampling.nearest).astype(np.float64)
        m = _valid(d, oh_ow=(oh, ow))
        v = d.mean(0)[m]
    if v.size == 0:
        raise ValueError(f"{ds.name}: no valid pixels in the stretch sample")
    lo, hi = np.percentile(v, STRETCH_PERCENTILES)
    return float(lo), float(hi if hi > lo else lo + 1)


def _validate_power_of_two_factors(factors):
    fs = sorted(set(int(f) for f in factors))
    if not fs:
        raise ValueError("pyramid factors cannot be empty")
    for f in fs:
        if f < 2 or (f & (f - 1)) != 0:
            raise ValueError(f"pyramid factor {f} must be a power of 2 >= 2")
    return tuple(fs)


def _build_one_pyramid(job):
    """Build power-of-2 uint8 pyramid for one scene via 2-step hierarchical pooling from uncompressed raw."""
    idx, raw_path, stored_rel, pyr_dir, factors, strip, chunk = job
    os.environ["GDAL_CACHEMAX"] = "256"
    done_path = os.path.join(pyr_dir, f"m{idx}.done")
    out_prefix = os.path.join(pyr_dir, f"m{idx}")

    if os.path.isfile(done_path):
        try:
            with open(done_path) as f:
                meta = json.load(f)
            expected = meta.get("entry", {}).get("pyramid", {})
            if (
                meta.get("raw_path") == raw_path
                and meta.get("requested_factors") == list(factors)
                and expected
                and all(os.path.isfile(os.path.join(pyr_dir, os.path.basename(p))) for p in expected.values())
            ):
                return idx, meta["entry"], 0.0, True
        except Exception:
            pass

    t = time.time()
    with rasterio.open(raw_path) as ds:
        bands = grey_bands(ds)
        a_idx = alpha_band(ds)
        stretch = sampled_stretch(ds, bands, ds.nodata, alpha_idx=a_idx)
        active = [f for f in factors if min(ds.width, ds.height) // f >= 16]
        if not active:
            raise ValueError(f"{raw_path}: too small ({ds.width}x{ds.height}) for factors {factors}")
        f_min, f_max = active[0], active[-1]
        strip_a = max(f_max, ((strip + f_max - 1) // f_max) * f_max)
        chunk_a = max(f_max, ((chunk + f_max - 1) // f_max) * f_max)

        arrays = {
            f: np.lib.format.open_memmap(
                f"{out_prefix}_d{f}.npy",
                mode="w+",
                dtype=np.uint8,
                shape=(-(-ds.height // f), -(-ds.width // f)),
            )
            for f in active
        }
        lo, hi = stretch
        inv_span = 1.0 / (hi - lo)
        nd = ds.nodata if ds.nodata is not None else 0

        for r0 in range(0, ds.height, strip_a):
            rh = min(strip_a, ds.height - r0)
            ph = -(-rh // f_max) * f_max
            for c0 in range(0, ds.width, chunk_a):
                cw = min(chunk_a, ds.width - c0)
                pw = -(-cw // f_max) * f_max
                w_in = Window(c0, r0, cw, rh)
                d = ds.read(bands, window=w_in).astype(np.float32)
                vm = np.isfinite(d[0])
                if ds.nodata is not None:
                    if np.isfinite(ds.nodata):
                        vm &= d[0] != float(ds.nodata)
                elif a_idx is not None:
                    vm &= ds.read(a_idx, window=w_in) > 0
                else:
                    vm &= d[0] != 0
                m = vm.astype(np.float32)
                grey = d[0] if len(bands) == 1 else d.mean(0)
                grey = np.where(vm, grey, lo)
                v = np.clip((grey - lo) * inv_span, 0.0, 1.0) * m
                if ph != rh or pw != cw:
                    v = np.pad(v, ((0, ph - rh), (0, pw - cw)))
                    m = np.pad(m, ((0, ph - rh), (0, pw - cw)))

                # Step 1: Pool native strip to finest pyramid level f_min (e.g. d4)
                sv = v.reshape(ph // f_min, f_min, pw // f_min, f_min).sum((1, 3))
                sm = m.reshape(ph // f_min, f_min, pw // f_min, f_min).sum((1, 3))
                cur_f = f_min

                # Step 2: Cascade 2x2 sums hierarchically (d4 -> d8 -> d16 -> ... -> d256)
                for f in active:
                    while cur_f < f:
                        h_c, w_c = sv.shape
                        sv = sv.reshape(h_c // 2, 2, w_c // 2, 2).sum((1, 3))
                        sm = sm.reshape(h_c // 2, 2, w_c // 2, 2).sum((1, 3))
                        cur_f *= 2
                    code = np.where(sm >= (f * f) * 0.5, 1.0 + np.rint(254.0 * sv / np.maximum(sm, 1.0)), 0.0).astype(
                        np.uint8
                    )
                    a = arrays[f]
                    rr, cc = r0 // f, c0 // f
                    hh = min(code.shape[0], a.shape[0] - rr)
                    ww = min(code.shape[1], a.shape[1] - cc)
                    a[rr : rr + hh, cc : cc + ww] = code[:hh, :ww]

        out_paths = []
        for f, a in arrays.items():
            a.flush()
            out_paths.append(f"{out_prefix}_d{f}.npy")
        del arrays
        drop_page_cache(raw_path, *out_paths)

        entry = {
            "file": stored_rel,
            "stretch": list(stretch),
            "pyramid": {str(f): os.path.join("pyramid", f"m{idx}_d{f}.npy") for f in active},
            "shape": [int(ds.height), int(ds.width)],
            "res": [float(ds.res[0]), float(ds.res[1])],
            "crs": str(ds.crs),
        }

    with open(done_path + ".part", "w") as f:
        json.dump({"raw_path": raw_path, "requested_factors": list(factors), "entry": entry}, f, indent=1)
    os.replace(done_path + ".part", done_path)
    return idx, entry, time.time() - t, False


def build_pyramids(
    sat_files,
    stored_rels,
    raw_dir,
    out_dir,
    factors=DEFAULT_PYRAMID_FACTORS,
    workers=8,
    strip=1024,
    chunk=8192,
    log=print,
):
    """Build uint8 pyramids for all scenes in parallel from uncompressed raw_dir."""
    factors = _validate_power_of_two_factors(factors)
    pyr_dir = os.path.join(out_dir, "pyramid")
    os.makedirs(pyr_dir, exist_ok=True)
    jobs = [
        (i, os.path.join(raw_dir, raw_rel), stored_rel, pyr_dir, factors, strip, chunk)
        for i, (raw_rel, stored_rel) in enumerate(zip(sat_files, stored_rels))
    ]
    n_workers = max(1, min(len(jobs), int(workers), os.cpu_count() or 1))
    t = time.time()
    entries = [None] * len(jobs)
    with ProcessPoolExecutor(n_workers, mp_context=mp.get_context("spawn")) as ex:
        for idx, entry, dt, skipped in ex.map(_build_one_pyramid, jobs):
            entries[idx] = entry
            tot_mb = sum(os.path.getsize(os.path.join(out_dir, p)) for p in entry["pyramid"].values()) / 2**20
            tag = "skipped (valid)" if skipped else f"{dt:.0f} s"
            log(
                f"  pyramid m{idx} [{os.path.basename(entry['file'])}] "
                f"factors={list(entry['pyramid'].keys())} ({tot_mb:.1f} MiB, {tag})"
            )
    log(f"pyramids: {len(jobs)} scene(s) done in {time.time() - t:.0f} s")
    return entries


# ---- Torch-free CPU worker pool (render + optional Canny edge extraction) ------------------------

_W = {}


def _caevl_edges_u8(img_u8, valid=None, thresholds=(70, 200), erode_px=2):
    e = cv2.Canny(img_u8, thresholds[0], thresholds[1], apertureSize=3, L2gradient=False) > 0
    if valid is not None and not valid.all():
        k = np.ones((2 * erode_px + 1,) * 2, np.uint8)
        e &= cv2.erode(valid.astype(np.uint8), k, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    return e.astype(np.uint8)


def render_worker_init(raw_index, raw_dir, out_dir, needs_canny, canny_scale, canny_thr, tile_px, min_valid):
    os.environ["GDAL_CACHEMAX"] = "128"
    cv2.setNumThreads(1)
    _W["maps"] = MapSet.from_index(raw_index, raw_dir, out_dir)
    _W["needs_canny"] = bool(needs_canny)
    _W["canny_scale"] = int(canny_scale)
    _W["canny_thr"] = tuple(canny_thr)
    _W["tile_px"] = int(tile_px)
    _W["min_valid"] = float(min_valid)


def render_worker_chunk(job):
    """Render one chunk of (lat, lon) centres, filter by valid fraction, and run Canny (torch-free)."""
    gsd, centres = job
    maps = _W["maps"]
    T = _W["tile_px"]
    min_valid = _W["min_valid"]
    needs_canny = _W["needs_canny"]
    canny_scale = _W["canny_scale"]
    canny_thr = _W["canny_thr"]

    meta, imgs = [], []
    for la, lo in centres:
        im, m = maps.render(float(la), float(lo), gsd, T, T)
        fr = float(m.mean())
        if fr < min_valid:
            continue
        u8 = np.rint(im * 255.0).astype(np.uint8)
        if needs_canny:
            e = _caevl_edges_u8(u8, m, canny_thr)
            if canny_scale != 1:
                e *= canny_scale
            imgs.append(e)
        else:
            imgs.append(u8)
        meta.append((gsd, float(la), float(lo), fr))

    if not meta:
        return np.empty((0, 4), dtype=np.float64), np.empty((0, T, T), dtype=np.uint8)
    return np.asarray(meta, dtype=np.float64), np.stack(imgs, axis=0)
