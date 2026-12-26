"""Scalable parallel data preparation, shared-mmap DEM mosaics, spatial anchors, and raw-patch shards.

Designed for 10,000 km^2 multi-scene satellite + DEM preparation with strict memory hygiene:
  - Single-thread BLAS/OpenMP/OpenCV/GDAL caps inside every spawned CPU worker (`mp_context="spawn"`).
  - Connected geographic region clustering (fixes multi-region union-grid blowups).
  - Seamless per-region `SharedDemMosaic` opened via read-only `np.load(..., mmap_mode="r")` so all
    workers share one OS page-cache mapping (50-200 MiB total instead of gigabytes per worker).
  - Zero-CPU-GeoTIFF-read training via `ShardPatchStore` (default `storage_mode="shard_cache"`),
    storing compact `(sat_u8, valid_u8, dem_rel_i16, meta_f32)` patches stratified across altitudes
    and terrain slopes while keeping `StreamingMapStore` as a drop-in fallback.
"""
from __future__ import annotations

import hashlib
import json
import math
import multiprocessing as mp
import os
import shutil
import sys
import time
import warnings
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import Affine, from_bounds
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_bounds
from scipy.ndimage import distance_transform_edt

# Ensure src/ is importable for `thermal_geoloc.map_proc.raster_ops`
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC_DIR = os.path.join(_REPO_ROOT, "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from thermal_geoloc.map_proc.raster_ops import (  # noqa: E402
    MapSet,
    MapSource,
    WGS84,
    _DatasetLRU,
    alpha_band,
    build_pyramids,
    copy_dems,
    copy_rasters,
    discover_rasters,
    drop_page_cache,
    grey_bands,
    is_dem_raster,
    local_to_latlon,
    m_per_deg,
    sampled_stretch,
)

from .geo_config import (  # noqa: E402
    GeoRegionConfig,
    assign_spatial_val_split,
    build_frozen_manifest,
    filter_points_by_regions,
)
from .settings import PhysicsConfig, RunConfig, config_sha256  # noqa: E402


# ---- Worker thread hygiene -----------------------------------------------------------------------

def set_single_thread_env(gdal_cache_mb: int = 128) -> None:
    """Enforce single-thread CPU library caps inside spawned workers to prevent oversubscription & OOM."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
    os.environ["GDAL_CACHEMAX"] = str(max(16, int(gdal_cache_mb)))
    try:
        cv2.setNumThreads(1)
    except Exception:
        pass


def _json_atomic_write(path: str, payload: Mapping[str, Any]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    part = path + ".part"
    with open(part, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
    os.replace(part, path)


def _sha256_json(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


# ---- Altitude stratification helper (shared by shard prep & physics) -----------------------------

def sample_stratified_altitude_m(phys: PhysicsConfig, rng: np.random.Generator) -> float:
    """Sample altitude in [alt_min_m, alt_max_m] with low-alt and high-alt boosts for uniform coverage."""
    lo = max(20.0, float(phys.alt_min_m))
    hi = max(lo + 1.0, float(phys.alt_max_m))
    u = float(rng.random())
    p_low = max(0.0, min(0.5, float(phys.alt_low_boost_prob)))
    p_high = max(0.0, min(0.8 - p_low, float(phys.alt_high_boost_prob)))
    if u < p_low:
        band_hi = min(hi, max(lo + 50.0, 450.0))
        return float(np.exp(rng.uniform(math.log(lo), math.log(band_hi))))
    if u < p_low + p_high:
        band_lo = max(lo, min(hi - 50.0, 1200.0))
        return float(np.exp(rng.uniform(math.log(band_lo), math.log(hi))))
    return float(np.exp(rng.uniform(math.log(lo), math.log(hi))))


# ---- Shared-mmap DEM Mosaic & FlatDem fallback ---------------------------------------------------

class FlatDem:
    """Zero-relief DEM fallback when no elevation rasters overlap a satellite region."""

    is_flat: bool = True

    def __init__(self, z_m: float = 0.0, bounds_wgs84: Optional[Tuple[float, float, float, float]] = None):
        self.z_m = float(z_m)
        self.coverage_pct = 0.0
        self.bounds_wgs84 = bounds_wgs84 or (-180.0, -90.0, 180.0, 90.0)
        self.z_median = self.z_m

    def sample(self, lats: np.ndarray | float, lons: np.ndarray | float) -> np.ndarray | float:
        la = np.asarray(lats, dtype=np.float64)
        lo = np.asarray(lons, dtype=np.float64)
        if la.ndim == 0 and lo.ndim == 0:
            return float(self.z_m)
        return np.full(np.broadcast_shapes(la.shape, lo.shape), self.z_m, dtype=np.float64)

    def sample_with_grad(
        self, lats: np.ndarray | float, lons: np.ndarray | float
    ) -> Tuple[np.ndarray | float, np.ndarray | float, np.ndarray | float]:
        la = np.asarray(lats, dtype=np.float64)
        lo = np.asarray(lons, dtype=np.float64)
        if la.ndim == 0 and lo.ndim == 0:
            return float(self.z_m), 0.0, 0.0
        shape = np.broadcast_shapes(la.shape, lo.shape)
        return (
            np.full(shape, self.z_m, dtype=np.float64),
            np.zeros(shape, dtype=np.float64),
            np.zeros(shape, dtype=np.float64),
        )


class SharedDemMosaic:
    """Read-only memory-mapped float32 WGS84 DEM mosaic shared across all workers via OS page cache."""

    is_flat: bool = False

    def __init__(self, npy_path: str, meta: Mapping[str, Any]):
        self.npy_path = os.path.abspath(npy_path)
        self.meta = dict(meta)
        self.arr = np.load(self.npy_path, mmap_mode="r")
        self.h, self.w = int(self.arr.shape[0]), int(self.arr.shape[1])
        a, b, c, d, e, f = [float(x) for x in meta["transform6"]]
        self.transform = Affine(a, b, c, d, e, f)
        self.inv_transform = ~self.transform
        self._ia, self._ib, self._ic, self._id, self._ie, self._if = [
            float(x) for x in self.inv_transform[:6]
        ]
        self.dlon_per_col = float(a)
        self.dlat_per_row = float(e)
        self.bounds_wgs84 = tuple(float(x) for x in meta["bounds_wgs84"])
        self.coverage_pct = float(meta.get("coverage_pct", 0.0))
        self.z_median = float(meta.get("z_median", 0.0))

    @classmethod
    def open(cls, meta_path: str) -> "SharedDemMosaic | FlatDem":
        """Open a prepared DEM mosaic from its `dem_region_*_meta.json` descriptor."""
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        if meta.get("is_flat", False):
            return FlatDem(
                z_m=float(meta.get("z_median", 0.0)),
                bounds_wgs84=tuple(meta["bounds_wgs84"]) if "bounds_wgs84" in meta else None,
            )
        npy_path = meta["npy_file"]
        if not os.path.isabs(npy_path):
            npy_path = os.path.join(os.path.dirname(os.path.abspath(meta_path)), npy_path)
        return cls(npy_path=npy_path, meta=meta)

    @classmethod
    def build(
        cls,
        dem_files: Sequence[str],
        region_bounds_wgs84: Tuple[float, float, float, float],
        out_dir: str,
        region_id: int,
        target_res_m: float = 30.0,
        gdal_cache_mb: int = 128,
        force: bool = False,
        log: Callable[[str], None] = print,
    ) -> Tuple["SharedDemMosaic | FlatDem", str, Dict[str, Any]]:
        """Build (or reuse if valid) a seamless float32 EPSG:4326 DEM mosaic via WarpedVRT."""
        os.makedirs(out_dir, exist_ok=True)
        meta_path = os.path.join(out_dir, f"dem_region_{region_id}_meta.json")
        npy_name = f"dem_region_{region_id}.npy"
        npy_path = os.path.join(out_dir, npy_name)

        rw, rs, re_, rn = [float(x) for x in region_bounds_wgs84]
        mid_lat = 0.5 * (rs + rn)
        m_lat, m_lon = m_per_deg(mid_lat)

        # Pad 5 km (or 25% of region span if tiny) so oblique rays near region edges stay inside DEM
        span_m = max((rn - rs) * m_lat, (re_ - rw) * m_lon)
        pad_m = min(5000.0, max(500.0, 0.25 * span_m))
        dlat_pad = pad_m / m_lat
        dlon_pad = pad_m / max(m_lon, 1000.0)
        pw, ps, pe, pn = rw - dlon_pad, max(-89.9, rs - dlat_pad), re_ + dlon_pad, min(89.9, rn + dlat_pad)

        # Filter DEM rasters overlapping the padded region
        overlapping: List[Tuple[str, Tuple[float, float, float, float], int]] = []
        for dp in sorted(dem_files):
            try:
                with rasterio.open(dp) as ds:
                    if ds.crs is None:
                        continue
                    b = tuple(float(x) for x in transform_bounds(ds.crs, WGS84, *ds.bounds, densify_pts=11))
                    if b[2] < pw or b[0] > pe or b[3] < ps or b[1] > pn:
                        continue
                    overlapping.append((os.path.abspath(dp), b, int(os.path.getsize(dp))))
            except Exception:
                continue

        fingerprint = _sha256_json(
            {
                "region_id": int(region_id),
                "region_bounds_wgs84": [round(x, 6) for x in (rw, rs, re_, rn)],
                "target_res_m": float(target_res_m),
                "sources": [(p, sz) for p, _, sz in overlapping],
            }
        )

        if not force and os.path.isfile(meta_path):
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    old = json.load(f)
                if old.get("fingerprint") == fingerprint and (
                    old.get("is_flat", False) or os.path.isfile(npy_path)
                ):
                    dem_obj = cls.open(meta_path)
                    log(
                        f"  DEM region {region_id}: cached ({'flat' if dem_obj.is_flat else f'{dem_obj.h}x{dem_obj.w}'}, "
                        f"coverage={old.get('coverage_pct', 0.0):.1f}%)"
                    )
                    return dem_obj, meta_path, old
            except Exception:
                pass

        if not overlapping:
            meta = {
                "region_id": int(region_id),
                "is_flat": True,
                "coverage_pct": 0.0,
                "z_median": 0.0,
                "z_min": 0.0,
                "z_max": 0.0,
                "bounds_wgs84": [rw, rs, re_, rn],
                "fingerprint": fingerprint,
                "n_sources": 0,
            }
            _json_atomic_write(meta_path, meta)
            log(f"  DEM region {region_id}: no overlapping DEM tiles -> FlatDem(0.0 m), coverage=0.0%")
            return FlatDem(0.0, bounds_wgs84=(rw, rs, re_, rn)), meta_path, meta

        # Determine mosaic grid resolution (respect native DEM if finer/coarser within sensible bounds)
        res_m = max(5.0, float(target_res_m))
        dlat = res_m / m_lat
        dlon = res_m / max(m_lon, 1000.0)
        dst_w = max(8, int(math.ceil((pe - pw) / dlon)))
        dst_h = max(8, int(math.ceil((pn - ps) / dlat)))

        # Cap mosaic side length so even huge multi-hundred-km regions stay memory-friendly
        max_side = 10_000
        if max(dst_w, dst_h) > max_side:
            scale = float(max_side) / float(max(dst_w, dst_h))
            dst_w = max(8, int(round(dst_w * scale)))
            dst_h = max(8, int(round(dst_h * scale)))

        dst_transform = from_bounds(pw, ps, pe, pn, dst_w, dst_h)
        part_npy = npy_path + ".part.npy"
        if os.path.exists(part_npy):
            os.remove(part_npy)

        arr_mm = np.lib.format.open_memmap(part_npy, mode="w+", dtype=np.float32, shape=(dst_h, dst_w))
        arr_mm[:] = np.nan
        valid_mask = np.zeros((dst_h, dst_w), dtype=bool)

        prev_gdal_cache = os.environ.get("GDAL_CACHEMAX")
        os.environ["GDAL_CACHEMAX"] = str(max(16, int(gdal_cache_mb)))
        strip_rows = 512
        try:
            for dem_path, _, _ in overlapping:
                with rasterio.open(dem_path) as src:
                    src_nodata = src.nodata
                    vrt_kw: Dict[str, Any] = {
                        "crs": "EPSG:4326",
                        "transform": dst_transform,
                        "width": dst_w,
                        "height": dst_h,
                        "resampling": Resampling.bilinear,
                        "dtype": "float32",
                        "dst_nodata": float("nan"),
                    }
                    if src_nodata is not None:
                        vrt_kw["src_nodata"] = src_nodata
                    with WarpedVRT(src, **vrt_kw) as vrt:
                        for r0 in range(0, dst_h, strip_rows):
                            rh = min(strip_rows, dst_h - r0)
                            win = rasterio.windows.Window(0, r0, dst_w, rh)
                            strip = vrt.read(1, window=win).astype(np.float32)
                            ok = np.isfinite(strip) & (strip > -1000.0) & (strip < 12000.0)
                            if src_nodata is not None and math.isfinite(float(src_nodata)):
                                ok &= np.abs(strip - float(src_nodata)) > 1e-3
                            take = ok & (~valid_mask[r0 : r0 + rh])
                            if take.any():
                                cur = np.asarray(arr_mm[r0 : r0 + rh])
                                cur[take] = strip[take]
                                arr_mm[r0 : r0 + rh] = cur
                                valid_mask[r0 : r0 + rh] |= take
        finally:
            if prev_gdal_cache is None:
                os.environ.pop("GDAL_CACHEMAX", None)
            else:
                os.environ["GDAL_CACHEMAX"] = prev_gdal_cache

        # Compute exact DEM coverage over the UN-PADDED satellite region bounds
        inv_t = ~dst_transform
        c0_f, r1_f = inv_t * (rw, rs)
        c1_f, r0_f = inv_t * (re_, rn)
        ic0 = max(0, min(dst_w - 1, int(math.floor(min(c0_f, c1_f)))))
        ic1 = max(ic0 + 1, min(dst_w, int(math.ceil(max(c0_f, c1_f)))))
        ir0 = max(0, min(dst_h - 1, int(math.floor(min(r0_f, r1_f)))))
        ir1 = max(ir0 + 1, min(dst_h, int(math.ceil(max(r0_f, r1_f)))))
        sat_valid_sub = valid_mask[ir0:ir1, ic0:ic1]
        coverage_pct = float(sat_valid_sub.mean() * 100.0) if sat_valid_sub.size > 0 else 0.0

        if not valid_mask.any() or coverage_pct <= 0.0:
            del arr_mm
            if os.path.exists(part_npy):
                os.remove(part_npy)
            meta = {
                "region_id": int(region_id),
                "is_flat": True,
                "coverage_pct": 0.0,
                "z_median": 0.0,
                "z_min": 0.0,
                "z_max": 0.0,
                "bounds_wgs84": [rw, rs, re_, rn],
                "fingerprint": fingerprint,
                "n_sources": len(overlapping),
            }
            _json_atomic_write(meta_path, meta)
            log(f"  DEM region {region_id}: overlapping tiles had 0% valid pixels -> FlatDem(0.0 m)")
            return FlatDem(0.0, bounds_wgs84=(rw, rs, re_, rn)), meta_path, meta

        # Compute elevation stats in strips to avoid copying huge arrays
        sample_vals = []
        z_min = float("inf")
        z_max = float("-inf")
        for r0 in range(0, dst_h, strip_rows):
            rh = min(strip_rows, dst_h - r0)
            vm = valid_mask[r0 : r0 + rh]
            if vm.any():
                vals = np.asarray(arr_mm[r0 : r0 + rh])[vm]
                z_min = min(z_min, float(vals.min()))
                z_max = max(z_max, float(vals.max()))
                sample_vals.append(vals[:: max(1, vals.size // 4096)])
        z_med = float(np.median(np.concatenate(sample_vals))) if sample_vals else 0.0

        # Fill holes cleanly so bilinear sampling never encounters NaN
        if (~valid_mask).any():
            if dst_h * dst_w <= 20_000_000:
                full = np.asarray(arr_mm)
                _, (ri, ci) = distance_transform_edt(~valid_mask, return_distances=False, return_indices=True)
                full[~valid_mask] = full[ri[~valid_mask], ci[~valid_mask]]
                arr_mm[:] = full
            else:
                for r0 in range(0, dst_h, strip_rows):
                    rh = min(strip_rows, dst_h - r0)
                    vm = valid_mask[r0 : r0 + rh]
                    if (~vm).any():
                        cur = np.asarray(arr_mm[r0 : r0 + rh])
                        cur[~vm] = z_med
                        arr_mm[r0 : r0 + rh] = cur

        arr_mm.flush()
        del arr_mm
        os.replace(part_npy, npy_path)
        drop_page_cache(npy_path)

        size_mb = os.path.getsize(npy_path) / (1024.0 ** 2)
        meta = {
            "region_id": int(region_id),
            "is_flat": False,
            "npy_file": npy_name,
            "shape": [int(dst_h), int(dst_w)],
            "transform6": [float(x) for x in dst_transform[:6]],
            "bounds_wgs84": [float(pw), float(ps), float(pe), float(pn)],
            "sat_bounds_wgs84": [float(rw), float(rs), float(re_), float(rn)],
            "coverage_pct": round(coverage_pct, 2),
            "z_median": round(z_med, 2),
            "z_min": round(z_min, 2),
            "z_max": round(z_max, 2),
            "size_mb": round(size_mb, 2),
            "n_sources": len(overlapping),
            "fingerprint": fingerprint,
        }
        _json_atomic_write(meta_path, meta)
        log(
            f"  DEM region {region_id}: built {dst_h}x{dst_w} float32 mmap ({size_mb:.1f} MiB), "
            f"coverage={coverage_pct:.1f}%, elev=[{z_min:.0f}, {z_max:.0f}] m (med={z_med:.0f} m)"
        )
        return cls(npy_path=npy_path, meta=meta), meta_path, meta

    def _interp_coords(
        self, lats: np.ndarray, lons: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        col = self._ia * lons + self._ib * lats + self._ic - 0.5
        row = self._id * lons + self._ie * lats + self._if - 0.5
        col = np.clip(col, 0.0, self.w - 1.000001)
        row = np.clip(row, 0.0, self.h - 1.000001)
        c0 = np.floor(col).astype(np.int64)
        r0 = np.floor(row).astype(np.int64)
        c1 = np.minimum(c0 + 1, self.w - 1)
        r1 = np.minimum(r0 + 1, self.h - 1)
        dc = col - c0
        dr = row - r0
        return r0, r1, c0, c1, dr, dc

    def sample(self, lats: np.ndarray | float, lons: np.ndarray | float) -> np.ndarray | float:
        """Vectorized bilinear elevation lookup (metres ASL) at WGS84 (lats, lons)."""
        la = np.asarray(lats, dtype=np.float64)
        lo = np.asarray(lons, dtype=np.float64)
        scalar = la.ndim == 0 and lo.ndim == 0
        la_b, lo_b = np.broadcast_arrays(np.atleast_1d(la), np.atleast_1d(lo))
        r0, r1, c0, c1, dr, dc = self._interp_coords(la_b, lo_b)
        z00 = self.arr[r0, c0].astype(np.float64)
        z01 = self.arr[r0, c1].astype(np.float64)
        z10 = self.arr[r1, c0].astype(np.float64)
        z11 = self.arr[r1, c1].astype(np.float64)
        z = (1.0 - dr) * ((1.0 - dc) * z00 + dc * z01) + dr * ((1.0 - dc) * z10 + dc * z11)
        return float(z.ravel()[0]) if scalar else z

    def sample_with_grad(
        self, lats: np.ndarray | float, lons: np.ndarray | float
    ) -> Tuple[np.ndarray | float, np.ndarray | float, np.ndarray | float]:
        """Vectorized bilinear elevation + exact local surface gradients (z_m, dz_dEast, dz_dNorth)."""
        la = np.asarray(lats, dtype=np.float64)
        lo = np.asarray(lons, dtype=np.float64)
        scalar = la.ndim == 0 and lo.ndim == 0
        la_b, lo_b = np.broadcast_arrays(np.atleast_1d(la), np.atleast_1d(lo))
        r0, r1, c0, c1, dr, dc = self._interp_coords(la_b, lo_b)

        z00 = self.arr[r0, c0].astype(np.float64)
        z01 = self.arr[r0, c1].astype(np.float64)
        z10 = self.arr[r1, c0].astype(np.float64)
        z11 = self.arr[r1, c1].astype(np.float64)

        z = (1.0 - dr) * ((1.0 - dc) * z00 + dc * z01) + dr * ((1.0 - dc) * z10 + dc * z11)
        dz_dcol = (1.0 - dr) * (z01 - z00) + dr * (z11 - z10)
        dz_drow = (1.0 - dc) * (z10 - z00) + dc * (z11 - z01)

        lat_mid = float(np.median(la_b))
        m_lat, m_lon = m_per_deg(lat_mid)
        dx_m = self.dlon_per_col * m_lon
        dy_m = self.dlat_per_row * m_lat  # negative when north-up (row increases southward)
        dz_de = dz_dcol / dx_m if abs(dx_m) > 1e-6 else np.zeros_like(z)
        dz_dn = dz_drow / dy_m if abs(dy_m) > 1e-6 else np.zeros_like(z)

        if scalar:
            return float(z.ravel()[0]), float(dz_de.ravel()[0]), float(dz_dn.ravel()[0])
        return z, dz_de, dz_dn


# ---- Connected geographic region clustering ------------------------------------------------------

def cluster_scene_regions(
    map_entries: Sequence[Mapping[str, Any]],
    gap_km: float = 25.0,
) -> List[Dict[str, Any]]:
    """Cluster satellite scenes into connected geographic regions to avoid multi-region union-grid blowups."""
    n = len(map_entries)
    if n == 0:
        return []

    bounds = [tuple(float(x) for x in m["bounds_wgs84"]) for m in map_entries]
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    gap_m = max(0.0, float(gap_km) * 1000.0)
    for i in range(n):
        wi, si, ei, ni = bounds[i]
        for j in range(i + 1, n):
            wj, sj, ej, nj = bounds[j]
            mid_lat = 0.25 * (si + ni + sj + nj)
            m_lat, m_lon = m_per_deg(mid_lat)
            dlat_gap = gap_m / m_lat
            dlon_gap = gap_m / max(m_lon, 1000.0)
            if not (ei + dlon_gap < wj or ej + dlon_gap < wi or ni + dlat_gap < sj or nj + dlat_gap < si):
                union(i, j)

    groups: Dict[int, List[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)

    # Sort deterministically by (south, west)
    region_list: List[Dict[str, Any]] = []
    for idxs in groups.values():
        w = min(bounds[i][0] for i in idxs)
        s = min(bounds[i][1] for i in idxs)
        e = max(bounds[i][2] for i in idxs)
        n_b = max(bounds[i][3] for i in idxs)
        region_list.append(
            {
                "scene_indices": sorted(idxs),
                "bounds_wgs84": [float(w), float(s), float(e), float(n_b)],
            }
        )
    region_list.sort(key=lambda r: (r["bounds_wgs84"][1], r["bounds_wgs84"][0]))
    for rid, r in enumerate(region_list):
        r["region_id"] = int(rid)
    return region_list


# ---- Spawned CPU worker: anchor macro-chunk evaluation -------------------------------------------

_ANCHOR_WORKER_STATE: Dict[str, Any] = {}


def _anchor_worker_init(
    region_maps: Dict[int, Dict[str, Any]],
    map_dir: str,
    prep_dir: str,
    dem_meta_paths: Dict[int, str],
    max_open_files: int,
    gdal_cache_mb: int,
) -> None:
    set_single_thread_env(gdal_cache_mb)
    _ANCHOR_WORKER_STATE.clear()
    _ANCHOR_WORKER_STATE["mapsets"] = {
        int(rid): MapSet.from_index({"maps": entries}, map_dir, prep_dir, max_open_files=max_open_files)
        for rid, entries in region_maps.items()
    }
    _ANCHOR_WORKER_STATE["dems"] = {
        int(rid): SharedDemMosaic.open(p) for rid, p in dem_meta_paths.items()
    }


def _eval_anchor_chunk(job: Tuple[Any, ...]) -> Dict[str, np.ndarray]:
    """Evaluate one spatial macro-chunk of candidate anchors via a single pyramid render + cv2 ops."""
    rid, lats, lons, eval_gsd, cell_spacing_m, canny_thr = job
    lats = np.asarray(lats, dtype=np.float64)
    lons = np.asarray(lons, dtype=np.float64)
    n_pts = lats.size
    if n_pts == 0:
        return {}

    maps: MapSet = _ANCHOR_WORKER_STATE["mapsets"][int(rid)]
    dem = _ANCHOR_WORKER_STATE["dems"][int(rid)]

    c_lat = 0.5 * (float(lats.min()) + float(lats.max()))
    c_lon = 0.5 * (float(lons.min()) + float(lons.max()))
    m_lat, m_lon = m_per_deg(c_lat)

    east_m = (lons - c_lon) * m_lon
    north_m = (lats - c_lat) * m_lat
    span_e = float(east_m.max() - east_m.min())
    span_n = float(north_m.max() - north_m.min())

    # Pad enough for distanceTransform & box filters without over-rendering tiny maps
    pad_m = max(float(cell_spacing_m), min(640.0, max(250.0, 0.35 * max(span_e, span_n, 250.0))))
    w_px = max(32, int(math.ceil((span_e + 2.0 * pad_m) / eval_gsd)) + 2)
    h_px = max(32, int(math.ceil((span_n + 2.0 * pad_m) / eval_gsd)) + 2)

    img, valid = maps.render(c_lat, c_lon, float(eval_gsd), w_px, h_px)
    valid_u8 = valid.astype(np.uint8)
    dist_map = cv2.distanceTransform(valid_u8, cv2.DIST_L2, 5).astype(np.float32) * float(eval_gsd)

    u8 = np.rint(np.clip(img, 0.0, 1.0) * 255.0).astype(np.uint8)
    edge = (cv2.Canny(u8, int(canny_thr[0]), int(canny_thr[1]), apertureSize=3, L2gradient=False) > 0)
    if not valid.all():
        ker = np.ones((5, 5), dtype=np.uint8)
        edge &= cv2.erode(valid_u8, ker, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0

    max_k = max(3, (min(h_px, w_px) // 3) | 1)

    def _ksize(win_m: float) -> int:
        k = max(3, int(round(win_m / eval_gsd)) | 1)
        return min(k, max_k)

    k_edge = _ksize(max(120.0, float(cell_spacing_m)))
    k_fine = _ksize(350.0)
    k_coarse = _ksize(900.0)

    vf_edge = cv2.boxFilter(valid.astype(np.float32), -1, (k_edge, k_edge), normalize=True)
    edge_dens = cv2.boxFilter(edge.astype(np.float32), -1, (k_edge, k_edge), normalize=True) / np.maximum(
        vf_edge, 1e-4
    )
    bright = ((u8 >= 242) & valid).astype(np.float32)
    cloud_frac = cv2.boxFilter(bright, -1, (k_edge, k_edge), normalize=True) / np.maximum(vf_edge, 1e-4)
    valid_fine = cv2.boxFilter(valid.astype(np.float32), -1, (k_fine, k_fine), normalize=True)
    valid_coarse = cv2.boxFilter(valid.astype(np.float32), -1, (k_coarse, k_coarse), normalize=True)

    # Map anchor (east_m, north_m) to macro-chunk pixel indices
    uu = np.clip(np.rint(east_m / eval_gsd + w_px * 0.5 - 0.5).astype(np.int64), 0, w_px - 1)
    vv = np.clip(np.rint(h_px * 0.5 - 0.5 - north_m / eval_gsd).astype(np.int64), 0, h_px - 1)

    z_m, dz_de, dz_dn = dem.sample_with_grad(lats, lons)
    slope_deg = np.degrees(np.arctan(np.hypot(dz_de, dz_dn))).astype(np.float32)

    return {
        "lat": lats,
        "lon": lons,
        "region_id": np.full(n_pts, int(rid), dtype=np.int32),
        "dist_to_nodata_m": dist_map[vv, uu].astype(np.float32),
        "edge_density": edge_dens[vv, uu].astype(np.float32),
        "cloud_bright_frac": cloud_frac[vv, uu].astype(np.float32),
        "valid_fine": valid_fine[vv, uu].astype(np.float32),
        "valid_coarse": valid_coarse[vv, uu].astype(np.float32),
        "dem_z_m": np.asarray(z_m, dtype=np.float32),
        "dem_slope_deg": slope_deg,
    }


# ---- Spawned CPU worker: raw patch shard writer --------------------------------------------------

_SHARD_WORKER_STATE: Dict[str, Any] = {}


def _shard_worker_init(
    region_maps: Dict[int, Dict[str, Any]],
    map_dir: str,
    prep_dir: str,
    dem_meta_paths: Dict[int, str],
    max_open_files: int,
    gdal_cache_mb: int,
    patch_px: int,
    min_valid_coarse: float,
) -> None:
    set_single_thread_env(gdal_cache_mb)
    _SHARD_WORKER_STATE.clear()
    _SHARD_WORKER_STATE["mapsets"] = {
        int(rid): MapSet.from_index({"maps": entries}, map_dir, prep_dir, max_open_files=max_open_files)
        for rid, entries in region_maps.items()
    }
    _SHARD_WORKER_STATE["dems"] = {
        int(rid): SharedDemMosaic.open(p) for rid, p in dem_meta_paths.items()
    }
    _SHARD_WORKER_STATE["patch_px"] = int(patch_px)
    _SHARD_WORKER_STATE["min_valid_coarse"] = float(min_valid_coarse)


def _render_raw_patch(
    maps: MapSet,
    dem: SharedDemMosaic | FlatDem,
    lat: float,
    lon: float,
    gsd: float,
    patch_px: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Render one north-up (sat_u8, valid_u8, dem_rel_i16, z0) raw patch at `(lat, lon, gsd)`."""
    sat_f32, valid = maps.render(float(lat), float(lon), float(gsd), patch_px, patch_px)
    sat_u8 = np.rint(np.clip(sat_f32, 0.0, 1.0) * 255.0).astype(np.uint8)
    valid_u8 = valid.astype(np.uint8)

    if dem.is_flat:
        z0 = float(dem.z_m)
        dem_rel_i16 = np.zeros((patch_px, patch_px), dtype=np.int16)
    else:
        coords = (np.arange(patch_px, dtype=np.float64) + 0.5 - patch_px * 0.5) * float(gsd)
        east_grid, north_grid = np.meshgrid(coords, -coords)
        lat_grid, lon_grid = local_to_latlon(east_grid, north_grid, float(lat), float(lon))
        z_grid = np.asarray(dem.sample(lat_grid, lon_grid), dtype=np.float64)
        z0 = float(np.median(z_grid[valid])) if valid.any() else float(np.median(z_grid))
        dem_rel_i16 = np.clip(np.rint((z_grid - z0) * 10.0), -32767.0, 32767.0).astype(np.int16)
    return sat_u8, valid_u8, dem_rel_i16, z0


def _build_one_shard_worker(job: Tuple[Any, ...]) -> Optional[Dict[str, Any]]:
    """Render a batch of raw patches into one sequentially-readable uncompressed `.npz` shard."""
    shard_id, split_name, out_path, items = job
    P = _SHARD_WORKER_STATE["patch_px"]
    min_valid = _SHARD_WORKER_STATE["min_valid_coarse"]
    mapsets = _SHARD_WORKER_STATE["mapsets"]
    dems = _SHARD_WORKER_STATE["dems"]

    sats: List[np.ndarray] = []
    valids: List[np.ndarray] = []
    dems_i16: List[np.ndarray] = []
    metas: List[np.ndarray] = []
    latlons: List[Tuple[float, float]] = []

    dropped = 0
    for lat, lon, gsd, rid, split_code, alt_hint in items:
        maps = mapsets[int(rid)]
        dem = dems[int(rid)]
        sat_u8, valid_u8, dem_rel_i16, z0 = _render_raw_patch(
            maps, dem, float(lat), float(lon), float(gsd), P
        )
        if float(valid_u8.mean()) < min_valid:
            dropped += 1
            continue
        sats.append(sat_u8)
        valids.append(valid_u8)
        dems_i16.append(dem_rel_i16)
        metas.append(
            np.array(
                [float(lat), float(lon), float(gsd), float(z0), float(rid), float(split_code), float(alt_hint)],
                dtype=np.float32,
            )
        )
        latlons.append((float(lat), float(lon)))

    if not sats:
        return None

    sat_arr = np.stack(sats, axis=0)
    val_arr = np.stack(valids, axis=0)
    dem_arr = np.stack(dems_i16, axis=0)
    meta_arr = np.stack(metas, axis=0)
    ll_arr = np.asarray(latlons, dtype=np.float64)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    part_path = out_path + ".part.npz"
    np.savez(
        part_path,
        sat_u8=sat_arr,
        valid_u8=val_arr,
        dem_rel_i16=dem_arr,
        meta_f32=meta_arr,
        latlon_f64=ll_arr,
    )
    os.replace(part_path, out_path)
    drop_page_cache(out_path)

    return {
        "shard_id": int(shard_id),
        "split": str(split_name),
        "file": os.path.basename(out_path),
        "count": int(len(sats)),
        "dropped": int(dropped),
        "size_bytes": int(os.path.getsize(out_path)),
        "meta_f32": meta_arr,
        "latlon_f64": ll_arr,
    }


# ---- Helper: raster index & pyramids (handles tiny test rasters gracefully too) ------------------

def _prepare_rasters_and_pyramids(
    raw_map_dir: str,
    dem_dir: Optional[str],
    work_dir: str,
    cfg: RunConfig,
    force: bool = False,
    log: Callable[[str], None] = print,
) -> Tuple[str, List[Dict[str, Any]], List[str], str]:
    """Discover rasters, copy lossless tiled DEFLATE maps (if enabled), copy DEMs, and build uint8 pyramids."""
    dp = cfg.data_prep
    prep_dir = os.path.join(work_dir, "prep")
    map_out_dir = os.path.join(prep_dir, "maps")
    dem_out_dir = os.path.join(prep_dir, "dem")
    done_path = os.path.join(prep_dir, "rasters_index.json")

    sat_rels, dem_files = discover_rasters(raw_map_dir, dem_dir=dem_dir)
    if not sat_rels:
        raise FileNotFoundError(f"No georeferenced satellite rasters found in {raw_map_dir}")

    src_sig = [
        (rel, int(os.path.getsize(os.path.join(raw_map_dir, rel))), int(os.path.getmtime(os.path.join(raw_map_dir, rel))))
        for rel in sat_rels
    ]
    dem_sig = [(os.path.abspath(p), int(os.path.getsize(p)), int(os.path.getmtime(p))) for p in sorted(dem_files)]
    rasters_fp = _sha256_json(
        {
            "raw_map_dir": os.path.abspath(raw_map_dir),
            "copy_maps": bool(dp.copy_maps),
            "pyramid_factors": list(dp.pyramid_factors),
            "sat_files": src_sig,
            "dem_files": dem_sig,
        }
    )

    if not force and os.path.isfile(done_path):
        try:
            with open(done_path, "r", encoding="utf-8") as f:
                cached = json.load(f)
            if cached.get("fingerprint") == rasters_fp:
                eff_map_dir = cached["effective_map_dir"]
                map_entries = cached["maps"]
                stored_dems = cached["dem_abs_paths"]
                if all(os.path.isfile(os.path.join(eff_map_dir, m["file"])) for m in map_entries):
                    log(f"[prepare_data] reusing cached rasters & pyramids ({len(map_entries)} scene(s))")
                    return eff_map_dir, map_entries, stored_dems, rasters_fp
        except Exception:
            pass

    os.makedirs(prep_dir, exist_ok=True)
    # Set single-thread env so spawned raster_ops workers inherit safe BLAS/OMP caps
    set_single_thread_env(dp.gdal_cache_mb)

    workers = max(1, min(int(dp.num_prep_workers), os.cpu_count() or 1))
    if dp.copy_maps:
        os.makedirs(map_out_dir, exist_ok=True)
        stored_rels = copy_rasters(sat_rels, raw_map_dir, map_out_dir, workers=workers, log=log)
        eff_map_dir = map_out_dir
    else:
        stored_rels = list(sat_rels)
        eff_map_dir = os.path.abspath(raw_map_dir)

    stored_dems: List[str] = []
    if dem_files:
        copy_dems(dem_files, dem_out_dir, log=log)
        stored_dems = [os.path.join(dem_out_dir, os.path.basename(p)) for p in dem_files]

    # Split scenes into those large enough for uint8 pyramids vs tiny test scenes (< 16 * min_factor px)
    min_factor = min(int(f) for f in dp.pyramid_factors)
    pyr_sat_rels, pyr_stored_rels, pyr_orig_idx = [], [], []
    tiny_items: List[Tuple[int, str, str]] = []
    for idx, (raw_rel, stored_rel) in enumerate(zip(sat_rels, stored_rels)):
        rp = os.path.join(raw_map_dir, raw_rel)
        with rasterio.open(rp) as ds:
            if min(ds.width, ds.height) // min_factor >= 16:
                pyr_sat_rels.append(raw_rel)
                pyr_stored_rels.append(stored_rel)
                pyr_orig_idx.append(idx)
            else:
                tiny_items.append((idx, rp, stored_rel))

    entries: List[Optional[Dict[str, Any]]] = [None] * len(sat_rels)
    if pyr_sat_rels:
        pyr_entries = build_pyramids(
            pyr_sat_rels,
            pyr_stored_rels,
            raw_map_dir,
            prep_dir,
            factors=tuple(int(f) for f in dp.pyramid_factors),
            workers=workers,
            log=log,
        )
        for orig_i, ent in zip(pyr_orig_idx, pyr_entries):
            entries[orig_i] = ent

    for orig_i, rp, stored_rel in tiny_items:
        with rasterio.open(rp) as ds:
            bands = grey_bands(ds)
            a_idx = alpha_band(ds)
            stretch = sampled_stretch(ds, bands, ds.nodata, alpha_idx=a_idx)
            entries[orig_i] = {
                "file": stored_rel,
                "stretch": list(stretch),
                "pyramid": {},
                "shape": [int(ds.height), int(ds.width)],
                "res": [float(ds.res[0]), float(ds.res[1])],
                "crs": str(ds.crs),
            }

    # Attach exact WGS84 bounds & approximate native GSD to each entry
    final_entries: List[Dict[str, Any]] = []
    for ent in entries:
        assert ent is not None
        fp = os.path.join(eff_map_dir, ent["file"])
        with rasterio.open(fp) as ds:
            bw, bs, be, bn = [float(x) for x in transform_bounds(ds.crs, WGS84, *ds.bounds, densify_pts=21)]
            m_lat, m_lon = m_per_deg(0.5 * (bs + bn))
            if ds.crs.is_geographic:
                native_gsd = 0.5 * (abs(ds.res[0]) * m_lon + abs(ds.res[1]) * m_lat)
            else:
                native_gsd = 0.5 * (abs(ds.res[0]) + abs(ds.res[1]))
            ent["bounds_wgs84"] = [bw, bs, be, bn]
            ent["native_gsd_m"] = float(native_gsd)
        final_entries.append(ent)

    _json_atomic_write(
        done_path,
        {
            "fingerprint": rasters_fp,
            "effective_map_dir": eff_map_dir,
            "maps": final_entries,
            "dem_abs_paths": stored_dems,
        },
    )
    return eff_map_dir, final_entries, stored_dems, rasters_fp


# ---- Spatial anchor manifest builder -------------------------------------------------------------

def _build_anchors(
    regions: Sequence[Dict[str, Any]],
    map_entries: Sequence[Dict[str, Any]],
    eff_map_dir: str,
    prep_dir: str,
    dem_meta_paths: Mapping[int, str],
    cfg: RunConfig,
    geo_cfg: GeoRegionConfig,
    rasters_fp: str,
    force: bool = False,
    log: Callable[[str], None] = print,
) -> Tuple[str, Dict[str, Any]]:
    """Build compact spatial anchor manifest (`anchors.npz`) with region filters & buffered val split."""
    dp = cfg.data_prep
    anchors_path = os.path.join(prep_dir, "anchors.npz")
    anchors_meta_path = os.path.join(prep_dir, "anchors_meta.json")

    anchors_fp = _sha256_json(
        {
            "rasters_fp": rasters_fp,
            "geo_sha256": config_sha256(geo_cfg),
            "cell_spacing_m": float(dp.cell_spacing_m),
            "min_valid_fine": float(dp.min_valid_fine),
            "min_valid_coarse": float(dp.min_valid_coarse),
            "min_edge_density": float(dp.min_edge_density),
            "max_cloud_bright_frac": float(dp.max_cloud_bright_frac),
            "anchor_eval_gsd_m": float(dp.anchor_eval_gsd_m),
            "alt_max_m": float(cfg.physics.alt_max_m),
            "canny_tile": list(cfg.caevl.canny_tile),
        }
    )

    if not force and os.path.isfile(anchors_path) and os.path.isfile(anchors_meta_path):
        try:
            with open(anchors_meta_path, "r", encoding="utf-8") as f:
                cached = json.load(f)
            if cached.get("fingerprint") == anchors_fp:
                log(
                    f"[prepare_data] reusing cached anchors.npz "
                    f"(total={cached['n_anchors_total']}, train={cached['n_anchors_train']}, "
                    f"val={cached['n_anchors_val']}, buf_drop={cached['n_anchors_buffer_drop']})"
                )
                return anchors_path, cached
        except Exception:
            pass

    t0 = time.time()
    # Conservative exclusion radius so wide-FOV / oblique crops never bleed into excluded bboxes
    # Note: only exclude_bboxes / exclude_frames_csv are expanded by footprint_radius_m.
    max_exclude_fp_r_m = max(300.0, float(cfg.physics.alt_max_m) * math.tan(math.radians(40.0)))

    region_maps: Dict[int, List[Dict[str, Any]]] = {}
    chunk_jobs: List[Tuple[Any, ...]] = []
    canny_thr = tuple(int(x) for x in cfg.caevl.canny_tile)

    for reg in regions:
        rid = int(reg["region_id"])
        scenes = [map_entries[i] for i in reg["scene_indices"]]
        region_maps[rid] = scenes
        rw, rs, re_, rn = reg["bounds_wgs84"]
        mid_lat = 0.5 * (rs + rn)
        m_lat, m_lon = m_per_deg(mid_lat)

        span_n_m = (rn - rs) * m_lat
        span_e_m = (re_ - rw) * m_lon
        min_span_m = min(span_n_m, span_e_m)
        spacing_m = float(dp.cell_spacing_m)
        if min_span_m < 2.5 * spacing_m and min_span_m > 20.0:
            spacing_m = max(25.0, min_span_m / 6.0)
            log(f"  region {rid}: small span ({min_span_m:.0f} m) -> anchor spacing adapted to {spacing_m:.1f} m")

        dlat = spacing_m / m_lat
        dlon = spacing_m / max(m_lon, 1000.0)
        lat_vals = np.arange(rs + 0.5 * dlat, rn, dlat, dtype=np.float64)
        lon_vals = np.arange(rw + 0.5 * dlon, re_, dlon, dtype=np.float64)
        if lat_vals.size == 0:
            lat_vals = np.array([0.5 * (rs + rn)], dtype=np.float64)
        if lon_vals.size == 0:
            lon_vals = np.array([0.5 * (rw + re_)], dtype=np.float64)

        lon_g, lat_g = np.meshgrid(lon_vals, lat_vals)
        la_all = lat_g.ravel()
        lo_all = lon_g.ravel()

        # Pre-filter to union of scene bboxes in this region
        in_scene = np.zeros(la_all.size, dtype=bool)
        for sc in scenes:
            bw, bs, be, bn = sc["bounds_wgs84"]
            in_scene |= (lo_all >= bw) & (lo_all <= be) & (la_all >= bs) & (la_all <= bn)
        la_all = la_all[in_scene]
        lo_all = lo_all[in_scene]
        if la_all.size == 0:
            continue

        # Strict geo_cfg include/exclude filter
        eff_fp_r = min(max_exclude_fp_r_m, 0.5 * max(span_n_m, span_e_m)) if (
            geo_cfg.exclude_bboxes or geo_cfg.exclude_frames_csv
        ) else 0.0
        # Never shrink exclusion buffer below actual footprint radius when real exclusions exist on normal maps
        if geo_cfg.exclude_bboxes or geo_cfg.exclude_frames_csv:
            eff_fp_r = max_exclude_fp_r_m if max(span_n_m, span_e_m) >= 10_000.0 else max(250.0, 0.15 * min_span_m)
        keep_geo = filter_points_by_regions(la_all, lo_all, geo_cfg, footprint_radius_m=eff_fp_r)
        la_all = la_all[keep_geo]
        lo_all = lo_all[keep_geo]
        if la_all.size == 0:
            continue

        # Tile surviving anchors into ~6.5 km spatial macro-chunks for blazing fast pyramid evaluation
        native_gsd = min(float(sc.get("native_gsd_m", 1.0)) for sc in scenes)
        eval_gsd = min(float(dp.anchor_eval_gsd_m), max(native_gsd, min_span_m / 128.0))
        eval_gsd = max(0.5, eval_gsd)
        macro_m = max(1500.0, min(6500.0, 800.0 * eval_gsd))
        mlat_step = macro_m / m_lat
        mlon_step = macro_m / max(m_lon, 1000.0)

        cy = np.floor((la_all - rs) / mlat_step).astype(np.int64)
        cx = np.floor((lo_all - rw) / mlon_step).astype(np.int64)
        cell_key = cy * 1_000_000 + cx
        order = np.argsort(cell_key)
        sorted_keys = cell_key[order]
        split_pts = np.flatnonzero(np.diff(sorted_keys)) + 1
        groups = np.split(order, split_pts)
        for grp in groups:
            chunk_jobs.append((rid, la_all[grp], lo_all[grp], eval_gsd, spacing_m, canny_thr))

    if not chunk_jobs:
        raise RuntimeError(
            "Zero candidate anchors survived region/bbox filtering. Check map_dir and [geo] include/exclude rules."
        )

    workers = max(1, min(len(chunk_jobs), int(dp.num_prep_workers), os.cpu_count() or 1))
    results: List[Dict[str, np.ndarray]] = []
    if workers == 1 or len(chunk_jobs) == 1:
        _anchor_worker_init(
            region_maps, eff_map_dir, prep_dir, dict(dem_meta_paths), int(dp.max_open_files), int(dp.gdal_cache_mb)
        )
        for job in chunk_jobs:
            r = _eval_anchor_chunk(job)
            if r:
                results.append(r)
    else:
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=mp.get_context("spawn"),
            initializer=_anchor_worker_init,
            initargs=(
                region_maps,
                eff_map_dir,
                prep_dir,
                dict(dem_meta_paths),
                int(dp.max_open_files),
                int(dp.gdal_cache_mb),
            ),
        ) as ex:
            for r in ex.map(_eval_anchor_chunk, chunk_jobs):
                if r:
                    results.append(r)

    keys = list(results[0].keys())
    merged = {k: np.concatenate([r[k] for r in results], axis=0) for k in keys}

    # Quality gates
    q_mask = (
        (merged["valid_coarse"] >= float(dp.min_valid_coarse))
        & (merged["edge_density"] >= float(dp.min_edge_density))
        & (merged["cloud_bright_frac"] <= float(dp.max_cloud_bright_frac))
    )
    if not q_mask.any():
        # Defensive fallback only for degenerate low-texture synthetic maps
        warnings.warn(
            "No anchors passed min_edge_density/cloud_bright_frac gates; relaxing to valid_coarse gate only.",
            RuntimeWarning,
            stacklevel=2,
        )
        q_mask = merged["valid_coarse"] >= max(0.3, float(dp.min_valid_coarse) * 0.5)
    if not q_mask.any():
        raise RuntimeError("Zero valid pixels found across all candidate anchors.")

    for k in keys:
        merged[k] = merged[k][q_mask]

    # Buffered spatial train/val split
    split_buf_m = min(
        max(500.0, float(cfg.physics.alt_max_m) * math.tan(math.radians(40.0))),
        0.25 * float(geo_cfg.val_block_km) * 1000.0,
    )
    split_code, block_ids = assign_spatial_val_split(
        merged["lat"],
        merged["lon"],
        val_block_km=float(geo_cfg.val_block_km),
        val_fraction=float(geo_cfg.val_fraction),
        seed=int(geo_cfg.val_seed),
        buffer_m=split_buf_m,
    )
    merged["split"] = split_code.astype(np.int8)
    merged["block_id"] = block_ids.astype(np.int64)
    merged["is_fine_valid"] = (
        (merged["valid_fine"] >= float(dp.min_valid_fine)) & (merged["dist_to_nodata_m"] >= 60.0)
    ).astype(np.uint8)

    part_npz = anchors_path + ".part.npz"
    np.savez(part_npz, **merged)
    os.replace(part_npz, anchors_path)
    drop_page_cache(anchors_path)

    n_total = int(merged["lat"].size)
    n_train = int((split_code == 0).sum())
    n_val = int((split_code == 1).sum())
    n_buf = int((split_code == -1).sum())
    n_fine = int(merged["is_fine_valid"].sum())

    meta = {
        "fingerprint": anchors_fp,
        "anchors_file": os.path.basename(anchors_path),
        "n_anchors_total": n_total,
        "n_anchors_train": n_train,
        "n_anchors_val": n_val,
        "n_anchors_buffer_drop": n_buf,
        "n_anchors_fine_valid": n_fine,
        "split_buffer_m": round(split_buf_m, 1),
        "size_mb": round(os.path.getsize(anchors_path) / (1024.0 ** 2), 3),
        "elapsed_s": round(time.time() - t0, 2),
    }
    _json_atomic_write(anchors_meta_path, meta)
    log(
        f"[prepare_data] anchors.npz: {n_total} kept (train={n_train}, val={n_val}, "
        f"buf_drop={n_buf}, fine_valid={n_fine}, {meta['size_mb']:.2f} MiB) in {meta['elapsed_s']:.1f} s"
    )
    return anchors_path, meta


# ---- Zero-GeoTIFF-read raw patch shard cache builder ---------------------------------------------

def _compute_patch_gsd_and_alt(
    dist_to_nodata_m: float,
    region_span_m: float,
    patch_px: int,
    cfg: RunConfig,
    rng: np.random.Generator,
) -> Tuple[float, float]:
    """Select stratified (alt_hint, patch_gsd) covering footprint + bank/shift margin inside valid map."""
    alt = sample_stratified_altitude_m(cfg.physics, rng)
    gsd_min = min(float(g) for g in cfg.data_prep.gsd_levels)
    gsd_max = max(float(g) for g in cfg.data_prep.gsd_levels)

    # Target ground span ~2.6 * alt so coarse shifts (±64 px, 1.35x) and fine 0.65x / ±22 deg bank fit
    raw_gsd = (2.6 * alt) / float(patch_px)

    # Cap patch size gracefully when near map border or on tiny synthetic maps
    avail_half_m = max(120.0, min(float(dist_to_nodata_m) * 1.15, 0.45 * float(region_span_m)))
    max_gsd_here = (2.0 * avail_half_m) / float(patch_px)
    if raw_gsd > max_gsd_here:
        raw_gsd = max(gsd_min, min(raw_gsd, max_gsd_here))
        alt = max(float(cfg.physics.alt_min_m), min(alt, (raw_gsd * float(patch_px)) / 2.6))

    gsd = float(np.clip(raw_gsd, gsd_min, gsd_max))
    return float(alt), gsd


def build_raw_patch_shards(
    anchors_path: str,
    regions: Sequence[Dict[str, Any]],
    map_entries: Sequence[Dict[str, Any]],
    eff_map_dir: str,
    prep_dir: str,
    dem_meta_paths: Mapping[int, str],
    cfg: RunConfig,
    geo_cfg: GeoRegionConfig,
    anchors_fp: str,
    force: bool = False,
    log: Callable[[str], None] = print,
) -> Tuple[str, Dict[str, Any]]:
    """Pre-extract sequentially-readable raw patch shards so GPU training does ZERO GeoTIFF reads."""
    dp = cfg.data_prep
    shards_dir = os.path.join(prep_dir, "shards")
    manifest_path = os.path.join(shards_dir, "manifest.json")
    index_npz_path = os.path.join(shards_dir, "index.npz")

    P = int(dp.shard_patch_px)
    bytes_per_sample = P * P * 4 + 7 * 4 + 16
    max_by_gb = max(1, int((float(dp.shard_cache_gb) * (1024.0 ** 3)) // bytes_per_sample))

    shards_fp = _sha256_json(
        {
            "anchors_fp": anchors_fp,
            "seed": int(cfg.seed),
            "shard_cache_gb": float(dp.shard_cache_gb),
            "shard_size": int(dp.shard_size),
            "shard_target_count": int(dp.shard_target_count),
            "shard_patch_px": P,
            "alt_min_m": float(cfg.physics.alt_min_m),
            "alt_max_m": float(cfg.physics.alt_max_m),
            "alt_high_boost_prob": float(cfg.physics.alt_high_boost_prob),
            "alt_low_boost_prob": float(cfg.physics.alt_low_boost_prob),
            "gsd_levels": list(dp.gsd_levels),
        }
    )

    if not force and os.path.isfile(manifest_path) and os.path.isfile(index_npz_path):
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                cached = json.load(f)
            if cached.get("fingerprint") == shards_fp and all(
                os.path.isfile(os.path.join(shards_dir, s["file"])) for s in cached.get("shards", [])
            ):
                log(
                    f"[prepare_data] reusing cached shard cache "
                    f"(train={cached['n_samples_train']}, val={cached['n_samples_val']}, "
                    f"{cached['total_size_gb']:.2f} GiB)"
                )
                return manifest_path, cached
        except Exception:
            pass

    t0 = time.time()
    os.makedirs(shards_dir, exist_ok=True)
    anc = np.load(anchors_path)
    lats = anc["lat"]
    lons = anc["lon"]
    rids = anc["region_id"]
    splits = anc["split"]
    dists = anc["dist_to_nodata_m"]
    slopes = anc["dem_slope_deg"]

    # Compute per-region metric span
    region_span_m: Dict[int, float] = {}
    region_maps: Dict[int, List[Dict[str, Any]]] = {}
    for reg in regions:
        rid = int(reg["region_id"])
        region_maps[rid] = [map_entries[i] for i in reg["scene_indices"]]
        rw, rs, re_, rn = reg["bounds_wgs84"]
        m_lat, m_lon = m_per_deg(0.5 * (rs + rn))
        region_span_m[rid] = min((rn - rs) * m_lat, (re_ - rw) * m_lon)

    train_idx = np.flatnonzero(splits == 0)
    val_idx = np.flatnonzero(splits == 1)
    if train_idx.size == 0:
        raise RuntimeError("Zero train anchors available for shard generation.")

    # Auto-scale target count gracefully for small maps while honoring shard_cache_gb ceiling
    avail_total = int(train_idx.size + val_idx.size)
    target_total = min(int(dp.shard_target_count), max_by_gb)
    if avail_total * 6 < target_total:
        target_total = max(min(target_total, 64), min(target_total, avail_total * 4))

    if val_idx.size > 0:
        val_frac = max(0.05, min(0.30, float(geo_cfg.val_fraction)))
        n_val_target = max(min(int(val_idx.size) * 2, 16), int(round(target_total * val_frac)))
        n_val_target = min(n_val_target, max(1, target_total // 2))
        n_train_target = max(1, target_total - n_val_target)
    else:
        n_val_target = 0
        n_train_target = target_total

    rng = np.random.default_rng(int(cfg.seed) + 1337)
    has_exclusions = bool(geo_cfg.exclude_bboxes or geo_cfg.exclude_frames_csv)

    def _plan_split_items(pool: np.ndarray, count: int, split_code: int) -> List[Tuple[float, float, float, int, int, float]]:
        if pool.size == 0 or count <= 0:
            return []
        # Slope-stratified weights: 50% uniform + 50% terrain-slope weighted so hills are richly represented
        p_slopes = slopes[pool].astype(np.float64)
        w_unif = np.full(pool.size, 1.0 / pool.size, dtype=np.float64)
        if float(p_slopes.max()) > 2.0:
            w_slope = np.clip(p_slopes, 0.5, 45.0)
            w_slope /= w_slope.sum()
            weights = 0.5 * w_unif + 0.5 * w_slope
        else:
            weights = w_unif

        # Small random jitter inside ±0.35 * cell_spacing_m prevents duplicate pixel grids when oversampling
        jitter_m = 0.35 * float(dp.cell_spacing_m)
        items: List[Tuple[float, float, float, int, int, float]] = []
        chosen = rng.choice(pool, size=count, replace=(count > pool.size), p=weights)
        for idx_a in chosen:
            rid = int(rids[idx_a])
            la = float(lats[idx_a])
            lo = float(lons[idx_a])
            m_lat, m_lon = m_per_deg(la)
            eff_jit = min(jitter_m, 0.15 * region_span_m[rid])
            if eff_jit > 1.0:
                la += float(rng.uniform(-eff_jit, eff_jit)) / m_lat
                lo += float(rng.uniform(-eff_jit, eff_jit)) / max(m_lon, 1000.0)
            alt_hint, gsd = _compute_patch_gsd_and_alt(
                float(dists[idx_a]), region_span_m[rid], P, cfg, rng
            )
            # Final strict per-patch exclusion guard with exact half-diagonal footprint radius
            if has_exclusions:
                half_diag_m = 0.5 * math.sqrt(2.0) * P * gsd
                if not bool(
                    filter_points_by_regions(
                        np.array([la]), np.array([lo]), geo_cfg, footprint_radius_m=half_diag_m
                    )[0]
                ):
                    continue
            items.append((la, lo, gsd, rid, int(split_code), alt_hint))
        return items

    train_items = _plan_split_items(train_idx, n_train_target, 0)
    val_items = _plan_split_items(val_idx, n_val_target, 1)

    shard_sz = max(1, int(dp.shard_size))
    jobs: List[Tuple[Any, ...]] = []
    shard_id_counter = 0
    for split_name, items in (("train", train_items), ("val", val_items)):
        for start in range(0, len(items), shard_sz):
            chunk = items[start : start + shard_sz]
            out_path = os.path.join(shards_dir, f"shard_{split_name}_{shard_id_counter:05d}.npz")
            jobs.append((shard_id_counter, split_name, out_path, chunk))
            shard_id_counter += 1

    if not jobs:
        raise RuntimeError("No shard jobs generated; check anchor availability and geo exclusions.")

    workers = max(1, min(len(jobs), int(dp.num_prep_workers), os.cpu_count() or 1))
    shard_results: List[Dict[str, Any]] = []
    if workers == 1 or len(jobs) == 1:
        _shard_worker_init(
            region_maps,
            eff_map_dir,
            prep_dir,
            dict(dem_meta_paths),
            int(dp.max_open_files),
            int(dp.gdal_cache_mb),
            P,
            float(dp.min_valid_coarse),
        )
        for job in jobs:
            res = _build_one_shard_worker(job)
            if res is not None:
                shard_results.append(res)
    else:
        with ProcessPoolExecutor(
            max_workers=workers,
            mp_context=mp.get_context("spawn"),
            initializer=_shard_worker_init,
            initargs=(
                region_maps,
                eff_map_dir,
                prep_dir,
                dict(dem_meta_paths),
                int(dp.max_open_files),
                int(dp.gdal_cache_mb),
                P,
                float(dp.min_valid_coarse),
            ),
        ) as ex:
            for res in ex.map(_build_one_shard_worker, jobs):
                if res is not None:
                    shard_results.append(res)

    shard_results.sort(key=lambda r: r["shard_id"])
    if not shard_results:
        raise RuntimeError("All shard samples failed min_valid_coarse check.")

    # Build fast in-memory sample index (`shards/index.npz`) for O(1) distractor lookup without opening shards
    idx_shard_slot: List[np.ndarray] = []
    idx_local: List[np.ndarray] = []
    idx_lat: List[np.ndarray] = []
    idx_lon: List[np.ndarray] = []
    idx_gsd: List[np.ndarray] = []
    idx_rid: List[np.ndarray] = []
    idx_split: List[np.ndarray] = []
    idx_alt: List[np.ndarray] = []

    manifest_shards: List[Dict[str, Any]] = []
    total_bytes = 0
    n_train_s = 0
    n_val_s = 0
    n_shards_train = 0
    n_shards_val = 0

    for slot, sr in enumerate(shard_results):
        cnt = int(sr["count"])
        meta_arr = sr["meta_f32"]
        ll_arr = sr["latlon_f64"]
        total_bytes += int(sr["size_bytes"])
        if sr["split"] == "train":
            n_train_s += cnt
            n_shards_train += 1
        else:
            n_val_s += cnt
            n_shards_val += 1

        idx_shard_slot.append(np.full(cnt, slot, dtype=np.int32))
        idx_local.append(np.arange(cnt, dtype=np.int32))
        idx_lat.append(ll_arr[:, 0])
        idx_lon.append(ll_arr[:, 1])
        idx_gsd.append(meta_arr[:, 2])
        idx_rid.append(meta_arr[:, 4].astype(np.int32))
        idx_split.append(meta_arr[:, 5].astype(np.int8))
        idx_alt.append(meta_arr[:, 6])

        manifest_shards.append(
            {
                "slot": int(slot),
                "shard_id": int(sr["shard_id"]),
                "split": sr["split"],
                "file": sr["file"],
                "count": cnt,
                "dropped": int(sr["dropped"]),
                "size_bytes": int(sr["size_bytes"]),
            }
        )

    part_idx = index_npz_path + ".part.npz"
    np.savez(
        part_idx,
        shard_slot=np.concatenate(idx_shard_slot),
        local_idx=np.concatenate(idx_local),
        lat=np.concatenate(idx_lat),
        lon=np.concatenate(idx_lon),
        gsd=np.concatenate(idx_gsd),
        region_id=np.concatenate(idx_rid),
        split=np.concatenate(idx_split),
        alt_hint=np.concatenate(idx_alt),
    )
    os.replace(part_idx, index_npz_path)

    manifest = {
        "fingerprint": shards_fp,
        "patch_px": P,
        "shards_dir": os.path.abspath(shards_dir),
        "index_file": "index.npz",
        "shards": manifest_shards,
        "n_shards_train": n_shards_train,
        "n_shards_val": n_shards_val,
        "n_samples_train": n_train_s,
        "n_samples_val": n_val_s,
        "total_size_bytes": total_bytes,
        "total_size_gb": round(total_bytes / (1024.0 ** 3), 4),
        "elapsed_s": round(time.time() - t0, 2),
    }
    _json_atomic_write(manifest_path, manifest)
    log(
        f"[prepare_data] shard cache: {len(manifest_shards)} shard(s) "
        f"(train={n_train_s}, val={n_val_s}, {manifest['total_size_gb']:.3f} GiB) in {manifest['elapsed_s']:.1f} s"
    )
    return manifest_path, manifest


# ---- Hard distractor anchor lookup (guaranteed disjoint, same split, 1-5 km nearby) --------------

def sample_hard_distractor_anchor(
    lats: np.ndarray,
    lons: np.ndarray,
    region_ids: np.ndarray,
    splits: np.ndarray,
    query_lat: float,
    query_lon: float,
    region_id: int,
    split: int,
    rng: np.random.Generator,
    alt_hints: Optional[np.ndarray] = None,
    query_alt_m: Optional[float] = None,
    min_dist_m: float = 1000.0,
    max_dist_m: float = 5000.0,
    alt_tol_ratio: float = 0.40,
    min_fallback_dist_m: float = 250.0,
    patch_radii_m: Optional[np.ndarray] = None,
    query_radius_m: Optional[float] = None,
    safety_margin_m: float = 250.0,
) -> Optional[int]:
    """Return index of a strictly non-overlapping same-region, same-split hard distractor.

    When `patch_radii_m` and `query_radius_m` are supplied, enforces the strict physical
    zero-overlap invariant `dist_m >= max(min_dist_m, query_radius_m + patch_radii_m[j] + safety_margin_m)`
    across all tiers (never falling back to overlapping crops!).
    """
    same = (region_ids == int(region_id)) & (splits == int(split))
    cand_idx = np.flatnonzero(same)
    if cand_idx.size <= 1:
        return None

    m_lat, m_lon = m_per_deg(float(query_lat))
    dn = (lats[cand_idx] - float(query_lat)) * m_lat
    de = (lons[cand_idx] - float(query_lon)) * m_lon
    dist_m = np.hypot(dn, de)

    strict_non_overlap = patch_radii_m is not None and query_radius_m is not None
    if strict_non_overlap:
        req_min = np.maximum(
            float(min_dist_m),
            float(query_radius_m) + np.asarray(patch_radii_m[cand_idx], dtype=np.float64) + float(safety_margin_m),
        )
        band_span = max(2000.0, float(max_dist_m) - float(min_dist_m))
        req_max = np.maximum(float(max_dist_m), req_min + band_span)
    else:
        req_min = np.full_like(dist_m, float(min_dist_m))
        req_max = np.full_like(dist_m, float(max_dist_m))

    # Tier 1: Prefer nearby non-overlapping band (+ same altitude band when available)
    in_band = (dist_m >= req_min) & (dist_m <= req_max)
    if alt_hints is not None and query_alt_m is not None and query_alt_m > 0.0:
        alt_rel = np.abs(alt_hints[cand_idx] - float(query_alt_m)) / max(float(query_alt_m), 1.0)
        band_alt = in_band & (alt_rel <= float(alt_tol_ratio))
        if band_alt.any():
            return int(cand_idx[rng.choice(np.flatnonzero(band_alt))])

    if in_band.any():
        return int(cand_idx[rng.choice(np.flatnonzero(in_band))])

    # Tier 2: Any strictly non-overlapping anchor >= req_min away (prefer matching altitude if available)
    far = dist_m >= req_min
    if far.any():
        if alt_hints is not None and query_alt_m is not None and query_alt_m > 0.0:
            alt_rel = np.abs(alt_hints[cand_idx] - float(query_alt_m)) / max(float(query_alt_m), 1.0)
            far_alt = far & (alt_rel <= float(alt_tol_ratio))
            if far_alt.any():
                return int(cand_idx[rng.choice(np.flatnonzero(far_alt))])
        return int(cand_idx[rng.choice(np.flatnonzero(far))])

    # When physical patch radii are enforced, NEVER return an overlapping ground crop!
    if strict_non_overlap:
        return None

    # Legacy fallback for radius-free anchor unit calls on tiny maps (< 1 km span)
    disjoint = dist_m >= float(min_fallback_dist_m)
    if disjoint.any():
        return int(cand_idx[rng.choice(np.flatnonzero(disjoint))])

    order = np.argsort(dist_m)
    if float(dist_m[order[-1]]) <= 1.0:
        return None
    top_k = order[max(1, int(len(order) * 0.75)) :]
    return int(cand_idx[rng.choice(top_k)])


# ---- Storage backends: ShardPatchStore (zero GeoTIFF reads) & StreamingMapStore ------------------

def _maybe_mirror_to_shm(
    shards_dir: str,
    manifest: Mapping[str, Any],
    use_shm_if_fits_gb: float,
) -> str:
    """Mirror small shard caches into /dev/shm when total size fits and /dev/shm has safe headroom."""
    if use_shm_if_fits_gb <= 0.0 or not os.path.isdir("/dev/shm"):
        return shards_dir
    total_bytes = int(manifest.get("total_size_bytes", 0))
    if total_bytes <= 0 or total_bytes > int(float(use_shm_if_fits_gb) * (1024.0 ** 3)):
        return shards_dir
    try:
        st = shutil.disk_usage("/dev/shm")
        if st.free < int(total_bytes * 1.5) + (256 << 20):
            return shards_dir
        fp = str(manifest.get("fingerprint", "cache"))[:16]
        shm_dir = os.path.join("/dev/shm", f"geoloc_ft_shards_{fp}")
        os.makedirs(shm_dir, exist_ok=True)
        for s in manifest.get("shards", []):
            src = os.path.join(shards_dir, s["file"])
            dst = os.path.join(shm_dir, s["file"])
            if not (os.path.isfile(dst) and os.path.getsize(dst) == os.path.getsize(src)):
                tmp = dst + ".part"
                shutil.copy2(src, tmp)
                os.replace(tmp, dst)
        return shm_dir
    except Exception:
        return shards_dir


class ShardPatchStore:
    """Zero-GeoTIFF-read raw patch store reading pre-extracted `.npz` shards (with bounded LRU)."""

    def __init__(
        self,
        manifest_path: str,
        split: str = "train",
        max_cached_shards: int = 2,
        use_shm_if_fits_gb: float = 0.0,
    ):
        self.manifest_path = os.path.abspath(manifest_path)
        self.split = str(split)
        self.max_cached_shards = max(1, int(max_cached_shards))

        with open(self.manifest_path, "r", encoding="utf-8") as f:
            self.manifest = json.load(f)

        base_dir = os.path.dirname(self.manifest_path)
        self.shards_dir = _maybe_mirror_to_shm(base_dir, self.manifest, float(use_shm_if_fits_gb))
        self.patch_px = int(self.manifest["patch_px"])
        self.shard_files = [os.path.join(self.shards_dir, s["file"]) for s in self.manifest["shards"]]

        idx_data = np.load(os.path.join(base_dir, self.manifest["index_file"]))
        all_split = idx_data["split"]
        if self.split == "train":
            sel = all_split == 0
        elif self.split == "val":
            sel = all_split == 1
        elif self.split == "all":
            sel = np.ones_like(all_split, dtype=bool)
        else:
            raise ValueError(f"Unknown split {self.split!r}; expected 'train', 'val', or 'all'")

        self.shard_slot = idx_data["shard_slot"][sel]
        self.local_idx = idx_data["local_idx"][sel]
        self.lats = idx_data["lat"][sel]
        self.lons = idx_data["lon"][sel]
        self.gsds = idx_data["gsd"][sel]
        self.region_ids = idx_data["region_id"][sel]
        self.splits = all_split[sel]
        self.alt_hints = idx_data["alt_hint"][sel]

        self._cache: OrderedDict[int, Dict[str, np.ndarray]] = OrderedDict()
        # Optional zero-CRC32 memory-mapped shard directories (<shards_dir>/mmap/<shard_stem>/*.npy).
        # Avoids 1.5s/sample ZIP CRC32 thrashing under shuffled multi-worker DataLoader reads.
        mmap_root = os.path.join(self.shards_dir, "mmap")
        self._mmap_dirs: List[Optional[str]] = []
        for sf in self.shard_files:
            stem = os.path.splitext(os.path.basename(sf))[0]
            cand = os.path.join(mmap_root, stem)
            if os.path.isfile(os.path.join(cand, "sat_u8.npy")):
                self._mmap_dirs.append(cand)
            else:
                self._mmap_dirs.append(None)
        self._mmap_handles: Dict[int, Dict[str, np.ndarray]] = {}

    def __len__(self) -> int:
        return int(self.lats.size)

    def _load_shard(self, slot: int) -> Dict[str, np.ndarray]:
        mdir = self._mmap_dirs[slot]
        if mdir is not None:
            mh = self._mmap_handles.get(slot)
            if mh is not None:
                return mh
            keys = ("sat_u8", "valid_u8", "dem_rel_i16", "meta_f32", "latlon_f64")
            mh = {k: np.load(os.path.join(mdir, f"{k}.npy"), mmap_mode="r") for k in keys}
            self._mmap_handles[slot] = mh
            return mh
        hit = self._cache.get(slot)
        if hit is not None:
            self._cache.move_to_end(slot)
            return hit
        with np.load(self.shard_files[slot]) as npz:
            data = {k: npz[k] for k in ("sat_u8", "valid_u8", "dem_rel_i16", "meta_f32", "latlon_f64")}
        self._cache[slot] = data
        self._cache.move_to_end(slot)
        while len(self._cache) > self.max_cached_shards:
            self._cache.popitem(last=False)
        return data

    def get_sample(self, idx: int) -> Dict[str, Any]:
        """Return one raw patch dict (zero GDAL/GeoTIFF IO)."""
        i = int(idx)
        slot = int(self.shard_slot[i])
        loc = int(self.local_idx[i])
        sh = self._load_shard(slot)
        sat_u8 = sh["sat_u8"][loc]
        valid_u8 = sh["valid_u8"][loc]
        dem_i16 = sh["dem_rel_i16"][loc]
        meta = sh["meta_f32"][loc]
        ll = sh["latlon_f64"][loc]
        return {
            "sat_f32": sat_u8.astype(np.float32) * (1.0 / 255.0),
            "sat_u8": sat_u8,
            "valid": valid_u8 > 0,
            "dem_rel_m": dem_i16.astype(np.float32) * 0.1,
            "z0_m": float(meta[3]),
            "lat": float(ll[0]),
            "lon": float(ll[1]),
            "gsd": float(meta[2]),
            "region_id": int(round(float(meta[4]))),
            "split": int(round(float(meta[5]))),
            "alt_hint": float(meta[6]),
            "meta_f32": meta,
            "sample_idx": i,
        }

    def sample_hard_distractor(
        self,
        idx: int,
        rng: np.random.Generator,
        min_dist_m: float = 1000.0,
        max_dist_m: float = 5000.0,
    ) -> Optional[Dict[str, Any]]:
        """Sample a strictly non-overlapping same-altitude nearby hard distractor raw patch."""
        i = int(idx)
        half_diag_m = 0.5 * math.sqrt(2.0) * float(self.patch_px) * np.asarray(self.gsds, dtype=np.float64)
        d_idx = sample_hard_distractor_anchor(
            self.lats,
            self.lons,
            self.region_ids,
            self.splits,
            query_lat=float(self.lats[i]),
            query_lon=float(self.lons[i]),
            region_id=int(self.region_ids[i]),
            split=int(self.splits[i]),
            rng=rng,
            alt_hints=self.alt_hints,
            query_alt_m=float(self.alt_hints[i]),
            min_dist_m=min_dist_m,
            max_dist_m=max_dist_m,
            patch_radii_m=half_diag_m,
            query_radius_m=float(half_diag_m[i]),
            safety_margin_m=250.0,
        )
        if d_idx is None:
            return None
        return self.get_sample(d_idx)

    def clear_cache(self) -> None:
        self._cache.clear()


class StreamingMapStore:
    """Streaming fallback raw patch store rendering directly from pyramids/GeoTIFFs + mmap DEMs."""

    def __init__(
        self,
        prepared_manifest: Mapping[str, Any],
        cfg: RunConfig,
        split: str = "train",
    ):
        self.prepared_manifest = dict(prepared_manifest)
        self.cfg = cfg
        self.split = str(split)
        self.patch_px = int(cfg.data_prep.shard_patch_px)

        anc = np.load(self.prepared_manifest["anchors_path"])
        all_split = anc["split"]
        if self.split == "train":
            sel = all_split == 0
        elif self.split == "val":
            sel = all_split == 1
        elif self.split == "all":
            sel = all_split >= 0
        else:
            raise ValueError(f"Unknown split {self.split!r}; expected 'train', 'val', or 'all'")

        self.lats = anc["lat"][sel]
        self.lons = anc["lon"][sel]
        self.region_ids = anc["region_id"][sel]
        self.splits = all_split[sel]
        self.dists = anc["dist_to_nodata_m"][sel]

        self.region_span_m: Dict[int, float] = {}
        for reg in self.prepared_manifest["regions"]:
            rid = int(reg["region_id"])
            rw, rs, re_, rn = reg["bounds_wgs84"]
            m_lat, m_lon = m_per_deg(0.5 * (rs + rn))
            self.region_span_m[rid] = min((rn - rs) * m_lat, (re_ - rw) * m_lon)

        # Lazily populated per worker process (safe across spawn!)
        self._pid: Optional[int] = None
        self._mapsets: Dict[int, MapSet] = {}
        self._dems: Dict[int, SharedDemMosaic | FlatDem] = {}

    def __len__(self) -> int:
        return int(self.lats.size)

    def _ensure_open(self) -> None:
        pid = os.getpid()
        if self._pid == pid and self._mapsets:
            return
        set_single_thread_env(self.cfg.data_prep.gdal_cache_mb)
        self._mapsets.clear()
        self._dems.clear()
        eff_map_dir = self.prepared_manifest["effective_map_dir"]
        prep_dir = self.prepared_manifest["prep_dir"]
        all_maps = self.prepared_manifest["maps"]
        max_open = int(self.cfg.data_prep.max_open_files)
        for reg in self.prepared_manifest["regions"]:
            rid = int(reg["region_id"])
            entries = [all_maps[i] for i in reg["scene_indices"]]
            self._mapsets[rid] = MapSet.from_index(
                {"maps": entries}, eff_map_dir, prep_dir, max_open_files=max_open
            )
            self._dems[rid] = SharedDemMosaic.open(reg["dem_meta_path"])
        self._pid = pid

    def get_sample(
        self,
        idx: int,
        rng: Optional[np.random.Generator] = None,
        alt_hint: Optional[float] = None,
        gsd: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Render one raw patch dict on-the-fly from pyramids/GeoTIFFs + mmap DEM."""
        self._ensure_open()
        i = int(idx)
        rid = int(self.region_ids[i])
        la = float(self.lats[i])
        lo = float(self.lons[i])
        local_rng = rng if rng is not None else np.random.default_rng(i + int(self.cfg.seed))
        if alt_hint is None or gsd is None:
            alt_s, gsd_s = _compute_patch_gsd_and_alt(
                float(self.dists[i]), self.region_span_m[rid], self.patch_px, self.cfg, local_rng
            )
            alt_use = float(alt_hint) if alt_hint is not None else alt_s
            gsd_use = float(gsd) if gsd is not None else gsd_s
        else:
            alt_use, gsd_use = float(alt_hint), float(gsd)

        sat_u8, valid_u8, dem_i16, z0 = _render_raw_patch(
            self._mapsets[rid], self._dems[rid], la, lo, gsd_use, self.patch_px
        )
        meta = np.array(
            [la, lo, gsd_use, z0, float(rid), float(self.splits[i]), alt_use], dtype=np.float32
        )
        return {
            "sat_f32": sat_u8.astype(np.float32) * (1.0 / 255.0),
            "sat_u8": sat_u8,
            "valid": valid_u8 > 0,
            "dem_rel_m": dem_i16.astype(np.float32) * 0.1,
            "z0_m": float(z0),
            "lat": la,
            "lon": lo,
            "gsd": gsd_use,
            "region_id": rid,
            "split": int(self.splits[i]),
            "alt_hint": alt_use,
            "meta_f32": meta,
            "sample_idx": i,
        }

    def sample_hard_distractor(
        self,
        idx: int,
        rng: np.random.Generator,
        min_dist_m: float = 1000.0,
        max_dist_m: float = 5000.0,
        alt_hint: Optional[float] = None,
        gsd: Optional[float] = None,
    ) -> Optional[Dict[str, Any]]:
        i = int(idx)
        est_r_m = (
            0.5 * math.sqrt(2.0) * float(self.patch_px) * float(gsd)
            if (gsd is not None and float(gsd) > 0.0)
            else max(500.0, 1.6 * float(alt_hint if alt_hint is not None else self.cfg.physics.alt_max_m))
        )
        patch_r = np.full(self.lats.shape, est_r_m, dtype=np.float64)
        d_idx = sample_hard_distractor_anchor(
            self.lats,
            self.lons,
            self.region_ids,
            self.splits,
            query_lat=float(self.lats[i]),
            query_lon=float(self.lons[i]),
            region_id=int(self.region_ids[i]),
            split=int(self.splits[i]),
            rng=rng,
            min_dist_m=min_dist_m,
            max_dist_m=max_dist_m,
            patch_radii_m=patch_r,
            query_radius_m=est_r_m,
            safety_margin_m=250.0,
        )
        if d_idx is None:
            return None
        return self.get_sample(d_idx, rng=rng, alt_hint=alt_hint, gsd=gsd)


class PreparedDataHandle:
    """Unified handle over prepared region assets supporting both ShardPatchStore and StreamingMapStore."""

    def __init__(self, manifest: Mapping[str, Any], cfg: RunConfig):
        self.manifest = dict(manifest)
        self.cfg = cfg
        self._anchors_cache: Optional[Dict[str, np.ndarray]] = None

    @classmethod
    def open(cls, work_dir: str, cfg: Optional[RunConfig] = None) -> "PreparedDataHandle":
        p = os.path.join(os.path.abspath(work_dir), "prepared_manifest.json")
        if not os.path.isfile(p):
            raise FileNotFoundError(f"Prepared manifest not found at {p}; run prepare_region_data first.")
        with open(p, "r", encoding="utf-8") as f:
            man = json.load(f)
        if cfg is None:
            from .settings import from_dict

            cfg = from_dict(man["frozen_manifest"]["run_config"], RunConfig)
        return cls(man, cfg)

    @property
    def storage_mode(self) -> str:
        return str(self.cfg.data_prep.storage_mode)

    def open_store(
        self,
        split: str = "train",
        storage_mode: Optional[str] = None,
        max_cached_shards: int = 2,
    ) -> ShardPatchStore | StreamingMapStore:
        mode = str(storage_mode or self.cfg.data_prep.storage_mode)
        if mode == "shard_cache":
            sm = self.manifest.get("shards_manifest_path")
            if not sm or not os.path.isfile(sm):
                raise FileNotFoundError(
                    "Shard cache manifest missing; re-run prepare_region_data with storage_mode='shard_cache'."
                )
            eff_shm_gb = 0.0 if os.environ.get("GEOLOC_DISABLE_SHM", "0") == "1" else float(self.cfg.data_prep.use_shm_if_fits_gb)
            return ShardPatchStore(
                manifest_path=sm,
                split=split,
                max_cached_shards=max_cached_shards,
                use_shm_if_fits_gb=eff_shm_gb,
            )
        if mode == "streaming":
            return StreamingMapStore(self.manifest, self.cfg, split=split)
        raise ValueError(f"Unknown storage_mode {mode!r}; expected 'shard_cache' or 'streaming'")

    def open_dem(self, region_id: int) -> SharedDemMosaic | FlatDem:
        for reg in self.manifest["regions"]:
            if int(reg["region_id"]) == int(region_id):
                return SharedDemMosaic.open(reg["dem_meta_path"])
        raise KeyError(f"Unknown region_id {region_id}")

    def load_anchors(self) -> Dict[str, np.ndarray]:
        if self._anchors_cache is None:
            with np.load(self.manifest["anchors_path"]) as z:
                self._anchors_cache = {k: z[k] for k in z.files}
        return self._anchors_cache

    def sample_hard_distractor_anchor(
        self,
        lat: float,
        lon: float,
        region_id: int,
        split: int,
        alt_m: float,
        rng: np.random.Generator,
        min_dist_m: float = 1000.0,
        max_dist_m: float = 5000.0,
    ) -> Optional[Dict[str, Any]]:
        """Sample a disjoint same-region, same-split nearby anchor dict from `anchors.npz`."""
        anc = self.load_anchors()
        d_idx = sample_hard_distractor_anchor(
            anc["lat"],
            anc["lon"],
            anc["region_id"],
            anc["split"],
            query_lat=float(lat),
            query_lon=float(lon),
            region_id=int(region_id),
            split=int(split),
            rng=rng,
            min_dist_m=min_dist_m,
            max_dist_m=max_dist_m,
        )
        if d_idx is None:
            return None
        return {
            "anchor_idx": d_idx,
            "lat": float(anc["lat"][d_idx]),
            "lon": float(anc["lon"][d_idx]),
            "region_id": int(anc["region_id"][d_idx]),
            "split": int(anc["split"][d_idx]),
            "dem_z_m": float(anc["dem_z_m"][d_idx]),
            "dem_slope_deg": float(anc["dem_slope_deg"][d_idx]),
            "dist_to_nodata_m": float(anc["dist_to_nodata_m"][d_idx]),
            "alt_m": float(alt_m),
        }


# ---- Top-level orchestration entrypoint ----------------------------------------------------------

def prepare_region_data(
    map_dir: str,
    work_dir: str,
    cfg: RunConfig,
    geo_cfg: GeoRegionConfig,
    dem_dir: Optional[str] = None,
    force: bool = False,
    log: Callable[[str], None] = print,
) -> Dict[str, Any]:
    """Run full idempotent data preparation for satellite + DEM regions.

    Steps:
      1. Discover satellite & DEM rasters, build lossless tiled DEFLATE copies + uint8 pyramids.
      2. Cluster scenes into connected geographic regions (fixes multi-region union-grid bug).
      3. Build per-region `SharedDemMosaic` float32 mmap and log exact % DEM coverage.
      4. Build spatial anchor manifest (`anchors.npz`) with geo filtering and buffered val split.
      5. When `storage_mode == "shard_cache"`, pre-extract compact raw patch shards for zero-GeoTIFF training.
    """
    t0 = time.time()
    raw_map_dir = os.path.abspath(os.path.expanduser(map_dir))
    work_abs = os.path.abspath(os.path.expanduser(work_dir))
    dem_abs = os.path.abspath(os.path.expanduser(dem_dir)) if dem_dir else None
    prep_dir = os.path.join(work_abs, "prep")
    dem_mosaic_dir = os.path.join(prep_dir, "dem_mosaics")
    os.makedirs(prep_dir, exist_ok=True)

    frozen_manifest = build_frozen_manifest(cfg, geo_cfg)
    log(
        f"[prepare_data] start work_dir={work_abs} storage_mode={cfg.data_prep.storage_mode} "
        f"manifest_sha256={frozen_manifest['manifest_sha256'][:12]}"
    )

    # 1. Rasters + pyramids
    eff_map_dir, map_entries, stored_dems, rasters_fp = _prepare_rasters_and_pyramids(
        raw_map_dir, dem_abs, work_abs, cfg, force=force, log=log
    )

    # 2. Connected region clustering
    regions = cluster_scene_regions(map_entries, gap_km=float(cfg.data_prep.region_cluster_gap_km))
    log(f"[prepare_data] clustered {len(map_entries)} scene(s) into {len(regions)} connected region(s)")

    # 3. Per-region SharedDemMosaic
    dem_meta_paths: Dict[int, str] = {}
    for reg in regions:
        rid = int(reg["region_id"])
        _, dem_meta_path, dem_meta = SharedDemMosaic.build(
            stored_dems,
            tuple(reg["bounds_wgs84"]),
            dem_mosaic_dir,
            region_id=rid,
            target_res_m=float(cfg.data_prep.dem_mosaic_res_m),
            gdal_cache_mb=int(cfg.data_prep.gdal_cache_mb),
            force=force,
            log=log,
        )
        dem_meta_paths[rid] = dem_meta_path
        reg["dem_meta_path"] = dem_meta_path
        reg["dem_coverage_pct"] = float(dem_meta.get("coverage_pct", 0.0))
        reg["dem_is_flat"] = bool(dem_meta.get("is_flat", True))

    # 4. Spatial anchor manifest
    anchors_path, anchors_meta = _build_anchors(
        regions=regions,
        map_entries=map_entries,
        eff_map_dir=eff_map_dir,
        prep_dir=prep_dir,
        dem_meta_paths=dem_meta_paths,
        cfg=cfg,
        geo_cfg=geo_cfg,
        rasters_fp=rasters_fp,
        force=force,
        log=log,
    )

    # 5. Raw patch shard cache (default)
    shards_manifest_path: Optional[str] = None
    shards_meta: Dict[str, Any] = {}
    if str(cfg.data_prep.storage_mode) == "shard_cache":
        shards_manifest_path, shards_meta = build_raw_patch_shards(
            anchors_path=anchors_path,
            regions=regions,
            map_entries=map_entries,
            eff_map_dir=eff_map_dir,
            prep_dir=prep_dir,
            dem_meta_paths=dem_meta_paths,
            cfg=cfg,
            geo_cfg=geo_cfg,
            anchors_fp=anchors_meta["fingerprint"],
            force=force,
            log=log,
        )

    summary = {
        "work_dir": work_abs,
        "prep_dir": prep_dir,
        "map_dir": raw_map_dir,
        "dem_dir": dem_abs,
        "effective_map_dir": eff_map_dir,
        "storage_mode": str(cfg.data_prep.storage_mode),
        "manifest_sha256": frozen_manifest["manifest_sha256"],
        "frozen_manifest": frozen_manifest,
        "maps": map_entries,
        "regions": regions,
        "anchors_path": anchors_path,
        "n_anchors_total": int(anchors_meta["n_anchors_total"]),
        "n_anchors_train": int(anchors_meta["n_anchors_train"]),
        "n_anchors_val": int(anchors_meta["n_anchors_val"]),
        "n_anchors_buffer_drop": int(anchors_meta["n_anchors_buffer_drop"]),
        "shards_manifest_path": shards_manifest_path,
        "n_shards_train": int(shards_meta.get("n_shards_train", 0)),
        "n_shards_val": int(shards_meta.get("n_shards_val", 0)),
        "n_samples_train": int(shards_meta.get("n_samples_train", 0)),
        "n_samples_val": int(shards_meta.get("n_samples_val", 0)),
        "shard_cache_gb_used": float(shards_meta.get("total_size_gb", 0.0)),
        "elapsed_s": round(time.time() - t0, 2),
    }
    _json_atomic_write(os.path.join(work_abs, "prepared_manifest.json"), summary)
    log(f"[prepare_data] complete in {summary['elapsed_s']:.1f} s")
    return summary
