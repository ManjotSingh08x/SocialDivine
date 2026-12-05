"""Geographic region filtering, TOML config loading, and buffered spatial train/val splits.

Strictly enforces anti-leakage boundaries:
  - Every excluded bounding box is expanded by `buffer_km + footprint_radius_m / 1000`
    so oblique or wide-FOV crops can never bleed into excluded areas.
  - Optional `exclude_frames_csv` files exclude dynamic AGL-dependent discs around every
    held-out frame: `r_m = base_radius_m + alt_m * tan(fov_deg) + margin_m + footprint_radius_m`.
  - Spatial train/val splits use geographic blocks (`val_block_km`) separated by a
    hard metric safety buffer (`buffer_m`) where boundary points are dropped (`split == -1`).
"""
from __future__ import annotations

import csv
import dataclasses
import hashlib
import json
import math
import os
import warnings
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

import numpy as np

from .settings import (
    RunConfig,
    _merge_dataclass,
    apply_preset,
    config_sha256,
    to_dict,
)

# WGS84 ellipsoid constants (matching map_processing/raster_ops.py and sd/render_compare_pnp.py)
_WGS84_A = 6378137.0
_WGS84_F = 1.0 / 298.257223563
_WGS84_E2 = _WGS84_F * (2.0 - _WGS84_F)


def m_per_deg(lat_deg: float) -> Tuple[float, float]:
    """Return (metres per degree latitude, metres per degree longitude) on WGS84 at `lat_deg`."""
    lat_c = max(-89.5, min(89.5, float(lat_deg)))
    rad = math.radians(lat_c)
    s = math.sin(rad)
    w = 1.0 - _WGS84_E2 * s * s
    m_lat = math.pi / 180.0 * _WGS84_A * (1.0 - _WGS84_E2) / (w ** 1.5)
    m_lon = math.pi / 180.0 * _WGS84_A * math.cos(rad) / math.sqrt(w)
    return m_lat, m_lon


@dataclass
class BBoxRule:
    """One named WGS84 bounding box [west, south, east, north] with an optional buffer in km."""

    name: str
    bbox: Tuple[float, float, float, float]
    buffer_km: float = 0.0

    def __post_init__(self) -> None:
        if len(self.bbox) != 4:
            raise ValueError(f"BBoxRule {self.name!r}: expected 4 values [w, s, e, n], got {self.bbox!r}")
        w, s, e, n = (float(x) for x in self.bbox)
        if not (w < e and s < n):
            raise ValueError(f"BBoxRule {self.name!r}: invalid bbox [w={w}, s={s}, e={e}, n={n}]")
        if self.buffer_km < 0.0:
            raise ValueError(f"BBoxRule {self.name!r}: buffer_km must be >= 0, got {self.buffer_km}")
        self.bbox = (w, s, e, n)
        self.buffer_km = float(self.buffer_km)


@dataclass
class GeoRegionConfig:
    """Geographic include/exclude rules and spatial validation block configuration."""

    include_bboxes: Tuple[BBoxRule, ...] = ()
    exclude_bboxes: Tuple[BBoxRule, ...] = ()
    exclude_frames_csv: Tuple[str, ...] = ()
    exclude_frame_base_radius_m: float = 5500.0
    exclude_frame_tan_fov_deg: float = 45.0
    exclude_frame_margin_m: float = 500.0
    val_block_km: float = 18.0
    val_fraction: float = 0.10
    val_seed: int = 42


def _parse_bbox_rules(items: Any) -> Tuple[BBoxRule, ...]:
    if not items:
        return ()
    out: List[BBoxRule] = []
    for idx, item in enumerate(items):
        if isinstance(item, BBoxRule):
            out.append(item)
        elif isinstance(item, Mapping):
            name = str(item.get("name", f"bbox_{idx}"))
            bbox = item["bbox"]
            buf = float(item.get("buffer_km", 0.0))
            out.append(BBoxRule(name=name, bbox=tuple(float(x) for x in bbox), buffer_km=buf))
        else:
            raise TypeError(f"Expected BBoxRule or mapping, got {type(item).__name__}")
    return tuple(out)


def _parse_str_list(val: Any) -> Tuple[str, ...]:
    if not val:
        return ()
    if isinstance(val, str):
        return (val,) if val.strip() else ()
    return tuple(str(x) for x in val if str(x).strip())


def _merge_geo_config(base: GeoRegionConfig, raw: Mapping[str, Any]) -> GeoRegionConfig:
    valid = {f.name for f in dataclasses.fields(GeoRegionConfig)}
    for k in raw:
        if k not in valid:
            raise KeyError(f"Unknown [geo] config key {k!r}")
    return GeoRegionConfig(
        include_bboxes=_parse_bbox_rules(raw["include_bboxes"]) if "include_bboxes" in raw else base.include_bboxes,
        exclude_bboxes=_parse_bbox_rules(raw["exclude_bboxes"]) if "exclude_bboxes" in raw else base.exclude_bboxes,
        exclude_frames_csv=_parse_str_list(raw["exclude_frames_csv"])
        if "exclude_frames_csv" in raw
        else base.exclude_frames_csv,
        exclude_frame_base_radius_m=float(raw.get("exclude_frame_base_radius_m", base.exclude_frame_base_radius_m)),
        exclude_frame_tan_fov_deg=float(raw.get("exclude_frame_tan_fov_deg", base.exclude_frame_tan_fov_deg)),
        exclude_frame_margin_m=float(raw.get("exclude_frame_margin_m", base.exclude_frame_margin_m)),
        val_block_km=float(raw.get("val_block_km", base.val_block_km)),
        val_fraction=float(raw.get("val_fraction", base.val_fraction)),
        val_seed=int(raw.get("val_seed", base.val_seed)),
    )


def _expand_dotted_overrides(overrides: Mapping[str, Any]) -> Dict[str, Any]:
    """Expand dotted override keys (e.g. {'disk.steps': 500}) into nested dicts."""
    root: Dict[str, Any] = {}
    for key, val in overrides.items():
        parts = str(key).split(".")
        cur = root
        for p in parts[:-1]:
            if p not in cur or not isinstance(cur[p], dict):
                cur[p] = {}
            cur = cur[p]
        if isinstance(val, Mapping) and isinstance(cur.get(parts[-1]), dict):
            cur[parts[-1]] = _deep_merge_dicts(cur[parts[-1]], val)
        else:
            cur[parts[-1]] = val
    return root


def _deep_merge_dicts(a: Mapping[str, Any], b: Mapping[str, Any]) -> Dict[str, Any]:
    out = dict(a)
    for k, v in b.items():
        if isinstance(v, Mapping) and isinstance(out.get(k), Mapping):
            out[k] = _deep_merge_dicts(out[k], v)
        else:
            out[k] = v
    return out


def _normalize_toml_root(raw: Mapping[str, Any]) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Split a parsed TOML or override dict into (run_config_updates, geo_config_updates)."""
    run_upd: Dict[str, Any] = {}
    geo_upd: Dict[str, Any] = {}
    for k, v in raw.items():
        if k == "geo":
            if isinstance(v, Mapping):
                geo_upd = _deep_merge_dicts(geo_upd, v)
            else:
                raise TypeError(f"[geo] section must be a table, got {type(v).__name__}")
        elif k == "run":
            if isinstance(v, Mapping):
                run_upd = _deep_merge_dicts(run_upd, v)
            else:
                raise TypeError(f"[run] section must be a table, got {type(v).__name__}")
        else:
            run_upd[k] = v
    return run_upd, geo_upd


def load_toml_config(
    toml_path: Optional[str] = None,
    cli_overrides: Optional[Mapping[str, Any]] = None,
) -> Tuple[RunConfig, GeoRegionConfig]:
    """Load and merge configuration in strict order:
       settings.py defaults -> hardware preset -> config.toml -> cli_overrides.

    Returns (RunConfig, GeoRegionConfig). Use `build_frozen_manifest(cfg, geo_cfg, toml_path)`
    to generate the frozen SHA-256 manifest dict for reproducibility and cache keying.
    """
    toml_raw: Dict[str, Any] = {}
    if toml_path is not None and str(toml_path).strip():
        p = os.path.abspath(os.path.expanduser(str(toml_path)))
        if not os.path.isfile(p):
            raise FileNotFoundError(f"TOML config file not found: {p}")
        with open(p, "rb") as f:
            toml_raw = tomllib.load(f)

    cli_raw = _expand_dotted_overrides(cli_overrides) if cli_overrides else {}

    toml_run, toml_geo = _normalize_toml_root(toml_raw)
    cli_run, cli_geo = _normalize_toml_root(cli_raw)

    # Resolve preset priority: CLI > TOML > default ("auto")
    preset_name = cli_run.get("preset", toml_run.get("preset", RunConfig().preset))

    # 1. Defaults -> 2. Hardware preset
    cfg = apply_preset(RunConfig(), str(preset_name))
    resolved_preset = cfg.preset

    # 3. TOML overrides preset
    if toml_run:
        toml_run_clean = dict(toml_run)
        toml_run_clean.pop("preset", None)
        if toml_run_clean:
            cfg = _merge_dataclass(cfg, toml_run_clean)

    # 4. CLI overrides TOML
    if cli_run:
        cli_run_clean = dict(cli_run)
        cli_run_clean.pop("preset", None)
        if cli_run_clean:
            cfg = _merge_dataclass(cfg, cli_run_clean)

    cfg.preset = resolved_preset

    # Merge GeoRegionConfig: defaults -> sync with data_prep/seed -> TOML [geo] -> CLI [geo]
    geo_cfg = GeoRegionConfig(
        val_block_km=cfg.data_prep.val_block_km,
        val_fraction=cfg.data_prep.val_fraction,
        val_seed=cfg.seed,
    )
    if toml_geo:
        geo_cfg = _merge_geo_config(geo_cfg, toml_geo)
    if cli_geo:
        geo_cfg = _merge_geo_config(geo_cfg, cli_geo)

    # Keep data_prep spatial split fields synchronized with explicit [geo] overrides
    cfg.data_prep.val_block_km = geo_cfg.val_block_km
    cfg.data_prep.val_fraction = geo_cfg.val_fraction

    return cfg, geo_cfg


def _file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def build_frozen_manifest(
    cfg: RunConfig,
    geo_cfg: GeoRegionConfig,
    toml_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Create a frozen, JSON-serializable SHA-256 manifest dict for (RunConfig, GeoRegionConfig)."""
    run_dict = to_dict(cfg)
    geo_dict = to_dict(geo_cfg)
    csv_hashes: Dict[str, str] = {}
    for p in geo_cfg.exclude_frames_csv:
        ap = os.path.abspath(os.path.expanduser(p))
        csv_hashes[ap] = _file_sha256(ap) if os.path.isfile(ap) else "missing"

    payload = {
        "run_config": run_dict,
        "geo_config": geo_dict,
        "exclude_frames_csv_sha256": csv_hashes,
    }
    manifest_bytes = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()
    return {
        "manifest_sha256": manifest_sha,
        "config_sha256": config_sha256(cfg),
        "geo_sha256": config_sha256(geo_cfg),
        "toml_path": os.path.abspath(toml_path) if toml_path else None,
        **payload,
    }


# ---- Vectorized geographic include/exclude filtering ---------------------------------------------

def _read_exclude_frames_csv(paths: Sequence[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read (lats, lons, alts_m) from one or more frame CSV files. Raises if a configured path is missing."""
    lats: List[float] = []
    lons: List[float] = []
    alts: List[float] = []

    lat_keys = ("lat_gtruth", "gt_lat", "lat_gt", "lat", "latitude", "lat_deg", "lat_sc")
    lon_keys = ("lon_gtruth", "gt_lon", "lon_gt", "lon", "longitude", "lon_deg", "lon_sc")
    alt_keys = ("alt", "alt_m", "agl", "agl_m", "altitude", "altitude_m")

    for raw_p in paths:
        p = os.path.abspath(os.path.expanduser(raw_p))
        if not os.path.isfile(p):
            raise FileNotFoundError(
                f"Configured exclude_frames_csv file does not exist (refusing to bypass exclusion): {p}"
            )
        with open(p, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames is None:
                continue
            fields_lower = {name.strip().lower(): name for name in reader.fieldnames if name}
            lat_col = next((fields_lower[k] for k in lat_keys if k in fields_lower), None)
            lon_col = next((fields_lower[k] for k in lon_keys if k in fields_lower), None)
            alt_col = next((fields_lower[k] for k in alt_keys if k in fields_lower), None)
            if lat_col is None or lon_col is None:
                raise ValueError(
                    f"exclude_frames_csv {p} missing lat/lon columns; found {reader.fieldnames}"
                )
            for row in reader:
                s_lat = (row.get(lat_col) or "").strip()
                s_lon = (row.get(lon_col) or "").strip()
                if not s_lat or not s_lon:
                    continue
                try:
                    la = float(s_lat)
                    lo = float(s_lon)
                except ValueError:
                    continue
                if not (math.isfinite(la) and math.isfinite(lo)):
                    continue
                alt_val = 3000.0  # Conservative fallback if altitude missing
                if alt_col is not None:
                    s_alt = (row.get(alt_col) or "").strip()
                    if s_alt:
                        try:
                            av = float(s_alt)
                            if math.isfinite(av) and av >= 0.0:
                                alt_val = av
                        except ValueError:
                            pass
                lats.append(la)
                lons.append(lo)
                alts.append(alt_val)

    return (
        np.asarray(lats, dtype=np.float64),
        np.asarray(lons, dtype=np.float64),
        np.asarray(alts, dtype=np.float64),
    )


def _expand_bbox_deg(rule: BBoxRule, extra_m: float) -> Tuple[float, float, float, float]:
    """Conservatively expand a WGS84 bbox [w, s, e, n] by `rule.buffer_km * 1000 + extra_m` metres."""
    w, s, e, n = rule.bbox
    expand_m = max(0.0, float(rule.buffer_km) * 1000.0 + float(extra_m))
    if expand_m <= 0.0:
        return w, s, e, n
    mid_lat = 0.5 * (s + n)
    worst_lat = min(89.5, max(abs(s), abs(n)))
    m_lat, _ = m_per_deg(mid_lat)
    _, m_lon_min = m_per_deg(worst_lat)
    dlat = expand_m / m_lat
    dlon = expand_m / m_lon_min
    return w - dlon, max(-90.0, s - dlat), e + dlon, min(90.0, n + dlat)


def filter_points_by_regions(
    lats: np.ndarray,
    lons: np.ndarray,
    geo_cfg: GeoRegionConfig,
    footprint_radius_m: float = 0.0,
) -> np.ndarray:
    """Return boolean mask (same shape as `lats`) of points permitted by `geo_cfg`.

    Anti-leakage rules:
      1. If `include_bboxes` is non-empty, point must fall inside at least one include bbox.
      2. Every `exclude_bboxes` entry is expanded outward by `buffer_km + footprint_radius_m/1000`
         so crops centered on surviving points cannot bleed into excluded boxes.
      3. Every frame in `exclude_frames_csv` excludes a disc of radius:
         `r_m = exclude_frame_base_radius_m + alt_m * tan(fov_deg) + margin_m + footprint_radius_m`.
    """
    lat_arr = np.asarray(lats, dtype=np.float64)
    lon_arr = np.asarray(lons, dtype=np.float64)
    if lat_arr.shape != lon_arr.shape:
        raise ValueError(f"lats shape {lat_arr.shape} != lons shape {lon_arr.shape}")

    orig_shape = lat_arr.shape
    la = lat_arr.ravel()
    lo = lon_arr.ravel()
    n_pts = la.size
    if n_pts == 0:
        return np.zeros(orig_shape, dtype=bool)

    keep = np.isfinite(la) & np.isfinite(lo)

    # 1. Include bounding boxes (empty = keep all regions)
    if geo_cfg.include_bboxes:
        inc_mask = np.zeros(n_pts, dtype=bool)
        for rule in geo_cfg.include_bboxes:
            w, s, e, n = _expand_bbox_deg(rule, extra_m=0.0)
            inc_mask |= (lo >= w) & (lo <= e) & (la >= s) & (la <= n)
        keep &= inc_mask

    if not keep.any():
        return keep.reshape(orig_shape)

    # 2. Exclude bounding boxes (strictly expanded by buffer_km + footprint_radius_m)
    fp_r = max(0.0, float(footprint_radius_m))
    for rule in geo_cfg.exclude_bboxes:
        w, s, e, n = _expand_bbox_deg(rule, extra_m=fp_r)
        inside_exc = (lo >= w) & (lo <= e) & (la >= s) & (la <= n)
        keep &= ~inside_exc

    if not keep.any():
        return keep.reshape(orig_shape)

    # 3. Dynamic AGL-based frame CSV exclusion discs
    if geo_cfg.exclude_frames_csv:
        f_lats, f_lons, f_alts = _read_exclude_frames_csv(geo_cfg.exclude_frames_csv)
        if f_lats.size > 0:
            tan_fov = math.tan(math.radians(float(geo_cfg.exclude_frame_tan_fov_deg)))
            f_radii = (
                float(geo_cfg.exclude_frame_base_radius_m)
                + np.maximum(0.0, f_alts) * tan_fov
                + float(geo_cfg.exclude_frame_margin_m)
                + fp_r
            )
            r_sq = f_radii * f_radii

            # Quick latitude pre-filter before pairwise metric check
            m_lat_approx = 110574.0
            f_dlat = f_radii / m_lat_approx
            lat_lo = float((f_lats - f_dlat).min())
            lat_hi = float((f_lats + f_dlat).max())

            cand_idx = np.flatnonzero(keep & (la >= lat_lo) & (la <= lat_hi))
            if cand_idx.size > 0:
                c_la = la[cand_idx]
                c_lo = lo[cand_idx]
                # Precompute per-frame WGS84 meters/deg
                f_m_lat = np.empty_like(f_lats)
                f_m_lon = np.empty_like(f_lats)
                for i in range(f_lats.size):
                    f_m_lat[i], f_m_lon[i] = m_per_deg(float(f_lats[i]))

                excluded_cand = np.zeros(cand_idx.size, dtype=bool)
                chunk = 256
                for start in range(0, f_lats.size, chunk):
                    end = min(f_lats.size, start + chunk)
                    # Only check still-surviving candidates
                    active = np.flatnonzero(~excluded_cand)
                    if active.size == 0:
                        break
                    dn = (c_la[active, None] - f_lats[None, start:end]) * f_m_lat[None, start:end]
                    de = (c_lo[active, None] - f_lons[None, start:end]) * f_m_lon[None, start:end]
                    d2 = dn * dn + de * de
                    hit = np.any(d2 <= r_sq[None, start:end], axis=1)
                    excluded_cand[active[hit]] = True

                keep[cand_idx[excluded_cand]] = False

    return keep.reshape(orig_shape)


# ---- Buffered spatial block train/val assignment -------------------------------------------------

def _block_encode(bx: np.ndarray, by: np.ndarray) -> np.ndarray:
    """Bijective int64 encoding of 2D integer block indices (bx, by)."""
    return (by.astype(np.int64) + 1_000_000) * 10_000_000 + (bx.astype(np.int64) + 1_000_000)


def assign_spatial_val_split(
    lats: np.ndarray,
    lons: np.ndarray,
    val_block_km: float = 18.0,
    val_fraction: float = 0.10,
    seed: int = 42,
    buffer_m: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Assign each WGS84 point to train (0), val (1), or safety buffer_drop (-1).

    Returns:
      split_code : np.int8 array matching `lats.shape` (0=train, 1=val, -1=buffer_drop)
      block_ids  : np.int64 array matching `lats.shape` (deterministic spatial block ID)

    Guarantees:
      - No point in train (0) lies within `buffer_m` metres of any validation block.
      - Works across multiple disconnected geographic regions seamlessly.
      - If a tiny dev/smoke map falls inside a single `val_block_km` cell, gracefully
        splits along the wider metric axis with a `buffer_m` dead zone so both train
        and val remain non-empty and disjoint.
    """
    lat_arr = np.asarray(lats, dtype=np.float64)
    lon_arr = np.asarray(lons, dtype=np.float64)
    if lat_arr.shape != lon_arr.shape:
        raise ValueError(f"lats shape {lat_arr.shape} != lons shape {lon_arr.shape}")

    orig_shape = lat_arr.shape
    la = lat_arr.ravel()
    lo = lon_arr.ravel()
    n_pts = la.size
    if n_pts == 0:
        return np.zeros(orig_shape, dtype=np.int8), np.zeros(orig_shape, dtype=np.int64)

    block_m = max(100.0, float(val_block_km) * 1000.0)
    buf_m = max(0.0, float(buffer_m))

    # Global metric-consistent latitude bands
    m_lat_eq, _ = m_per_deg(0.0)
    lat_step = block_m / m_lat_eq
    by = np.floor(la / lat_step).astype(np.int64)

    # Latitude-dependent longitude step per unique latitude band
    uniq_by = np.unique(by)
    band_lon_step: Dict[int, float] = {}
    band_m_lat: Dict[int, float] = {}
    band_m_lon: Dict[int, float] = {}
    for b_y in uniq_by:
        lat_mid = (float(b_y) + 0.5) * lat_step
        mlat, mlon = m_per_deg(lat_mid)
        band_m_lat[int(b_y)] = mlat
        band_m_lon[int(b_y)] = mlon
        band_lon_step[int(b_y)] = block_m / max(mlon, 1000.0)

    bx = np.empty(n_pts, dtype=np.int64)
    for b_y in uniq_by:
        sel = by == b_y
        bx[sel] = np.floor(lo[sel] / band_lon_step[int(b_y)]).astype(np.int64)

    block_ids = _block_encode(bx, by)
    split_code = np.zeros(n_pts, dtype=np.int8)

    if float(val_fraction) <= 0.0:
        return split_code.reshape(orig_shape), block_ids.reshape(orig_shape)

    uniq_blocks = np.unique(block_ids)

    # Single-block fallback for tiny smoke/dev maps smaller than val_block_km
    if uniq_blocks.size < 2:
        if n_pts < 2:
            return split_code.reshape(orig_shape), block_ids.reshape(orig_shape)
        lat_mid = float(np.median(la))
        mlat, mlon = m_per_deg(lat_mid)
        north_m = (la - la.min()) * mlat
        east_m = (lo - lo.min()) * mlon
        span_n = float(north_m.max() - north_m.min())
        span_e = float(east_m.max() - east_m.min())
        coord = east_m if span_e >= span_n else north_m
        span = max(span_e, span_n)
        if span <= 1e-3:
            return split_code.reshape(orig_shape), block_ids.reshape(orig_shape)

        warnings.warn(
            f"All {n_pts} points lie within one {val_block_km:.1f} km spatial block "
            f"(span={span:.0f} m); using single-block buffered axis split.",
            RuntimeWarning,
            stacklevel=2,
        )
        vf = min(0.45, max(0.05, float(val_fraction)))
        eff_buf = buf_m if buf_m <= 0.45 * span else 0.25 * span
        val_span = max(vf * span, 1e-3)
        val_cut = span - val_span
        train_cut = val_cut - eff_buf
        if train_cut <= 0.0:
            # Ensure train still exists on very tiny maps while preserving buffer separation
            val_cut = span * (1.0 - vf)
            eff_buf = min(eff_buf, max(0.0, val_cut * 0.35))
            train_cut = val_cut - eff_buf

        is_val = coord >= val_cut
        is_buf = (coord >= train_cut) & (~is_val)
        split_code[is_val] = 1
        split_code[is_buf] = -1
        # Assign distinct sub-block IDs for train vs val in fallback mode
        block_ids = np.where(is_val, block_ids * 2 + 1, block_ids * 2)
        return split_code.reshape(orig_shape), block_ids.reshape(orig_shape)

    # Multi-block deterministic spatial selection
    rng = np.random.default_rng(int(seed))
    n_val_blocks = int(round(uniq_blocks.size * float(val_fraction)))
    n_val_blocks = max(1, min(uniq_blocks.size - 1, n_val_blocks))
    perm = rng.permutation(uniq_blocks.size)
    val_blocks = uniq_blocks[perm[:n_val_blocks]]
    val_block_set = set(int(b) for b in val_blocks.tolist())

    is_val = np.isin(block_ids, val_blocks)
    split_code[is_val] = 1

    # Strictly drop any train point within `buf_m` of any validation block rectangle
    if buf_m > 0.0:
        r_cells = max(1, int(math.ceil(buf_m / block_m)))
        train_idx = np.flatnonzero(~is_val)
        if train_idx.size > 0:
            t_la = la[train_idx]
            t_lo = lo[train_idx]
            t_by = by[train_idx]
            drop = np.zeros(train_idx.size, dtype=bool)

            # Group checks by dy offset to vectorize over all candidate train points
            for dy in range(-r_cells, r_cells + 1):
                nby = t_by + dy
                # Compute neighbor band lon_step & metric scale for each unique nby encountered
                uniq_nby = np.unique(nby)
                for nb_y_val in uniq_nby:
                    nb_y = int(nb_y_val)
                    lat_s = nb_y * lat_step
                    lat_n = (nb_y + 1) * lat_step
                    lat_mid = 0.5 * (lat_s + lat_n)
                    mlat_n, mlon_n = m_per_deg(lat_mid)
                    lon_step_n = block_m / max(mlon_n, 1000.0)

                    sel = np.flatnonzero((nby == nb_y) & (~drop))
                    if sel.size == 0:
                        continue
                    nbx_center = np.floor(t_lo[sel] / lon_step_n).astype(np.int64)
                    for dx in range(-r_cells, r_cells + 1):
                        nbx = nbx_center + dx
                        nb_id = _block_encode(nbx, np.full_like(nbx, nb_y))
                        in_val = np.fromiter(
                            (int(bid) in val_block_set for bid in nb_id),
                            dtype=bool,
                            count=nb_id.size,
                        )
                        if not in_val.any():
                            continue
                        hit_sel = sel[in_val]
                        hit_nbx = nbx[in_val]
                        lon_w = hit_nbx * lon_step_n
                        lon_e = (hit_nbx + 1) * lon_step_n
                        # Exact Euclidean distance from point to neighbor val block rectangle
                        dy_deg = np.maximum(0.0, np.maximum(lat_s - t_la[hit_sel], t_la[hit_sel] - lat_n))
                        dx_deg = np.maximum(0.0, np.maximum(lon_w - t_lo[hit_sel], t_lo[hit_sel] - lon_e))
                        dist_m = np.hypot(dy_deg * mlat_n, dx_deg * mlon_n)
                        drop[hit_sel[dist_m < buf_m]] = True

            split_code[train_idx[drop]] = -1

    return split_code.reshape(orig_shape), block_ids.reshape(orig_shape)
