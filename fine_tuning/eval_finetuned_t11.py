#!/usr/bin/env python3
"""Multi-GPU evaluation harness for fine-tuned (CAEVL, DISK, LightGlue) checkpoints in production T11.

Evaluates freshly fine-tuned coarse retrieval (CAEVL) and fine matching (DISK + LightGlue) weights
directly inside the production `T11` localisation pipeline via its artefacts-bundled model hooks:
  - `<store>/models/caevl.pt` + `<store>/query_mean.json` (with strict SHA-256 verification)
  - `<store>/models/disk.pt`
  - `<store>/models/lg_disk.pt`
  - `<store>/dem/` + `index.json["dem"]` (real region elevation map tiles)

Supports up to 4 paired experimental arms on any region (e.g., Pokhran `test400` regression check
and unseen Dahisar `all` 500 frames with `<300 m`, `>=250 m`, and `>300 m` altitude slices):
  1. `T11_Baseline`      : Baseline CAEVL store + baseline DISK + baseline LightGlue
  2. `T11_FT_CoarseOnly` : Fine-tuned CAEVL store + baseline DISK + baseline LightGlue
  3. `T11_FT_FineOnly`   : Baseline CAEVL store + fine-tuned DISK/LightGlue
  4. `T11_FT_Full`       : Fine-tuned CAEVL store + fine-tuned DISK/LightGlue

Execution guarantees:
  - Enforces single-thread BLAS/OMP/MKL/NUMEXPR/GDAL before importing numpy/cv2/torch, plus
    `cv2.setNumThreads(1)` and `torch.set_num_threads(1)` in every `spawn` worker.
  - Builds overview pyramids ONCE per satellite map under `<work_dir>/shared_base/` (or reuses
    pyramids from `--baseline-store` when available) and symlinks them across stores.
  - Runs tile embedding in an isolated `spawn` child process so the parent process holds zero GPU
    memory when parallel evaluation workers launch.
  - Writes atomic, SHA-256-verified, resumable per-arm JSONL checkpoints under `<work_dir>/eval/`.
"""
from __future__ import annotations

import os

# Must be set at line 1 BEFORE importing numpy / cv2 / torch / rasterio.
for _ev in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "GDAL_NUM_THREADS",
):
    os.environ[_ev] = "1"
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("GDAL_CACHEMAX", "256")

import argparse
import csv
import datetime as _dt
import hashlib
import json
import math
import multiprocessing as mp
import random
import shutil
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

# ---- Constants -----------------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CODE_DIR = REPO_ROOT / "submission" / "code"
DEFAULT_MODELS_DIR = REPO_ROOT / "submission" / "models"

DEFAULT_GSD_LEVELS: Tuple[float, ...] = (
    0.57, 0.8, 1.13, 1.6, 2.26, 3.2, 4.5, 6.4, 9.0, 12.8, 18.0, 25.6, 36.0,
)
DEFAULT_PYRAMID_FACTORS: Tuple[int, ...] = (4, 8, 16, 32, 64, 128, 256)
BANDS_4: Tuple[str, ...] = ("0-300 m", "300-1000 m", "1000-2000 m", ">=2000 m")
SLICE_ORDER: Tuple[str, ...] = ("all", "lt_300m", "ge_250m", "gt_300m")
ALL_ARMS: Tuple[str, ...] = (
    "T11_Baseline",
    "T11_FT_CoarseOnly",
    "T11_FT_FineOnly",
    "T11_FT_Full",
)

# ---- Utility & Atomic I/O Helpers ----------------------------------------------------------------


def _utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _json_clean(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else obj
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, np.ndarray):
        return [_json_clean(x) for x in obj.tolist()]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _json_clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_clean(x) for x in obj]
    return str(obj)


def _write_json_atomic(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(_json_clean(obj), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _write_jsonl_atomic(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(_json_clean(dict(r)), allow_nan=False) + "\n")
    os.replace(tmp, path)


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def _copy_file_atomic(src: str | Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.is_symlink():
        dst.unlink()
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    shutil.copy2(str(src), str(tmp))
    os.replace(tmp, dst)


def _force_symlink(target: str | Path, link_path: Path) -> None:
    """Create or atomically replace symlink `link_path -> abspath(target)` without touching target."""
    target_abs = os.path.abspath(str(target))
    link_path.parent.mkdir(parents=True, exist_ok=True)
    if link_path.is_symlink():
        if os.readlink(link_path) == target_abs:
            return
        link_path.unlink()
    elif link_path.exists():
        if link_path.is_dir():
            shutil.rmtree(link_path)
        else:
            link_path.unlink()
    os.symlink(target_abs, str(link_path))


def _ensure_code_on_path(code_dir: str | Path) -> str:
    cabs = os.path.abspath(str(code_dir))
    if cabs not in sys.path:
        sys.path.insert(0, cabs)
    cur = os.environ.get("PYTHONPATH", "")
    parts = [p for p in cur.split(os.pathsep) if p]
    if cabs not in parts:
        os.environ["PYTHONPATH"] = os.pathsep.join([cabs] + parts) if parts else cabs
    return cabs


def _parse_csv_floats(spec: str) -> Tuple[float, ...]:
    vals = tuple(float(tok.strip()) for tok in str(spec).split(",") if tok.strip())
    if not vals:
        raise ValueError(f"Empty float list: {spec!r}")
    return vals


def _parse_gpus(spec: str) -> List[str]:
    raw = str(spec or "").strip()
    if not raw or raw.lower() in ("cpu", "none", "-1"):
        return []
    out: List[str] = []
    for tok in raw.split(","):
        t = tok.strip()
        if t and t not in out:
            out.append(t)
    return out


def _map_worker_cuda_visible(gpu_tokens: Sequence[str], orig_cvd: Optional[str]) -> List[Optional[str]]:
    """Map requested `--gpus` tokens to per-worker `CUDA_VISIBLE_DEVICES` values cleanly."""
    if not gpu_tokens:
        return [None]
    phys: Optional[List[str]] = None
    if orig_cvd is not None and orig_cvd.strip() not in ("", "-1"):
        phys = [x.strip() for x in orig_cvd.split(",") if x.strip()]
    mapped: List[Optional[str]] = []
    for tok in gpu_tokens:
        if phys is not None and tok.isdigit():
            idx = int(tok)
            if 0 <= idx < len(phys) and tok not in phys:
                mapped.append(phys[idx])
                continue
        mapped.append(tok)
    return mapped


# ---- Geodesy, Altitude Bands, Official Scoring & Aggregation -------------------------------------


def _alt_band_4(alt_m: float) -> str:
    if alt_m < 300.0:
        return "0-300 m"
    if alt_m < 1000.0:
        return "300-1000 m"
    if alt_m < 2000.0:
        return "1000-2000 m"
    return ">=2000 m"


def _geodesic_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = (
        math.sin((p2 - p1) / 2.0) ** 2
        + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2.0) ** 2
    )
    return 2.0 * 6371008.8 * math.asin(math.sqrt(min(1.0, max(0.0, a))))


def _sigma_m(alt_m: float, fx: float) -> float:
    """Official per-frame tolerance sigma (metres): hypot(8 m, 3 * max(alt, 100) / fx)."""
    return math.hypot(8.0, 3.0 * max(float(alt_m), 100.0) / max(float(fx), 1.0))


def _score_err(err_m: float, alt_m: float, fx: float) -> Tuple[float, float, int, bool]:
    """Official competition scoring rule ([-20, +10]): <=1s:+10, <=2s:+6, <=4s:+3, <=8s:0, >8s:-20 (wrong)."""
    sig_m = _sigma_m(alt_m, fx)
    es = float(err_m) / sig_m
    if es <= 1.0:
        return sig_m, es, 10, False
    if es <= 2.0:
        return sig_m, es, 6, False
    if es <= 4.0:
        return sig_m, es, 3, False
    if es <= 8.0:
        return sig_m, es, 0, False
    return sig_m, es, -20, True


def _hit_rank(
    cands: Sequence[Sequence[float]],
    fp_gt_lat: float,
    fp_gt_lon: float,
    cover_r_m: float,
) -> Optional[int]:
    """1-based rank of first candidate whose centre lies within `cover_r_m` of ground-truth footprint."""
    for r_idx, c in enumerate(cands, 1):
        if _geodesic_m(float(c[0]), float(c[1]), fp_gt_lat, fp_gt_lon) <= cover_r_m:
            return r_idx
    return None


def _safe_stat(vals: Sequence[float], fn: Any, ndigits: int = 3) -> Optional[float]:
    arr = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    if not arr:
        return None
    return round(float(fn(arr)), ndigits)


def summarize_rows(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Compute complete end-to-end, coarse-recall, accuracy, and timing metrics over frame rows."""
    n = len(rows)
    if n == 0:
        return {"n_frames": 0}
    ans = [r for r in rows if bool(r.get("answered", False))]
    errs = [
        float(r["err_m"])
        for r in ans
        if r.get("err_m") is not None and math.isfinite(float(r["err_m"]))
    ]
    pts_sum = sum(int(r.get("points", 0)) for r in rows)
    n_10pt = sum(1 for r in ans if int(r.get("points", 0)) == 10)
    n_wrong = sum(1 for r in ans if bool(r.get("wrong", False)))
    n_le50 = sum(1 for e in errs if e <= 50.0)
    n_gt50 = sum(1 for e in errs if e > 50.0)
    ranks = [r.get("hit_rank") for r in rows]
    tot_s = [float(r.get("total_s", 0.0)) for r in rows]
    coarse_s = [float(r.get("coarse_s", 0.0)) for r in rows]
    fine_s = [float(r.get("fine_s", 0.0)) for r in rows]
    orin_s = [
        float(r["orin_model_s"])
        for r in rows
        if r.get("orin_model_s") is not None and math.isfinite(float(r["orin_model_s"]))
    ]
    stages = Counter(str(r.get("stage", "rejected")) for r in rows)

    def _recall(k: int) -> float:
        return round(100.0 * sum(1 for rk in ranks if rk is not None and 0 < int(rk) <= k) / n, 2)

    return {
        "n_frames": n,
        "answered": len(ans),
        "points": int(pts_sum),
        "points_per_4000": round(float(pts_sum) * (400.0 / n), 2),
        "avg_pts": round(float(pts_sum) / n, 4),
        "avail_pct": round(100.0 * len(ans) / n, 2),
        "le50_pct": round(100.0 * n_le50 / n, 2),
        "wrong": int(n_wrong),
        "med_err_m": _safe_stat(errs, np.median, 3),
        "p90_err_m": _safe_stat(errs, lambda a: np.percentile(a, 90), 3),
        "R@1": _recall(1),
        "R@16": _recall(16),
        "R@24": _recall(24),
        "R@28": _recall(28),
        "mean_s": _safe_stat(tot_s, np.mean, 4),
        "p95_s": _safe_stat(tot_s, lambda a: np.percentile(a, 95), 4),
        "max_s": _safe_stat(tot_s, np.max, 4),
        "coarse_mean_s": _safe_stat(coarse_s, np.mean, 4),
        "fine_mean_s": _safe_stat(fine_s, np.mean, 4),
        "orin_model_mean_s": _safe_stat(orin_s, np.mean, 3),
        "orin_model_max_s": _safe_stat(orin_s, np.max, 3),
        "n_10pt": int(n_10pt),
        "le50": int(n_le50),
        "gt50": int(n_gt50),
        "stages": dict(sorted(stages.items())),
    }


def _slice_rows(rows: Sequence[Mapping[str, Any]], slice_name: str) -> List[Mapping[str, Any]]:
    if slice_name == "all":
        return list(rows)
    if slice_name == "lt_300m":
        return [r for r in rows if float(r["alt_m"]) < 300.0]
    if slice_name == "ge_250m":
        return [r for r in rows if float(r["alt_m"]) >= 250.0]
    if slice_name == "gt_300m":
        return [r for r in rows if float(r["alt_m"]) > 300.0]
    raise ValueError(f"Unknown slice {slice_name!r}")


def summarize_arm(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Compute overall, 4-band, and altitude-slice metrics plus DEM coverage telemetry."""
    overall = summarize_rows(rows)
    by_band4 = {b: summarize_rows([r for r in rows if r.get("band4") == b]) for b in BANDS_4}
    slices = {s: summarize_rows(_slice_rows(rows, s)) for s in SLICE_ORDER}
    dem_reasons = Counter(str(r.get("dem_reason", "unknown")) for r in rows)
    dem_active_n = sum(1 for r in rows if bool(r.get("dem_active", False)))
    return {
        "overall": overall,
        "by_band4": by_band4,
        "slices": slices,
        "dem_telemetry": {
            "dem_active_frames": int(dem_active_n),
            "dem_active_pct": round(100.0 * dem_active_n / max(1, len(rows)), 2),
            "dem_reasons": dict(sorted(dem_reasons.items())),
        },
    }


def _compute_paired_delta(
    base_rows: Sequence[Mapping[str, Any]],
    cand_rows: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Paired delta between `cand_rows` and `base_rows` (aligned by filename) with regression verdict."""
    sb = summarize_rows(base_rows)
    sc = summarize_rows(cand_rows)
    if sb.get("n_frames", 0) == 0 or sc.get("n_frames", 0) == 0:
        return {"n_frames": 0, "regression_verdict": "NO_DATA"}

    d_pts4k = round(float(sc["points_per_4000"]) - float(sb["points_per_4000"]), 2)
    d_avg = round(float(sc["avg_pts"]) - float(sb["avg_pts"]), 4)
    d_avail = round(float(sc["avail_pct"]) - float(sb["avail_pct"]), 2)
    d_wrong = int(sc["wrong"]) - int(sb["wrong"])
    d_r1 = round(float(sc["R@1"]) - float(sb["R@1"]), 2)
    d_r16 = round(float(sc["R@16"]) - float(sb["R@16"]), 2)
    d_r24 = round(float(sc["R@24"]) - float(sb["R@24"]), 2)
    d_r28 = round(float(sc["R@28"]) - float(sb["R@28"]), 2)
    if sc.get("med_err_m") is not None and sb.get("med_err_m") is not None:
        d_med: Optional[float] = round(float(sc["med_err_m"]) - float(sb["med_err_m"]), 3)
    else:
        d_med = None

    bmap = {str(r["filename"]): r for r in base_rows}
    cmap = {str(r["filename"]): r for r in cand_rows}
    common = [fn for fn in bmap if fn in cmap]
    gained = sum(1 for fn in common if bool(cmap[fn].get("answered")) and not bool(bmap[fn].get("answered")))
    lost = sum(1 for fn in common if not bool(cmap[fn].get("answered")) and bool(bmap[fn].get("answered")))
    improved_pts = sum(1 for fn in common if int(cmap[fn].get("points", 0)) > int(bmap[fn].get("points", 0)))
    regressed_pts = sum(1 for fn in common if int(cmap[fn].get("points", 0)) < int(bmap[fn].get("points", 0)))

    if d_wrong > 0:
        verdict = "REGRESSION (WRONG)"
    elif d_pts4k < -20.0:
        verdict = "REGRESSION"
    elif d_pts4k > 20.0 and d_wrong <= 0:
        verdict = "IMPROVED"
    else:
        verdict = "NEUTRAL"

    return {
        "n_frames": int(sc["n_frames"]),
        "delta_pts_per_4000": d_pts4k,
        "delta_avg_pts": d_avg,
        "delta_avail_pct": d_avail,
        "delta_wrong": d_wrong,
        "delta_r1_pct": d_r1,
        "delta_r16_pct": d_r16,
        "delta_r24_pct": d_r24,
        "delta_r28_pct": d_r28,
        "delta_med_err_m": d_med,
        "paired_gained_frames": int(gained),
        "paired_lost_frames": int(lost),
        "paired_improved_pts": int(improved_pts),
        "paired_regressed_pts": int(regressed_pts),
        "regression_verdict": verdict,
    }


# ---- Dataset Loading & Exact Seed-42 Stratified Split --------------------------------------------


def _resolve_image_path(images_dir: str, filename: str) -> str:
    p = os.path.join(images_dir, filename)
    if os.path.isfile(p):
        return p
    alt = os.path.join(images_dir, os.path.basename(filename))
    return alt if os.path.isfile(alt) else p


def _is_unperturbed_sc(rows: Sequence[Mapping[str, str]]) -> bool:
    if not rows:
        return False
    same = 0
    for r in rows:
        try:
            lat_gt = float(r.get("lat_gtruth") or r.get("lat_gt"))
            lon_gt = float(r.get("lon_gtruth") or r.get("lon_gt"))
            lat_sc = float(r["lat_sc"])
            lon_sc = float(r["lon_sc"])
            if abs(lat_sc - lat_gt) < 1e-7 and abs(lon_sc - lon_gt) < 1e-7:
                same += 1
        except (TypeError, ValueError, KeyError):
            pass
    return (same / len(rows)) >= 0.95


def load_dataset_items(
    metadata_csv: str | Path,
    images_dir: str | Path,
    dataset_name: str,
    split_mode: str = "all",
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Load evaluation rows from `metadata_csv`, applying exact stratified seed-42 `test400` if requested."""
    meta_path = Path(metadata_csv)
    if not meta_path.is_file():
        raise FileNotFoundError(f"Metadata CSV not found: {meta_path}")
    img_dir = str(Path(images_dir).resolve())

    with meta_path.open("r", newline="", encoding="utf-8") as f:
        raw_rows = [dict(r) for r in csv.DictReader(f) if r.get("filename")]
    if not raw_rows:
        raise ValueError(f"Metadata CSV has zero rows: {meta_path}")

    split_info: Dict[str, Any] = {
        "requested_split": split_mode,
        "raw_rows": len(raw_rows),
        "seed": int(seed),
        "sc_perturbed_inline": False,
    }

    if split_mode == "test400":
        if len(raw_rows) <= 400:
            chosen = raw_rows
            split_info["note"] = f"CSV already has {len(raw_rows)} <= 400 rows; kept verbatim without re-splitting."
        else:
            # Exact stratified 20% tune / 80% test split in CSV band insertion order (matches Pokhran seed-42 test400)
            bands: Dict[str, List[Dict[str, str]]] = {}
            for r in raw_rows:
                b = _alt_band_4(float(r["alt"]))
                bands.setdefault(b, []).append(dict(r))
            rng = random.Random(int(seed))
            tune_rows: List[Dict[str, str]] = []
            test_rows: List[Dict[str, str]] = []
            for arr in bands.values():
                a = list(arr)
                rng.shuffle(a)
                nt = max(1, int(round(len(a) * 0.2)))
                tune_rows.extend(a[:nt])
                test_rows.extend(a[nt:])
            rng.shuffle(tune_rows)
            rng.shuffle(test_rows)

            if _is_unperturbed_sc(raw_rows):
                # Bit-for-bit identical 5 km search-centre perturbation to canonical seed-42 test400.csv
                for grp in (tune_rows, test_rows):
                    for r in grp:
                        lat_gt = float(r.get("lat_gtruth") or r.get("lat_gt"))
                        lon_gt = float(r.get("lon_gtruth") or r.get("lon_gt"))
                        d = 5000.0 * math.sqrt(rng.random())
                        th = rng.uniform(0.0, 2.0 * math.pi)
                        r["lat_sc"] = f"{lat_gt + d * math.cos(th) / 111320.0:.6f}"
                        r["lon_sc"] = f"{lon_gt + d * math.sin(th) / (111320.0 * math.cos(math.radians(lat_gt))):.6f}"
                split_info["sc_perturbed_inline"] = True
            chosen = test_rows
            split_info["n_tune_excluded"] = len(tune_rows)
    elif split_mode == "all":
        chosen = raw_rows
        if _is_unperturbed_sc(raw_rows):
            print(
                f"[warn] {meta_path}: >=95% of rows have lat_sc == lat_gtruth (unperturbed search centres).",
                flush=True,
            )
    else:
        raise ValueError(f"Unsupported --split {split_mode!r}; expected 'all' or 'test400'")

    items: List[Dict[str, Any]] = []
    for idx, row in enumerate(chosen):
        fn = str(row["filename"])
        lat_gt = float(row.get("lat_gtruth") or row.get("lat_gt"))
        lon_gt = float(row.get("lon_gtruth") or row.get("lon_gt"))
        lat_sc = float(row["lat_sc"])
        lon_sc = float(row["lon_sc"])
        alt_m = float(row["alt"])
        fx = float(row.get("cam_fx") or 202.4)
        items.append(
            {
                "order_idx": idx,
                "dataset": str(dataset_name),
                "split": str(split_mode),
                "filename": fn,
                "img_path": _resolve_image_path(img_dir, fn),
                "lat_gt": lat_gt,
                "lon_gt": lon_gt,
                "lat_sc": lat_sc,
                "lon_sc": lon_sc,
                "alt_m": alt_m,
                "fx": fx,
                "band4": _alt_band_4(alt_m),
                "meta": dict(row),
            }
        )
    split_info["selected_rows"] = len(items)
    return items, split_info


# ---- Automatic Store Construction & Lightweight Arm Overlays -------------------------------------


def _index_dem_links(dem_files: Sequence[str], dem_out_dir: Path) -> List[Dict[str, Any]]:
    """Symlink DEM GeoTIFFs into `dem_out_dir` and return `index.json['dem']` entries."""
    if not dem_files:
        return []
    import rasterio
    from pyproj import CRS
    from rasterio.warp import transform_bounds

    wgs84 = CRS.from_epsg(4326)
    dem_out_dir.mkdir(parents=True, exist_ok=True)
    entries: List[Dict[str, Any]] = []
    seen_names: set[str] = set()
    for src in dem_files:
        src_abs = os.path.abspath(str(src))
        name = os.path.basename(src_abs)
        if name in seen_names:
            continue
        seen_names.add(name)
        dst = dem_out_dir / name
        _force_symlink(src_abs, dst)
        with rasterio.open(str(dst)) as ds:
            bounds = list(transform_bounds(ds.crs, wgs84, *ds.bounds, densify_pts=11))
            entries.append(
                {
                    "file": os.path.join("dem", name),
                    "shape": [int(ds.height), int(ds.width)],
                    "crs": str(ds.crs),
                    "bounds_wgs84": [round(float(x), 6) for x in bounds],
                    "size_bytes": int(os.path.getsize(src_abs)),
                }
            )
    return entries


def _resolve_store_map_dir(index_doc: Mapping[str, Any], store_dir: Path, fallback_map_dir: Path) -> Optional[Path]:
    maps = index_doc.get("maps") or []
    if not maps:
        return None
    for cand in (fallback_map_dir, store_dir / "map"):
        if cand.is_dir() and all((cand / str(m["file"])).is_file() for m in maps):
            return cand.resolve()
    return None


def _store_dems_valid(index_doc: Mapping[str, Any], store_dir: Path) -> bool:
    entries = index_doc.get("dem") or []
    if not entries:
        return False
    for e in entries:
        rel = e.get("file") if isinstance(e, dict) else str(e)
        if not rel:
            return False
        p = Path(rel) if os.path.isabs(rel) else (store_dir / rel)
        if not p.is_file():
            return False
    return True


def ensure_shared_base(
    shared_base_dir: Path,
    map_dir: Path,
    dem_dir: Optional[Path],
    code_dir: Path,
    *,
    reuse_store: Optional[Path] = None,
    pyramid_factors: Sequence[int] = DEFAULT_PYRAMID_FACTORS,
    pyr_workers: int = 8,
) -> Dict[str, Any]:
    """Ensure overview pyramids and DEM links exist ONCE under `shared_base_dir` for all CAEVL stores."""
    _ensure_code_on_path(code_dir)
    from sd.map_proc import raster_ops as mp_raster

    shared_base_dir.mkdir(parents=True, exist_ok=True)
    map_dir_abs = map_dir.resolve()
    dem_dir_abs = dem_dir.resolve() if dem_dir is not None else None

    sat_files, dem_files = mp_raster.discover_rasters(
        str(map_dir_abs),
        dem_dir=str(dem_dir_abs) if dem_dir_abs is not None else None,
    )
    dem_entries = _index_dem_links(dem_files, shared_base_dir / "dem")

    # Fast path 1: reuse pyramids & stretches directly from an existing `--baseline-store` for the same map
    if reuse_store is not None and (reuse_store / "index.json").is_file():
        r_idx = json.loads((reuse_store / "index.json").read_text(encoding="utf-8"))
        eff_map = _resolve_store_map_dir(r_idx, reuse_store, map_dir_abs)
        r_maps = r_idx.get("maps") or []
        pyrs_ok = bool(r_maps) and all(
            (reuse_store / p).is_file()
            for m in r_maps
            for p in (m.get("pyramid") or {}).values()
        )
        if eff_map is not None and pyrs_ok:
            if not dem_entries and _store_dems_valid(r_idx, reuse_store):
                existing_dem_paths = [
                    str((reuse_store / (e["file"] if isinstance(e, dict) else str(e))).resolve())
                    for e in r_idx.get("dem", [])
                ]
                dem_entries = _index_dem_links(existing_dem_paths, shared_base_dir / "dem")
            _force_symlink(reuse_store / "pyramid", shared_base_dir / "pyramid")
            _force_symlink(eff_map, shared_base_dir / "map")
            manifest = {
                "shared_root": str(shared_base_dir.resolve()),
                "map_dir": str(map_dir_abs),
                "effective_map_dir": str(eff_map),
                "dem_dir": str(dem_dir_abs) if dem_dir_abs is not None else None,
                "reused_from": str(reuse_store.resolve()),
                "pyramid_factors": list(r_idx.get("settings", {}).get("PYRAMID_FACTORS", list(pyramid_factors))),
                "map_entries": r_maps,
                "dem_entries": dem_entries,
            }
            _write_json_atomic(shared_base_dir / "base_manifest.json", manifest)
            print(
                f"[shared_base] Reused pyramids from {reuse_store} "
                f"({len(r_maps)} satellite raster(s), {len(dem_entries)} DEM tile(s))",
                flush=True,
            )
            return manifest

    if not sat_files:
        raise FileNotFoundError(f"No georeferenced satellite rasters found in {map_dir_abs}")

    # Fast path 2: resume previously built `shared_base/`
    man_path = shared_base_dir / "base_manifest.json"
    if man_path.is_file():
        try:
            prev = json.loads(man_path.read_text(encoding="utf-8"))
            prev_maps = prev.get("map_entries") or []
            if (
                prev.get("map_dir") == str(map_dir_abs)
                and [m.get("file") for m in prev_maps] == list(sat_files)
                and list(prev.get("pyramid_factors", [])) == list(pyramid_factors)
                and all((shared_base_dir / p).is_file() for m in prev_maps for p in (m.get("pyramid") or {}).values())
            ):
                prev["shared_root"] = str(shared_base_dir.resolve())
                prev["dem_entries"] = dem_entries
                prev["dem_dir"] = str(dem_dir_abs) if dem_dir_abs is not None else None
                _force_symlink(map_dir_abs, shared_base_dir / "map")
                _write_json_atomic(man_path, prev)
                print(
                    f"[shared_base] Resumed cached pyramids at {shared_base_dir} "
                    f"({len(prev_maps)} raster(s), {len(dem_entries)} DEM tile(s))",
                    flush=True,
                )
                return prev
        except Exception:
            pass

    # Build pyramids ONCE into `<shared_base_dir>/pyramid/`
    print(
        f"[shared_base] Building overview pyramids for {len(sat_files)} satellite raster(s) -> {shared_base_dir}",
        flush=True,
    )
    t0 = time.perf_counter()
    map_entries = mp_raster.build_pyramids(
        sat_files,
        list(sat_files),
        str(map_dir_abs),
        str(shared_base_dir),
        factors=tuple(int(f) for f in pyramid_factors),
        workers=max(1, int(pyr_workers)),
        log=lambda *a: print("[shared_base]", *a, flush=True),
    )
    _force_symlink(map_dir_abs, shared_base_dir / "map")
    manifest = {
        "shared_root": str(shared_base_dir.resolve()),
        "map_dir": str(map_dir_abs),
        "effective_map_dir": str(map_dir_abs),
        "dem_dir": str(dem_dir_abs) if dem_dir_abs is not None else None,
        "reused_from": None,
        "pyramid_factors": [int(f) for f in pyramid_factors],
        "map_entries": map_entries,
        "dem_entries": dem_entries,
    }
    _write_json_atomic(man_path, manifest)
    print(
        f"[shared_base] Built pyramids in {time.perf_counter() - t0:.1f} s "
        f"({len(map_entries)} raster(s), {len(dem_entries)} DEM tile(s))",
        flush=True,
    )
    return manifest


def _validate_and_prepare_query_mean(
    query_mean_json: Path,
    caevl_pt: Path,
    dst_path: Path,
    *,
    require_sha_match: bool,
) -> Tuple[str, int]:
    """Validate `query_mean_json` against `caevl_pt` SHA-256 and write atomically to `dst_path`."""
    if not query_mean_json.is_file():
        raise FileNotFoundError(f"Query mean JSON not found: {query_mean_json}")
    w_sha = _file_sha256(caevl_pt)
    doc = json.loads(query_mean_json.read_text(encoding="utf-8"))
    enc = doc.get("encoder", "caevl")
    if enc != "caevl":
        raise ValueError(f"{query_mean_json} is for encoder={enc!r}, expected 'caevl'")
    mean_vec = np.asarray(doc.get("mean"), dtype=np.float32)
    if mean_vec.ndim != 1 or mean_vec.size == 0 or not np.isfinite(mean_vec).all():
        raise ValueError(f"{query_mean_json} has invalid 'mean' vector of shape {mean_vec.shape}")
    rec_sha = doc.get("weights_sha256")
    if rec_sha is not None:
        if str(rec_sha) != w_sha:
            raise ValueError(
                f"Query mean SHA-256 mismatch: {query_mean_json} has weights_sha256={str(rec_sha)[:12]}..., "
                f"but {caevl_pt} has sha256={w_sha[:12]}..."
            )
    elif require_sha_match:
        raise ValueError(
            f"Fine-tuned CAEVL requires query_mean.json with matching weights_sha256={w_sha[:12]}..., "
            f"but {query_mean_json} has no 'weights_sha256' field."
        )
    else:
        doc["weights_sha256"] = w_sha
        doc["weights_sha256_note"] = "stamped from legacy baseline query mean for artefacts-bundled parity"
    _write_json_atomic(dst_path, doc)
    return w_sha, int(mean_vec.size)


def _embed_store_child(job: Tuple[Any, ...]) -> Dict[str, Any]:
    """Isolated `spawn` worker for multi-GPU tile embedding so parent holds zero CUDA context."""
    for ev in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "GDAL_NUM_THREADS",
    ):
        os.environ[ev] = "1"

    (
        code_dir,
        raw_index,
        raw_dir,
        out_dir,
        weights_path,
        devices_str,
        embed_workers,
        embed_batch_size,
        gsd_levels,
        canny_thr,
        tile_px,
        min_valid,
        stride_fraction,
    ) = job

    import cv2
    import torch

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    _ensure_code_on_path(code_dir)
    from sd.map_proc import embed as mp_embed

    return mp_embed.embed_all_levels(
        raw_index=raw_index,
        raw_dir=raw_dir,
        out_dir=out_dir,
        encoder="caevl",
        weights=weights_path,
        devices=devices_str,
        workers=int(embed_workers),
        batch_size=int(embed_batch_size),
        levels=tuple(float(x) for x in gsd_levels),
        pre_centre=True,
        canny_thr=tuple(int(x) for x in canny_thr),
        tile_px=int(tile_px),
        min_valid=float(min_valid),
        stride_fraction=float(stride_fraction),
        log=lambda *a: print("[embed]", *a, flush=True),
    )


def ensure_caevl_store(
    store_dir: Path,
    shared_base: Mapping[str, Any],
    caevl_pt: Path,
    query_mean_json: Path,
    gpus: Sequence[str],
    code_dir: Path,
    *,
    gsd_levels: Sequence[float] = DEFAULT_GSD_LEVELS,
    embed_workers: int = 12,
    embed_batch_size: int = 256,
    require_query_mean_sha: bool = True,
) -> Path:
    """Build or resume a production-compatible pre-centred CAEVL store for any map + `caevl.pt`."""
    _ensure_code_on_path(code_dir)
    from sd import settings as sd_settings

    caevl_abs = caevl_pt.resolve()
    qm_abs = query_mean_json.resolve()
    if not caevl_abs.is_file():
        raise FileNotFoundError(f"CAEVL checkpoint not found: {caevl_abs}")
    w_sha = _file_sha256(caevl_abs)

    shared_dir = Path(shared_base["effective_map_dir"])
    shared_root = store_dir.parent.parent / "shared_base"
    if not (shared_root / "pyramid").exists():
        shared_root = Path(shared_base.get("shared_root", shared_root))
    map_entries = list(shared_base["map_entries"])
    dem_entries = list(shared_base.get("dem_entries") or [])
    pyr_factors = list(shared_base.get("pyramid_factors") or DEFAULT_PYRAMID_FACTORS)
    req_levels = [float(x) for x in gsd_levels]

    # Check if existing store is already valid for this exact checkpoint SHA-256 and GSD levels
    idx_path = store_dir / "index.json"
    if (
        idx_path.is_file()
        and (store_dir / "tiles.npy").is_file()
        and (store_dir / "tokens.npy").is_file()
        and (store_dir / "sat_means.npz").is_file()
        and (store_dir / "models" / "caevl.pt").is_file()
        and (store_dir / "query_mean.json").is_file()
    ):
        try:
            idx = json.loads(idx_path.read_text(encoding="utf-8"))
            built_sha = (idx.get("builder") or {}).get("weights_sha256")
            built_lvls = [round(float(x), 4) for x in idx.get("levels", [])]
            want_lvls = [round(float(x), 4) for x in req_levels]
            if (
                built_sha == w_sha
                and bool(idx.get("tokens_centred", False))
                and built_lvls == want_lvls
                and _file_sha256(store_dir / "models" / "caevl.pt") == w_sha
            ):
                _validate_and_prepare_query_mean(
                    qm_abs,
                    store_dir / "models" / "caevl.pt",
                    store_dir / "query_mean.json",
                    require_sha_match=require_query_mean_sha,
                )
                if dem_entries and not _store_dems_valid(idx, store_dir):
                    if (shared_root / "dem").is_dir():
                        _force_symlink(shared_root / "dem", store_dir / "dem")
                    idx["dem"] = dem_entries
                    _write_json_atomic(idx_path, idx)
                print(
                    f"[store] Reused valid CAEVL store {store_dir} "
                    f"(sha={w_sha[:12]}, tiles={idx.get('builder', {}).get('total_tiles', '?')})",
                    flush=True,
                )
                return store_dir
        except Exception as exc:
            print(f"[store] Existing store at {store_dir} not reusable ({exc}); rebuilding.", flush=True)

    store_dir.mkdir(parents=True, exist_ok=True)
    (store_dir / "models").mkdir(parents=True, exist_ok=True)
    _force_symlink(shared_root / "pyramid", store_dir / "pyramid")
    _force_symlink(shared_dir, store_dir / "map")
    if dem_entries and (shared_root / "dem").is_dir():
        _force_symlink(shared_root / "dem", store_dir / "dem")

    dst_caevl = store_dir / "models" / "caevl.pt"
    _copy_file_atomic(caevl_abs, dst_caevl)
    _, qm_dim = _validate_and_prepare_query_mean(
        qm_abs,
        dst_caevl,
        store_dir / "query_mean.json",
        require_sha_match=require_query_mean_sha,
    )

    raw_index = {
        "maps": [
            {"file": m["file"], "stretch": m["stretch"], "pyramid": m["pyramid"]}
            for m in map_entries
        ]
    }
    devices_str = ",".join(f"cuda:{g}" for g in gpus) if gpus else "cpu"
    print(
        f"[store] Embedding CAEVL store {store_dir} (sha={w_sha[:12]}, levels={len(req_levels)}, "
        f"devices={devices_str}, workers={embed_workers})",
        flush=True,
    )
    t0 = time.perf_counter()
    job = (
        str(code_dir.resolve()),
        raw_index,
        str(shared_dir),
        str(store_dir.resolve()),
        str(dst_caevl.resolve()),
        devices_str,
        int(embed_workers),
        int(embed_batch_size),
        tuple(req_levels),
        tuple(int(x) for x in sd_settings.CAEVL_CANNY_TILE),
        int(sd_settings.TILE_PX),
        float(sd_settings.TILE_MIN_VALID),
        float(sd_settings.TILE_STRIDE_FRACTION),
    )
    ctx = mp.get_context("spawn")
    with ctx.Pool(1) as pool:
        embed_info = pool.apply(_embed_store_child, (job,))

    if int(embed_info["dim"]) != qm_dim:
        raise ValueError(
            f"Descriptor dim mismatch: embedded dim={embed_info['dim']} vs query_mean dim={qm_dim}"
        )

    index_doc = {
        "version": 1,
        "settings": {
            "RETRIEVAL_ENCODER": "caevl",
            "TILE_PX": int(sd_settings.TILE_PX),
            "TILE_STRIDE_FRACTION": float(sd_settings.TILE_STRIDE_FRACTION),
            "TILE_MIN_VALID": float(sd_settings.TILE_MIN_VALID),
            "TILE_GSD_LEVELS": req_levels,
            "PYRAMID_FACTORS": pyr_factors,
            "STRETCH_PERCENTILES": list(sd_settings.STRETCH_PERCENTILES),
            "CAEVL_CANNY_TILE": list(sd_settings.CAEVL_CANNY_TILE),
            "CENTRE_DESCRIPTORS": True,
        },
        "maps": map_entries,
        "dem": dem_entries,
        "levels": req_levels,
        "tile_px": int(sd_settings.TILE_PX),
        "stride_fraction": float(sd_settings.TILE_STRIDE_FRACTION),
        "tokens_centred": bool(embed_info["tokens_centred"]),
        "spatial_block_m": float(embed_info["spatial_block_m"]),
        "level_slices": embed_info["level_slices"],
        "builder": {
            "tool": "fine_tuning/eval_finetuned_t11.py",
            "encoder": embed_info["encoder"],
            "encoder_arch": embed_info["encoder_arch"],
            "weights": os.path.basename(str(caevl_abs)),
            "weights_sha256": w_sha,
            "copy_map": False,
            "total_tiles": int(embed_info["total_tiles"]),
            "dim": int(embed_info["dim"]),
        },
    }
    _write_json_atomic(idx_path, index_doc)
    print(
        f"[store] Built {store_dir} in {time.perf_counter() - t0:.1f} s "
        f"(tiles={embed_info['total_tiles']:,}, dim={embed_info['dim']})",
        flush=True,
    )
    return store_dir


def prepare_arm_overlay(
    overlay_dir: Path,
    coarse_store_dir: Path,
    shared_base: Mapping[str, Any],
    *,
    caevl_pt: Optional[Path],
    query_mean_json: Optional[Path],
    disk_pt: Optional[Path],
    lg_pt: Optional[Path],
    require_qm_sha: bool,
) -> Tuple[Path, Path, Dict[str, Any]]:
    """Build lightweight symlink-only store overlay exercising all 3 production `models/` hooks."""
    coarse_abs = coarse_store_dir.resolve()
    src_idx_path = coarse_abs / "index.json"
    if not src_idx_path.is_file():
        raise FileNotFoundError(f"Coarse store missing index.json: {coarse_abs}")
    idx = json.loads(src_idx_path.read_text(encoding="utf-8"))

    eff_map = _resolve_store_map_dir(idx, coarse_abs, Path(shared_base["effective_map_dir"]))
    if eff_map is None:
        raise FileNotFoundError(
            f"Could not locate satellite rasters referenced by {src_idx_path} under "
            f"{shared_base['effective_map_dir']} or {coarse_abs / 'map'}"
        )

    overlay_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("tiles.npy", "tokens.npy", "sat_means.npz"):
        src_f = coarse_abs / fname
        if src_f.is_file():
            _force_symlink(src_f, overlay_dir / fname)
    if (coarse_abs / "pyramid").exists():
        _force_symlink(coarse_abs / "pyramid", overlay_dir / "pyramid")
    else:
        _force_symlink(Path(shared_base["shared_root"]) / "pyramid", overlay_dir / "pyramid")
    _force_symlink(eff_map, overlay_dir / "map")

    # DEM wiring: preserve coarse_store DEMs if valid, else inject shared_base DEMs
    if _store_dems_valid(idx, coarse_abs):
        if (coarse_abs / "dem").exists():
            _force_symlink(coarse_abs / "dem", overlay_dir / "dem")
    elif shared_base.get("dem_entries"):
        shared_dem = Path(shared_base["shared_root"]) / "dem"
        if shared_dem.is_dir():
            _force_symlink(shared_dem, overlay_dir / "dem")
            idx["dem"] = list(shared_base["dem_entries"])

    _write_json_atomic(overlay_dir / "index.json", idx)

    # Fresh `<overlay_dir>/models/` directory with exact requested checkpoint symlinks
    models_dir = overlay_dir / "models"
    if models_dir.is_symlink():
        models_dir.unlink()
    elif models_dir.exists():
        shutil.rmtree(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    qm_dst = overlay_dir / "query_mean.json"
    if qm_dst.is_symlink() or qm_dst.is_file():
        qm_dst.unlink()

    # 1. CAEVL encoder + query_mean.json hook
    active_caevl: Optional[Path] = None
    active_qm: Optional[Path] = None
    store_caevl = coarse_abs / "models" / "caevl.pt"
    store_qm = coarse_abs / "query_mean.json"
    if store_caevl.is_file():
        active_caevl = store_caevl.resolve()
        _force_symlink(active_caevl, models_dir / "caevl.pt")
        qm_src = store_qm if store_qm.is_file() else query_mean_json
        if qm_src is None or not qm_src.is_file():
            raise FileNotFoundError(f"Missing query_mean.json for artefacts-bundled CAEVL {active_caevl}")
        _validate_and_prepare_query_mean(qm_src, active_caevl, qm_dst, require_sha_match=require_qm_sha)
        active_qm = qm_dst
    elif caevl_pt is not None and caevl_pt.is_file():
        active_caevl = caevl_pt.resolve()
        _force_symlink(active_caevl, models_dir / "caevl.pt")
        if query_mean_json is None or not query_mean_json.is_file():
            raise FileNotFoundError(f"Missing query_mean.json for CAEVL checkpoint {active_caevl}")
        _validate_and_prepare_query_mean(query_mean_json, active_caevl, qm_dst, require_sha_match=require_qm_sha)
        active_qm = qm_dst

    # 2. DISK hook (`<store>/models/disk.pt`)
    active_disk: Optional[Path] = None
    if disk_pt is not None:
        if not disk_pt.is_file():
            raise FileNotFoundError(f"DISK checkpoint not found: {disk_pt}")
        active_disk = disk_pt.resolve()
        _force_symlink(active_disk, models_dir / "disk.pt")

    # 3. LightGlue hook (`<store>/models/lg_disk.pt`)
    active_lg: Optional[Path] = None
    if lg_pt is not None:
        if not lg_pt.is_file():
            raise FileNotFoundError(f"LightGlue checkpoint not found: {lg_pt}")
        active_lg = lg_pt.resolve()
        _force_symlink(active_lg, models_dir / "lg_disk.pt")

    ckpt_meta = {
        "coarse_store_dir": str(coarse_abs),
        "overlay_dir": str(overlay_dir.resolve()),
        "map_dir": str(eff_map),
        "caevl_path": str(active_caevl) if active_caevl else None,
        "caevl_sha256": _file_sha256(active_caevl) if active_caevl else None,
        "query_mean_path": str(active_qm) if active_qm else (str(query_mean_json.resolve()) if query_mean_json else None),
        "disk_path": str(active_disk) if active_disk else None,
        "disk_sha256": _file_sha256(active_disk) if active_disk else None,
        "lg_path": str(active_lg) if active_lg else None,
        "lg_sha256": _file_sha256(active_lg) if active_lg else None,
        "n_dem_tiles": len(idx.get("dem") or []),
    }
    return overlay_dir.resolve(), eff_map, ckpt_meta


# ---- Multi-GPU Production T11 Worker -------------------------------------------------------------


def _worker_eval_t11(args: Tuple[Any, ...]) -> List[Dict[str, Any]]:
    """Spawn worker executing verbatim uncapped production `T11` on a shard of frames."""
    for ev in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "GDAL_NUM_THREADS",
    ):
        os.environ[ev] = "1"

    (
        wid,
        worker_cvd,
        items,
        arm_name,
        overlay_dir,
        map_dir,
        code_dir,
        models_dir,
        fallback_caevl,
        fallback_qmean,
        fallback_disk,
    ) = args

    if worker_cvd is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(worker_cvd)
    os.environ["SD_MAP"] = str(map_dir)
    os.environ["SD_PREPROCESS"] = str(overlay_dir)
    if models_dir:
        os.environ["SD_MODELS"] = str(models_dir)

    import cv2
    import torch

    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    _ensure_code_on_path(code_dir)

    from sd import blas as sd_blas
    from sd import geo as sd_geo
    from sd import query as sd_query
    from sd import settings as sd_settings
    from sd.localise import Localiser

    sd_blas.set_threads(1)

    sd_settings.MAP_DIR = str(map_dir)
    sd_settings.PREPROCESS_DIR = str(overlay_dir)
    if models_dir:
        sd_settings.MODELS_DIR = str(models_dir)
        sd_settings.CAEVL_WEIGHTS = os.path.join(str(models_dir), "caevl", "caevl.pt")
        sd_settings.DISK_LG_WEIGHTS = os.path.join(str(models_dir), "disklg", "epipolar-save.pth")
        sd_settings.PNP_DEM = os.path.join(
            str(models_dir), "dem", "Copernicus_DSM_COG_10_N27_00_E071_00_DEM.tif"
        )
    if fallback_caevl:
        sd_settings.CAEVL_WEIGHTS = str(fallback_caevl)
    if fallback_qmean:
        sd_settings.CAEVL_QUERY_MEAN = str(fallback_qmean)
    if fallback_disk:
        sd_settings.DISK_LG_WEIGHTS = str(fallback_disk)

    # Exact verbatim production T11 with uncapped latency (`ops_budget_enabled=False`)
    sd_settings.RETRIEVAL_ENCODER = "caevl"
    sd_settings.COARSE = "default"
    sd_settings.CENTRE_DESCRIPTORS = True
    sd_settings.FINE_SCHEDULE = "t11"
    sd_settings.T_TIERS["t11"]["ops_budget_enabled"] = False
    sd_settings.T_OPS_BUDGET = False
    sd_settings.T_FAST_TIER = None
    sd_settings.DEADLINE_S = 1e9
    sd_settings.HARD_DEADLINE_S = 1e9
    sd_settings.RERANK_BUDGET_S = 180.0
    sd_settings.RERANK_WORKERS = 2
    sd_settings.RERANK_RENDER_THREADS = 2
    sd_settings.DINO_COMPILE = False
    sd_settings.MAP_PAGECACHE_DROP = False
    sd_settings.PYRAMID_IN_RAM = False
    sd_settings.DIAG = False

    device_str = "cuda" if (worker_cvd is not None and torch.cuda.is_available()) else "cpu"
    loc = Localiser(preprocess_dir=str(overlay_dir), map_dir=str(map_dir), device=device_str)

    if wid == 0:
        art_disk = os.path.join(str(overlay_dir), "models", "disk.pt")
        art_lg = os.path.join(str(overlay_dir), "models", "lg_disk.pt")
        active_disk_path = art_disk if os.path.isfile(art_disk) else sd_settings.DISK_LG_WEIGHTS
        active_lg_path = (
            art_lg
            if os.path.isfile(art_lg)
            else os.path.join(sd_settings.MODELS_DIR, "disklg", sd_settings.T_TIER_CKPT["t11"])
        )
        ckpt_meta = getattr(loc.matcher2, "ckpt_meta", {}) or {}
        lg_exp_disk_sha = ckpt_meta.get("disk_weights_sha256")
        if lg_exp_disk_sha and os.path.isfile(active_disk_path):
            actual_disk_sha = _file_sha256(active_disk_path)
            if str(lg_exp_disk_sha) != actual_disk_sha:
                print(
                    f"[warn:{arm_name}] LightGlue expects disk_weights_sha256={str(lg_exp_disk_sha)[:12]}..., "
                    f"but active DISK {active_disk_path} has sha256={actual_disk_sha[:12]}...",
                    flush=True,
                )
        print(
            f"[worker:{arm_name} w0 dev={device_str} gpu={worker_cvd}] loaded: "
            f"caevl={getattr(loc, '_encoder_weights_path', None)} | "
            f"disk={active_disk_path} | lg={active_lg_path} | "
            f"dem_bounds={loc.tdem_bounds}",
            flush=True,
        )

    t11_cfg = sd_settings.T_TIERS["t11"]
    k_top = max(
        int(sd_settings.TOP_K),
        int(t11_cfg["s1_k"]),
        int(t11_cfg["s2b_k_tail_max"]) if t11_cfg["s2b_enabled"] else 0,
    )

    rows: List[Dict[str, Any]] = []
    t_worker = time.perf_counter()

    for fi, item in enumerate(items):
        lat_sc = float(item["lat_sc"])
        lon_sc = float(item["lon_sc"])
        lat_gt = float(item["lat_gt"])
        lon_gt = float(item["lon_gt"])
        alt_m = float(item["alt_m"])
        fx = float(item["fx"])
        meta = item["meta"]

        loc.cancel.clear()
        t0_wall = time.time()
        loc._tl = None
        loc._t0 = t0_wall
        info: Dict[str, Any] = {}

        t_start = time.perf_counter()
        q = sd_query.prepare(meta, item["img_path"])
        g, cands = loc.candidates(q, lat_sc, lon_sc, info, k=k_top)
        t_coarse_end = time.perf_counter()

        tile_m = float(sd_settings.TILE_PX) * float(g)
        ce, cn = q["centre_offset_m"]
        fp_gt_lat, fp_gt_lon = sd_geo.local_to_latlon(ce, cn, lat_gt, lon_gt)
        hrank = _hit_rank(cands[:k_top], float(fp_gt_lat), float(fp_gt_lon), 0.5 * tile_m * math.sqrt(2.0))

        if cands:
            out = loc.fine_t(meta, q, g, cands, lat_sc, lon_sc, t0_wall, info)
        else:
            out = {
                "answered": False,
                "stage": "no_cands",
                "cand_idx": -1,
                "est_lat": float("nan"),
                "est_lon": float("nan"),
                "inliers": 0,
                "reproj_px": float("nan"),
            }
        t_fine_end = time.perf_counter()

        coarse_s = t_coarse_end - t_start
        fine_s = t_fine_end - t_coarse_end
        total_s = t_fine_end - t_start

        est_lat_raw = float(out.get("est_lat", float("nan")))
        est_lon_raw = float(out.get("est_lon", float("nan")))
        answered = bool(out.get("answered", False)) and math.isfinite(est_lat_raw) and math.isfinite(est_lon_raw)

        sig_m = _sigma_m(alt_m, fx)
        if answered:
            err_m = _geodesic_m(est_lat_raw, est_lon_raw, lat_gt, lon_gt)
            sig_m, err_sigma, pts, is_wrong = _score_err(err_m, alt_m, fx)
        else:
            err_m, err_sigma, pts, is_wrong = None, None, 0, False

        t_info = info.get("t") or {}
        rows.append(
            {
                "filename": str(item["filename"]),
                "alt_m": round(alt_m, 2),
                "band4": str(item["band4"]),
                "hit_rank": int(hrank) if hrank is not None else None,
                "answered": bool(answered),
                "stage": str(out.get("stage", "rejected")),
                "est_lat": round(est_lat_raw, 8) if answered else None,
                "est_lon": round(est_lon_raw, 8) if answered else None,
                "err_m": round(err_m, 3) if err_m is not None else None,
                "sigma_m": round(sig_m, 3),
                "err_sigma": round(err_sigma, 4) if err_sigma is not None else None,
                "points": int(pts),
                "wrong": bool(is_wrong),
                "coarse_s": round(coarse_s, 4),
                "fine_s": round(fine_s, 4),
                "total_s": round(total_s, 4),
                "fx": round(fx, 4),
                "g": float(g),
                "cand_idx": int(out.get("cand_idx", -1)),
                "inliers": int(out.get("inliers", 0)),
                "dem_active": bool(t_info.get("dem_active", False)),
                "dem_reason": str(t_info.get("dem_reason", "none")),
                "orin_model_s": t_info.get("orin_model_s"),
            }
        )

        if (fi + 1) % 25 == 0 or (fi + 1) == len(items):
            print(
                f"[{arm_name} w{wid} gpu={worker_cvd}] {fi + 1}/{len(items)} "
                f"({time.perf_counter() - t_worker:.1f} s)",
                flush=True,
            )
    return rows


def run_arm_parallel(
    arm_name: str,
    items: Sequence[Dict[str, Any]],
    overlay_dir: Path,
    map_dir: Path,
    code_dir: Path,
    models_dir: Optional[Path],
    ckpt_meta: Mapping[str, Any],
    eval_dir: Path,
    *,
    worker_cvds: Sequence[Optional[str]],
    workers_per_gpu: int,
    dataset_name: str,
    split_mode: str,
    fallback_caevl: Optional[Path],
    fallback_qmean: Optional[Path],
    fallback_disk: Optional[Path],
    force: bool = False,
) -> List[Dict[str, Any]]:
    """Run or safely resume `arm_name` across parallel `spawn` GPU workers, writing atomic JSONL."""
    jsonl_path = eval_dir / f"{arm_name}.jsonl"
    meta_path = eval_dir / f"{arm_name}.meta.json"
    expected_sig = {
        "arm": arm_name,
        "dataset_name": dataset_name,
        "split": split_mode,
        "n_frames": len(items),
        "caevl_sha256": ckpt_meta.get("caevl_sha256"),
        "disk_sha256": ckpt_meta.get("disk_sha256"),
        "lg_sha256": ckpt_meta.get("lg_sha256"),
    }

    cached_by_fn: Dict[str, Dict[str, Any]] = {}
    if not force and jsonl_path.is_file() and meta_path.is_file():
        try:
            prev_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if prev_meta.get("signature") == expected_sig:
                for r in _read_jsonl(jsonl_path):
                    if r.get("filename"):
                        cached_by_fn[str(r["filename"])] = r
            else:
                print(
                    f"[{arm_name}] Existing checkpoint signature differs from active weights; re-evaluating.",
                    flush=True,
                )
        except Exception as exc:
            print(f"[{arm_name}] Could not read cached checkpoint ({exc}); re-evaluating.", flush=True)

    order_index = {str(it["filename"]): int(it["order_idx"]) for it in items}
    missing = [it for it in items if str(it["filename"]) not in cached_by_fn]

    if not missing:
        ordered = sorted(
            (cached_by_fn[str(it["filename"])] for it in items),
            key=lambda r: order_index[str(r["filename"])],
        )
        print(f"[{arm_name}] Resumed complete checkpoint {jsonl_path} ({len(ordered)} frames)", flush=True)
        return ordered

    if cached_by_fn:
        print(
            f"[{arm_name}] Resuming partial checkpoint: {len(cached_by_fn)} cached, "
            f"{len(missing)} remaining",
            flush=True,
        )

    n_workers = max(1, min(len(missing), len(worker_cvds) * max(1, int(workers_per_gpu))))
    shards = [list(missing[i::n_workers]) for i in range(n_workers)]
    tasks = [
        (
            w,
            worker_cvds[w % len(worker_cvds)],
            shards[w],
            arm_name,
            str(overlay_dir),
            str(map_dir),
            str(code_dir),
            str(models_dir) if models_dir else None,
            str(fallback_caevl) if fallback_caevl else None,
            str(fallback_qmean) if fallback_qmean else None,
            str(fallback_disk) if fallback_disk else None,
        )
        for w in range(n_workers)
        if shards[w]
    ]

    t0 = time.perf_counter()
    print(
        f"[{arm_name}] Launching {len(tasks)} spawn worker(s) across {len(worker_cvds)} device(s) "
        f"for {len(missing)} frame(s)...",
        flush=True,
    )
    ctx = mp.get_context("spawn")
    with ctx.Pool(len(tasks)) as pool:
        parts = pool.map(_worker_eval_t11, tasks)

    for part in parts:
        for r in part:
            cached_by_fn[str(r["filename"])] = r

    ordered = [cached_by_fn[str(it["filename"])] for it in items if str(it["filename"]) in cached_by_fn]
    if len(ordered) != len(items):
        raise RuntimeError(f"[{arm_name}] Expected {len(items)} evaluated rows, got {len(ordered)}")

    _write_jsonl_atomic(jsonl_path, ordered)
    _write_json_atomic(
        meta_path,
        {
            "utc": _utc_now(),
            "elapsed_s": round(time.perf_counter() - t0, 2),
            "signature": expected_sig,
            "checkpoints": dict(ckpt_meta),
        },
    )
    print(
        f"[{arm_name}] Finished {len(missing)} frame(s) in {time.perf_counter() - t0:.1f} s -> {jsonl_path}",
        flush=True,
    )
    return ordered


# ---- Arm Resolution & Reporting ------------------------------------------------------------------


def _auto_find_query_mean(caevl_pt: Optional[Path]) -> Optional[Path]:
    if caevl_pt is None:
        return None
    parent = caevl_pt.resolve().parent
    for name in ("caevl_query_mean.json", "query_mean.json"):
        cand = parent / name
        if cand.is_file():
            return cand
    return None


def _plan_arms(
    requested_arms: Sequence[str],
    *,
    ft_caevl: Optional[Path],
    ft_qm: Optional[Path],
    ft_disk: Optional[Path],
    ft_lg: Optional[Path],
) -> Tuple[List[str], Dict[str, str]]:
    """Determine which requested arms can run vs skip cleanly based on provided checkpoints."""
    active: List[str] = []
    skipped: Dict[str, str] = {}
    has_ft_coarse = ft_caevl is not None
    has_ft_fine = (ft_disk is not None) or (ft_lg is not None)

    for arm in requested_arms:
        if arm not in ALL_ARMS:
            raise ValueError(f"Unknown arm {arm!r}; expected subset of {ALL_ARMS}")
        if arm == "T11_Baseline":
            active.append(arm)
        elif arm == "T11_FT_CoarseOnly":
            if not has_ft_coarse:
                skipped[arm] = "skipped (--ft-caevl not provided)"
            elif ft_qm is None:
                skipped[arm] = "skipped (--ft-query-mean not provided and not auto-found next to --ft-caevl)"
            else:
                active.append(arm)
        elif arm == "T11_FT_FineOnly":
            if not has_ft_fine:
                skipped[arm] = "skipped (neither --ft-disk nor --ft-lg provided)"
            else:
                active.append(arm)
        elif arm == "T11_FT_Full":
            missing_parts = []
            if not has_ft_coarse:
                missing_parts.append("--ft-caevl")
            elif ft_qm is None:
                missing_parts.append("--ft-query-mean")
            if not has_ft_fine:
                missing_parts.append("--ft-disk/--ft-lg")
            if missing_parts:
                skipped[arm] = f"skipped (missing {', '.join(missing_parts)})"
            else:
                active.append(arm)
    return active, skipped


def _fmt(val: Any, spec: str = ".2f", prefix: str = "") -> str:
    if val is None:
        return "-"
    return f"{prefix}{float(val):{spec}}"


def format_markdown_report(summary: Mapping[str, Any]) -> str:
    """Format crisp plain-English Markdown comparison tables with table explanations."""
    lines: List[str] = []
    ds = summary["dataset_name"]
    sp = summary["split"]
    n_f = summary["n_frames"]
    arms: Mapping[str, Any] = summary["arms"]
    deltas: Mapping[str, Any] = summary.get("deltas_vs_baseline") or {}

    lines.append(f"## Production T11 Fine-Tuning Evaluation: `{ds}` (`split={sp}`, `N={n_f}` frames)")
    lines.append("")
    lines.append("### 1. Overall End-to-End Performance")
    lines.append("")
    lines.append(
        "| Arm | Frames | Points (/4000) | Avg Pts | Avail (%) | <=50 m (%) | Wrong | "
        "Med Err (m) | P90 Err (m) | R@1 (%) | R@16 (%) | R@24 (%) | R@28 (%) | "
        "Mean (s) | P95 (s) | Max (s) |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for arm_name, adata in arms.items():
        m = adata["overall"]
        lines.append(
            f"| {arm_name} | {m['n_frames']} | {_fmt(m['points_per_4000'], '.1f')} | "
            f"{_fmt(m['avg_pts'], '.3f')} | {_fmt(m['avail_pct'], '.2f')} | {_fmt(m['le50_pct'], '.2f')} | "
            f"{m['wrong']} | {_fmt(m['med_err_m'], '.2f')} | {_fmt(m['p90_err_m'], '.2f')} | "
            f"{_fmt(m['R@1'], '.2f')} | {_fmt(m['R@16'], '.2f')} | {_fmt(m['R@24'], '.2f')} | "
            f"{_fmt(m['R@28'], '.2f')} | {_fmt(m['mean_s'], '.2f')} | {_fmt(m['p95_s'], '.2f')} | "
            f"{_fmt(m['max_s'], '.2f')} |"
        )
    lines.append("")
    lines.append(
        "Table explanation: Columns report competition score scaled to a 4,000-point (400-frame) scale, "
        "average points per frame (max 10.0), fraction of answered frames (`Avail`), fraction of frames "
        "within 50 m horizontal error (`<=50 m`), severe wrong count (`>8 sigma`, -20 points each), "
        "median and 90th-percentile horizontal error among answered frames, coarse top-K candidate recall "
        "(`R@1/16/24/28`), and uncapped end-to-end wall-clock runtime per frame."
    )

    # Altitude slices (all, <300 m, >=250 m, >300 m) + non-empty standard 4 bands
    lines.append("")
    lines.append("### 2. Altitude-Stratified Performance (Key Slices & Standard Bands)")
    lines.append("")
    lines.append(
        "| Subset | Arm | Frames | Points (/4000) | Avg Pts | Avail (%) | Wrong | "
        "Med Err (m) | R@16 (%) | R@28 (%) |"
    )
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")

    subset_specs: List[Tuple[str, str, str]] = [
        ("slices", "lt_300m", "Altitude < 300 m"),
        ("slices", "ge_250m", "Altitude >= 250 m"),
        ("slices", "gt_300m", "Altitude > 300 m"),
        ("by_band4", "0-300 m", "Band 0-300 m"),
        ("by_band4", "300-1000 m", "Band 300-1000 m"),
        ("by_band4", "1000-2000 m", "Band 1000-2000 m"),
        ("by_band4", ">=2000 m", "Band >=2000 m"),
    ]
    for group_key, sub_key, label in subset_specs:
        first_arm = next(iter(arms.values()))
        if first_arm[group_key].get(sub_key, {}).get("n_frames", 0) == 0:
            continue
        for arm_name, adata in arms.items():
            m = adata[group_key][sub_key]
            lines.append(
                f"| {label} | {arm_name} | {m['n_frames']} | {_fmt(m['points_per_4000'], '.1f')} | "
                f"{_fmt(m['avg_pts'], '.3f')} | {_fmt(m['avail_pct'], '.2f')} | {m['wrong']} | "
                f"{_fmt(m['med_err_m'], '.2f')} | {_fmt(m['R@16'], '.2f')} | {_fmt(m['R@28'], '.2f')} |"
            )
    lines.append("")
    lines.append(
        "Table explanation: Breaks down accuracy, availability, severe wrong answers, and coarse recall "
        "across altitude slices (`<300 m`, `>=250 m`, `>300 m`) and the four standard competition height "
        "bands (omitting empty bands) so low-altitude and high-altitude behaviour can be inspected separately."
    )

    if deltas:
        lines.append("")
        lines.append("### 3. Paired Delta vs `T11_Baseline`")
        lines.append("")
        lines.append(
            "| Arm | Slice | dPts (/4000) | dAvail (%) | dWrong | dR@28 (%) | "
            "dMed Err (m) | +Gained / -Lost | Verdict |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---|---|")
        for arm_name, d_arm in deltas.items():
            for skey, s_label in (("all", "All"), ("lt_300m", "<300 m"), ("ge_250m", ">=250 m"), ("gt_300m", ">300 m")):
                d = d_arm["slices"].get(skey) or {}
                if d.get("n_frames", 0) == 0:
                    continue
                lines.append(
                    f"| {arm_name} | {s_label} | {_fmt(d['delta_pts_per_4000'], '+.1f')} | "
                    f"{_fmt(d['delta_avail_pct'], '+.2f')} | {int(d['delta_wrong']):+d} | "
                    f"{_fmt(d['delta_r28_pct'], '+.2f')} | {_fmt(d['delta_med_err_m'], '+.2f')} | "
                    f"+{d['paired_gained_frames']} / -{d['paired_lost_frames']} | "
                    f"{d['regression_verdict']} |"
                )
        lines.append("")
        lines.append(
            "Table explanation: Paired differences relative to `T11_Baseline` on the exact same frames. "
            "Positive `dPts`, `dAvail`, and `dR@28` indicate improvement; negative `dMed Err` indicates "
            "tighter positioning; any increase in severe wrong answers (`dWrong > 0`) triggers `REGRESSION (WRONG)`."
        )

    return "\n".join(lines)


# ---- CLI -----------------------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Multi-GPU production T11 evaluation harness for fine-tuned CAEVL, DISK, and LightGlue checkpoints."
    )
    ap.add_argument("--dataset-name", required=True, help="Dataset identifier (e.g. 'pokhran_test400' or 'dahisar_500').")
    ap.add_argument("--map-dir", required=True, help="Directory containing satellite GeoTIFF map raster(s).")
    ap.add_argument(
        "--dem-dir",
        default=None,
        help="Optional directory containing elevation map (DEM) GeoTIFF tile(s) linked into store dem/ & index.json.",
    )
    ap.add_argument("--metadata", required=True, help="Path to evaluation frames metadata.csv.")
    ap.add_argument("--images-dir", required=True, help="Directory containing thermal query images.")
    ap.add_argument(
        "--split",
        default="all",
        choices=("all", "test400"),
        help="Frame selection mode: 'all' (e.g. Dahisar 500) or 'test400' (exact stratified seed-42 Pokhran 400).",
    )
    ap.add_argument(
        "--baseline-store",
        default=None,
        help="Optional existing preprocessed baseline CAEVL store (reuses tokens & overview pyramids).",
    )
    ap.add_argument("--work-dir", required=True, help="Working directory for shared_base/, stores/, arm_stores/, eval/.")
    ap.add_argument("--baseline-caevl", default=None, help="Path to baseline CAEVL checkpoint (.pt).")
    ap.add_argument("--baseline-query-mean", default=None, help="Optional path to baseline CAEVL query_mean.json.")
    ap.add_argument("--baseline-disk", default=None, help="Optional path to baseline DISK weights (.pth/.pt).")
    ap.add_argument("--baseline-lg", default=None, help="Optional path to baseline LightGlue checkpoint (.pt).")
    ap.add_argument("--ft-caevl", default=None, help="Optional path to fine-tuned CAEVL checkpoint (.pt).")
    ap.add_argument(
        "--ft-query-mean",
        default=None,
        help="Optional path to fine-tuned CAEVL query_mean.json (auto-discovered beside --ft-caevl if omitted).",
    )
    ap.add_argument("--ft-disk", default=None, help="Optional path to fine-tuned DISK checkpoint (.pt).")
    ap.add_argument("--ft-lg", default=None, help="Optional path to fine-tuned LightGlue checkpoint (.pt).")
    ap.add_argument(
        "--arms",
        default=",".join(ALL_ARMS),
        help=f"Comma-separated arms to evaluate (default: {','.join(ALL_ARMS)}).",
    )
    ap.add_argument("--gpus", default="0,1,2,3", help="Comma-separated GPU IDs (default: '0,1,2,3'; 'cpu' for CPU).")
    ap.add_argument("--workers-per-gpu", type=int, default=3, help="Spawned T11 worker processes per GPU (default: 3).")
    ap.add_argument(
        "--code-dir",
        default=str(DEFAULT_CODE_DIR),
        help="Path to production submission/code directory (default: repo submission/code).",
    )
    ap.add_argument(
        "--models-dir",
        default=str(DEFAULT_MODELS_DIR) if DEFAULT_MODELS_DIR.is_dir() else None,
        help="Optional production models directory fallback when baseline checkpoint paths are omitted.",
    )
    ap.add_argument(
        "--gsd-levels",
        default=",".join(str(x) for x in DEFAULT_GSD_LEVELS),
        help="Comma-separated coarse tile GSD levels in m/px (default: all 13 standard levels 0.57..36.0).",
    )
    ap.add_argument(
        "--embed-workers",
        type=int,
        default=min(16, max(4, (os.cpu_count() or 8) // 2)),
        help="CPU workers for parallel tile rendering during CAEVL store embedding.",
    )
    ap.add_argument("--embed-batch-size", type=int, default=256, help="GPU batch size for CAEVL store embedding.")
    ap.add_argument("--out-json", default=None, help="Output summary JSON path (default: <work-dir>/eval/<dataset>_summary.json).")
    ap.add_argument("--force", action="store_true", help="Ignore cached per-arm JSONL checkpoints and re-evaluate.")
    ap.add_argument("--dry-run", action="store_true", help="Validate inputs, splits, stores, and arm plan without running GPU work.")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_arg_parser()
    args = ap.parse_args(argv)

    work_dir = Path(args.work_dir).resolve()
    code_dir = Path(args.code_dir).resolve()
    map_dir = Path(args.map_dir).resolve()
    dem_dir = Path(args.dem_dir).resolve() if args.dem_dir else None
    models_dir = Path(args.models_dir).resolve() if args.models_dir else None
    baseline_store = Path(args.baseline_store).resolve() if args.baseline_store else None

    if not code_dir.is_dir():
        raise FileNotFoundError(f"--code-dir not found: {code_dir}")
    if not map_dir.is_dir():
        raise FileNotFoundError(f"--map-dir not found: {map_dir}")
    if dem_dir is not None and not dem_dir.is_dir():
        raise FileNotFoundError(f"--dem-dir not found: {dem_dir}")
    if baseline_store is not None and not baseline_store.is_dir():
        raise FileNotFoundError(f"--baseline-store not found: {baseline_store}")

    # Resolve baseline & FT checkpoint paths cleanly
    baseline_caevl = Path(args.baseline_caevl).resolve() if args.baseline_caevl else None
    if baseline_caevl is None and models_dir is not None:
        cand = models_dir / "caevl" / "caevl.pt"
        if cand.is_file():
            baseline_caevl = cand

    baseline_qm = Path(args.baseline_query_mean).resolve() if args.baseline_query_mean else None
    if baseline_qm is None:
        cand = code_dir / "sd" / "caevl_query_mean.json"
        if cand.is_file():
            baseline_qm = cand

    baseline_disk = Path(args.baseline_disk).resolve() if args.baseline_disk else None
    baseline_lg = Path(args.baseline_lg).resolve() if args.baseline_lg else None

    ft_caevl = Path(args.ft_caevl).resolve() if args.ft_caevl else None
    ft_qm = Path(args.ft_query_mean).resolve() if args.ft_query_mean else _auto_find_query_mean(ft_caevl)
    ft_disk = Path(args.ft_disk).resolve() if args.ft_disk else None
    ft_lg = Path(args.ft_lg).resolve() if args.ft_lg else None

    requested_arms = [a.strip() for a in str(args.arms).split(",") if a.strip()]
    active_arms, skipped_arms = _plan_arms(
        requested_arms,
        ft_caevl=ft_caevl,
        ft_qm=ft_qm,
        ft_disk=ft_disk,
        ft_lg=ft_lg,
    )
    if not active_arms:
        raise SystemExit(f"No runnable arms after filtering: skipped={skipped_arms}")

    gsd_levels = _parse_csv_floats(args.gsd_levels)
    gpu_tokens = _parse_gpus(args.gpus)
    worker_cvds = _map_worker_cuda_visible(gpu_tokens, os.environ.get("CUDA_VISIBLE_DEVICES"))

    items, split_info = load_dataset_items(
        args.metadata,
        args.images_dir,
        dataset_name=args.dataset_name,
        split_mode=args.split,
        seed=42,
    )
    band_counts = Counter(it["band4"] for it in items)
    slice_counts = {s: len(_slice_rows(items, s)) for s in SLICE_ORDER}
    missing_imgs = sum(1 for it in items if not os.path.isfile(it["img_path"]))

    out_json = (
        Path(args.out_json).resolve()
        if args.out_json
        else (work_dir / "eval" / f"{args.dataset_name}_summary.json")
    )

    needs_base_coarse = any(a in ("T11_Baseline", "T11_FT_FineOnly") for a in active_arms)
    needs_ft_coarse = any(a in ("T11_FT_CoarseOnly", "T11_FT_Full") for a in active_arms)

    if args.dry_run:
        _ensure_code_on_path(code_dir)
        from sd.map_proc import raster_ops as mp_raster

        sat_files, dem_files = mp_raster.discover_rasters(
            str(map_dir),
            dem_dir=str(dem_dir) if dem_dir is not None else None,
        )

        def _ckpt_info(p: Optional[Path]) -> Dict[str, Any]:
            if p is None:
                return {"path": None, "exists": False}
            return {"path": str(p), "exists": bool(p.is_file())}

        plan = {
            "mode": "dry_run",
            "dataset_name": args.dataset_name,
            "split": split_info,
            "n_frames": len(items),
            "missing_images": missing_imgs,
            "band4_counts": {b: band_counts.get(b, 0) for b in BANDS_4},
            "slice_counts": slice_counts,
            "map_dir": str(map_dir),
            "discovered_satellite_rasters": len(sat_files),
            "discovered_dem_tiles": [os.path.basename(p) for p in dem_files],
            "gsd_levels": list(gsd_levels),
            "gpus_requested": gpu_tokens,
            "worker_cuda_visible": worker_cvds,
            "workers_per_gpu": int(args.workers_per_gpu),
            "total_workers": max(1, len(worker_cvds) * max(1, int(args.workers_per_gpu))),
            "baseline_store_reuse": str(baseline_store) if baseline_store else None,
            "checkpoints": {
                "baseline_caevl": _ckpt_info(baseline_caevl),
                "baseline_query_mean": _ckpt_info(baseline_qm),
                "baseline_disk": _ckpt_info(baseline_disk),
                "baseline_lg": _ckpt_info(baseline_lg),
                "ft_caevl": _ckpt_info(ft_caevl),
                "ft_query_mean": _ckpt_info(ft_qm),
                "ft_disk": _ckpt_info(ft_disk),
                "ft_lg": _ckpt_info(ft_lg),
            },
            "arms_active": active_arms,
            "arms_skipped": skipped_arms,
            "work_dir": str(work_dir),
            "out_json": str(out_json),
        }
        print(json.dumps(plan, indent=2), flush=True)
        return 0

    if needs_base_coarse and baseline_store is None and (baseline_caevl is None or not baseline_caevl.is_file()):
        raise FileNotFoundError(
            "Baseline coarse store required, but neither --baseline-store nor a valid --baseline-caevl was provided."
        )
    if needs_ft_coarse and (ft_caevl is None or not ft_caevl.is_file()):
        raise FileNotFoundError(f"Fine-tuned CAEVL checkpoint required but not found: {ft_caevl}")
    if needs_ft_coarse and (ft_qm is None or not ft_qm.is_file()):
        raise FileNotFoundError(f"Fine-tuned CAEVL query_mean.json required but not found: {ft_qm}")

    if missing_imgs > 0:
        raise FileNotFoundError(
            f"{missing_imgs}/{len(items)} query images were not found under {args.images_dir}"
        )

    for arm, reason in skipped_arms.items():
        print(f"[plan] {arm}: {reason}", flush=True)

    # 1. Shared overview pyramids + DEM links (built ONCE per map)
    shared_base_dir = work_dir / "shared_base"
    shared_base = ensure_shared_base(
        shared_base_dir,
        map_dir,
        dem_dir,
        code_dir,
        reuse_store=baseline_store,
        pyramid_factors=DEFAULT_PYRAMID_FACTORS,
        pyr_workers=min(8, max(1, os.cpu_count() or 4)),
    )
    shared_base["shared_root"] = str(shared_base_dir.resolve())

    # 2. Ensure required CAEVL stores exist (baseline & fine-tuned)
    stores_dir = work_dir / "stores"
    base_store_dir: Optional[Path] = None
    ft_store_dir: Optional[Path] = None

    if needs_base_coarse:
        if baseline_store is not None:
            base_store_dir = baseline_store
            print(f"[store] Using existing baseline store: {base_store_dir}", flush=True)
        else:
            assert baseline_caevl is not None and baseline_qm is not None
            base_store_dir = ensure_caevl_store(
                stores_dir / "baseline_caevl",
                shared_base,
                baseline_caevl,
                baseline_qm,
                gpu_tokens,
                code_dir,
                gsd_levels=gsd_levels,
                embed_workers=args.embed_workers,
                embed_batch_size=args.embed_batch_size,
                require_query_mean_sha=False,
            )

    if needs_ft_coarse:
        assert ft_caevl is not None and ft_qm is not None
        ft_store_dir = ensure_caevl_store(
            stores_dir / "ft_caevl",
            shared_base,
            ft_caevl,
            ft_qm,
            gpu_tokens,
            code_dir,
            gsd_levels=gsd_levels,
            embed_workers=args.embed_workers,
            embed_batch_size=args.embed_batch_size,
            require_query_mean_sha=True,
        )

    # 3. Run verbatim production T11 across every active arm
    arm_overlays_root = work_dir / "arm_stores"
    eval_dir = work_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)

    arm_rows: Dict[str, List[Dict[str, Any]]] = {}
    arm_summaries: Dict[str, Dict[str, Any]] = {}

    for arm in active_arms:
        use_ft_coarse = arm in ("T11_FT_CoarseOnly", "T11_FT_Full")
        use_ft_fine = arm in ("T11_FT_FineOnly", "T11_FT_Full")

        coarse_dir = ft_store_dir if use_ft_coarse else base_store_dir
        assert coarse_dir is not None
        arm_caevl = ft_caevl if use_ft_coarse else baseline_caevl
        arm_qm = ft_qm if use_ft_coarse else baseline_qm
        arm_disk = (ft_disk if ft_disk is not None else baseline_disk) if use_ft_fine else baseline_disk
        arm_lg = (ft_lg if ft_lg is not None else baseline_lg) if use_ft_fine else baseline_lg

        overlay_dir, eff_map_dir, ckpt_meta = prepare_arm_overlay(
            arm_overlays_root / arm,
            coarse_dir,
            shared_base,
            caevl_pt=arm_caevl,
            query_mean_json=arm_qm,
            disk_pt=arm_disk,
            lg_pt=arm_lg,
            require_qm_sha=use_ft_coarse,
        )

        rows = run_arm_parallel(
            arm,
            items,
            overlay_dir,
            eff_map_dir,
            code_dir,
            models_dir,
            ckpt_meta,
            eval_dir,
            worker_cvds=worker_cvds,
            workers_per_gpu=args.workers_per_gpu,
            dataset_name=args.dataset_name,
            split_mode=args.split,
            fallback_caevl=arm_caevl,
            fallback_qmean=arm_qm,
            fallback_disk=arm_disk,
            force=args.force,
        )
        arm_rows[arm] = rows
        arm_summary = summarize_arm(rows)
        arm_summary["checkpoints"] = ckpt_meta
        arm_summary["jsonl"] = str((eval_dir / f"{arm}.jsonl").resolve())
        arm_summaries[arm] = arm_summary

    # 4. Paired deltas vs T11_Baseline across overall, altitude slices, and standard 4 bands
    deltas_vs_baseline: Dict[str, Any] = {}
    if "T11_Baseline" in arm_rows:
        base_r = arm_rows["T11_Baseline"]
        for arm in active_arms:
            if arm == "T11_Baseline":
                continue
            cand_r = arm_rows[arm]
            deltas_vs_baseline[arm] = {
                "overall": _compute_paired_delta(base_r, cand_r),
                "slices": {
                    s: _compute_paired_delta(_slice_rows(base_r, s), _slice_rows(cand_r, s))
                    for s in SLICE_ORDER
                },
                "by_band4": {
                    b: _compute_paired_delta(
                        [r for r in base_r if r.get("band4") == b],
                        [r for r in cand_r if r.get("band4") == b],
                    )
                    for b in BANDS_4
                },
            }

    summary_doc = {
        "utc": _utc_now(),
        "dataset_name": args.dataset_name,
        "split": args.split,
        "split_info": split_info,
        "n_frames": len(items),
        "config": {
            "map_dir": str(map_dir),
            "dem_dir": str(dem_dir) if dem_dir else None,
            "metadata": str(Path(args.metadata).resolve()),
            "images_dir": str(Path(args.images_dir).resolve()),
            "code_dir": str(code_dir),
            "work_dir": str(work_dir),
            "gpus": gpu_tokens,
            "workers_per_gpu": int(args.workers_per_gpu),
            "gsd_levels": list(gsd_levels),
            "arms_requested": requested_arms,
            "arms_evaluated": active_arms,
            "arms_skipped": skipped_arms,
        },
        "arms": arm_summaries,
        "deltas_vs_baseline": deltas_vs_baseline,
    }
    _write_json_atomic(out_json, summary_doc)

    print("", flush=True)
    print(format_markdown_report(summary_doc), flush=True)
    print(f"\n[done] Summary written to {out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
