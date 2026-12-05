#!/usr/bin/env python3
"""4-GPU Parallel Sandboxed T12 Ablation Runner targeting vitallab2.

Strictly read-only against /tmp/sd_eval_vineet/code_ffd2b68 (ZERO edits to submission/).
Strictly neutral configuration IDs (C0..C7, T9, T11, T12, OPT-1..5, GEN-1..4).
Starts from frozen T11 settings (settings.T_TIERS["t11"]) with NO fixed 30 s deadline cutoff
during ablations so exact uncapped per-stage latencies are recorded cleanly.

Single-thread BLAS / OMP / CV2 / Torch discipline is enforced before importing numpy/cv2/torch
and inside every spawned GPU worker (2 workers/GPU x 4 GPUs = 8 parallel workers).

Checkpoints per-stage & per-arm JSON/JSONL outputs under `/tmp/sd_eval_vineet/results_t12_gpu/`
so interrupted runs resume cleanly.

Supported `--blocks`:
  - coarse_sweep        : C0, C1, C2_k3/k5/k6/k9/k15, C3 (flatfield), C4 (+flyable DEM AGL) on
                          4-seed Pokhran tune100 + syn800 regression check for B3 flatfield.
  - tune_b6_b7          : Pure 4-seed tune100 parameter scans for B6 (Stage 2e) and B7 (3D-DEM
                          sub-patch polish), auto-selecting best 0-wrong settings and freezing
                          `frozen_t12_manifest.json` with SHA-256 (ZERO leakage into test400!).
  - opt_bench           : Before-vs-after latency, VRAM delta, and numerical parity benchmark of
                          OPT-1..5 on 40 stratified tune100 frames.
  - heldout_test        : Single-shot held-out evaluation of cumulative ladder C0..C7 on:
                          (1) Real Pokhran 4-seed test400 (1,600 frames + 4 altitude bands),
                          (2) syn800 (800 frames, zero-regression & 0-wrong check),
                          (3) Real Pokhran +20 deg compass-storm stress test (seed 42, test400).
  - datum_audit         : Empirical audit of visual PnP cam_agl_m vs alt_raw vs agl_b4_flyable.
  - kernel_quad         : Speedup-kernels 400-frame held-out test comparison (`T9`, `T9+`, `T12`,
                          `T12+`, NO Dahisar!) with strict paired regression audit and full
                          11-stage uncapped latency breakdown + VRAM & kernel load telemetry.
  - final_blind_dahisar : OPT-IN ONLY (requires `--allow-final-blind-dahisar` AND verified
                          `frozen_t12_manifest.json`). Evaluates T12 vs T11 vs T9 on Dahisar
                          (>300 m slice and full 500 frames).
"""
from __future__ import annotations

import os

for _ev in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "GDAL_NUM_THREADS",
):
    os.environ[_ev] = "1"

import argparse
import csv
import datetime
import hashlib
import json
import math
import multiprocessing as mp
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

cv2.setNumThreads(1)

# ---------------------------------------------------------------------------
# vitallab2 Paths & Constants (Read-Only Inputs, Sandboxed Checkpoints)
# ---------------------------------------------------------------------------

T12_DIR = Path(__file__).resolve().parent

CODE = os.environ.get("T12_CODE", "/tmp/sd_eval_vineet/code_ffd2b68")
PYDEPS = os.environ.get("T12_PYDEPS", "/tmp/sd_eval_vineet/pydeps")
MAP = os.environ.get("T12_MAP", "/tmp/sd_eval_vineet/data/map/cartosat_full")
MODELS = os.environ.get("T12_MODELS", "/tmp/sd_eval_vineet/data/models")
STORE_CAEVL = os.environ.get("T12_STORE_CAEVL", "/tmp/sd_eval_vineet/stores/centred_map_caevl")
D1_IMAGES = os.environ.get("T12_D1_IMAGES", "/tmp/sd_eval_vineet/data/drone/d1/frames")
D1_META_CSV = Path(os.environ.get("T12_D1_META", "/tmp/sd_eval_vineet/data/drone/d1/metadata.csv"))
D1_COARSE_REF = Path(os.environ.get("T12_D1_COARSE_REF", "/home/vineet51005/socialdivine/results_multiseed/coarse"))
SYN_IMAGES = os.environ.get("T12_SYN_IMAGES", "/tmp/sd_eval_vineet/data/drone/syn800/images")
SYN_META_CSV = Path(os.environ.get("T12_SYN_META", "/tmp/sd_eval_vineet/data/drone/syn800/metadata.csv"))
SYN_COARSE_REF = Path(
    os.environ.get("T12_SYN_COARSE_REF", "/tmp/sd_eval_vineet/results_nobudget_syn800/coarse/caevl_seed999.jsonl")
)
OUT_DIR = Path(os.environ.get("T12_OUT_DIR", "/tmp/sd_eval_vineet/results_t12_gpu"))

# Opt-in blind Dahisar paths (NEVER accessed unless explicitly unlocked + manifest frozen)
DEFAULT_DAHISAR_MAP = os.environ.get("T12_DAHISAR_MAP", "/tmp/sd_eval_vineet/data/map/dahisar")
DEFAULT_DAHISAR_STORE = os.environ.get("T12_DAHISAR_STORE", "/tmp/sd_eval_vineet/stores/centred_map_caevl_dahisar")
DEFAULT_DAHISAR_IMAGES = os.environ.get("T12_DAHISAR_IMAGES", "/tmp/sd_eval_vineet/data/drone/dahisar/images")
DEFAULT_DAHISAR_META = Path(os.environ.get("T12_DAHISAR_META", "/tmp/sd_eval_vineet/data/drone/dahisar/metadata.csv"))

SEEDS_D1 = [42, 101, 202, 303]
GPUS_DEFAULT = [0, 1, 2, 3]
BANDS_4 = ["0-300 m", "300-1000 m", "1000-2000 m", ">=2000 m"]

COARSE_SWEEP_ARMS_D1 = ["C0", "C1", "C2_k3", "C2_k5", "C2_k6", "C2_k9", "C2_k15", "C3", "C4"]
COARSE_SWEEP_ARMS_SYN = ["C0", "C1", "C2_k9", "C3"]
LADDER_IDS = ["C0", "C1", "C2_best", "C3", "C4", "C5", "C6", "C7"]
KERNEL_QUAD_ARMS = ["T9", "T9+", "T12", "T12+"]
KERNEL_QUAD_STAGES_11 = (
    "prepare",
    "caevl_encode",
    "caevl_search_nms",
    "flatfield",
    "dsmac_fft",
    "dsmac_peaks",
    "rerank",
    "t_fine_base",
    "b6_stage2e",
    "b7_patch_polish",
    "total",
)

B6_GRID_MIN_INL = [150, 170, 200]
B6_GRID_MAX_REPROJ = [1.52, 1.70, 1.90]
B6_GRID_MAX_TRY = [2, 4, 6]
B6_GRID_LOCAL_SWEEP_K = [1, 3]

B7_GRID_N = [4, 5]
B7_GRID_PATCH_FRAC = [0.18, 0.22]
B7_GRID_MIN_SCORE = [0.15, 0.20, 0.25]
B7_GRID_MIN_INL_FRAC = [0.50, 0.55, 0.60]

SWEEP_GRID_DESCS = {
    1: "0 deg x 1.00",
    3: "{-3,0,+3} deg x 1.00",
    5: "cross yaw+/-3 deg & scale+/-7%",
    6: "{-3,0,+3} deg x {0.96,1.04}",
    9: "{-3,0,+3} deg x {0.93,1.0,1.07}",
    15: "{-4,-2,0,+2,+4} deg x {0.93,1.0,1.07}",
}


# ---------------------------------------------------------------------------
# Environment Setup (Per-Worker GPU Binding & Single-Thread Discipline)
# ---------------------------------------------------------------------------

def _ensure_parent_paths(code_dir: Optional[str] = None) -> None:
    """Insert T12_DIR, PYDEPS, and active CODE (with local repo fallback) onto sys.path."""
    active_code = str(code_dir or os.environ.get("T12_CODE", CODE))
    code_path = active_code if os.path.isdir(active_code) else str(T12_DIR.parents[1] / "submission" / "code")
    for p in (str(T12_DIR), str(PYDEPS), code_path):
        if os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)


def _setup_env(
    gpu_id: int,
    *,
    map_dir: str = MAP,
    store_dir: str = STORE_CAEVL,
    models_dir: str = MODELS,
    code_dir: Optional[str] = None,
):
    """Bind spawned worker strictly to `gpu_id` and enforce 1-thread BLAS/OMP/CV2/Torch."""
    for ev in (
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "GDAL_NUM_THREADS",
    ):
        os.environ[ev] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    os.environ["SD_MAP"] = str(map_dir)
    os.environ["SD_MODELS"] = str(models_dir)
    os.environ["SD_PREPROCESS"] = str(store_dir)
    cv2.setNumThreads(1)

    import torch

    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    active_code = str(code_dir or os.environ.get("T12_CODE", CODE))
    for p in (str(T12_DIR), str(PYDEPS), active_code):
        if p not in sys.path:
            sys.path.insert(0, p)

    from sd import blas, settings

    blas.set_threads(1)
    settings.MAP_DIR = str(map_dir)
    settings.MODELS_DIR = str(models_dir)
    settings.PREPROCESS_DIR = str(store_dir)
    settings.CAEVL_WEIGHTS = os.path.join(str(models_dir), "caevl", "caevl.pt")
    settings.DISK_LG_WEIGHTS = os.path.join(str(models_dir), "disklg", "epipolar-save.pth")
    settings.PNP_DEM = os.path.join(str(models_dir), "dem", "Copernicus_DSM_COG_10_N27_00_E071_00_DEM.tif")
    settings.RETRIEVAL_ENCODER = "caevl"
    settings.FINE_SCHEDULE = "t11"
    settings.DINO_COMPILE = False
    settings.MAP_PAGECACHE_DROP = False
    settings.DIAG = False
    # Uncapped timings during ablations (no artificial 30 s hard cutoff)
    settings.RERANK_BUDGET_S = 180.0
    settings.RERANK_WORKERS = 2
    settings.RERANK_RENDER_THREADS = 2
    settings.DEADLINE_S = 1e9
    settings.HARD_DEADLINE_S = 1e9
    settings.T_OPS_BUDGET = False
    settings.T_FAST_TIER = None
    return settings, torch


# ---------------------------------------------------------------------------
# Strict JSON / Atomic Checkpoint I/O & Manifest Verification
# ---------------------------------------------------------------------------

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


def _write_jsonl_atomic(path: Path, rows: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(_json_clean(r), allow_nan=False) + "\n")
    os.replace(tmp, path)


def _read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    return rows


def _manifest_hash(payload: Dict[str, Any]) -> str:
    canonical = json.dumps(_json_clean(payload), sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _load_and_verify_manifest(out_dir: Path) -> Dict[str, Any]:
    mpath = out_dir / "frozen_t12_manifest.json"
    if not mpath.is_file():
        raise FileNotFoundError(
            f"Frozen manifest not found at {mpath}. Run `--blocks coarse_sweep,tune_b6_b7` first "
            "so hyperparameters are selected strictly on tune100 and frozen with SHA-256."
        )
    m = json.loads(mpath.read_text(encoding="utf-8"))
    expected = _manifest_hash({
        "base_tier": m["base_tier"],
        "selected_config": m["selected_config"],
        "ladder_configs": m["ladder_configs"],
    })
    if m.get("sha256") != expected:
        raise ValueError(
            f"Frozen manifest SHA-256 mismatch at {mpath}: recorded={m.get('sha256')} != computed={expected}"
        )
    return m


# ---------------------------------------------------------------------------
# Scoring, Geometry, Altitude Bands & Aggregation Helpers
# ---------------------------------------------------------------------------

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


def _score_err(err_m: float, alt_m: float, fx: float) -> Tuple[float, float, int, bool]:
    """Official competition scoring rule ([-20, +10]): sigma = hypot(8 m, 3 * max(alt, 100) / fx)."""
    sig_m = math.hypot(8.0, 3.0 * max(float(alt_m), 100.0) / max(float(fx), 1.0))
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
    """1-based rank of first candidate whose centre lies within cover_r_m (0.5 * tile_m * sqrt(2)) of GT footprint."""
    for r_idx, c in enumerate(cands, 1):
        if _geodesic_m(float(c[0]), float(c[1]), fp_gt_lat, fp_gt_lon) <= cover_r_m:
            return r_idx
    return None


def _lat_stats(vals: Sequence[float]) -> Dict[str, Optional[float]]:
    arr = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    if not arr:
        return {"mean": None, "med": None, "p95": None, "max": None}
    return {
        "mean": round(float(np.mean(arr)), 4),
        "med": round(float(np.median(arr)), 4),
        "p95": round(float(np.percentile(arr, 95)), 4),
        "max": round(float(np.max(arr)), 4),
    }


def _summarize_coarse_rows(rows: Sequence[Dict[str, Any]], label: str = "") -> Dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"label": label, "n": 0}
    ranks = [r.get("hit_rank") for r in rows]
    res: Dict[str, Any] = {"label": label, "n": n}
    for k in (1, 16, 24, 28):
        res[f"R@{k}"] = round(100.0 * sum(1 for rk in ranks if rk is not None and 0 < int(rk) <= k) / n, 3)
    res["timing"] = {
        "caevl_s": _lat_stats([r.get("caevl_s", 0.0) for r in rows]),
        "ff_s": _lat_stats([r.get("ff_s", 0.0) for r in rows]),
        "dsmac_s": _lat_stats([r.get("dsmac_s", 0.0) for r in rows]),
        "rerank_s": _lat_stats([r.get("rerank_s", 0.0) for r in rows]),
        "coarse_s": _lat_stats([r.get("coarse_s", 0.0) for r in rows]),
    }
    vrams = [float(r["dsmac_vram_mb"]) for r in rows if r.get("dsmac_vram_mb") is not None]
    res["dsmac_vram_max_mb"] = round(float(max(vrams)), 1) if vrams else None
    res["by_band4"] = {}
    for b in BANDS_4:
        sub = [r for r in rows if r.get("band4") == b]
        if sub:
            sr = [r.get("hit_rank") for r in sub]
            res["by_band4"][b] = {
                "n": len(sub),
                "R@1": round(100.0 * sum(1 for rk in sr if rk is not None and 0 < int(rk) <= 1) / len(sub), 2),
                "R@16": round(100.0 * sum(1 for rk in sr if rk is not None and 0 < int(rk) <= 16) / len(sub), 2),
                "R@24": round(100.0 * sum(1 for rk in sr if rk is not None and 0 < int(rk) <= 24) / len(sub), 2),
                "R@28": round(100.0 * sum(1 for rk in sr if rk is not None and 0 < int(rk) <= 28) / len(sub), 2),
            }
    return res


def _summarize_e2e_rows(rows: Sequence[Dict[str, Any]], label: str = "") -> Dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"label": label, "n": 0}
    ans = [r for r in rows if r.get("answered")]
    errs = [float(r["err_m"]) for r in ans if r.get("err_m") is not None and math.isfinite(float(r["err_m"]))]
    pts_sum = sum(int(r.get("pts", 0)) for r in rows)
    n_10pt = sum(1 for r in ans if int(r.get("pts", 0)) == 10)
    n_wrong = sum(1 for r in ans if bool(r.get("wrong", False)))
    n_le50 = sum(1 for e in errs if e <= 50.0)
    n_gt50 = sum(1 for e in errs if e > 50.0)
    ranks = [r.get("hit_rank") for r in rows]
    tot_s = [float(r.get("coarse_s", 0.0)) + float(r.get("fine_s", 0.0)) for r in rows]
    stages = Counter(str(r.get("stage", "rejected")) for r in rows)
    out: Dict[str, Any] = {
        "label": label,
        "n": n,
        "answered": len(ans),
        "avail_pct": round(100.0 * len(ans) / n, 2),
        "pts": int(pts_sum),
        "avg_pts": round(float(pts_sum) / n, 4),
        "pts_per_400": round(float(pts_sum) * (400.0 / n), 2),
        "n_10pt": n_10pt,
        "le50": n_le50,
        "gt50": n_gt50,
        "wrong_sum": n_wrong,
        "med_err_m": round(float(np.median(errs)), 3) if errs else None,
        "p90_err_m": round(float(np.percentile(errs, 90)), 3) if errs else None,
        "R@1": round(100.0 * sum(1 for rk in ranks if rk is not None and 0 < int(rk) <= 1) / n, 2),
        "R@16": round(100.0 * sum(1 for rk in ranks if rk is not None and 0 < int(rk) <= 16) / n, 2),
        "R@24": round(100.0 * sum(1 for rk in ranks if rk is not None and 0 < int(rk) <= 24) / n, 2),
        "R@28": round(100.0 * sum(1 for rk in ranks if rk is not None and 0 < int(rk) <= 28) / n, 2),
        "timing": {
            "caevl_s": _lat_stats([r.get("caevl_s", 0.0) for r in rows]),
            "ff_s": _lat_stats([r.get("ff_s", 0.0) for r in rows]),
            "dsmac_s": _lat_stats([r.get("dsmac_s", 0.0) for r in rows]),
            "rerank_s": _lat_stats([r.get("rerank_s", 0.0) for r in rows]),
            "coarse_s": _lat_stats([r.get("coarse_s", 0.0) for r in rows]),
            "t11_fine_s": _lat_stats([r.get("t11_fine_s", 0.0) for r in rows]),
            "b6_s": _lat_stats([r.get("b6_s", 0.0) for r in rows]),
            "b7_s": _lat_stats([r.get("b7_s", 0.0) for r in rows]),
            "fine_s": _lat_stats([r.get("fine_s", 0.0) for r in rows]),
            "total_s": _lat_stats(tot_s),
        },
        "stages": dict(stages),
    }
    return out


def _summarize_4seed(rows: Sequence[Dict[str, Any]], label: str) -> Dict[str, Any]:
    agg = _summarize_e2e_rows(rows, label)
    per_seed: Dict[str, Any] = {}
    pts_list: List[float] = []
    avail_list: List[float] = []
    for s in SEEDS_D1:
        sub = [r for r in rows if int(r.get("seed", -1)) == s]
        if sub:
            sd_sum = _summarize_e2e_rows(sub, f"{label}:s{s}")
            per_seed[str(s)] = sd_sum
            pts_list.append(float(sd_sum["pts"]))
            avail_list.append(float(sd_sum["avail_pct"]))
    by_band4: Dict[str, Any] = {}
    for b in BANDS_4:
        sub = [r for r in rows if r.get("band4") == b]
        if sub:
            bs = _summarize_e2e_rows(sub, f"{label}:{b}")
            by_band4[b] = {
                "n": bs["n"],
                "avg_pts": bs["avg_pts"],
                "avail_pct": bs["avail_pct"],
                "wrong_sum": bs["wrong_sum"],
                "med_err_m": bs["med_err_m"],
                "p90_err_m": bs["p90_err_m"],
                "mean_s": bs["timing"]["total_s"]["mean"],
            }
    agg["pts_mean"] = round(float(np.mean(pts_list)), 2) if pts_list else agg.get("pts_per_400")
    agg["pts_std"] = round(float(np.std(pts_list, ddof=1)), 2) if len(pts_list) > 1 else 0.0
    agg["avail_std"] = round(float(np.std(avail_list, ddof=1)), 2) if len(avail_list) > 1 else 0.0
    agg["per_seed"] = per_seed
    agg["by_band4"] = by_band4
    return agg


# ---------------------------------------------------------------------------
# Dataset Loaders (d1 4-seed, syn800, Opt-In Dahisar)
# ---------------------------------------------------------------------------

def _is_split_match(sp: str, target: Optional[str]) -> bool:
    if target is None:
        return True
    sp_l = str(sp).strip().lower()
    t_l = str(target).strip().lower()
    if t_l in ("tune", "tune100"):
        return sp_l in ("tune", "tune100")
    if t_l in ("test", "test400"):
        return sp_l in ("test", "test400")
    return sp_l == t_l


def _read_csv_map(csv_path: Path) -> Dict[str, Dict[str, str]]:
    if not csv_path.is_file():
        return {}
    with csv_path.open("r", encoding="utf-8") as f:
        return {r["filename"]: dict(r) for r in csv.DictReader(f) if r.get("filename")}


def _load_d1_items(seeds: Sequence[int], split_filter: Optional[str] = None) -> List[Dict[str, Any]]:
    csv_map = _read_csv_map(D1_META_CSV)
    items: List[Dict[str, Any]] = []
    for seed in seeds:
        ref_path = D1_COARSE_REF / f"caevl_seed{seed}.jsonl"
        with ref_path.open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                rec = json.loads(s)
                sp = str(rec.get("split", "test400"))
                if not _is_split_match(sp, split_filter):
                    continue
                fn = str(rec["filename"])
                meta = dict(csv_map.get(fn, {}))
                if isinstance(rec.get("meta"), dict):
                    # Preserve per-seed randomized lat_sc/lon_sc from rec["meta"] while keeping CSV backfill
                    for k, v in rec["meta"].items():
                        if v not in (None, ""):
                            meta[k] = str(v)
                        elif k not in meta:
                            meta[k] = ""
                if "lat_sc" not in meta and rec.get("lat_sc") is not None:
                    meta["lat_sc"] = str(rec["lat_sc"])
                if "lon_sc" not in meta and rec.get("lon_sc") is not None:
                    meta["lon_sc"] = str(rec["lon_sc"])
                lat_gt = float(meta.get("lat_gtruth") or rec.get("lat_gt"))
                lon_gt = float(meta.get("lon_gtruth") or rec.get("lon_gt"))
                lat_sc = float(meta["lat_sc"])
                lon_sc = float(meta["lon_sc"])
                alt_m = float(meta.get("alt") or rec.get("alt_m"))
                fx = float(meta.get("cam_fx", 202.4))
                items.append({
                    "dataset": "d1",
                    "seed": int(seed),
                    "split": "tune100" if _is_split_match(sp, "tune100") else "test400",
                    "filename": fn,
                    "img_path": os.path.join(D1_IMAGES, fn),
                    "lat_gt": lat_gt,
                    "lon_gt": lon_gt,
                    "lat_sc": lat_sc,
                    "lon_sc": lon_sc,
                    "alt_m": alt_m,
                    "fx": fx,
                    "band4": _alt_band_4(alt_m),
                    "meta": meta,
                })
    return items


def _load_syn800_items() -> List[Dict[str, Any]]:
    csv_map = _read_csv_map(SYN_META_CSV)
    items: List[Dict[str, Any]] = []
    with SYN_COARSE_REF.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            rec = json.loads(s)
            fn = str(rec["filename"])
            meta = dict(csv_map.get(fn, {}))
            if isinstance(rec.get("meta"), dict):
                for k, v in rec["meta"].items():
                    if v not in (None, ""):
                        meta[k] = str(v)
                    elif k not in meta:
                        meta[k] = ""
            lat_gt = float(meta.get("lat_gtruth") or rec.get("lat_gt"))
            lon_gt = float(meta.get("lon_gtruth") or rec.get("lon_gt"))
            lat_sc = float(meta.get("lat_sc") or rec.get("lat_sc"))
            lon_sc = float(meta.get("lon_sc") or rec.get("lon_sc"))
            alt_m = float(meta.get("alt") or rec.get("alt_m"))
            fx = float(meta.get("cam_fx", 202.4))
            items.append({
                "dataset": "syn800",
                "seed": 999,
                "split": "syn800",
                "filename": fn,
                "img_path": os.path.join(SYN_IMAGES, fn),
                "lat_gt": lat_gt,
                "lon_gt": lon_gt,
                "lat_sc": lat_sc,
                "lon_sc": lon_sc,
                "alt_m": alt_m,
                "fx": fx,
                "band4": _alt_band_4(alt_m),
                "meta": meta,
            })
    return items


def _load_dahisar_items(meta_csv: Path, images_dir: str) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    with meta_csv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            fn = str(row["filename"])
            meta = dict(row)
            lat_gt = float(meta.get("lat_gtruth") or meta.get("lat_gt"))
            lon_gt = float(meta.get("lon_gtruth") or meta.get("lon_gt"))
            lat_sc = float(meta["lat_sc"])
            lon_sc = float(meta["lon_sc"])
            alt_m = float(meta["alt"])
            fx = float(meta.get("cam_fx", 202.4))
            items.append({
                "dataset": "dahisar",
                "seed": 0,
                "split": "blind_dahisar",
                "filename": fn,
                "img_path": os.path.join(images_dir, fn),
                "lat_gt": lat_gt,
                "lon_gt": lon_gt,
                "lat_sc": lat_sc,
                "lon_sc": lon_sc,
                "alt_m": alt_m,
                "fx": fx,
                "band4": _alt_band_4(alt_m),
                "meta": meta,
            })
    return items


# ---------------------------------------------------------------------------
# Multiprocessing 4-GPU Dispatcher
# ---------------------------------------------------------------------------

def _dispatch_list(
    worker_fn,
    items: Sequence[Any],
    extra_args: Tuple[Any, ...],
    gpus: Sequence[int],
    workers_per_gpu: int,
) -> List[Dict[str, Any]]:
    n_workers = max(1, len(gpus) * int(workers_per_gpu))
    shards = [list(items[i::n_workers]) for i in range(n_workers)]
    tasks = [(w, int(gpus[w % len(gpus)]), shards[w], *extra_args) for w in range(n_workers) if shards[w]]
    if not tasks:
        return []
    ctx = mp.get_context("spawn")
    with ctx.Pool(len(tasks)) as pool:
        parts = pool.map(worker_fn, tasks)
    merged: List[Dict[str, Any]] = []
    for part in parts:
        merged.extend(part)
    return merged


# ---------------------------------------------------------------------------
# Worker Helpers: Frame Prep with Optional B4 Flyable-DEM AGL
# ---------------------------------------------------------------------------

def _prepare_frame_for_cfg(
    sd_query,
    t12,
    item: Dict[str, Any],
    dem: Any,
    cfg_t12: Dict[str, Any],
    yaw_bias_deg: float = 0.0,
) -> Tuple[Dict[str, Any], Dict[str, Any], Optional[float], Dict[str, Any]]:
    """Prepare `(meta_eff, q_eff, takeoff_dem_eff, b4_info)` cleanly from original metadata."""
    meta_raw = dict(item["meta"])
    if abs(yaw_bias_deg) > 1e-9:
        meta_raw["yaw"] = f"{float(sd_query.fnum(meta_raw, 'yaw')) + float(yaw_bias_deg):.6f}"
    meta_raw["lat_sc"] = str(item["lat_sc"])
    meta_raw["lon_sc"] = str(item["lon_sc"])

    takeoff_eff: Optional[float] = None
    b4_info: Dict[str, Any] = {"b4_active": False}
    meta_eff = meta_raw
    if cfg_t12.get("b4_flyable_dem", False):
        t_b4 = time.perf_counter()
        meta_b4, to_b4, b4_info = t12.apply_b4_flyable_dem_agl(
            meta_raw, dem, float(item["lat_sc"]), float(item["lon_sc"]),
            deadband_m=float(cfg_t12.get("b4_deadband_m", 40.0)),
        )
        b4_info["b4_ms"] = round((time.perf_counter() - t_b4) * 1000.0, 3)
        if b4_info.get("b4_active"):
            meta_eff = meta_b4
            takeoff_eff = to_b4
    q_eff = sd_query.prepare(meta_eff, item["img_path"])
    return meta_eff, q_eff, takeoff_eff, b4_info


# ---------------------------------------------------------------------------
# Block 1 Workers: coarse_sweep
# ---------------------------------------------------------------------------

def _worker_coarse_arm(args):
    wid, gpu_id, items, arm_id, cfg_t12, save_pools = args
    sd_settings, torch = _setup_env(gpu_id)
    from sd import geo as sd_geo, query as sd_query
    from sd.localise import Localiser
    import t12_blocks as t12

    loc = Localiser(STORE_CAEVL, MAP, device="cuda")
    rows: List[Dict[str, Any]] = []
    t_start = time.perf_counter()

    for fi, item in enumerate(items):
        lat_sc, lon_sc = float(item["lat_sc"]), float(item["lon_sc"])
        lat_gt, lon_gt = float(item["lat_gt"]), float(item["lon_gt"])
        dem, _, _ = loc._t_dem_for(lat_sc, lon_sc)

        meta_eff, q_eff, to_eff, b4_info = _prepare_frame_for_cfg(sd_query, t12, item, dem, cfg_t12)
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        g, cands, cinfo = t12.run_coarse_t12(loc, q_eff, meta_eff, cfg_t12, pool=128, top_k=28)
        vram_mb = (
            round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 1)
            if torch.cuda.is_available()
            else None
        )

        tile_m = float(sd_settings.TILE_PX * g)
        ce, cn = q_eff["centre_offset_m"]
        fp_gt_lat, fp_gt_lon = sd_geo.local_to_latlon(ce, cn, lat_gt, lon_gt)
        cover_r_m = 0.5 * tile_m * math.sqrt(2.0)
        hrank = _hit_rank(cands, float(fp_gt_lat), float(fp_gt_lon), cover_r_m)

        rec: Dict[str, Any] = {
            "arm": arm_id,
            "dataset": item["dataset"],
            "seed": item["seed"],
            "split": item["split"],
            "filename": item["filename"],
            "alt_m": round(float(item["alt_m"]), 2),
            "band4": item["band4"],
            "g": float(g),
            "hit_rank": hrank,
            "caevl_s": cinfo.get("caevl_s", 0.0),
            "ff_s": cinfo.get("ff_s", 0.0),
            "dsmac_s": cinfo.get("dsmac_s", 0.0),
            "rerank_s": cinfo.get("rerank_s", 0.0),
            "coarse_s": cinfo.get("coarse_s", 0.0),
            "dsmac_vram_mb": vram_mb,
            "b4_active": bool(b4_info.get("b4_active", False)),
            "takeoff_dem_eff": to_eff,
        }
        if save_pools:
            rec["cands"] = [[round(c[0], 8), round(c[1], 8), round(c[2], 5)] for c in cands[:28]]
            rec["global_peaks_uav"] = (cinfo.get("dsmac_info") or {}).get("global_peaks_uav", [])
        rows.append(rec)
        if (fi + 1) % 25 == 0 or (fi + 1) == len(items):
            print(
                f"[coarse:{item['dataset']}:{arm_id} w{wid} gpu{gpu_id}] "
                f"{fi + 1}/{len(items)} ({time.perf_counter() - t_start:.1f}s)",
                flush=True,
            )
    return rows


def run_block_coarse_sweep(out_dir: Path, gpus: Sequence[int], workers_per_gpu: int, force: bool = False) -> Dict[str, Any]:
    print("=== BLOCK 1: coarse_sweep (4-seed d1 tune100 + syn800 B3 regression audit) ===", flush=True)
    _ensure_parent_paths()
    import t12_blocks as t12

    sub_dir = out_dir / "coarse_sweep"
    sub_dir.mkdir(parents=True, exist_ok=True)
    d1_tune = _load_d1_items(SEEDS_D1, split_filter="tune100")
    syn_items = _load_syn800_items()

    d1_summaries: Dict[str, Any] = {}
    for arm_id in COARSE_SWEEP_ARMS_D1:
        ckpt = sub_dir / f"d1_tune100_{arm_id}.jsonl"
        if ckpt.is_file() and not force:
            rows = _read_jsonl(ckpt)
            print(f"[coarse_sweep] Resumed {ckpt.name} ({len(rows)} rows)", flush=True)
        else:
            cfg = t12.make_config(arm_id)
            rows = _dispatch_list(_worker_coarse_arm, d1_tune, (arm_id, cfg, False), gpus, workers_per_gpu)
            _write_jsonl_atomic(ckpt, rows)
        d1_summaries[arm_id] = _summarize_coarse_rows(rows, f"d1_tune100:{arm_id}")
        s = d1_summaries[arm_id]
        print(
            f"  [d1_tune100] {arm_id:7s}: R@1={s['R@1']:5.2f} R@16={s['R@16']:5.2f} "
            f"R@24={s['R@24']:5.2f} R@28={s['R@28']:5.2f} | "
            f"dsmac={s['timing']['dsmac_s']['mean']:.3f}s coarse={s['timing']['coarse_s']['mean']:.3f}s",
            flush=True,
        )

    syn_summaries: Dict[str, Any] = {}
    for arm_id in COARSE_SWEEP_ARMS_SYN:
        ckpt = sub_dir / f"syn800_{arm_id}.jsonl"
        if ckpt.is_file() and not force:
            rows = _read_jsonl(ckpt)
            print(f"[coarse_sweep] Resumed {ckpt.name} ({len(rows)} rows)", flush=True)
        else:
            cfg = t12.make_config(arm_id)
            rows = _dispatch_list(_worker_coarse_arm, syn_items, (arm_id, cfg, False), gpus, workers_per_gpu)
            _write_jsonl_atomic(ckpt, rows)
        syn_summaries[arm_id] = _summarize_coarse_rows(rows, f"syn800:{arm_id}")
        s = syn_summaries[arm_id]
        print(
            f"  [syn800]     {arm_id:7s}: R@1={s['R@1']:5.2f} R@16={s['R@16']:5.2f} "
            f"R@24={s['R@24']:5.2f} R@28={s['R@28']:5.2f} | "
            f"dsmac={s['timing']['dsmac_s']['mean']:.3f}s coarse={s['timing']['coarse_s']['mean']:.3f}s",
            flush=True,
        )

    # Select best B2 sweep k strictly on d1 tune100 (highest R@24, tie-break R@16, R@1, lowest dsmac mean_s)
    sweep_arms = [("C1", 1), ("C2_k3", 3), ("C2_k5", 5), ("C2_k6", 6), ("C2_k9", 9), ("C2_k15", 15)]
    best_arm_k = max(
        sweep_arms,
        key=lambda ak: (
            d1_summaries[ak[0]]["R@24"],
            d1_summaries[ak[0]]["R@16"],
            d1_summaries[ak[0]]["R@1"],
            -(d1_summaries[ak[0]]["timing"]["dsmac_s"]["mean"] or 0.0),
        ),
    )
    best_sweep_k = int(best_arm_k[1])

    # Explicit B3 flatfield regression audit on BOTH d1_tune100 and syn800 (C3 vs C2_k9)
    b3_audit: Dict[str, Any] = {}
    for ds_name, sums in (("d1_tune100", d1_summaries), ("syn800", syn_summaries)):
        ref = sums["C2_k9"]
        ff = sums["C3"]
        d1 = round(ff["R@1"] - ref["R@1"], 3)
        d16 = round(ff["R@16"] - ref["R@16"], 3)
        d24 = round(ff["R@24"] - ref["R@24"], 3)
        d28 = round(ff["R@28"] - ref["R@28"], 3)
        reg = bool(d16 < 0.0 or d24 < 0.0 or d28 < 0.0)
        b3_audit[ds_name] = {
            "ref_arm": "C2_k9",
            "ff_arm": "C3",
            "delta_R@1": d1,
            "delta_R@16": d16,
            "delta_R@24": d24,
            "delta_R@28": d28,
            "regressed": reg,
        }
        if reg:
            print(
                f"  [WARNING] B3 FLATFIELD REGRESSION FLAGGED on {ds_name}: "
                f"dR@1={d1:+.2f}, dR@16={d16:+.2f}, dR@24={d24:+.2f}, dR@28={d28:+.2f}",
                flush=True,
            )

    b3_selected = not (b3_audit["d1_tune100"]["delta_R@24"] < 0.0 or b3_audit["syn800"]["delta_R@24"] < -0.25)

    summary = {
        "d1_tune100": d1_summaries,
        "syn800": syn_summaries,
        "selected_sweep_k": best_sweep_k,
        "selected_sweep_arm": best_arm_k[0],
        "b3_regression_audit": b3_audit,
        "b3_flatfield_selected": b3_selected,
    }
    _write_json_atomic(out_dir / "coarse_sweep_summary.json", summary)

    # Export report-compatible dsmac_sweep.json & b3_regression_audit.json
    sweep_list = []
    for aid, kv in sweep_arms:
        s = d1_summaries[aid]
        sweep_list.append({
            "k": kv,
            "arm": aid,
            "grid_desc": SWEEP_GRID_DESCS[kv],
            "r1": s["R@1"],
            "r16": s["R@16"],
            "r24": s["R@24"],
            "r28": s["R@28"],
            "mean_s": s["timing"]["dsmac_s"]["mean"],
            "p95_s": s["timing"]["dsmac_s"]["p95"],
            "max_s": s["timing"]["dsmac_s"]["max"],
            "vram_mb": s.get("dsmac_vram_max_mb"),
        })
    _write_json_atomic(out_dir / "dsmac_sweep.json", {"selected_k": best_sweep_k, "sweep": sweep_list})
    _write_json_atomic(out_dir / "b3_regression_audit.json", {
        "d1": {
            "raw": {"r1": d1_summaries["C2_k9"]["R@1"], "r16": d1_summaries["C2_k9"]["R@16"], "r24": d1_summaries["C2_k9"]["R@24"], "r28": d1_summaries["C2_k9"]["R@28"]},
            "b3_flatfield": {"r1": d1_summaries["C3"]["R@1"], "r16": d1_summaries["C3"]["R@16"], "r24": d1_summaries["C3"]["R@24"], "r28": d1_summaries["C3"]["R@28"], "ff_ms": round(1000.0 * (d1_summaries["C3"]["timing"]["ff_s"]["mean"] or 0.0), 3)},
            "audit": b3_audit["d1_tune100"],
        },
        "syn800": {
            "raw": {"r1": syn_summaries["C2_k9"]["R@1"], "r16": syn_summaries["C2_k9"]["R@16"], "r24": syn_summaries["C2_k9"]["R@24"], "r28": syn_summaries["C2_k9"]["R@28"]},
            "b3_flatfield": {"r1": syn_summaries["C3"]["R@1"], "r16": syn_summaries["C3"]["R@16"], "r24": syn_summaries["C3"]["R@24"], "r28": syn_summaries["C3"]["R@28"], "ff_ms": round(1000.0 * (syn_summaries["C3"]["timing"]["ff_s"]["mean"] or 0.0), 3)},
            "audit": b3_audit["syn800"],
        },
    })
    return summary


# ---------------------------------------------------------------------------
# Block 2 Workers: tune_b6_b7 (Pure 4-seed tune100 Scans -> Frozen Manifest!)
# ---------------------------------------------------------------------------

def _worker_base_c4_tune(args):
    wid, gpu_id, items, cfg_c4 = args
    sd_settings, _ = _setup_env(gpu_id)
    from sd import geo as sd_geo, query as sd_query, ttiers
    from sd.localise import Localiser
    import t12_blocks as t12

    loc = Localiser(STORE_CAEVL, MAP, device="cuda")
    rows: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    for fi, item in enumerate(items):
        lat_sc, lon_sc = float(item["lat_sc"]), float(item["lon_sc"])
        lat_gt, lon_gt = float(item["lat_gt"]), float(item["lon_gt"])
        dem, _, _ = loc._t_dem_for(lat_sc, lon_sc)
        env = {"matcher": loc.matcher2, "maps": loc.maps, "dem": dem, "evaluate": loc.evaluate_matches}

        meta_eff, q_eff, to_eff, b4_info = _prepare_frame_for_cfg(sd_query, t12, item, dem, cfg_c4)
        g, cands, cinfo = t12.run_coarse_t12(loc, q_eff, meta_eff, cfg_c4, pool=128, top_k=28)
        tile_m = float(sd_settings.TILE_PX * g)
        ce, cn = q_eff["centre_offset_m"]
        fp_gt_lat, fp_gt_lon = sd_geo.local_to_latlon(ce, cn, lat_gt, lon_gt)
        hrank = _hit_rank(cands, float(fp_gt_lat), float(fp_gt_lon), 0.5 * tile_m * math.sqrt(2.0))

        t11_cfg = ttiers.tier_cfg(dict(sd_settings.T_TIERS["t11"]))
        t11_cfg.ops_budget_enabled = False
        t11_cfg.takeoff_dem_m = to_eff

        cands_ll = [(float(c[0]), float(c[1])) for c in cands[:28]]
        out = t12.run_fine_t12(env, q_eff, meta_eff, g, lat_sc, lon_sc, cands_ll, t11_cfg, cfg_c4, coarse_info=cinfo)
        answered = bool(out.get("answered")) and math.isfinite(float(out.get("est_lat", float("nan"))))
        if answered:
            err_m = _geodesic_m(float(out["est_lat"]), float(out["est_lon"]), lat_gt, lon_gt)
            _, es, pts, is_wrong = _score_err(err_m, float(item["alt_m"]), float(item["fx"]))
        else:
            err_m, es, pts, is_wrong = None, None, 0, False

        rows.append({
            "seed": item["seed"],
            "split": item["split"],
            "filename": item["filename"],
            "alt_m": round(float(item["alt_m"]), 2),
            "fx": float(item["fx"]),
            "band4": item["band4"],
            "lat_gt": lat_gt,
            "lon_gt": lon_gt,
            "lat_sc": lat_sc,
            "lon_sc": lon_sc,
            "img_path": item["img_path"],
            "meta": item["meta"],
            "g": float(g),
            "hit_rank": hrank,
            "cands": [[round(c[0], 8), round(c[1], 8)] for c in cands[:28]],
            "global_peaks_uav": (cinfo.get("dsmac_info") or {}).get("global_peaks_uav", []),
            "answered": answered,
            "stage": str(out.get("stage", "rejected")),
            "est_lat": float(out["est_lat"]) if answered else None,
            "est_lon": float(out["est_lon"]) if answered else None,
            "err_m": round(err_m, 3) if err_m is not None else None,
            "err_sig": round(es, 3) if es is not None else None,
            "pts": int(pts),
            "wrong": bool(is_wrong),
            "takeoff_dem_eff": to_eff,
            "b4_active": bool(b4_info.get("b4_active", False)),
            "coarse_s": cinfo.get("coarse_s", 0.0),
            "t11_fine_s": out.get("t11_fine_s", 0.0),
            "fine_s": out.get("fine_s", 0.0),
        })
        if (fi + 1) % 25 == 0 or (fi + 1) == len(items):
            print(f"[tune:base_c4 w{wid} gpu{gpu_id}] {fi + 1}/{len(items)} ({time.perf_counter() - t0:.1f}s)", flush=True)
    return rows


def _worker_b6_scan(args):
    wid, gpu_id, rejected_rows, cfg_c4, b6_grid = args
    sd_settings, _ = _setup_env(gpu_id)
    from sd import query as sd_query, ttiers
    from sd.localise import Localiser
    import t12_blocks as t12

    loc = Localiser(STORE_CAEVL, MAP, device="cuda")
    out_rows: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    for fi, row in enumerate(rejected_rows):
        lat_sc, lon_sc = float(row["lat_sc"]), float(row["lon_sc"])
        lat_gt, lon_gt = float(row["lat_gt"]), float(row["lon_gt"])
        dem, _, _ = loc._t_dem_for(lat_sc, lon_sc)
        env = {"matcher": loc.matcher2, "maps": loc.maps, "dem": dem, "evaluate": loc.evaluate_matches}

        meta_eff, q_eff, to_eff, _ = _prepare_frame_for_cfg(sd_query, t12, row, dem, cfg_c4)
        t12.ensure_shared_flatfield(q_eff, meta_eff)
        K, q_val, _, modes = t12.prepare_modes_fast(q_eff)

        t11_cfg = ttiers.tier_cfg(dict(sd_settings.T_TIERS["t11"]))
        t11_cfg.ops_budget_enabled = False
        t11_cfg.takeoff_dem_m = to_eff
        cands_ll = [(float(c[0]), float(c[1])) for c in row["cands"]]
        g_peaks = row.get("global_peaks_uav") or []

        for gcfg in b6_grid:
            # Fresh rc_qfeat cache per config so OPT-5 latency is measured cleanly within a single frame call
            fcache = {"K": K, "q_val": q_val, "modes": modes}
            t_b6 = time.perf_counter()
            b6_res = t12.run_b6_stage2e_orient_rc(
                env, q_eff, meta_eff, float(row["g"]), lat_sc, lon_sc, cands_ll, t11_cfg, fcache,
                global_peaks_uav=g_peaks,
                local_k=12,
                max_try=int(gcfg["max_try"]),
                local_sweep_k=int(gcfg["local_sweep_k"]),
                min_inl_override=int(gcfg["min_inl"]),
                max_reproj_override=float(gcfg["max_reproj"]),
                polish_view_carryover=True,
            )
            dt_b6 = time.perf_counter() - t_b6
            if b6_res is not None:
                res_d, _, _ = b6_res
                err_m = _geodesic_m(float(res_d["est_lat"]), float(res_d["est_lon"]), lat_gt, lon_gt)
                _, es, pts, is_wrong = _score_err(err_m, float(row["alt_m"]), float(row["fx"]))
                out_rows.append({
                    "cfg_tag": gcfg["tag"],
                    "seed": row["seed"],
                    "filename": row["filename"],
                    "answered": True,
                    "est_lat": float(res_d["est_lat"]),
                    "est_lon": float(res_d["est_lon"]),
                    "err_m": round(err_m, 3),
                    "err_sig": round(es, 3),
                    "pts": int(pts),
                    "wrong": bool(is_wrong),
                    "b6_s": round(dt_b6, 4),
                })
            else:
                out_rows.append({
                    "cfg_tag": gcfg["tag"],
                    "seed": row["seed"],
                    "filename": row["filename"],
                    "answered": False,
                    "est_lat": None,
                    "est_lon": None,
                    "err_m": None,
                    "err_sig": None,
                    "pts": 0,
                    "wrong": False,
                    "b6_s": round(dt_b6, 4),
                })
        print(f"[tune:b6_scan w{wid} gpu{gpu_id}] {fi + 1}/{len(rejected_rows)} rejected frames ({time.perf_counter() - t0:.1f}s)", flush=True)
    return out_rows


def _worker_b7_scan(args):
    wid, gpu_id, accepted_rows, cfg_c5, b7_grid = args
    sd_settings, _ = _setup_env(gpu_id)
    from sd import query as sd_query, ttiers
    from sd.localise import Localiser
    from sd.pnp_pose import R_BODY_FROM_CAM, body_to_ned
    from sd.render_compare_pnp import render_dem_perspective, wgs84_latlon_to_local, wgs84_local_to_latlon
    import t12_blocks as t12

    loc = Localiser(STORE_CAEVL, MAP, device="cuda")
    out_rows: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    for fi, row in enumerate(accepted_rows):
        lat_sc, lon_sc = float(row["lat_sc"]), float(row["lon_sc"])
        lat_gt, lon_gt = float(row["lat_gt"]), float(row["lon_gt"])
        dem, _, _ = loc._t_dem_for(lat_sc, lon_sc)

        meta_eff, q_eff, to_eff, _ = _prepare_frame_for_cfg(sd_query, t12, row, dem, cfg_c5)
        K, q_val, _, modes = t12.prepare_modes_fast(q_eff)
        q_view_b7 = modes.get("ff", modes["ff_dde"])

        yaw_i = float(sd_query.fnum(meta_eff, "yaw"))
        pitch_i = float(sd_query.fnum(meta_eff, "pitch"))
        roll_i = float(sd_query.fnum(meta_eff, "roll"))
        alt_i = float(sd_query.fnum(meta_eff, "alt"))

        t11_cfg = ttiers.tier_cfg(dict(sd_settings.T_TIERS["t11"]))
        t11_cfg.ops_budget_enabled = False
        t11_cfg.takeoff_dem_m = to_eff

        init_lat = float(row["est_lat"])
        init_lon = float(row["est_lon"])
        init_pose = SimpleNamespace(used_pnp=False, est_lat=init_lat, est_lon=init_lon)

        # Build shared OPT-1 3D DEM perspective render bundle ONCE per frame across all 36 B7 grid settings
        h_s, w_s = q_val.shape
        K_cal = np.array(K, dtype=np.float64).copy()
        K_cal[0, 0] *= float(t11_cfg.focal_scale)
        K_cal[1, 1] *= float(t11_cfg.focal_scale)
        R_init = body_to_ned(yaw_i, pitch_i + t11_cfg.boresight_pitch_deg, roll_i + t11_cfg.boresight_roll_deg) @ R_BODY_FROM_CAM
        z_g = float(dem.sample(init_lat, init_lon))
        z_cam_asl = (float(to_eff) if to_eff is not None else z_g) + alt_i
        agl_est = max(40.0, z_cam_asl - z_g)
        d_ax = R_init[:, 2]
        lam_ax = agl_est / max(float(d_ax[2]), 0.3)
        lat_fp, lon_fp = wgs84_local_to_latlon(float(lam_ax * d_ax[1]), float(lam_ax * d_ax[0]), init_lat, init_lon)
        z_fp = float(dem.sample(lat_fp, lon_fp))
        e_c, n_c = wgs84_latlon_to_local(init_lat, init_lon, lat_fp, lon_fp)
        C_fp = np.array([n_c, e_c, -(z_cam_asl - z_fp)], dtype=np.float64)
        up = 1.5
        fov_m = 3.0 * agl_est * math.hypot(w_s * 0.5, h_s * 0.5) / float(K_cal[0, 0])
        g_nat = max(0.30, agl_est / max(float(K_cal[0, 0]), 200.0) / max(1.0, up * 0.85), fov_m / 1800.0)
        cpx = int(min(1800, max(512, round(fov_m / g_nat))))
        sat_c, sat_v = loc.maps.render(float(lat_fp), float(lon_fp), float(g_nat), cpx, cpx)

        bundle = None
        if sat_c is not None and float(sat_v.mean()) >= 0.2:
            I_r, M_r, P_ned = render_dem_perspective(
                sat_c, sat_v, g_nat, lat_fp, lon_fp, K_cal, w_s, h_s, R_init, C_fp, dem, z_fp,
                up=up, n_iters=5, max_render_px=960,
            )
            W_r, H_r = I_r.shape[1], I_r.shape[0]
            bundle = {
                "I_r": I_r, "M_r": M_r, "P_ned": P_ned,
                "lat_fp": lat_fp, "lon_fp": lon_fp, "z_fp": z_fp,
                "K_cal": K_cal, "C_fp": C_fp, "R_init": R_init,
                "sx": float(W_r) / float(max(1, w_s)),
                "sy": float(H_r) / float(max(1, h_s)),
                "W_r": W_r, "H_r": H_r,
            }

        err_before = float(row["err_m"])
        pts_before = int(row["pts"])

        for gcfg in b7_grid:
            p_b7, b7_info = t12.run_b7_dem_patch_polish(
                loc.maps, dem, q_view_b7, q_val, K,
                yaw_i, pitch_i, roll_i, alt_i,
                lat_sc, lon_sc, init_pose, t11_cfg,
                render_bundle=bundle,
                up=up,
                grid_n=int(gcfg["grid_n"]),
                patch_frac=float(gcfg["patch_frac"]),
                min_patch_score=float(gcfg["min_score"]),
                min_inlier_frac=float(gcfg["min_inl_frac"]),
            )
            applied = bool(b7_info.get("b7_applied", False))
            if applied:
                err_after = _geodesic_m(float(p_b7.est_lat), float(p_b7.est_lon), lat_gt, lon_gt)
                _, _, pts_after, is_wrong = _score_err(err_after, float(row["alt_m"]), float(row["fx"]))
            else:
                err_after = err_before
                pts_after = pts_before
                is_wrong = bool(row["wrong"])
            out_rows.append({
                "cfg_tag": gcfg["tag"],
                "seed": row["seed"],
                "filename": row["filename"],
                "b7_applied": applied,
                "reason": str(b7_info.get("reason", "applied" if applied else "unknown")),
                "err_before_m": round(err_before, 3),
                "err_after_m": round(err_after, 3),
                "pts_before": pts_before,
                "pts_after": int(pts_after),
                "wrong": bool(is_wrong),
                "b7_s": float(b7_info.get("b7_s", 0.0)),
            })
        if (fi + 1) % 25 == 0 or (fi + 1) == len(accepted_rows):
            print(f"[tune:b7_scan w{wid} gpu{gpu_id}] {fi + 1}/{len(accepted_rows)} accepted frames ({time.perf_counter() - t0:.1f}s)", flush=True)
    return out_rows


def run_block_tune_b6_b7(out_dir: Path, gpus: Sequence[int], workers_per_gpu: int, force: bool = False) -> Dict[str, Any]:
    print("=== BLOCK 2: tune_b6_b7 (Pure 4-seed tune100 scans -> frozen_t12_manifest.json) ===", flush=True)
    _ensure_parent_paths()
    from sd import settings as sd_settings
    import t12_blocks as t12

    sub_dir = out_dir / "tune_b6_b7"
    sub_dir.mkdir(parents=True, exist_ok=True)

    # Read coarse_sweep selection strictly from tune100 if available
    cs_path = out_dir / "coarse_sweep_summary.json"
    if cs_path.is_file():
        cs = json.loads(cs_path.read_text(encoding="utf-8"))
        best_sweep_k = int(cs.get("selected_sweep_k", 9))
        b3_selected = bool(cs.get("b3_flatfield_selected", True))
    else:
        best_sweep_k = 9
        b3_selected = True

    cfg_c4 = t12.make_config("C4", b2_sweep_k=best_sweep_k, b3_flatfield=b3_selected, opt_rc_qfeat_cache=True)
    d1_tune = _load_d1_items(SEEDS_D1, split_filter="tune100")

    # Step 2a: Base C4 (coarse + verbatim T11 fine) on 4-seed tune100
    base_ckpt = sub_dir / "base_c4_tune100.jsonl"
    if base_ckpt.is_file() and not force:
        base_rows = _read_jsonl(base_ckpt)
        print(f"[tune_b6_b7] Resumed {base_ckpt.name} ({len(base_rows)} rows)", flush=True)
    else:
        base_rows = _dispatch_list(_worker_base_c4_tune, d1_tune, (cfg_c4,), gpus, workers_per_gpu)
        _write_jsonl_atomic(base_ckpt, base_rows)

    n_tune = len(base_rows)
    base_acc = [r for r in base_rows if r["answered"]]
    base_rej = [r for r in base_rows if not r["answered"]]
    base_pts = sum(int(r["pts"]) for r in base_rows)
    base_wrong = sum(1 for r in base_acc if r["wrong"])
    print(
        f"[tune_b6_b7] Base C4 on tune100: {len(base_acc)}/{n_tune} answered, "
        f"{len(base_rej)} rejected, pts={base_pts}, wrong={base_wrong}",
        flush=True,
    )

    # Step 2b: B6 parameter scan on tune100 T11-rejected frames
    b6_grid: List[Dict[str, Any]] = []
    for min_inl in B6_GRID_MIN_INL:
        for max_rpx in B6_GRID_MAX_REPROJ:
            for max_try in B6_GRID_MAX_TRY:
                for lsk in B6_GRID_LOCAL_SWEEP_K:
                    b6_grid.append({
                        "tag": f"inl{min_inl}_rpx{max_rpx:.2f}_try{max_try}_sk{lsk}",
                        "min_inl": min_inl,
                        "max_reproj": max_rpx,
                        "max_try": max_try,
                        "local_sweep_k": lsk,
                    })

    b6_ckpt = sub_dir / "b6_scan_rows.jsonl"
    if b6_ckpt.is_file() and not force:
        b6_rows = _read_jsonl(b6_ckpt)
        print(f"[tune_b6_b7] Resumed {b6_ckpt.name} ({len(b6_rows)} rows)", flush=True)
    else:
        b6_rows = _dispatch_list(_worker_b6_scan, base_rej, (cfg_c4, b6_grid), gpus, workers_per_gpu)
        _write_jsonl_atomic(b6_ckpt, b6_rows)

    b6_by_tag: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in b6_rows:
        b6_by_tag[r["cfg_tag"]].append(r)

    b6_scan_summary: List[Dict[str, Any]] = []
    for gcfg in b6_grid:
        sub = b6_by_tag.get(gcfg["tag"], [])
        resc = [r for r in sub if r["answered"]]
        resc_pts = sum(int(r["pts"]) for r in resc)
        resc_10 = sum(1 for r in resc if int(r["pts"]) == 10)
        resc_le50 = sum(1 for r in resc if r["err_m"] is not None and float(r["err_m"]) <= 50.0)
        resc_wrong = sum(1 for r in resc if r["wrong"])
        b6_times = [float(r["b6_s"]) for r in sub]
        b6_all_s = b6_times + [0.0] * len(base_acc)
        tot_pts = base_pts + resc_pts
        tot_wrong = base_wrong + resc_wrong
        b6_scan_summary.append({
            **gcfg,
            "rescued": len(resc),
            "rescued_10pt": resc_10,
            "rescued_le50": resc_le50,
            "rescued_wrong": resc_wrong,
            "delta_pts": int(resc_pts),
            "tune100_pts": int(tot_pts),
            "tune100_avail_pct": round(100.0 * (len(base_acc) + len(resc)) / max(1, n_tune), 2),
            "wrong_sum": int(tot_wrong),
            "b6_mean_s_rejected": round(float(np.mean(b6_times)), 4) if b6_times else 0.0,
            "b6_mean_s_all": round(float(np.mean(b6_all_s)), 4) if b6_all_s else 0.0,
            "b6_p95_s_all": round(float(np.percentile(b6_all_s, 95)), 4) if b6_all_s else 0.0,
            "b6_max_s": round(float(np.max(b6_times)), 4) if b6_times else 0.0,
        })

    # Strictly select best 0-wrong B6 config on tune100
    b6_safe = [s for s in b6_scan_summary if int(s["rescued_wrong"]) == 0 and int(s["wrong_sum"]) == 0]
    if b6_safe:
        b6_best = max(
            b6_safe,
            key=lambda s: (
                int(s["delta_pts"]),
                int(s["rescued_10pt"]),
                -float(s["b6_mean_s_all"]),
                int(s["min_inl"]),
                -float(s["max_reproj"]),
            ),
        )
        b6_enabled = int(b6_best["delta_pts"]) > 0
    else:
        b6_best = {
            "tag": "disabled", "min_inl": 170, "max_reproj": 1.52, "max_try": 4, "local_sweep_k": 1,
            "delta_pts": 0, "rescued": 0, "wrong_sum": base_wrong, "b6_mean_s_all": 0.0,
        }
        b6_enabled = False
    print(f"[tune_b6_b7] Selected B6 (enabled={b6_enabled}): {b6_best}", flush=True)

    # Assemble C5 accepted tune100 frames (base C4 accepted + selected B6 rescued) for B7 scan
    c5_accepted: List[Dict[str, Any]] = list(base_acc)
    if b6_enabled:
        best_b6_map = {(r["seed"], r["filename"]): r for r in b6_by_tag[b6_best["tag"]] if r["answered"]}
        for r in base_rej:
            hit = best_b6_map.get((r["seed"], r["filename"]))
            if hit is not None:
                merged_r = dict(r)
                merged_r.update(
                    answered=True,
                    stage="stage2e_orient_rc",
                    est_lat=hit["est_lat"],
                    est_lon=hit["est_lon"],
                    err_m=hit["err_m"],
                    err_sig=hit["err_sig"],
                    pts=hit["pts"],
                    wrong=hit["wrong"],
                )
                c5_accepted.append(merged_r)

    cfg_c5 = t12.make_config(
        "C5",
        b2_sweep_k=best_sweep_k,
        b3_flatfield=b3_selected,
        b4_flyable_dem=True,
        b6_stage2e=b6_enabled,
        b6_min_inl=int(b6_best["min_inl"]),
        b6_max_reproj=float(b6_best["max_reproj"]),
        b6_max_try=int(b6_best["max_try"]),
        b6_local_sweep_k=int(b6_best["local_sweep_k"]),
        opt_rc_qfeat_cache=True,
    )

    # Step 2c: B7 parameter scan on all C5-accepted tune100 frames
    b7_grid: List[Dict[str, Any]] = []
    for gn in B7_GRID_N:
        for pf in B7_GRID_PATCH_FRAC:
            for ms in B7_GRID_MIN_SCORE:
                for mif in B7_GRID_MIN_INL_FRAC:
                    b7_grid.append({
                        "tag": f"gn{gn}_pf{pf:.2f}_ms{ms:.2f}_if{mif:.2f}",
                        "grid_n": gn,
                        "patch_frac": pf,
                        "min_score": ms,
                        "min_inl_frac": mif,
                    })

    b7_ckpt = sub_dir / "b7_scan_rows.jsonl"
    if b7_ckpt.is_file() and not force:
        b7_rows = _read_jsonl(b7_ckpt)
        print(f"[tune_b6_b7] Resumed {b7_ckpt.name} ({len(b7_rows)} rows)", flush=True)
    else:
        b7_rows = _dispatch_list(_worker_b7_scan, c5_accepted, (cfg_c5, b7_grid), gpus, workers_per_gpu)
        _write_jsonl_atomic(b7_ckpt, b7_rows)

    b7_by_tag: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in b7_rows:
        b7_by_tag[r["cfg_tag"]].append(r)

    b7_scan_summary: List[Dict[str, Any]] = []
    for gcfg in b7_grid:
        sub = b7_by_tag.get(gcfg["tag"], [])
        n_sub = len(sub)
        applied = sum(1 for r in sub if r["b7_applied"])
        up_10 = sum(1 for r in sub if int(r["pts_before"]) < 10 and int(r["pts_after"]) == 10)
        dn_10 = sum(1 for r in sub if int(r["pts_before"]) == 10 and int(r["pts_after"]) < 10)
        reg_gt50 = sum(1 for r in sub if float(r["err_before_m"]) <= 50.0 and float(r["err_after_m"]) > 50.0)
        wrong_after = sum(1 for r in sub if r["wrong"])
        d_pts = sum(int(r["pts_after"]) - int(r["pts_before"]) for r in sub)
        e_bef = [float(r["err_before_m"]) for r in sub]
        e_aft = [float(r["err_after_m"]) for r in sub]
        b7_ms = [1000.0 * float(r["b7_s"]) for r in sub]
        b7_scan_summary.append({
            **gcfg,
            "n_accepted": n_sub,
            "b7_applied": applied,
            "rollback_pct": round(100.0 * (n_sub - applied) / max(1, n_sub), 1),
            "upgrades_10pt": up_10,
            "downgrades_10pt": dn_10,
            "net_10pt_upgrades": up_10 - dn_10,
            "regressions_to_gt50m": reg_gt50,
            "wrong_sum": wrong_after,
            "delta_pts": int(d_pts),
            "med_err_before_m": round(float(np.median(e_bef)), 3) if e_bef else None,
            "med_err_after_m": round(float(np.median(e_aft)), 3) if e_aft else None,
            "mean_b7_ms": round(float(np.mean(b7_ms)), 2) if b7_ms else 0.0,
            "p95_b7_ms": round(float(np.percentile(b7_ms, 95)), 2) if b7_ms else 0.0,
            "max_b7_ms": round(float(np.max(b7_ms)), 2) if b7_ms else 0.0,
        })

    b7_safe = [s for s in b7_scan_summary if int(s["wrong_sum"]) == 0 and int(s["regressions_to_gt50m"]) == 0]
    if b7_safe:
        b7_best = max(
            b7_safe,
            key=lambda s: (
                int(s["delta_pts"]),
                int(s["net_10pt_upgrades"]),
                -(float(s["med_err_after_m"]) if s["med_err_after_m"] is not None else 999.0),
                -float(s["mean_b7_ms"]),
            ),
        )
        b7_enabled = int(b7_best["delta_pts"]) >= 0 and (
            int(b7_best["delta_pts"]) > 0
            or (
                b7_best["med_err_after_m"] is not None
                and b7_best["med_err_before_m"] is not None
                and float(b7_best["med_err_after_m"]) < float(b7_best["med_err_before_m"])
            )
        )
    else:
        b7_best = {
            "tag": "disabled", "grid_n": 5, "patch_frac": 0.22, "min_score": 0.20, "min_inl_frac": 0.55,
            "delta_pts": 0, "upgrades_10pt": 0, "regressions_to_gt50m": 0, "wrong_sum": 0, "mean_b7_ms": 0.0,
        }
        b7_enabled = False
    print(f"[tune_b6_b7] Selected B7 (enabled={b7_enabled}): {b7_best}", flush=True)

    # Step 2d: Build frozen cumulative ladder C0..C7 and freeze manifest with SHA-256!
    ladder_configs: Dict[str, Dict[str, Any]] = {
        "C0": t12.make_config("C0"),
        "C1": t12.make_config("C1"),
        "C2_best": t12.make_config("C1", b2_sweep_k=best_sweep_k),
        "C3": t12.make_config("C1", b2_sweep_k=best_sweep_k, b3_flatfield=b3_selected),
        "C4": t12.make_config("C1", b2_sweep_k=best_sweep_k, b3_flatfield=b3_selected, b4_flyable_dem=True),
        "C5": dict(cfg_c5, id="C5"),
        "C6": dict(
            cfg_c5,
            id="C6",
            b7_patch_polish=b7_enabled,
            b7_grid_n=int(b7_best["grid_n"]),
            b7_patch_frac=float(b7_best["patch_frac"]),
            b7_min_score=float(b7_best["min_score"]),
            b7_min_inl_frac=float(b7_best["min_inl_frac"]),
            opt_share_b7_render=True,
        ),
        "C7": dict(
            cfg_c5,
            id="C7",
            b7_patch_polish=b7_enabled,
            b7_grid_n=int(b7_best["grid_n"]),
            b7_patch_frac=float(b7_best["patch_frac"]),
            b7_min_score=float(b7_best["min_score"]),
            b7_min_inl_frac=float(b7_best["min_inl_frac"]),
            b11_polish_view_carryover=True,
            opt_rc_qfeat_cache=True,
            opt_share_b7_render=True,
        ),
    }
    ladder_configs["C2_best"]["id"] = "C2_best"
    ladder_configs["C3"]["id"] = "C3"
    ladder_configs["C4"]["id"] = "C4"

    base_tier = dict(sd_settings.T_TIERS["t11"])
    selected_config = dict(ladder_configs["C7"])
    sha = _manifest_hash({
        "base_tier": base_tier,
        "selected_config": selected_config,
        "ladder_configs": ladder_configs,
    })

    manifest = {
        "version": "T12_frozen_v1",
        "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "selection_split": "d1_4seed_tune100",
        "base_tier_name": "t11",
        "base_tier": base_tier,
        "selected_config": selected_config,
        "ladder_configs": ladder_configs,
        "tune100_selection": {
            "selected_sweep_k": best_sweep_k,
            "b3_flatfield_selected": b3_selected,
            "b6_enabled": b6_enabled,
            "b6_best": b6_best,
            "b7_enabled": b7_enabled,
            "b7_best": b7_best,
        },
        "sha256": sha,
    }
    _write_json_atomic(out_dir / "frozen_t12_manifest.json", manifest)
    print(f"[tune_b6_b7] Froze manifest {out_dir / 'frozen_t12_manifest.json'} SHA-256={sha[:16]}...", flush=True)

    summary = {
        "base_c4_tune100": _summarize_4seed(base_rows, "C4:tune100"),
        "b6_scan": b6_scan_summary,
        "b6_best": b6_best,
        "b7_scan": b7_scan_summary,
        "b7_best": b7_best,
        "manifest_sha256": sha,
    }
    _write_json_atomic(out_dir / "tune_b6_b7_summary.json", summary)

    # Export report-compatible tune100_scans.json
    b6_rep_grid = []
    for s in b6_scan_summary:
        prof = f"inl>={s['min_inl']}, rpx<={s['max_reproj']:.2f}*s, sk={s['local_sweep_k']}"
        b6_rep_grid.append({
            "profile": prof,
            "max_try": s["max_try"],
            "delta_pts": s["delta_pts"],
            "rescues": s["rescued"],
            "wrong_sum": s["wrong_sum"],
            "mean_b6_ms": round(1000.0 * s["b6_mean_s_all"], 2),
            "selected": (s["tag"] == b6_best.get("tag") and b6_enabled),
        })
    b7_rep_grid = []
    for s in b7_scan_summary:
        b7_rep_grid.append({
            "grid_n": s["grid_n"],
            "patch_frac": s["patch_frac"],
            "min_patch_score": s["min_score"],
            "min_inl_frac": s["min_inl_frac"],
            "delta_pts": s["delta_pts"],
            "upgrades_10pt": s["upgrades_10pt"],
            "regressions_to_gt50m": s["regressions_to_gt50m"],
            "rollback_pct": s["rollback_pct"],
            "mean_b7_ms": s["mean_b7_ms"],
            "wrong_sum": s["wrong_sum"],
            "selected": (s["tag"] == b7_best.get("tag") and b7_enabled),
        })
    b6_top = sorted(b6_rep_grid, key=lambda x: (x["wrong_sum"] == 0, x["delta_pts"], -x["mean_b6_ms"]), reverse=True)[:5]
    b7_top = sorted(b7_rep_grid, key=lambda x: (x["wrong_sum"] == 0 and x["regressions_to_gt50m"] == 0, x["delta_pts"], -x["mean_b7_ms"]), reverse=True)[:5]
    _write_json_atomic(out_dir / "tune100_scans.json", {
        "b6_scan": {
            "profiles": sorted(set(x["profile"] for x in b6_rep_grid)),
            "max_try_values": B6_GRID_MAX_TRY,
            "grid": b6_rep_grid,
            "top_summary": b6_top,
        },
        "b7_scan": {
            "grid_n_values": B7_GRID_N,
            "min_score_values": B7_GRID_MIN_SCORE,
            "grid": b7_rep_grid,
            "top_summary": b7_top,
        },
    })
    return summary


# ---------------------------------------------------------------------------
# Block 3: opt_bench (OPT-1..5 Speedup, VRAM Delta & Parity on 40 Tune Frames)
# ---------------------------------------------------------------------------

def _worker_opt_bench(args):
    gpu_id, items = args
    sd_settings, torch = _setup_env(gpu_id)
    from sd import dsmac as sd_dsmac, query as sd_query, ttiers
    from sd.localise import Localiser
    from sd.pnp_pose import R_BODY_FROM_CAM, body_to_ned
    from sd.thermal_preproc import restore_thermal_frame
    import t12_blocks as t12

    loc = Localiser(STORE_CAEVL, MAP, device="cuda")
    t11_cfg = ttiers.tier_cfg(dict(sd_settings.T_TIERS["t11"]))
    t11_cfg.ops_budget_enabled = False

    def _sync():
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def _vram_reset():
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

    def _vram_mb() -> float:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            return float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0)
        return 0.0

    rec: Dict[str, Dict[str, List[float]]] = {
        k: {"before_ms": [], "after_ms": [], "before_vram": [], "after_vram": [], "diff": []}
        for k in ("OPT-1", "OPT-2", "OPT-3", "OPT-4", "OPT-5")
    }

    t_all = time.perf_counter()
    for fi, item in enumerate(items):
        is_warmup = (fi < 2)
        lat_sc, lon_sc = float(item["lat_sc"]), float(item["lon_sc"])
        lat_gt, lon_gt = float(item["lat_gt"]), float(item["lon_gt"])
        dem, _, _ = loc._t_dem_for(lat_sc, lon_sc)
        meta = dict(item["meta"])
        meta["lat_sc"] = str(lat_sc)
        meta["lon_sc"] = str(lon_sc)
        q_raw = sd_query.prepare(meta, item["img_path"])
        g = min(loc.levels, key=lambda L: abs(math.log(q_raw["preview_gsd"] / L)))

        # ---- OPT-2: Single-pass Huber flat-field (1 IRLS fit vs 3 redundant IRLS fits) ----
        q_unc = dict(q_raw)
        t0 = time.perf_counter()
        ff_unc = restore_thermal_frame(q_unc["und"], q_unc["und_valid"], mode="flatfield")
        _, _, _, m_ref = ttiers.prepare_modes(q_unc)
        t_opt2_bef = (time.perf_counter() - t0) * 1000.0

        q_cac = dict(q_raw)
        t0 = time.perf_counter()
        t12.ensure_shared_flatfield(q_cac, meta)
        _, _, _, m_fast = t12.prepare_modes_fast(q_cac)
        t_opt2_aft = (time.perf_counter() - t0) * 1000.0
        d_opt2 = max(
            float(np.max(np.abs(m_fast[k] - m_ref[k]))) for k in ("raw", "ff_clahe", "ff_dde")
        )
        d_opt2 = max(d_opt2, float(np.max(np.abs(m_fast["ff"] - ff_unc))))

        # ---- OPT-4: Single-buffer FFT sweep vs naive k=9 sd_dsmac.orient_scores loop ----
        q_ff = q_cac["q_ff"]
        gsd_c = max(float(g), float(sd_settings.DSMAC_MIN_GSD))
        T_np, Vt_np = sd_dsmac.template(q_ff, gsd_c)
        th, tw = T_np.shape
        ce, cn = q_ff["centre_offset_m"]
        tile_m = sd_settings.TILE_PX * float(g)
        R_disc = sd_settings.SEARCH_RADIUS_M + sd_settings.SEARCH_MARGIN_M + math.hypot(ce, cn) + tile_m * 0.5
        S_px = int(math.ceil(2.0 * R_disc / gsd_c)) + max(th, tw)
        img_d, val_d = loc.maps.render(lat_sc, lon_sc, gsd_c, S_px, S_px)
        Ts_np, M_np = t12.build_sweep_templates(T_np, Vt_np, t12.SWEEP_GRIDS[9], erode_border=True)
        dev = loc.dsmac.device
        to_t = lambda a: torch.from_numpy(np.ascontiguousarray(a, np.float32)).to(dev)  # noqa: E731
        I_t, Vi_t, M_t = to_t(img_d), to_t(val_d), to_t(M_np)
        Ts_t = [to_t(x) for x in Ts_np]

        _vram_reset()
        _sync()
        t0 = time.perf_counter()
        S_stack = None
        for tk in Ts_t:
            sk, _ = sd_dsmac.orient_scores(I_t, Vi_t, tk, M_t)
            S_stack = sk if S_stack is None else torch.maximum(S_stack, sk)
        _sync()
        t_opt4_bef = (time.perf_counter() - t0) * 1000.0
        v_opt4_bef = _vram_mb()

        _vram_reset()
        _sync()
        t0 = time.perf_counter()
        S_opt, _, _ = t12.orient_scores_sweep_opt(I_t, Vi_t, Ts_t, M_t, return_best_idx=True)
        _sync()
        t_opt4_aft = (time.perf_counter() - t0) * 1000.0
        v_opt4_aft = _vram_mb()
        d_opt4 = float((S_opt - S_stack).abs().max().item())
        del I_t, Vi_t, M_t, Ts_t, S_stack, S_opt

        # ---- OPT-3: Global peak reuse vs redundant 2nd full-disc DSMAC render+FFT ----
        _vram_reset()
        _sync()
        t0 = time.perf_counter()
        _, dinfo_1 = t12.run_dsmac_t12(loc.dsmac, q_ff, g, lat_sc, lon_sc, sd_settings.DSMAC_INTERLEAVE, erode_border=True, sweep_k=9)
        _sync()
        t_opt3_bef = (time.perf_counter() - t0) * 1000.0
        v_opt3_bef = _vram_mb()

        _vram_reset()
        t0 = time.perf_counter()
        reused_peaks = list(dinfo_1.get("global_peaks_uav", []))
        t_opt3_aft = (time.perf_counter() - t0) * 1000.0
        v_opt3_aft = _vram_mb()
        d_opt3 = 0.0 if reused_peaks == dinfo_1.get("global_peaks_uav", []) else 1.0

        # ---- OPT-5 & OPT-1: Cached Pass-2 Query DISK Features & Shared DEM Render for B7 ----
        yaw_i = float(sd_query.fnum(meta, "yaw"))
        pitch_i = float(sd_query.fnum(meta, "pitch"))
        roll_i = float(sd_query.fnum(meta, "roll"))
        alt_i = float(sd_query.fnum(meta, "alt"))
        K = q_raw["K"]
        q_val = q_raw["und_valid"]
        R_init = body_to_ned(yaw_i, pitch_i, roll_i) @ R_BODY_FROM_CAM
        z_asl = float(dem.sample(lat_gt, lon_gt)) + alt_i
        views_list = [m_fast["raw"], m_fast["ff_dde"]]

        # Uncached 2 consecutive Pass-2 calls at up=1.5 (simulating Verify + Polish)
        _vram_reset()
        _sync()
        t0 = time.perf_counter()
        _, p_ref1, _, _ = ttiers.run_pass2_dual_render_compare(
            loc.matcher2, loc.maps, dem, views_list, q_val, K,
            yaw_i, pitch_i, roll_i, alt_i, lat_gt, lon_gt, R_init, z_asl, t11_cfg,
            up_override=1.5, return_both_unstrat_and_strat=True, filter_threshold=0.10,
        )
        _, p_ref2, _, _ = ttiers.run_pass2_dual_render_compare(
            loc.matcher2, loc.maps, dem, views_list, q_val, K,
            yaw_i, pitch_i, roll_i, alt_i, lat_gt, lon_gt, R_init, z_asl, t11_cfg,
            up_override=1.5, return_both_unstrat_and_strat=False, filter_threshold=0.10,
        )
        _sync()
        t_opt5_bef = (time.perf_counter() - t0) * 1000.0
        v_opt5_bef = _vram_mb()

        # Cached 2 consecutive Pass-2 calls (OPT-5 + OPT-1 render bundle)
        fc_opt5: Dict[str, Any] = {}
        _vram_reset()
        _sync()
        t0 = time.perf_counter()
        _, p_cac1, _, _, _ = t12.run_pass2_cached(
            loc.matcher2, loc.maps, dem, ("raw", "ff_dde"), m_fast, q_val, K,
            yaw_i, pitch_i, roll_i, alt_i, lat_gt, lon_gt, R_init, z_asl, t11_cfg, fc_opt5,
            up_override=1.5, return_both_unstrat_and_strat=True, filter_threshold=0.10,
            return_render_bundle=True,
        )
        _, p_cac2, _, _, bnd_shared = t12.run_pass2_cached(
            loc.matcher2, loc.maps, dem, ("raw", "ff_dde"), m_fast, q_val, K,
            yaw_i, pitch_i, roll_i, alt_i, lat_gt, lon_gt, R_init, z_asl, t11_cfg, fc_opt5,
            up_override=1.5, return_both_unstrat_and_strat=False, filter_threshold=0.10,
            return_render_bundle=True,
        )
        _sync()
        t_opt5_aft = (time.perf_counter() - t0) * 1000.0
        v_opt5_aft = _vram_mb()

        d_opt5 = 0.0
        if p_ref2 is not None and p_cac2 is not None and p_ref2.used_pnp and p_cac2.used_pnp:
            d_opt5 = _geodesic_m(p_ref2.est_lat, p_ref2.est_lon, p_cac2.est_lat, p_cac2.est_lon)

        # ---- OPT-1: B7 without shared render_bundle vs with shared render_bundle ----
        init_pose = SimpleNamespace(
            used_pnp=True, est_lat=lat_gt, est_lon=lon_gt,
            z_cam_asl_m=z_asl, yaw_pnp_deg=yaw_i, pitch_pnp_deg=pitch_i, roll_pnp_deg=roll_i,
        )
        t0 = time.perf_counter()
        p_b7_bef, _ = t12.run_b7_dem_patch_polish(
            loc.maps, dem, m_fast["ff"], q_val, K, yaw_i, pitch_i, roll_i, alt_i,
            lat_sc, lon_sc, init_pose, t11_cfg, render_bundle=None, up=1.5,
        )
        t_opt1_bef = (time.perf_counter() - t0) * 1000.0

        t0 = time.perf_counter()
        p_b7_aft, _ = t12.run_b7_dem_patch_polish(
            loc.maps, dem, m_fast["ff"], q_val, K, yaw_i, pitch_i, roll_i, alt_i,
            lat_sc, lon_sc, init_pose, t11_cfg, render_bundle=bnd_shared, up=1.5,
        )
        t_opt1_aft = (time.perf_counter() - t0) * 1000.0
        d_opt1 = _geodesic_m(p_b7_bef.est_lat, p_b7_bef.est_lon, p_b7_aft.est_lat, p_b7_aft.est_lon)

        if not is_warmup:
            for k, tb, ta, vb, va, df in (
                ("OPT-1", t_opt1_bef, t_opt1_aft, 0.0, 0.0, d_opt1),
                ("OPT-2", t_opt2_bef, t_opt2_aft, 0.0, 0.0, d_opt2),
                ("OPT-3", t_opt3_bef, t_opt3_aft, v_opt3_bef, v_opt3_aft, d_opt3),
                ("OPT-4", t_opt4_bef, t_opt4_aft, v_opt4_bef, v_opt4_aft, d_opt4),
                ("OPT-5", t_opt5_bef, t_opt5_aft, v_opt5_bef, v_opt5_aft, d_opt5),
            ):
                rec[k]["before_ms"].append(tb)
                rec[k]["after_ms"].append(ta)
                rec[k]["before_vram"].append(vb)
                rec[k]["after_vram"].append(va)
                rec[k]["diff"].append(df)

        if (fi + 1) % 10 == 0 or (fi + 1) == len(items):
            print(f"[opt_bench gpu{gpu_id}] {fi + 1}/{len(items)} ({time.perf_counter() - t_all:.1f}s)", flush=True)
    return rec


def run_block_opt_bench(out_dir: Path, gpus: Sequence[int], force: bool = False) -> Dict[str, Any]:
    print("=== BLOCK 3: opt_bench (OPT-1..5 Before/After Latency, VRAM & Parity on 40 tune frames) ===", flush=True)
    sum_path = out_dir / "opt_bench_summary.json"
    if sum_path.is_file() and not force:
        print(f"[opt_bench] Reusing existing {sum_path}", flush=True)
        return json.loads(sum_path.read_text(encoding="utf-8"))

    # Select 40 deterministic stratified frames (+2 warmup) from seed 42 tune100
    s42_tune = _load_d1_items([42], split_filter="tune100")
    by_b: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for it in sorted(s42_tune, key=lambda x: x["filename"]):
        by_b[it["band4"]].append(it)
    picked: List[Dict[str, Any]] = []
    for b in BANDS_4:
        picked.extend(by_b[b][:11])
    picked = picked[:42]  # 2 warmup + 40 timed frames

    ctx = mp.get_context("spawn")
    with ctx.Pool(1) as pool:
        rec = pool.apply(_worker_opt_bench, ((int(gpus[0]), picked),))

    meta_opts = {
        "OPT-1": ("Shared DEM Render (B7)", "Reuse Pass-2 3D DEM perspective render inside B7 sub-patch polish", "B7 Polish", "B7", "m"),
        "OPT-2": ("Single-Pass Flat-Field", "Cache Huber 2D flat-field fit once per frame for DSMAC, Rerank, and Fine", "Preproc", "FF", "abs"),
        "OPT-3": ("Global Peak Reuse (B6)", "Export UAV-frame global DSMAC peaks directly to Stage 2e (zero 2nd 5 km FFT)", "B6 Stage 2e", "B6", "m"),
        "OPT-4": ("Single-Buffer FFT Sweep", "Reuse single workspace across all k=9 DSMAC templates", "B2 DSMAC", "DSMAC", "abs"),
        "OPT-5": ("Cached Query DISK Feats", "Cache sub-pixel thermal DISK features by (view_key, W_r, H_r) across Pass-2 calls", "Fine Pass-2", "Pass2", "m"),
    }

    opts_out: List[Dict[str, Any]] = []
    for oid in ("OPT-1", "OPT-2", "OPT-3", "OPT-4", "OPT-5"):
        r = rec[oid]
        bef_ms = float(np.mean(r["before_ms"])) if r["before_ms"] else 0.0
        aft_ms = float(np.mean(r["after_ms"])) if r["after_ms"] else 0.0
        bef_vr = float(np.max(r["before_vram"])) if r["before_vram"] else 0.0
        aft_vr = float(np.max(r["after_vram"])) if r["after_vram"] else 0.0
        max_df = float(np.max(r["diff"])) if r["diff"] else 0.0
        sname, desc, stage, st_short, unit = meta_opts[oid]
        parity_ok = (max_df < 1e-5) if unit == "abs" else (max_df < 1e-2)
        status = "BIT-IDENTICAL" if max_df < 1e-6 else ("PARITY PASS" if parity_ok else "DRIFT")
        opts_out.append({
            "id": oid,
            "short_name": sname,
            "name": desc,
            "stage": stage,
            "stage_short": st_short,
            "n_frames": len(r["before_ms"]),
            "before_ms": round(bef_ms, 3),
            "after_ms": round(aft_ms, 3),
            "saved_ms": round(bef_ms - aft_ms, 3),
            "speedup_x": round(bef_ms / max(aft_ms, 1e-4), 2),
            "before_vram_mb": round(bef_vr, 1),
            "after_vram_mb": round(aft_vr, 1),
            "vram_delta_mb": round(aft_vr - bef_vr, 1),
            "max_diff": round(max_df, 7),
            "max_diff_m": round(max_df, 6),
            "diff_unit": unit,
            "parity_status": status,
        })
        print(
            f"  [{oid}] {bef_ms:7.2f} ms -> {aft_ms:7.2f} ms (saved {bef_ms - aft_ms:6.2f} ms, "
            f"{bef_ms / max(aft_ms, 1e-4):5.2f}x) | VRAM {bef_vr:.0f}->{aft_vr:.0f} MB | "
            f"max_diff={max_df:.2e} ({status})",
            flush=True,
        )

    summary = {
        "n_frames": len(picked) - 2,
        "optimizations": opts_out,
        "totals": {
            "sum_before_ms": round(sum(o["before_ms"] for o in opts_out), 2),
            "sum_after_ms": round(sum(o["after_ms"] for o in opts_out), 2),
            "sum_saved_ms": round(sum(o["saved_ms"] for o in opts_out), 2),
            "peak_vram_before_mb": round(max(o["before_vram_mb"] for o in opts_out), 1),
            "peak_vram_after_mb": round(max(o["after_vram_mb"] for o in opts_out), 1),
        },
    }
    _write_json_atomic(sum_path, summary)
    _write_json_atomic(out_dir / "local_opts.json", summary)
    return summary


# ---------------------------------------------------------------------------
# Block 4 Workers: heldout_test (Single-Shot Full Ladder C0..C7)
# ---------------------------------------------------------------------------

def _worker_e2e_arm(args):
    wid, gpu_id, items, arm_id, cfg_t12, yaw_bias_deg, map_dir, store_dir, tier_name = args
    sd_settings, _ = _setup_env(gpu_id, map_dir=map_dir, store_dir=store_dir)
    from sd import geo as sd_geo, query as sd_query, ttiers
    from sd.localise import Localiser
    import t12_blocks as t12

    loc = Localiser(store_dir, map_dir, device="cuda")
    rows: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    for fi, item in enumerate(items):
        lat_sc, lon_sc = float(item["lat_sc"]), float(item["lon_sc"])
        lat_gt, lon_gt = float(item["lat_gt"]), float(item["lon_gt"])
        dem, _, _ = loc._t_dem_for(lat_sc, lon_sc)
        env = {"matcher": loc.matcher2, "maps": loc.maps, "dem": dem, "evaluate": loc.evaluate_matches}

        meta_eff, q_eff, to_eff, b4_info = _prepare_frame_for_cfg(
            sd_query, t12, item, dem, cfg_t12, yaw_bias_deg=yaw_bias_deg
        )
        g, cands, cinfo = t12.run_coarse_t12(loc, q_eff, meta_eff, cfg_t12, pool=128, top_k=28)
        tile_m = float(sd_settings.TILE_PX * g)
        ce, cn = q_eff["centre_offset_m"]
        fp_gt_lat, fp_gt_lon = sd_geo.local_to_latlon(ce, cn, lat_gt, lon_gt)
        hrank = _hit_rank(cands, float(fp_gt_lat), float(fp_gt_lon), 0.5 * tile_m * math.sqrt(2.0))

        base_tcfg = ttiers.tier_cfg(dict(sd_settings.T_TIERS[tier_name]))
        base_tcfg.ops_budget_enabled = False
        base_tcfg.takeoff_dem_m = to_eff

        cands_ll = [(float(c[0]), float(c[1])) for c in cands[:28]]
        out = t12.run_fine_t12(env, q_eff, meta_eff, g, lat_sc, lon_sc, cands_ll, base_tcfg, cfg_t12, coarse_info=cinfo)

        answered = bool(out.get("answered")) and math.isfinite(float(out.get("est_lat", float("nan"))))
        if answered:
            err_m = _geodesic_m(float(out["est_lat"]), float(out["est_lon"]), lat_gt, lon_gt)
            _, es, pts, is_wrong = _score_err(err_m, float(item["alt_m"]), float(item["fx"]))
        else:
            err_m, es, pts, is_wrong = None, None, 0, False

        b7_info = out.get("b7_info") or {}
        rows.append({
            "arm": arm_id,
            "dataset": item["dataset"],
            "seed": item["seed"],
            "split": item["split"],
            "filename": item["filename"],
            "alt_m": round(float(item["alt_m"]), 2),
            "band4": item["band4"],
            "hit_rank": hrank,
            "answered": answered,
            "stage": str(out.get("stage", "rejected")),
            "cand_idx": int(out.get("cand_idx", -1)),
            "est_lat": float(out["est_lat"]) if answered else None,
            "est_lon": float(out["est_lon"]) if answered else None,
            "err_m": round(err_m, 3) if err_m is not None else None,
            "err_sig": round(es, 3) if es is not None else None,
            "pts": int(pts),
            "wrong": bool(is_wrong),
            "b4_active": bool(b4_info.get("b4_active", False)),
            "b7_applied": bool(b7_info.get("b7_applied", False)),
            "b7_reason": str(b7_info.get("reason", "applied" if b7_info.get("b7_applied") else "none")),
            "caevl_s": cinfo.get("caevl_s", 0.0),
            "ff_s": cinfo.get("ff_s", 0.0),
            "dsmac_s": cinfo.get("dsmac_s", 0.0),
            "rerank_s": cinfo.get("rerank_s", 0.0),
            "coarse_s": cinfo.get("coarse_s", 0.0),
            "t11_fine_s": out.get("t11_fine_s", 0.0),
            "b6_s": out.get("b6_s", 0.0),
            "b7_s": out.get("b7_s", 0.0),
            "fine_s": out.get("fine_s", 0.0),
        })
        if (fi + 1) % 40 == 0 or (fi + 1) == len(items):
            tag = f"{item['dataset']}:y{int(yaw_bias_deg):+d}" if abs(yaw_bias_deg) > 1e-6 else item["dataset"]
            print(f"[e2e:{tag}:{arm_id} w{wid} gpu{gpu_id}] {fi + 1}/{len(items)} ({time.perf_counter() - t0:.1f}s)", flush=True)
    return rows


def _export_b7_cdf_and_upgrades(
    out_dir: Path,
    rows_c0: Sequence[Dict[str, Any]],
    rows_c5: Sequence[Dict[str, Any]],
    rows_c7: Sequence[Dict[str, Any]],
) -> None:
    errs_grid = np.linspace(0.0, 120.0, 61)
    cdf_obj: Dict[str, Any] = {"err_m": [round(float(x), 2) for x in errs_grid], "stats": {}}
    for key, rlist in (("C0", rows_c0), ("C5", rows_c5), ("C7", rows_c7)):
        ea = np.array([float(r["err_m"]) for r in rlist if r.get("answered") and r.get("err_m") is not None], dtype=np.float64)
        if ea.size > 0:
            cdf_obj[key] = [round(100.0 * float(np.mean(ea <= thr)), 2) for thr in errs_grid]
            cdf_obj["stats"][key] = {
                "med_m": round(float(np.median(ea)), 2),
                "p90_m": round(float(np.percentile(ea, 90)), 2),
                "pct_lt10m": round(100.0 * float(np.mean(ea < 10.0)), 2),
                "pct_lt25m": round(100.0 * float(np.mean(ea < 25.0)), 2),
                "pct_lt50m": round(100.0 * float(np.mean(ea < 50.0)), 2),
            }
        else:
            cdf_obj[key] = [0.0] * len(errs_grid)
            cdf_obj["stats"][key] = {}

    m_c5 = {(r["seed"], r["filename"]): r for r in rows_c5}
    mid_to_10 = low_to_hi = lt50_up = unchanged = downgraded = 0
    rb_counts: Counter = Counter()
    applied_n = 0
    for r7 in rows_c7:
        if r7.get("answered"):
            if r7.get("b7_applied"):
                applied_n += 1
            else:
                rb_counts[str(r7.get("b7_reason", "other"))] += 1
        r5 = m_c5.get((r7["seed"], r7["filename"]))
        if r5 is not None and r5.get("answered") and r7.get("answered"):
            p5, p7 = int(r5["pts"]), int(r7["pts"])
            e5, e7 = float(r5["err_m"]), float(r7["err_m"])
            if p5 < 10 and p7 == 10:
                mid_to_10 += 1
            elif p7 > p5:
                low_to_hi += 1
            elif p7 < p5:
                downgraded += 1
            else:
                unchanged += 1
            if e5 > 50.0 and e7 <= 50.0:
                lt50_up += 1

    rb_dict = {"applied": applied_n, "total_rolled_back": sum(rb_counts.values())}
    for k, v in rb_counts.items():
        rb_dict[k] = int(v)
    _write_json_atomic(out_dir / "b7_cdf_upgrades.json", {
        "cdf": cdf_obj,
        "transitions": {
            "mid_to_10pt": mid_to_10,
            "low_to_high": low_to_hi,
            "lt50m_upgrades": lt50_up,
            "unchanged": unchanged,
            "downgraded": downgraded,
        },
        "rollback_guards": rb_dict,
    })


def run_block_heldout_test(out_dir: Path, gpus: Sequence[int], workers_per_gpu: int, force: bool = False) -> Dict[str, Any]:
    print("=== BLOCK 4: heldout_test (Single-Shot Frozen Ladder C0..C7 on test400, syn800, +20 deg storm) ===", flush=True)
    manifest = _load_and_verify_manifest(out_dir)
    ladder_cfgs = manifest["ladder_configs"]
    print(f"[heldout_test] Verified frozen_t12_manifest.json SHA-256={manifest['sha256'][:16]}...", flush=True)

    sub_dir = out_dir / "heldout_test"
    sub_dir.mkdir(parents=True, exist_ok=True)

    d1_test400 = _load_d1_items(SEEDS_D1, split_filter="test400")
    syn800 = _load_syn800_items()
    d1_s42_test = _load_d1_items([42], split_filter="test400")

    results: Dict[str, Dict[str, Any]] = {"d1_test400": {}, "syn800": {}, "d1_compass20": {}}
    rows_d1_by_arm: Dict[str, List[Dict[str, Any]]] = {}

    # 1. Real Pokhran 4-seed test400 (1,600 frames)
    for arm_id in LADDER_IDS:
        ckpt = sub_dir / f"d1_test400_{arm_id}.jsonl"
        if ckpt.is_file() and not force:
            rows = _read_jsonl(ckpt)
            print(f"[heldout_test] Resumed {ckpt.name} ({len(rows)} rows)", flush=True)
        else:
            rows = _dispatch_list(
                _worker_e2e_arm, d1_test400, (arm_id, ladder_cfgs[arm_id], 0.0, MAP, STORE_CAEVL, "t11"),
                gpus, workers_per_gpu,
            )
            _write_jsonl_atomic(ckpt, rows)
        rows_d1_by_arm[arm_id] = rows
        s = _summarize_4seed(rows, f"d1_test400:{arm_id}")
        results["d1_test400"][arm_id] = s
        print(
            f"  [test400] {arm_id:7s}: pts={s['pts_mean']:6.1f}+/-{s['pts_std']:4.1f} "
            f"(avg {s['avg_pts']:.3f}) avail={s['avail_pct']:5.2f}% wrong={s['wrong_sum']} "
            f"med={s['med_err_m']}m | tot={s['timing']['total_s']['mean']:.3f}s (p95 {s['timing']['total_s']['p95']:.3f}s)",
            flush=True,
        )

    # 2. syn800 (800 frames, zero-regression & 0-wrong verification)
    for arm_id in LADDER_IDS:
        ckpt = sub_dir / f"syn800_{arm_id}.jsonl"
        if ckpt.is_file() and not force:
            rows = _read_jsonl(ckpt)
            print(f"[heldout_test] Resumed {ckpt.name} ({len(rows)} rows)", flush=True)
        else:
            rows = _dispatch_list(
                _worker_e2e_arm, syn800, (arm_id, ladder_cfgs[arm_id], 0.0, MAP, STORE_CAEVL, "t11"),
                gpus, workers_per_gpu,
            )
            _write_jsonl_atomic(ckpt, rows)
        s = _summarize_e2e_rows(rows, f"syn800:{arm_id}")
        results["syn800"][arm_id] = s
        print(
            f"  [syn800]  {arm_id:7s}: pts={s['pts']:6d} (avg {s['avg_pts']:.3f}) "
            f"avail={s['avail_pct']:5.2f}% wrong={s['wrong_sum']} med={s['med_err_m']}m | "
            f"tot={s['timing']['total_s']['mean']:.3f}s",
            flush=True,
        )

    # 3. Real Pokhran +20 deg compass-storm stress test (seed 42, test400)
    for arm_id in LADDER_IDS:
        ckpt = sub_dir / f"d1_compass20_{arm_id}.jsonl"
        if ckpt.is_file() and not force:
            rows = _read_jsonl(ckpt)
            print(f"[heldout_test] Resumed {ckpt.name} ({len(rows)} rows)", flush=True)
        else:
            rows = _dispatch_list(
                _worker_e2e_arm, d1_s42_test, (arm_id, ladder_cfgs[arm_id], 20.0, MAP, STORE_CAEVL, "t11"),
                gpus, workers_per_gpu,
            )
            _write_jsonl_atomic(ckpt, rows)
        s = _summarize_e2e_rows(rows, f"d1_compass20:{arm_id}")
        results["d1_compass20"][arm_id] = s
        print(
            f"  [yaw+20]  {arm_id:7s}: pts={s['pts']:6d} (avg {s['avg_pts']:.3f}) "
            f"avail={s['avail_pct']:5.2f}% wrong={s['wrong_sum']} med={s['med_err_m']}m | "
            f"tot={s['timing']['total_s']['mean']:.3f}s",
            flush=True,
        )

    summary = {
        "manifest_sha256": manifest["sha256"],
        "ladder_ids": LADDER_IDS,
        "results": results,
    }
    _write_json_atomic(out_dir / "heldout_test_summary.json", summary)

    # Export report-compatible ladder_c0_to_c7.json, b7_cdf_upgrades.json, stress_and_latency.json
    block_labels = {
        "C0": "Frozen T11",
        "C1": "+B1 Erosion",
        "C2_best": f"+B2 Sweep k={ladder_cfgs['C2_best']['b2_sweep_k']}",
        "C3": "+B3 FlatField",
        "C4": "+B4 DEM AGL",
        "C5": "+B6 Stage 2e",
        "C6": "+B7 3D Polish",
        "C7": "+B11 GEN/OPT",
    }
    rep_configs = []
    for aid in LADDER_IDS:
        s = results["d1_test400"][aid]
        cid = "C2" if aid == "C2_best" else aid
        rep_configs.append({
            "id": cid,
            "arm_id": aid,
            "block": block_labels[aid],
            "pts_mean": s["pts_mean"],
            "pts_std": s["pts_std"],
            "avg_pts": s["avg_pts"],
            "avail_pct": s["avail_pct"],
            "wrong_sum": s["wrong_sum"],
            "med_err_m": s["med_err_m"],
            "p90_err_m": s["p90_err_m"],
            "mean_s": s["timing"]["total_s"]["mean"],
            "med_s": s["timing"]["total_s"]["med"],
            "p95_s": s["timing"]["total_s"]["p95"],
            "max_s": s["timing"]["total_s"]["max"],
            "by_band4": s["by_band4"],
        })
    _write_json_atomic(out_dir / "ladder_c0_to_c7.json", {
        "is_mock": False,
        "manifest_sha256": manifest["sha256"],
        "meta": {"gpu_hardware": f"{len(gpus)}x Workstation GPU (4-Seed Stratified)"},
        "configs": rep_configs,
    })

    _export_b7_cdf_and_upgrades(out_dir, rows_d1_by_arm["C0"], rows_d1_by_arm["C5"], rows_d1_by_arm["C7"])

    _write_json_atomic(out_dir / "stress_and_latency.json", {
        "gpu_hardware": f"{len(gpus)}x Workstation GPU",
        "compass_storm": {
            "20": {
                ("C2" if aid == "C2_best" else aid): {
                    "avg_pts": results["d1_compass20"][aid]["avg_pts"],
                    "avail_pct": results["d1_compass20"][aid]["avail_pct"],
                    "wrong_sum": results["d1_compass20"][aid]["wrong_sum"],
                    "med_err_m": results["d1_compass20"][aid]["med_err_m"],
                }
                for aid in LADDER_IDS
            },
        },
        "syn800": {
            ("C2" if aid == "C2_best" else aid): {
                "avg_pts": results["syn800"][aid]["avg_pts"],
                "avail_pct": results["syn800"][aid]["avail_pct"],
                "wrong_sum": results["syn800"][aid]["wrong_sum"],
                "med_err_m": results["syn800"][aid]["med_err_m"],
            }
            for aid in LADDER_IDS
        },
        "gpu_latency": {
            ("C2" if aid == "C2_best" else aid): {
                "mean_s": results["d1_test400"][aid]["timing"]["total_s"]["mean"],
                "med_s": results["d1_test400"][aid]["timing"]["total_s"]["med"],
                "p95_s": results["d1_test400"][aid]["timing"]["total_s"]["p95"],
                "max_s": results["d1_test400"][aid]["timing"]["total_s"]["max"],
                "stage_means_s": {
                    "coarse_s": results["d1_test400"][aid]["timing"]["coarse_s"]["mean"],
                    "dsmac_s": results["d1_test400"][aid]["timing"]["dsmac_s"]["mean"],
                    "t11_fine_s": results["d1_test400"][aid]["timing"]["t11_fine_s"]["mean"],
                    "b6_s": results["d1_test400"][aid]["timing"]["b6_s"]["mean"],
                    "b7_s": results["d1_test400"][aid]["timing"]["b7_s"]["mean"],
                },
            }
            for aid in LADDER_IDS
        },
    })
    return summary


# ---------------------------------------------------------------------------
# Block 5 Workers: datum_audit (Empirical Visual PnP AGL vs alt_raw vs B4 AGL)
# ---------------------------------------------------------------------------

def _worker_datum_audit(args):
    wid, gpu_id, items = args
    sd_settings, _ = _setup_env(gpu_id)
    from sd import query as sd_query, ttiers
    from sd.localise import Localiser
    import t12_blocks as t12

    loc = Localiser(STORE_CAEVL, MAP, device="cuda")
    cfg_c0 = t12.make_config("C0")
    t11_cfg = ttiers.tier_cfg(dict(sd_settings.T_TIERS["t11"]))
    t11_cfg.ops_budget_enabled = False
    t11_cfg.takeoff_dem_m = None  # datum-free visual PnP reference

    rows: List[Dict[str, Any]] = []
    t0 = time.perf_counter()

    for fi, item in enumerate(items):
        lat_sc, lon_sc = float(item["lat_sc"]), float(item["lon_sc"])
        lat_gt, lon_gt = float(item["lat_gt"]), float(item["lon_gt"])
        dem, _, _ = loc._t_dem_for(lat_sc, lon_sc)
        env = {"matcher": loc.matcher2, "maps": loc.maps, "dem": dem, "evaluate": loc.evaluate_matches}

        meta = dict(item["meta"])
        meta["lat_sc"] = str(lat_sc)
        meta["lon_sc"] = str(lon_sc)
        alt_raw = float(sd_query.fnum(meta, "alt"))

        t_b4 = time.perf_counter()
        meta_b4, to_b4, b4_info = t12.apply_b4_flyable_dem_agl(meta, dem, lat_sc, lon_sc)
        b4_ms = (time.perf_counter() - t_b4) * 1000.0
        agl_b4 = float(meta_b4["alt"]) if b4_info.get("b4_active") else alt_raw

        # Compute true ground DEM at GT camera position (for ground-truth datum residual if takeoff_dem exists)
        raw_to = meta.get("alt_takeoff_pt_dem", "")
        try:
            takeoff_m = float(raw_to) if raw_to not in ("", None) else None
        except (TypeError, ValueError):
            takeoff_m = None
        z_gt_ground = float(dem.sample(lat_gt, lon_gt)) if not getattr(dem, "is_flat", False) else None
        asl_drift_m = (
            abs((agl_b4 + float(to_b4)) - (float(takeoff_m) + alt_raw))
            if (b4_info.get("b4_active") and takeoff_m is not None and to_b4 is not None)
            else 0.0
        )

        # Capture visual PnP cam_agl_m & z_cam_asl_m from verbatim T11 Pass-2
        q_raw = sd_query.prepare(meta, item["img_path"])
        g, cands, _ = t12.run_coarse_t12(loc, q_raw, meta, cfg_c0, pool=128, top_k=28)
        cands_ll = [(float(c[0]), float(c[1])) for c in cands[:28]]

        captured_pnp: List[Any] = []
        orig_p2 = ttiers.run_pass2_dual_render_compare

        def _spy_p2(*a, **kw):
            res = orig_p2(*a, **kw)
            pv, pp = res[0], res[1]
            if pp is not None and pp.used_pnp:
                captured_pnp.append(pp)
            elif pv is not None and pv.used_pnp:
                captured_pnp.append(pv)
            return res

        ttiers.run_pass2_dual_render_compare = _spy_p2
        try:
            out = ttiers.run_on_list(env, q_raw, meta, g, lat_sc, lon_sc, cands_ll, t11_cfg, {}, budget=None)
        finally:
            ttiers.run_pass2_dual_render_compare = orig_p2

        answered = bool(out.get("answered")) and math.isfinite(float(out.get("est_lat", float("nan"))))
        pnp_cam_agl_fp = None
        pnp_cam_agl_nadir = None
        pnp_z_asl = None
        err_xy_m = None
        if answered:
            est_lat, est_lon = float(out["est_lat"]), float(out["est_lon"])
            err_xy_m = _geodesic_m(est_lat, est_lon, lat_gt, lon_gt)
            # Pick the captured PnPResult closest to the final accepted coordinates
            best_p = None
            best_d = 1e9
            for p_cand in captured_pnp:
                d = _geodesic_m(p_cand.est_lat, p_cand.est_lon, est_lat, est_lon)
                if d < best_d:
                    best_d = d
                    best_p = p_cand
            if best_p is not None and best_d < 5.0 and math.isfinite(best_p.z_cam_asl_m):
                pnp_cam_agl_fp = float(best_p.cam_agl_m)
                pnp_z_asl = float(best_p.z_cam_asl_m)
                pnp_cam_agl_nadir = pnp_z_asl - float(dem.sample(best_p.est_lat, best_p.est_lon))

        # True barometric AGL above GT nadir ground (when takeoff_dem_m and DEM are valid)
        true_agl_from_datum = (
            (float(takeoff_m) + alt_raw - float(z_gt_ground))
            if (takeoff_m is not None and z_gt_ground is not None)
            else None
        )

        rows.append({
            "seed": item["seed"],
            "split": item["split"],
            "filename": item["filename"],
            "band4": item["band4"],
            "alt_raw_m": round(alt_raw, 2),
            "takeoff_dem_m": round(takeoff_m, 2) if takeoff_m is not None else None,
            "z_gt_ground_m": round(z_gt_ground, 2) if z_gt_ground is not None else None,
            "true_agl_from_datum_m": round(true_agl_from_datum, 2) if true_agl_from_datum is not None else None,
            "b4_active": bool(b4_info.get("b4_active", False)),
            "z_fly_med_m": round(float(to_b4), 2) if to_b4 is not None else None,
            "agl_b4_flyable_m": round(agl_b4, 2),
            "flyable_frac": b4_info.get("flyable_frac"),
            "asl_drift_m": round(asl_drift_m, 6),
            "b4_ms": round(b4_ms, 3),
            "answered": answered,
            "err_xy_m": round(err_xy_m, 3) if err_xy_m is not None else None,
            "pnp_cam_agl_fp_m": round(pnp_cam_agl_fp, 2) if pnp_cam_agl_fp is not None else None,
            "pnp_cam_agl_nadir_m": round(pnp_cam_agl_nadir, 2) if pnp_cam_agl_nadir is not None else None,
            "pnp_z_asl_m": round(pnp_z_asl, 2) if pnp_z_asl is not None else None,
        })
        if (fi + 1) % 30 == 0 or (fi + 1) == len(items):
            print(f"[datum_audit w{wid} gpu{gpu_id}] {fi + 1}/{len(items)} ({time.perf_counter() - t0:.1f}s)", flush=True)
    return rows


def _summarize_datum_rows(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    raw_vs_pnp = []
    b4_vs_pnp = []
    raw_vs_true = []
    b4_vs_true = []
    fly_fracs = []
    asl_drifts = []
    b4_ms = []
    for r in rows:
        if r.get("flyable_frac") is not None:
            fly_fracs.append(float(r["flyable_frac"]))
        asl_drifts.append(float(r.get("asl_drift_m", 0.0)))
        b4_ms.append(float(r.get("b4_ms", 0.0)))
        if r.get("true_agl_from_datum_m") is not None:
            t_agl = float(r["true_agl_from_datum_m"])
            raw_vs_true.append(abs(float(r["alt_raw_m"]) - t_agl))
            b4_vs_true.append(abs(float(r["agl_b4_flyable_m"]) - t_agl))
        if r.get("pnp_cam_agl_nadir_m") is not None and r.get("err_xy_m") is not None and float(r["err_xy_m"]) <= 50.0:
            p_agl = float(r["pnp_cam_agl_nadir_m"])
            raw_vs_pnp.append(abs(float(r["alt_raw_m"]) - p_agl))
            b4_vs_pnp.append(abs(float(r["agl_b4_flyable_m"]) - p_agl))

    def _med(a):
        return round(float(np.median(a)), 2) if a else None

    def _p90(a):
        return round(float(np.percentile(a, 90)), 2) if a else None

    return {
        "n": n,
        "n_pnp_valid": len(raw_vs_pnp),
        "active_pct": round(100.0 * sum(1 for r in rows if r["b4_active"]) / n, 2),
        "flyable_frac_mean": round(float(np.mean(fly_fracs)), 4) if fly_fracs else None,
        "max_asl_drift_m": round(float(max(asl_drifts)), 6) if asl_drifts else 0.0,
        "mean_ms": round(float(np.mean(b4_ms)), 3) if b4_ms else 0.0,
        "raw_abs_err_med_m": _med(raw_vs_true),
        "b4_abs_err_med_m": _med(b4_vs_true),
        "raw_abs_err_p90_m": _p90(raw_vs_true),
        "b4_abs_err_p90_m": _p90(b4_vs_true),
        "raw_pnp_agree_med_m": _med(raw_vs_pnp),
        "b4_pnp_agree_med_m": _med(b4_vs_pnp),
        "raw_pnp_agree_p90_m": _p90(raw_vs_pnp),
        "b4_pnp_agree_p90_m": _p90(b4_vs_pnp),
    }


def run_block_datum_audit(out_dir: Path, gpus: Sequence[int], workers_per_gpu: int, force: bool = False) -> Dict[str, Any]:
    print("=== BLOCK 5: datum_audit (Visual PnP cam_agl_m vs alt_raw vs agl_b4_flyable on Pokhran) ===", flush=True)
    sub_dir = out_dir / "datum_audit"
    sub_dir.mkdir(parents=True, exist_ok=True)
    ckpt = sub_dir / "d1_seed42_datum_audit.jsonl"

    if ckpt.is_file() and not force:
        rows = _read_jsonl(ckpt)
        print(f"[datum_audit] Resumed {ckpt.name} ({len(rows)} rows)", flush=True)
    else:
        items = _load_d1_items([42], split_filter=None)  # All 500 unique Pokhran frames (seed 42)
        rows = _dispatch_list(_worker_datum_audit, items, (), gpus, workers_per_gpu)
        _write_jsonl_atomic(ckpt, rows)

    overall = _summarize_datum_rows(rows)
    by_band4 = {b: _summarize_datum_rows([r for r in rows if r["band4"] == b]) for b in BANDS_4}
    by_split = {
        "tune100": _summarize_datum_rows([r for r in rows if r["split"] == "tune100"]),
        "test400": _summarize_datum_rows([r for r in rows if r["split"] == "test400"]),
    }
    summary = {"overall": overall, "by_band4": by_band4, "by_split": by_split}
    _write_json_atomic(out_dir / "datum_audit_summary.json", summary)
    _write_json_atomic(out_dir / "b4_datum_audit.json", summary)

    # Combine with b3_regression_audit.json into b3_b4_audits.json when present
    b3_path = out_dir / "b3_regression_audit.json"
    b3_obj = json.loads(b3_path.read_text(encoding="utf-8")) if b3_path.is_file() else {}
    _write_json_atomic(out_dir / "b3_b4_audits.json", {"b3_regression": b3_obj, "b4_datum": summary})

    print(
        f"  [datum_audit] active={overall['active_pct']}% | "
        f"vs_pnp med: raw={overall['raw_pnp_agree_med_m']}m -> B4={overall['b4_pnp_agree_med_m']}m | "
        f"vs_datum med: raw={overall['raw_abs_err_med_m']}m -> B4={overall['b4_abs_err_med_m']}m | "
        f"max_asl_drift={overall['max_asl_drift_m']}m",
        flush=True,
    )
    return summary


# ---------------------------------------------------------------------------
# Block 6b: kernel_quad (T9 vs T9+ vs T12 vs T12+ on 400 Held-Out Test Frames)
# ---------------------------------------------------------------------------

def _lat_stats_5(vals: Sequence[float]) -> Dict[str, Optional[float]]:
    """Compute mean, median, p90, p95, max latency statistics (seconds)."""
    arr = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    if not arr:
        return {"mean": None, "median": None, "p90": None, "p95": None, "max": None}
    return {
        "mean": round(float(np.mean(arr)), 5),
        "median": round(float(np.median(arr)), 5),
        "p90": round(float(np.percentile(arr, 90)), 5),
        "p95": round(float(np.percentile(arr, 95)), 5),
        "max": round(float(np.max(arr)), 5),
    }


def _worker_kernel_quad_arm(args):
    wid, gpu_id, items, arm_name, cfg_t12, code_dir = args
    sd_settings, torch = _setup_env(gpu_id, map_dir=MAP, store_dir=STORE_CAEVL, code_dir=code_dir)
    from sd import geo as sd_geo, query as sd_query, ttiers
    from sd.localise import Localiser
    import t12_blocks as t12

    k_init = t12.set_kernel_mode(bool(cfg_t12.get("use_kernels", False)))
    loc = Localiser(STORE_CAEVL, MAP, device="cuda")
    tier_name = str(cfg_t12.get("base_tier", "t11"))

    rows: List[Dict[str, Any]] = []
    t_start = time.perf_counter()

    for fi, item in enumerate(items):
        lat_sc, lon_sc = float(item["lat_sc"]), float(item["lon_sc"])
        lat_gt, lon_gt = float(item["lat_gt"]), float(item["lon_gt"])
        dem, _, _ = loc._t_dem_for(lat_sc, lon_sc)
        env = {"matcher": loc.matcher2, "maps": loc.maps, "dem": dem, "evaluate": loc.evaluate_matches}

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

        t_frame0 = time.perf_counter()

        # Stage 1: prepare (image read, undistort, north-up, optional B4 flyable-DEM AGL)
        t_prep0 = time.perf_counter()
        meta_eff, q_eff, to_eff, b4_info = _prepare_frame_for_cfg(sd_query, t12, item, dem, cfg_t12)
        t_prepare = time.perf_counter() - t_prep0

        # Stages 2-7: coarse (caevl_encode, caevl_search_nms, flatfield, dsmac_fft, dsmac_peaks, rerank)
        g, cands, cinfo = t12.run_coarse_t12(loc, q_eff, meta_eff, cfg_t12, pool=128, top_k=28)
        tile_m = float(sd_settings.TILE_PX * g)
        ce, cn = q_eff["centre_offset_m"]
        fp_gt_lat, fp_gt_lon = sd_geo.local_to_latlon(ce, cn, lat_gt, lon_gt)
        hrank = _hit_rank(cands, float(fp_gt_lat), float(fp_gt_lon), 0.5 * tile_m * math.sqrt(2.0))

        # Stages 8-10: fine (t_fine_base, b6_stage2e, b7_patch_polish)
        base_tcfg = ttiers.tier_cfg(dict(sd_settings.T_TIERS[tier_name]))
        base_tcfg.ops_budget_enabled = False
        base_tcfg.takeoff_dem_m = to_eff
        cands_ll = [(float(c[0]), float(c[1])) for c in cands[:28]]
        out = t12.run_fine_t12(env, q_eff, meta_eff, g, lat_sc, lon_sc, cands_ll, base_tcfg, cfg_t12, coarse_info=cinfo)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            peak_vram_mb = round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 1)
        else:
            peak_vram_mb = 0.0

        t_total = time.perf_counter() - t_frame0

        answered = bool(out.get("answered")) and math.isfinite(float(out.get("est_lat", float("nan"))))
        if answered:
            err_m = _geodesic_m(float(out["est_lat"]), float(out["est_lon"]), lat_gt, lon_gt)
            _, es, pts, is_wrong = _score_err(err_m, float(item["alt_m"]), float(item["fx"]))
        else:
            err_m, es, pts, is_wrong = None, None, 0, False

        dsmac_s = float(cinfo.get("dsmac_s", 0.0))
        dsmac_peaks_s = float(cinfo.get("dsmac_peaks_s", 0.0))
        dsmac_fft_s = max(0.0, dsmac_s - dsmac_peaks_s)
        kinfo = cinfo.get("kernels") or k_init

        rows.append({
            "arm": arm_name,
            "base_tier": tier_name,
            "use_kernels": bool(cfg_t12.get("use_kernels", False)),
            "seed": item["seed"],
            "split": item["split"],
            "filename": item["filename"],
            "alt_m": round(float(item["alt_m"]), 2),
            "band4": item["band4"],
            "hit_rank": hrank,
            "answered": answered,
            "stage": str(out.get("stage", "rejected")),
            "cand_idx": int(out.get("cand_idx", -1)),
            "est_lat": float(out["est_lat"]) if answered else None,
            "est_lon": float(out["est_lon"]) if answered else None,
            "err_m": round(err_m, 4) if err_m is not None else None,
            "err_sig": round(es, 4) if es is not None else None,
            "pts": int(pts),
            "severe_wrong": bool(is_wrong),
            "b4_active": bool(b4_info.get("b4_active", False)),
            "peak_vram_mb": peak_vram_mb,
            "kernels": kinfo,
            "stage_s": {
                "prepare": round(t_prepare, 5),
                "caevl_encode": round(float(cinfo.get("caevl_encode_s", 0.0)), 5),
                "caevl_search_nms": round(float(cinfo.get("caevl_search_nms_s", 0.0)), 5),
                "flatfield": round(float(cinfo.get("ff_s", 0.0)), 5),
                "dsmac_fft": round(dsmac_fft_s, 5),
                "dsmac_peaks": round(dsmac_peaks_s, 5),
                "rerank": round(float(cinfo.get("rerank_s", 0.0)), 5),
                "t_fine_base": round(float(out.get("t11_fine_s", 0.0)), 5),
                "b6_stage2e": round(float(out.get("b6_s", 0.0)), 5),
                "b7_patch_polish": round(float(out.get("b7_s", 0.0)), 5),
                "total": round(t_total, 5),
            },
        })
        if (fi + 1) % 25 == 0 or (fi + 1) == len(items):
            print(
                f"[kernel_quad:{arm_name} w{wid} gpu{gpu_id}] {fi + 1}/{len(items)} "
                f"({time.perf_counter() - t_start:.1f}s)",
                flush=True,
            )
    return rows


def _summarize_kernel_quad_slice(rows: Sequence[Dict[str, Any]], label: str) -> Dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"label": label, "n": 0}
    ans = [r for r in rows if r.get("answered")]
    errs = [float(r["err_m"]) for r in ans if r.get("err_m") is not None and math.isfinite(float(r["err_m"]))]
    pts_sum = sum(int(r.get("pts", 0)) for r in rows)
    ranks = [r.get("hit_rank") for r in rows]

    latency_11 = {
        st: _lat_stats_5([float((r.get("stage_s") or {}).get(st, 0.0)) for r in rows])
        for st in KERNEL_QUAD_STAGES_11
    }
    vrams = [float(r["peak_vram_mb"]) for r in rows if r.get("peak_vram_mb") is not None]
    k_first = next((r.get("kernels") for r in rows if isinstance(r.get("kernels"), dict)), {})
    ret_used_n = sum(1 for r in rows if bool((r.get("kernels") or {}).get("retrieval_used", False)))

    return {
        "label": label,
        "n": n,
        "answered": len(ans),
        "avail_pct": round(100.0 * len(ans) / n, 2),
        "points": int(pts_sum),
        "points_max": int(10 * n),
        "avg_pts": round(float(pts_sum) / n, 4),
        "n_10pt": sum(1 for r in ans if int(r.get("pts", 0)) == 10),
        "le50": sum(1 for e in errs if e <= 50.0),
        "le100": sum(1 for e in errs if e <= 100.0),
        "le250": sum(1 for e in errs if e <= 250.0),
        "gt250": sum(1 for e in errs if e > 250.0),
        "severe_wrong": sum(1 for r in ans if bool(r.get("severe_wrong", False))),
        "med_err_m": round(float(np.median(errs)), 3) if errs else None,
        "p90_err_m": round(float(np.percentile(errs, 90)), 3) if errs else None,
        "R@1": round(100.0 * sum(1 for rk in ranks if rk is not None and 0 < int(rk) <= 1) / n, 2),
        "R@16": round(100.0 * sum(1 for rk in ranks if rk is not None and 0 < int(rk) <= 16) / n, 2),
        "R@24": round(100.0 * sum(1 for rk in ranks if rk is not None and 0 < int(rk) <= 24) / n, 2),
        "R@28": round(100.0 * sum(1 for rk in ranks if rk is not None and 0 < int(rk) <= 28) / n, 2),
        "latency_11_stages_s": latency_11,
        "peak_vram_mb": {
            "mean": round(float(np.mean(vrams)), 1) if vrams else None,
            "p95": round(float(np.percentile(vrams, 95)), 1) if vrams else None,
            "max": round(float(np.max(vrams)), 1) if vrams else None,
        },
        "kernels_loaded": {
            "requested": bool(k_first.get("requested", False)),
            "loaded": bool(k_first.get("loaded", False)),
            "arch": k_first.get("arch"),
            "retrieval_active": bool(k_first.get("retrieval_active", False)),
            "dsmac_peaks_active": bool(k_first.get("dsmac_peaks_active", False)),
            "retrieval_used_frames": int(ret_used_n),
            "error": k_first.get("error"),
        },
        "stages": dict(Counter(str(r.get("stage", "rejected")) for r in rows)),
    }


def _summarize_kernel_quad_arm(rows: Sequence[Dict[str, Any]], arm_name: str) -> Dict[str, Any]:
    out = _summarize_kernel_quad_slice(rows, f"kernel_quad:{arm_name}")
    out["by_band4"] = {
        b: _summarize_kernel_quad_slice([r for r in rows if r.get("band4") == b], f"kernel_quad:{arm_name}:{b}")
        for b in BANDS_4
    }
    return out


def _paired_regression_audit(
    base_rows: Sequence[Dict[str, Any]],
    plus_rows: Sequence[Dict[str, Any]],
    base_name: str,
    plus_name: str,
) -> Dict[str, Any]:
    """Strict per-frame paired regression & speedup audit between `plus` and `base` arms."""
    m_base = {r["filename"]: r for r in base_rows}
    m_plus = {r["filename"]: r for r in plus_rows}
    common = sorted(set(m_base.keys()) & set(m_plus.keys()))

    ans_match = 0
    both_ans = 0
    only_base = 0
    only_plus = 0
    stage_match = 0
    coord_diffs: List[float] = []
    pts_base = 0
    pts_plus = 0
    wr_base = 0
    wr_plus = 0

    for fn in common:
        rb, rp = m_base[fn], m_plus[fn]
        pts_base += int(rb.get("pts", 0))
        pts_plus += int(rp.get("pts", 0))
        wr_base += 1 if (rb.get("answered") and rb.get("severe_wrong")) else 0
        wr_plus += 1 if (rp.get("answered") and rp.get("severe_wrong")) else 0
        ab, ap = bool(rb.get("answered")), bool(rp.get("answered"))
        if ab == ap:
            ans_match += 1
        if ab and ap:
            both_ans += 1
            if str(rb.get("stage")) == str(rp.get("stage")):
                stage_match += 1
            d_m = _geodesic_m(float(rb["est_lat"]), float(rb["est_lon"]), float(rp["est_lat"]), float(rp["est_lon"]))
            coord_diffs.append(d_m)
        elif ab and not ap:
            only_base += 1
        elif ap and not ab:
            only_plus += 1

    def _sp(stage_key: str, stat_fn) -> Optional[float]:
        vb = [float((m_base[fn].get("stage_s") or {}).get(stage_key, 0.0)) for fn in common]
        vp = [float((m_plus[fn].get("stage_s") or {}).get(stage_key, 0.0)) for fn in common]
        if not vb or not vp:
            return None
        sb, sp = float(stat_fn(vb)), float(stat_fn(vp))
        return round(sb / max(sp, 1e-6), 3) if sb > 0.0 else 1.0

    max_cd = round(float(max(coord_diffs)), 5) if coord_diffs else 0.0
    med_cd = round(float(np.median(coord_diffs)), 5) if coord_diffs else 0.0
    p95_cd = round(float(np.percentile(coord_diffs, 95)), 5) if coord_diffs else 0.0
    delta_pts = int(pts_plus - pts_base)
    delta_wrong = int(wr_plus - wr_base)

    # Zero point drop, zero extra severe wrong, and coordinate parity (<= 1.0 m max diff)
    reg_pass = bool(
        len(common) > 0
        and delta_pts >= 0
        and delta_wrong <= 0
        and ans_match == len(common)
        and max_cd <= 1.0
    )
    strict_exact = bool(len(common) > 0 and ans_match == len(common) and max_cd <= 0.05)

    return {
        "pair": f"{plus_name}_vs_{base_name}",
        "n_paired": len(common),
        "delta_pts": delta_pts,
        "delta_wrong": delta_wrong,
        "answer_match_count": int(ans_match),
        "answer_match_str": f"{ans_match}/{len(common)}",
        "both_answered_count": int(both_ans),
        "only_base_answered": int(only_base),
        "only_plus_answered": int(only_plus),
        "stage_match_count": int(stage_match),
        "max_coord_diff_m": max_cd,
        "median_coord_diff_m": med_cd,
        "p95_coord_diff_m": p95_cd,
        "speedup_total_mean_x": _sp("total", np.mean),
        "speedup_total_median_x": _sp("total", np.median),
        "speedup_total_p95_x": _sp("total", lambda a: np.percentile(a, 95)),
        "speedup_caevl_search_nms_x": _sp("caevl_search_nms", np.mean),
        "speedup_dsmac_peaks_x": _sp("dsmac_peaks", np.mean),
        "regression_pass": reg_pass,
        "strict_exact_parity": strict_exact,
    }


def run_block_kernel_quad(
    out_dir: Path,
    gpus: Sequence[int],
    workers_per_gpu: int,
    *,
    seed: int = 42,
    code_dir: Optional[str] = None,
    force: bool = False,
) -> Dict[str, Any]:
    """Evaluate T9, T9+, T12, T12+ on 400 Pokhran held-out test frames (NO Dahisar!)."""
    active_code = str(code_dir or os.environ.get("T12_CODE", CODE))
    print(
        f"=== BLOCK 7: kernel_quad (T9 vs T9+ vs T12 vs T12+ on test400 seed={seed}, code_dir={active_code}) ===",
        flush=True,
    )
    _ensure_parent_paths(active_code)
    import t12_blocks as t12

    sub_dir = out_dir / "kernel_quad"
    sub_dir.mkdir(parents=True, exist_ok=True)
    items = _load_d1_items([int(seed)], split_filter="test400")

    # Use frozen_t12_manifest.json hyperparameters when present, else C7 defaults
    mpath = out_dir / "frozen_t12_manifest.json"
    if mpath.is_file():
        manifest = _load_and_verify_manifest(out_dir)
        sel = dict(manifest["selected_config"])
        t12_src = "frozen_t12_manifest"
        manifest_sha = manifest["sha256"]
        cfg_t12 = dict(sel, id="T12", base_tier="t11", use_kernels=False, opt_rc_qfeat_cache=False, opt_share_b7_render=False)
        cfg_t12p = dict(sel, id="T12+", base_tier="t11", use_kernels=True, opt_rc_qfeat_cache=True, opt_share_b7_render=True)
    else:
        t12_src = "c7_defaults"
        manifest_sha = None
        cfg_t12 = t12.make_config("T12")
        cfg_t12p = t12.make_config("T12+")

    arm_cfgs = {
        "T9": t12.make_config("T9"),
        "T9+": t12.make_config("T9+"),
        "T12": cfg_t12,
        "T12+": cfg_t12p,
    }

    rows_by_arm: Dict[str, List[Dict[str, Any]]] = {}
    arms_summary: Dict[str, Any] = {}
    for arm_name in KERNEL_QUAD_ARMS:
        safe_arm = arm_name.replace("+", "plus")
        ckpt = sub_dir / f"kernel_quad_seed{seed}_{safe_arm}.jsonl"
        if ckpt.is_file() and not force:
            rows = _read_jsonl(ckpt)
            print(f"[kernel_quad] Resumed {ckpt.name} ({len(rows)} rows)", flush=True)
        else:
            rows = _dispatch_list(
                _worker_kernel_quad_arm,
                items,
                (arm_name, arm_cfgs[arm_name], active_code),
                gpus,
                workers_per_gpu,
            )
            _write_jsonl_atomic(ckpt, rows)
        rows_by_arm[arm_name] = rows
        s = _summarize_kernel_quad_arm(rows, arm_name)
        arms_summary[arm_name] = s
        lt = s["latency_11_stages_s"]
        kl = s["kernels_loaded"]
        print(
            f"  [{arm_name:4s}] pts={s['points']:4d}/{s['points_max']} (avg {s['avg_pts']:.3f}) "
            f"avail={s['avail_pct']:5.2f}% wrong={s['severe_wrong']} med={s['med_err_m']}m | "
            f"tot={lt['total']['mean']:.3f}s (p95 {lt['total']['p95']:.3f}s) "
            f"nms={lt['caevl_search_nms']['mean']:.4f}s pk={lt['dsmac_peaks']['mean']:.4f}s | "
            f"kernels_loaded={kl['loaded']} ({kl['arch']}) vram_max={s['peak_vram_mb']['max']}MB",
            flush=True,
        )

    audit_t9 = _paired_regression_audit(rows_by_arm["T9"], rows_by_arm["T9+"], "T9", "T9+")
    audit_t12 = _paired_regression_audit(rows_by_arm["T12"], rows_by_arm["T12+"], "T12", "T12+")

    for tag, aud in (("T9+ vs T9", audit_t9), ("T12+ vs T12", audit_t12)):
        print(
            f"  [AUDIT {tag:11s}] pass={aud['regression_pass']} | dPts={aud['delta_pts']:+d} "
            f"dWrong={aud['delta_wrong']:+d} ans_match={aud['answer_match_str']} "
            f"max_diff={aud['max_coord_diff_m']:.4f}m med_diff={aud['median_coord_diff_m']:.4f}m | "
            f"speedup tot={aud['speedup_total_mean_x']}x nms={aud['speedup_caevl_search_nms_x']}x "
            f"pk={aud['speedup_dsmac_peaks_x']}x",
            flush=True,
        )

    def _pair_delta(a_name: str, b_name: str) -> Dict[str, Any]:
        sa, sb = arms_summary[a_name], arms_summary[b_name]
        ta = sa["latency_11_stages_s"]["total"]["mean"] or 0.0
        tb = sb["latency_11_stages_s"]["total"]["mean"] or 0.0
        return {
            "delta_pts": int(sb["points"] - sa["points"]),
            "delta_avail_pct": round(float(sb["avail_pct"] - sa["avail_pct"]), 2),
            "delta_wrong": int(sb["severe_wrong"] - sa["severe_wrong"]),
            "delta_med_err_m": (
                round(float(sb["med_err_m"] - sa["med_err_m"]), 3)
                if (sa["med_err_m"] is not None and sb["med_err_m"] is not None)
                else None
            ),
            "speedup_total_mean_x": round(ta / max(tb, 1e-6), 3) if ta > 0.0 else None,
        }

    result = {
        "dataset": "d1_pokhran_test400",
        "seed": int(seed),
        "n_frames": len(items),
        "code_dir": active_code,
        "t12_config_source": t12_src,
        "manifest_sha256": manifest_sha,
        "arms_order": KERNEL_QUAD_ARMS,
        "stages_11": list(KERNEL_QUAD_STAGES_11),
        "configs": arm_cfgs,
        "arms": arms_summary,
        "regression_audit": {
            "T9+_vs_T9": audit_t9,
            "T12+_vs_T12": audit_t12,
        },
        "comparisons": {
            "T12_vs_T9": _pair_delta("T9", "T12"),
            "T12+_vs_T9": _pair_delta("T9", "T12+"),
            "T12+_vs_T9+": _pair_delta("T9+", "T12+"),
        },
    }
    _write_json_atomic(sub_dir / "kernel_quad_400.json", result)
    _write_json_atomic(out_dir / "kernel_quad_400.json", result)
    return result


# ---------------------------------------------------------------------------
# Block 6: final_blind_dahisar (OPT-IN ONLY + Requires Frozen T12 Manifest!)
# ---------------------------------------------------------------------------

def run_block_final_blind_dahisar(
    out_dir: Path,
    gpus: Sequence[int],
    workers_per_gpu: int,
    *,
    allow_blind: bool,
    dahisar_map: str,
    dahisar_store: str,
    dahisar_images: str,
    dahisar_meta: Path,
    force: bool = False,
) -> Dict[str, Any]:
    if not allow_blind:
        raise RuntimeError(
            "REFUSED: `final_blind_dahisar` is strictly opt-in! Pass `--allow-final-blind-dahisar` "
            "(or `--final-blind-dahisar`) ONLY after finalizing all tune100 ablations."
        )
    manifest = _load_and_verify_manifest(out_dir)
    for label, p in (
        ("dahisar_map", Path(dahisar_map)),
        ("dahisar_store", Path(dahisar_store)),
        ("dahisar_images", Path(dahisar_images)),
        ("dahisar_meta", dahisar_meta),
    ):
        if not p.exists():
            raise FileNotFoundError(
                f"REFUSED: Blind Dahisar asset `{label}` is not staged yet at {p}. "
                "Stage Dahisar data or pass --dahisar-map/--dahisar-store/--dahisar-images/--dahisar-meta."
            )

    print(
        f"=== BLOCK 6: FINAL BLIND DAHISAR (manifest SHA-256={manifest['sha256'][:16]}...) ===",
        flush=True,
    )
    sub_dir = out_dir / "final_blind_dahisar"
    sub_dir.mkdir(parents=True, exist_ok=True)
    items = _load_dahisar_items(dahisar_meta, dahisar_images)

    _ensure_parent_paths()
    import t12_blocks as t12

    arm_specs = [
        ("T9", t12.make_config("C0"), "t9"),
        ("T11", t12.make_config("C0"), "t11"),
        ("T12", dict(manifest["selected_config"]), "t11"),
    ]

    arms_out: Dict[str, Any] = {}
    for arm_name, cfg_arm, tier_name in arm_specs:
        ckpt = sub_dir / f"dahisar_{arm_name}.jsonl"
        if ckpt.is_file() and not force:
            rows = _read_jsonl(ckpt)
            print(f"[final_blind_dahisar] Resumed {ckpt.name} ({len(rows)} rows)", flush=True)
        else:
            rows = _dispatch_list(
                _worker_e2e_arm, items, (arm_name, cfg_arm, 0.0, dahisar_map, dahisar_store, tier_name),
                gpus, workers_per_gpu,
            )
            _write_jsonl_atomic(ckpt, rows)

        gt300 = [r for r in rows if float(r["alt_m"]) > 300.0]
        full_s = _summarize_e2e_rows(rows, f"dahisar_all:{arm_name}")
        gt300_s = _summarize_e2e_rows(gt300, f"dahisar_gt300m:{arm_name}")
        by_b = {}
        for b in BANDS_4:
            sub = [r for r in rows if r["band4"] == b]
            if sub:
                bs = _summarize_e2e_rows(sub, f"dahisar:{arm_name}:{b}")
                by_b[b] = {
                    "n_frames": bs["n"],
                    "avg_pts": bs["avg_pts"],
                    "avail_pct": bs["avail_pct"],
                    "wrong_sum": bs["wrong_sum"],
                    "med_err_m": bs["med_err_m"],
                    "mean_s": bs["timing"]["total_s"]["mean"],
                }
        arms_out[arm_name] = {"full_all": full_s, "gt300m": gt300_s, "by_band4": by_b}
        print(
            f"  [dahisar {arm_name:3s}] ALL({full_s['n']}): avg={full_s['avg_pts']:.3f} avail={full_s['avail_pct']:.2f}% "
            f"wrong={full_s['wrong_sum']} med={full_s['med_err_m']}m | "
            f">300m({gt300_s['n']}): avg={gt300_s['avg_pts']:.3f} avail={gt300_s['avail_pct']:.2f}% wrong={gt300_s['wrong_sum']}",
            flush=True,
        )

    t12_full = arms_out["T12"]["full_all"]
    result = {
        "manifest_sha256": manifest["sha256"],
        "n_total_frames": len(items),
        "arms": arms_out,
        # Top-level report-compatible keys pointing to finalized T12
        "summary": {
            "n_frames": t12_full["n"],
            "avg_pts": t12_full["avg_pts"],
            "avail_pct": t12_full["avail_pct"],
            "wrong_sum": t12_full["wrong_sum"],
            "med_err_m": t12_full["med_err_m"],
            "mean_s": t12_full["timing"]["total_s"]["mean"],
        },
        "by_band4": arms_out["T12"]["by_band4"],
    }
    _write_json_atomic(sub_dir / "final_blind_dahisar.json", result)
    _write_json_atomic(out_dir / "final_blind_dahisar.json", result)
    return result


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="4-GPU Sandboxed T12 Ablation Runner (strictly read-only against submission/)."
    )
    ap.add_argument(
        "--blocks",
        default="coarse_sweep,tune_b6_b7,opt_bench,heldout_test,datum_audit",
        help=(
            "Comma-separated ablation blocks to execute: "
            "coarse_sweep, tune_b6_b7, opt_bench, heldout_test, datum_audit, kernel_quad, final_blind_dahisar"
        ),
    )
    ap.add_argument("--code-dir", default=CODE, help="Code directory containing sd/ (e.g. /tmp/sd_eval_vineet/code_6146a18).")
    ap.add_argument("--kernel-quad-seed", type=int, default=42, help="Seed for 400-frame test400 kernel_quad benchmark (default: 42).")
    ap.add_argument("--gpus", default="0,1,2,3", help="Comma-separated GPU IDs (default: 0,1,2,3).")
    ap.add_argument("--workers-per-gpu", type=int, default=2, help="Parallel worker processes per GPU (default: 2).")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR, help="Checkpoint & summary output directory.")
    ap.add_argument("--force", action="store_true", help="Recompute checkpoints even if output files already exist.")
    ap.add_argument(
        "--allow-final-blind-dahisar",
        "--final-blind-dahisar",
        dest="allow_final_blind_dahisar",
        action="store_true",
        help="Explicit opt-in lock required to run `final_blind_dahisar` (also requires frozen_t12_manifest.json).",
    )
    ap.add_argument("--dahisar-map", default=DEFAULT_DAHISAR_MAP, help="Staged Dahisar map directory.")
    ap.add_argument("--dahisar-store", default=DEFAULT_DAHISAR_STORE, help="Staged Dahisar CAEVL preprocess store.")
    ap.add_argument("--dahisar-images", default=DEFAULT_DAHISAR_IMAGES, help="Staged Dahisar thermal images directory.")
    ap.add_argument("--dahisar-meta", type=Path, default=DEFAULT_DAHISAR_META, help="Staged Dahisar metadata.csv path.")
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> None:
    global CODE
    args = parse_args(argv)
    CODE = str(args.code_dir)
    os.environ["T12_CODE"] = CODE

    blocks = [b.strip() for b in args.blocks.split(",") if b.strip()]
    valid_blocks = {
        "coarse_sweep", "tune_b6_b7", "opt_bench", "heldout_test",
        "datum_audit", "kernel_quad", "final_blind_dahisar",
    }
    unknown = [b for b in blocks if b not in valid_blocks]
    if unknown:
        raise ValueError(f"Unknown --blocks value(s): {unknown}. Allowed: {sorted(valid_blocks)}")

    # Hard guard: refuse immediately if final_blind_dahisar was requested without opt-in flag
    if "final_blind_dahisar" in blocks and not args.allow_final_blind_dahisar:
        raise RuntimeError(
            "REFUSED: `final_blind_dahisar` cannot run without `--allow-final-blind-dahisar` "
            "(or `--final-blind-dahisar`) and a verified `frozen_t12_manifest.json`."
        )

    gpus = [int(g.strip()) for g in args.gpus.split(",") if g.strip()]
    if not gpus:
        gpus = list(GPUS_DEFAULT)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    if "coarse_sweep" in blocks:
        run_block_coarse_sweep(args.out_dir, gpus, args.workers_per_gpu, force=args.force)
    if "tune_b6_b7" in blocks:
        run_block_tune_b6_b7(args.out_dir, gpus, args.workers_per_gpu, force=args.force)
    if "opt_bench" in blocks:
        run_block_opt_bench(args.out_dir, gpus, force=args.force)
    if "heldout_test" in blocks:
        run_block_heldout_test(args.out_dir, gpus, args.workers_per_gpu, force=args.force)
    if "datum_audit" in blocks:
        run_block_datum_audit(args.out_dir, gpus, args.workers_per_gpu, force=args.force)
    if "kernel_quad" in blocks:
        run_block_kernel_quad(
            args.out_dir,
            gpus,
            args.workers_per_gpu,
            seed=int(args.kernel_quad_seed),
            code_dir=CODE,
            force=args.force,
        )
    if "final_blind_dahisar" in blocks:
        run_block_final_blind_dahisar(
            args.out_dir,
            gpus,
            args.workers_per_gpu,
            allow_blind=bool(args.allow_final_blind_dahisar),
            dahisar_map=args.dahisar_map,
            dahisar_store=args.dahisar_store,
            dahisar_images=args.dahisar_images,
            dahisar_meta=args.dahisar_meta,
            force=args.force,
        )

    print(f"\n=== T12 GPU ABLATION RUNNER FINISHED ({time.perf_counter() - t_all:.1f}s) ===", flush=True)


if __name__ == "__main__":
    main()
