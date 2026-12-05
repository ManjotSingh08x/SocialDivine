#!/usr/bin/env python3
"""Unified Dahisar Transfer Report & Cross-Platform Parity Audit Generator.

Reads GPU (`run_dahisar_transfer_gpu.py`) and Jetson Orin NX 15W (`run_ablations_jetson.py`,
mode `transfer_triad` / `kernel_quad`) summary JSONs and per-frame JSONL logs under
`--results-dir`, then emits a structured JSON summary (`--out-json`) and plain-English
Markdown report (`--out-md`) with six audit sections:

  (a) Checkpoint Sweep Table (tune100: p33 / p66 / p100 / best) for CAEVL & DISK+LightGlue
  (b) 4-Arm Weight Ablation Gain Table (ZeroShot -> FT_CoarseOnly -> FT_FineOnly -> FT_Full)
  (c) Pipeline Triad Table (T9+, T11+, T12+ on GPU & Jetson: overall, <300 m, >=300 m)
      with full stagewise accuracy funnel (CAEVL -> DSMAC Pool -> Rerank -> Fine S1..S2e/Rejected)
  (d) Jetson Orin NX 15W 12-Stage Latency, Derived <=30 s Compliance & Peak RAM Table
  (e) 4-Kernel Speedup & Regression Parity Table (T9 vs T9+, T11 vs T11+, T12 vs T12+)
  (f) Cross-Platform GPU vs Jetson Per-Frame Parity Audit (exact matches & diverging frame list)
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
import datetime
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Constants & Canonical Ordering
# ---------------------------------------------------------------------------

STAGE_KEYS_12: Tuple[str, ...] = (
    "prepare",
    "caevl_encode",
    "caevl_search_nms",
    "flatfield",
    "dsmac_render",
    "dsmac_grad_fft",
    "dsmac_peaks",
    "rerank",
    "t_fine_s1",
    "t_fine_s2",
    "b6_stage2e",
    "total",
)

FINE_BUCKETS: Tuple[str, ...] = ("S1", "S2a", "S2b", "S2c", "S2d", "S2e", "Rejected")
WEIGHT_ARMS_ORDER: Tuple[str, ...] = ("ZeroShot", "FT_CoarseOnly", "FT_FineOnly", "FT_Full")
TRIAD_ARMS_ORDER: Tuple[str, ...] = ("T9", "T9+", "T11", "T11+", "T12", "T12+")
KERNEL_PAIRS: Tuple[Tuple[str, str], ...] = (("T9", "T9+"), ("T11", "T11+"), ("T12", "T12+"))

_HOME_PATH_RE = re.compile(r"/home/[^/\s'\"`]+/")


# ---------------------------------------------------------------------------
# Basic Helpers (Geodesy, Scoring, Stats, Path Redaction)
# ---------------------------------------------------------------------------

def _redact(text: str) -> str:
    return _HOME_PATH_RE.sub("~/", str(text))


def _safe_json(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, int)):
        return obj
    if isinstance(obj, str):
        return _redact(obj)
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else round(obj, 6)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else round(v, 6)
    if isinstance(obj, np.ndarray):
        return [_safe_json(x) for x in obj.tolist()]
    if isinstance(obj, Path):
        return _redact(str(obj))
    if isinstance(obj, dict):
        return {str(k): _safe_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_safe_json(x) for x in obj]
    return _redact(str(obj))


def _geodesic_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = (
        math.sin((p2 - p1) / 2.0) ** 2
        + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2.0) ** 2
    )
    return 2.0 * 6371008.8 * math.asin(math.sqrt(min(1.0, max(0.0, a))))


def _as_float(val: Any) -> Optional[float]:
    if val is None or val == "":
        return None
    try:
        v = float(val)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _as_int(val: Any) -> Optional[int]:
    if val is None or val == "":
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _score_points(err_m: Optional[float], sigma_m: Optional[float]) -> int:
    if err_m is None or sigma_m is None or sigma_m <= 0.0:
        return 0
    for mult, pts in ((1.0, 10), (2.0, 6), (4.0, 3), (8.0, 0)):
        if err_m <= mult * sigma_m:
            return pts
    return -20


def _dist_stats(values: Sequence[Optional[float]]) -> Dict[str, Optional[float]]:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not clean:
        return {"mean": None, "median": None, "p90": None, "p95": None, "max": None, "n": 0}
    arr = np.asarray(clean, dtype=np.float64)
    return {
        "mean": round(float(np.mean(arr)), 4),
        "median": round(float(np.median(arr)), 4),
        "p90": round(float(np.percentile(arr, 90)), 4),
        "p95": round(float(np.percentile(arr, 95)), 4),
        "max": round(float(np.max(arr)), 4),
        "n": int(arr.size),
    }


def _stage_bucket(stage: str, answered: bool) -> str:
    if not answered:
        return "Rejected"
    s = (stage or "").strip().lower()
    if not s or s in ("rejected", "no_match", "none", "coarse_only"):
        return "Rejected"
    if s.startswith("stage1") or s == "s1":
        return "S1"
    if s.startswith("stage2a") or s == "s2a":
        return "S2a"
    if s.startswith("stage2b") or s == "s2b":
        return "S2b"
    if s.startswith("stage2c") or s == "s2c":
        return "S2c"
    if s.startswith("stage2d") or s == "s2d":
        return "S2d"
    if s.startswith("stage2e") or s == "s2e":
        return "S2e"
    return "S2_other"


def _canon_weight_arm(name: str) -> Optional[str]:
    s = re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")
    if not s:
        return None
    if "zeroshot" in s or "zero_shot" in s or s in ("baseline", "t11_baseline", "t12_baseline", "arm0"):
        return "ZeroShot"
    if "coarse" in s and ("only" in s or "ft_coarse" in s):
        return "FT_CoarseOnly"
    if "fine" in s and ("only" in s or "ft_fine" in s):
        return "FT_FineOnly"
    if "ft_full" in s or s in ("full", "finetuned_full", "all_ft"):
        return "FT_Full"
    return None


def _canon_triad_arm(name: str) -> Optional[str]:
    s = str(name).strip()
    if not s:
        return None
    low = s.lower().replace("plus", "+")
    # Match exact or delimited token (e.g. T9+, T11+, T12+, T9, T11, T12)
    m = re.search(r"(?:^|[_\-\s])(t(?:9|11|12)\+?)(?:$|[_\-\s])", low)
    if m:
        return m.group(1).upper()
    return None


def _infer_platform(path: Path, doc_or_rec: Optional[Dict[str, Any]] = None, explicit: Optional[str] = None) -> str:
    if explicit in ("gpu", "jetson"):
        return explicit
    if isinstance(doc_or_rec, dict):
        plat = str(doc_or_rec.get("platform") or "").lower()
        if "jetson" in plat or "orin" in plat:
            return "jetson"
        if "gpu" in plat or "kratos" in plat or "x86" in plat:
            return "gpu"
        hw = doc_or_rec.get("hardware")
        if isinstance(hw, dict):
            if hw.get("is_jetson") is True:
                return "jetson"
            lbl = str(hw.get("hardware_label") or "").lower()
            if "jetson" in lbl or "orin" in lbl:
                return "jetson"
        elif isinstance(hw, str) and ("jetson" in hw.lower() or "orin" in hw.lower()):
            return "jetson"
        if doc_or_rec.get("schema_version") == "t12_jetson_v1":
            return "jetson"
        if doc_or_rec.get("mode") in ("transfer_triad", "kernel_quad") and "hardware" in doc_or_rec:
            return "jetson"
        if "stage_11_s" in doc_or_rec and "memory_mb" in doc_or_rec:
            return "jetson"
    p_low = str(path).lower()
    if any(tok in p_low for tok in ("jetson", "orin")):
        return "jetson"
    if any(tok in p_low for tok in ("gpu", "kratos", "vitallab")):
        return "gpu"
    if "transfer_triad" in p_low:
        return "jetson"
    return "gpu"


def _infer_split(path: Path, rec: Optional[Dict[str, Any]] = None) -> str:
    if isinstance(rec, dict):
        for k in ("split", "split_name", "dataset"):
            v = str(rec.get(k) or "").lower()
            if "tune100" in v or "tune" in v:
                return "tune100"
            if "test400" in v or "test" in v or "heldout" in v:
                return "test400"
    p_low = str(path).lower()
    if "tune100" in p_low or "ckpt_sweep" in p_low or "checkpoint_sweep" in p_low or "sweep" in p_low:
        return "tune100"
    if "test400" in p_low or "heldout" in p_low:
        return "test400"
    return "test400"


# ---------------------------------------------------------------------------
# Per-Frame Record Normalization & Metric Aggregation
# ---------------------------------------------------------------------------

def _extract_12stage_s(rec: Dict[str, Any]) -> Dict[str, Optional[float]]:
    s12 = rec.get("stage_12_s") if isinstance(rec.get("stage_12_s"), dict) else {}
    s11 = rec.get("stage_11_s") if isinstance(rec.get("stage_11_s"), dict) else {}
    s10 = rec.get("stage_s") if isinstance(rec.get("stage_s"), dict) else {}
    db = rec.get("dsmac_breakdown_s") if isinstance(rec.get("dsmac_breakdown_s"), dict) else {}

    def _pick(*vals: Any) -> Optional[float]:
        for v in vals:
            fv = _as_float(v)
            if fv is not None:
                return fv
        return None

    prepare = _pick(s12.get("prepare"), s11.get("prepare"), s10.get("prepare"), rec.get("prepare_s"))
    caevl_enc = _pick(s12.get("caevl_encode"), s11.get("caevl_encode"), s10.get("caevl_encode"), rec.get("caevl_encode_s"))
    caevl_srch = _pick(s12.get("caevl_search_nms"), s11.get("caevl_search_nms"), s10.get("caevl_search_nms"), rec.get("caevl_search_nms_s"))
    flatfield = _pick(s12.get("flatfield"), s11.get("flatfield"), s10.get("flatfield"), rec.get("ff_s"))
    dsmac_render = _pick(s12.get("dsmac_render"), db.get("render"), s10.get("dsmac_render"), rec.get("dsmac_render_s"))
    dsmac_peaks = _pick(s12.get("dsmac_peaks"), db.get("peaks"), s11.get("dsmac_peaks"), s10.get("dsmac_peaks"), rec.get("dsmac_peaks_s"))
    dsmac_grad_fft = _pick(s12.get("dsmac_grad_fft"), db.get("grad_fft"), s10.get("dsmac_grad_fft"), rec.get("dsmac_grad_fft_s"))
    if dsmac_grad_fft is None:
        df = _pick(s11.get("dsmac_fft"), s10.get("dsmac_fft"))
        if df is not None:
            dsmac_grad_fft = max(0.0, df - (dsmac_render or 0.0)) if dsmac_render is not None else df
    rerank = _pick(s12.get("rerank"), s11.get("rerank"), s10.get("rerank"), rec.get("rerank_s"))
    t_s1 = _pick(s12.get("t_fine_s1"), s10.get("t11_s1"), s10.get("t_fine_s1"), rec.get("t_fine_s1_s"))
    t_s2 = _pick(s12.get("t_fine_s2"), s10.get("t11_s2"), s10.get("t_fine_s2"), rec.get("t_fine_s2_s"))
    if t_s1 is None and t_s2 is None:
        tfb = _pick(s11.get("t_fine_base"), s10.get("t_fine_base"), rec.get("t11_fine_s"))
        if tfb is not None:
            t_s1 = tfb
            t_s2 = 0.0
    b6 = _pick(s12.get("b6_stage2e"), s11.get("b6_stage2e"), s10.get("b6_stage2e"), rec.get("b6_s"))
    total = _pick(s12.get("total"), s11.get("total"), s10.get("total"), rec.get("total_s"))
    return {
        "prepare": prepare,
        "caevl_encode": caevl_enc,
        "caevl_search_nms": caevl_srch,
        "flatfield": flatfield,
        "dsmac_render": dsmac_render,
        "dsmac_grad_fft": dsmac_grad_fft,
        "dsmac_peaks": dsmac_peaks,
        "rerank": rerank,
        "t_fine_s1": t_s1,
        "t_fine_s2": t_s2,
        "b6_stage2e": b6,
        "total": total,
    }


def _norm_record(rec: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    fn = rec.get("filename") or rec.get("frame") or rec.get("image") or rec.get("name")
    if not fn:
        return None
    answered_raw = rec.get("answered")
    if answered_raw is None and "status" in rec:
        answered = str(rec["status"]).lower() == "match"
    else:
        answered = bool(answered_raw)

    alt_m = _as_float(rec.get("alt_m") if rec.get("alt_m") is not None else (rec.get("alt") if rec.get("alt") is not None else rec.get("agl")))
    est_lat = _as_float(rec.get("est_lat") if rec.get("est_lat") is not None else rec.get("lat"))
    est_lon = _as_float(rec.get("est_lon") if rec.get("est_lon") is not None else rec.get("lon"))
    gt_lat = _as_float(rec.get("gt_lat") if rec.get("gt_lat") is not None else rec.get("lat_gtruth"))
    gt_lon = _as_float(rec.get("gt_lon") if rec.get("gt_lon") is not None else rec.get("lon_gtruth"))
    err_m = _as_float(rec.get("err_m"))
    if err_m is None and answered and None not in (est_lat, est_lon, gt_lat, gt_lon):
        err_m = _geodesic_m(est_lat, est_lon, gt_lat, gt_lon)

    sigma_m = _as_float(rec.get("sigma_m"))
    if sigma_m is None and alt_m is not None:
        fx = _as_float(rec.get("cam_fx"))
        if fx is not None and fx > 0:
            sigma_m = math.hypot(8.0, 3.0 * max(alt_m, 100.0) / fx)

    pts = _as_int(rec.get("points") if rec.get("points") is not None else rec.get("pts"))
    if pts is None:
        pts = _score_points(err_m, sigma_m) if answered else 0

    wrong = bool(rec.get("severe_wrong") or rec.get("wrong") or (pts == -20))
    stage = str(rec.get("stage") or ("rejected" if not answered else "unknown"))

    caevl_rank = _as_int(
        rec.get("caevl_rank_hit")
        if rec.get("caevl_rank_hit") is not None
        else (
            rec.get("hit_rank_caevl")
            if rec.get("hit_rank_caevl") is not None
            else (rec.get("caevl_hit_rank") if rec.get("caevl_hit_rank") is not None else rec.get("ret_rank_hit"))
        )
    )
    dsmac_pool_rank = _as_int(
        rec.get("dsmac_pool_rank_hit")
        if rec.get("dsmac_pool_rank_hit") is not None
        else (
            rec.get("hit_rank_dsmac_pool")
            if rec.get("hit_rank_dsmac_pool") is not None
            else (rec.get("dsmac_pool_hit_rank") if rec.get("dsmac_pool_hit_rank") is not None else rec.get("pool_rank_hit"))
        )
    )
    dsmac_peak_rank = _as_int(
        rec.get("dsmac_rank_hit")
        if rec.get("dsmac_rank_hit") is not None
        else (rec.get("hit_rank_dsmac_peaks") if rec.get("hit_rank_dsmac_peaks") is not None else rec.get("dsmac_hit_rank"))
    )
    rerank_rank = _as_int(
        rec.get("coarse_rank_hit")
        if rec.get("coarse_rank_hit") is not None
        else (
            rec.get("hit_rank_rerank")
            if rec.get("hit_rank_rerank") is not None
            else (
                rec.get("rerank_rank_hit")
                if rec.get("rerank_rank_hit") is not None
                else (rec.get("rerank_hit_rank") if rec.get("rerank_hit_rank") is not None else rec.get("hit_rank"))
            )
        )
    )

    mem = rec.get("memory_mb") if isinstance(rec.get("memory_mb"), dict) else {}
    cuda_peak_alloc_mb = _as_float(mem.get("cuda_peak_alloc_mb") if mem.get("cuda_peak_alloc_mb") is not None else rec.get("peak_vram_mb"))
    cuda_peak_res_mb = _as_float(mem.get("cuda_peak_reserved_mb"))
    vmhwm_mb = _as_float(mem.get("vmhwm_mb"))
    rss_after_mb = _as_float(mem.get("rss_after_mb"))
    mem_total_mb = _as_float(mem.get("mem_total_mb"))
    mem_avail_after_mb = _as_float(mem.get("mem_avail_after_mb"))

    has_caevl_key = any(k in rec for k in ("caevl_rank_hit", "hit_rank_caevl", "caevl_hit_rank", "ret_rank_hit"))
    has_pool_key = any(k in rec for k in ("dsmac_pool_rank_hit", "hit_rank_dsmac_pool", "dsmac_pool_hit_rank", "pool_rank_hit"))
    has_dsmac_key = any(k in rec for k in ("dsmac_rank_hit", "hit_rank_dsmac_peaks", "dsmac_hit_rank"))
    has_rerank_key = any(k in rec for k in ("coarse_rank_hit", "hit_rank_rerank", "rerank_rank_hit", "rerank_hit_rank", "hit_rank"))

    return {
        "filename": str(fn),
        "arm_raw": str(rec.get("config_id") or rec.get("arm") or rec.get("arm_id") or ""),
        "alt_m": alt_m,
        "answered": answered,
        "stage": stage,
        "stage_bucket": _stage_bucket(stage, answered),
        "est_lat": est_lat,
        "est_lon": est_lon,
        "gt_lat": gt_lat,
        "gt_lon": gt_lon,
        "err_m": err_m,
        "points": int(pts),
        "wrong": wrong,
        "caevl_rank_hit": caevl_rank,
        "dsmac_pool_rank_hit": dsmac_pool_rank,
        "dsmac_rank_hit": dsmac_peak_rank,
        "rerank_rank_hit": rerank_rank,
        "has_caevl_key": has_caevl_key,
        "has_pool_key": has_pool_key,
        "has_dsmac_key": has_dsmac_key,
        "has_rerank_key": has_rerank_key,
        "stage_12_s": _extract_12stage_s(rec),
        "cuda_peak_alloc_mb": cuda_peak_alloc_mb,
        "cuda_peak_reserved_mb": cuda_peak_res_mb,
        "vmhwm_mb": vmhwm_mb,
        "rss_after_mb": rss_after_mb,
        "mem_total_mb": mem_total_mb,
        "mem_avail_after_mb": mem_avail_after_mb,
    }


def _recall_at(ranks: Sequence[Optional[int]], n: int, ks: Sequence[int]) -> Dict[str, Optional[float]]:
    if n <= 0:
        return {f"r@{k}": None for k in ks}
    # If all values are None, check whether rank logging was absent vs all misses
    return {
        f"r@{k}": round(100.0 * sum(1 for r in ranks if r is not None and r <= k) / float(n), 2)
        for k in ks
    }


def summarize_records(
    recs: Sequence[Dict[str, Any]],
    *,
    latency_cap_s: float = 30.0,
    summary_hint: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    n = len(recs)
    if n == 0:
        return {"n_frames": 0}

    ans_recs = [r for r in recs if r["answered"]]
    errs = [r["err_m"] for r in ans_recs if r["err_m"] is not None]
    pts_sum = sum(int(r["points"]) for r in recs)
    wrong_cnt = sum(1 for r in recs if r["wrong"])
    le50_cnt = sum(1 for e in errs if e <= 50.0)

    # Recall funnel (distinguish genuinely 0.0% recall from unlogged rank keys)
    has_caevl = any(r.get("has_caevl_key") or r["caevl_rank_hit"] is not None for r in recs)
    has_pool = any(r.get("has_pool_key") or r["dsmac_pool_rank_hit"] is not None for r in recs)
    has_dsmac_pk = any(r.get("has_dsmac_key") or r["dsmac_rank_hit"] is not None for r in recs)
    has_rerank = any(r.get("has_rerank_key") or r["rerank_rank_hit"] is not None for r in recs)

    caevl_rec = _recall_at([r["caevl_rank_hit"] for r in recs], n, (1, 16, 24, 28)) if has_caevl else {f"r@{k}": None for k in (1, 16, 24, 28)}
    if has_pool:
        pool_rec = _recall_at([r["dsmac_pool_rank_hit"] for r in recs], n, (1, 16, 24, 28))
        pool_source = "dsmac_pool"
    elif has_dsmac_pk:
        pool_rec = _recall_at([r["dsmac_rank_hit"] for r in recs], n, (1, 16, 24, 28))
        pool_source = "dsmac_peaks_fallback"
    else:
        pool_rec = {f"r@{k}": None for k in (1, 16, 24, 28)}
        pool_source = "absent"
    rerank_rec = _recall_at([r["rerank_rank_hit"] for r in recs], n, (1, 16, 24, 28)) if has_rerank else {f"r@{k}": None for k in (1, 16, 24, 28)}

    # Fine stage counts
    fine_counts = {b: 0 for b in FINE_BUCKETS}
    fine_wrong = {b: 0 for b in FINE_BUCKETS}
    s2_other = 0
    for r in recs:
        b = r["stage_bucket"]
        if b in fine_counts:
            fine_counts[b] += 1
            if r["wrong"]:
                fine_wrong[b] += 1
        else:
            s2_other += 1
    if s2_other:
        fine_counts["S2_other"] = s2_other

    # 12-stage latency
    stage_12_stats = {
        k: _dist_stats([r["stage_12_s"][k] for r in recs])
        for k in STAGE_KEYS_12
    }
    totals = [r["stage_12_s"]["total"] for r in recs if r["stage_12_s"]["total"] is not None]
    le_cap = sum(1 for t in totals if t <= latency_cap_s)
    pct_le_cap = round(100.0 * le_cap / float(len(totals)), 2) if totals else None
    n_over_cap = (len(totals) - le_cap) if totals else None

    # Peak memory
    cuda_allocs = [r["cuda_peak_alloc_mb"] for r in recs if r["cuda_peak_alloc_mb"] is not None]
    cuda_res = [r["cuda_peak_reserved_mb"] for r in recs if r["cuda_peak_reserved_mb"] is not None]
    vmhwms = [r["vmhwm_mb"] for r in recs if r["vmhwm_mb"] is not None]
    mem_totals = [r["mem_total_mb"] for r in recs if r["mem_total_mb"] is not None]
    mem_avails = [r["mem_avail_after_mb"] for r in recs if r["mem_avail_after_mb"] is not None]

    peak_cuda_alloc_mb = round(max(cuda_allocs), 1) if cuda_allocs else None
    peak_ram_gib: Optional[float] = None
    if mem_totals and mem_avails:
        peak_ram_gib = round((max(mem_totals) - min(mem_avails)) / 1024.0, 3)
    elif vmhwms:
        peak_ram_gib = round((max(vmhwms) + (max(cuda_res) if cuda_res else 0.0)) / 1024.0, 3)
    if summary_hint:
        if peak_ram_gib is None:
            peak_ram_gib = _as_float(summary_hint.get("peak_ram_gib"))
        if peak_cuda_alloc_mb is None:
            peak_cuda_alloc_mb = _as_float(summary_hint.get("cuda_peak_alloc_mb"))

    return {
        "n_frames": n,
        "answered": len(ans_recs),
        "avail_pct": round(100.0 * len(ans_recs) / float(n), 2),
        "points": int(pts_sum),
        "max_pts": int(10 * n),
        "accuracy_pct": round(100.0 * pts_sum / float(10 * n), 2),
        "final_score_60": round(60.0 * max(0.0, pts_sum / float(10 * n)), 2),
        "wrong": int(wrong_cnt),
        "le50": int(le50_cnt),
        "le50_pct": round(100.0 * le50_cnt / float(n), 2),
        "med_err_m": round(float(np.median(errs)), 2) if errs else None,
        "p90_err_m": round(float(np.percentile(errs, 90)), 2) if errs else None,
        "funnel": {
            "caevl": caevl_rec,
            "dsmac_pool": pool_rec,
            "dsmac_pool_source": pool_source,
            "rerank": rerank_rec,
            "fine_counts": fine_counts,
            "fine_wrong": fine_wrong,
        },
        "latency_12_s": stage_12_stats,
        "compliance": {
            "cap_s": float(latency_cap_s),
            "n_timed": len(totals),
            "n_le_cap": le_cap if totals else None,
            "n_over_cap": n_over_cap,
            "pct_le_cap": pct_le_cap,
            "p95_s": stage_12_stats["total"]["p95"],
            "max_s": stage_12_stats["total"]["max"],
            "mean_s": stage_12_stats["total"]["mean"],
            "med_s": stage_12_stats["total"]["median"],
        },
        "peak_ram_gib": peak_ram_gib,
        "cuda_peak_alloc_mb": peak_cuda_alloc_mb,
    }


def summarize_with_slices(
    recs: Sequence[Dict[str, Any]],
    *,
    latency_cap_s: float = 30.0,
    summary_hint: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    lt300 = [r for r in recs if r["alt_m"] is not None and r["alt_m"] < 300.0]
    ge300 = [r for r in recs if r["alt_m"] is not None and r["alt_m"] >= 300.0]
    return {
        "overall": summarize_records(recs, latency_cap_s=latency_cap_s, summary_hint=summary_hint),
        "lt_300m": summarize_records(lt300, latency_cap_s=latency_cap_s),
        "ge_300m": summarize_records(ge300, latency_cap_s=latency_cap_s),
    }


# ---------------------------------------------------------------------------
# Summary-JSON Fallback Adapter (when JSONLs are absent for an arm)
# ---------------------------------------------------------------------------

def _summary_entry_to_metrics(entry: Dict[str, Any], latency_cap_s: float = 30.0) -> Dict[str, Any]:
    acc = entry.get("overall") if isinstance(entry.get("overall"), dict) else (
        entry.get("accuracy") if isinstance(entry.get("accuracy"), dict) else entry
    )
    n = _as_int(acc.get("n_frames") or acc.get("n") or entry.get("n_frames")) or 0
    pts = _as_int(acc.get("points") if acc.get("points") is not None else acc.get("pts_sum")) or 0
    max_pts = _as_int(acc.get("max_pts")) or (10 * n)
    wrong = _as_int(acc.get("wrong") if acc.get("wrong") is not None else (acc.get("severe_wrong") if acc.get("severe_wrong") is not None else acc.get("wrong_sum"))) or 0
    avail = _as_float(acc.get("avail_pct"))
    med_err = _as_float(acc.get("med_err_m"))
    p90_err = _as_float(acc.get("p90_err_m"))
    le50_pct = _as_float(acc.get("le50_pct"))
    if le50_pct is None and n > 0 and acc.get("le50") is not None:
        le50_pct = round(100.0 * float(acc["le50"]) / float(n), 2)

    cf = entry.get("coarse_funnel") if isinstance(entry.get("coarse_funnel"), dict) else None
    rec_d = entry.get("recall") if isinstance(entry.get("recall"), dict) else {}

    def _rec_pct(d: Dict[str, Any], *keys: str) -> Optional[float]:
        for k in keys:
            v = _as_float(d.get(k))
            if v is not None:
                return round(v * 100.0, 2) if (v <= 1.0001 and not k.startswith("R@")) else round(v, 2)
        return None

    if cf is not None:
        cf_c = cf.get("caevl") if isinstance(cf.get("caevl"), dict) else {}
        cf_p = cf.get("dsmac_pool") if isinstance(cf.get("dsmac_pool"), dict) else {}
        cf_r = cf.get("rerank") if isinstance(cf.get("rerank"), dict) else {}
        caevl_rec = {f"r@{k}": _rec_pct(cf_c, f"R@{k}", f"r@{k}") for k in (1, 16, 24, 28)}
        pool_rec = {f"r@{k}": _rec_pct(cf_p, f"R@{k}", f"r@{k}") for k in (1, 16, 24, 28)}
        rerank_rec = {f"r@{k}": _rec_pct(cf_r, f"R@{k}", f"r@{k}") for k in (1, 16, 24, 28)}
    else:
        caevl_rec = {
            "r@1": _rec_pct(rec_d, "caevl_r_at_1", "caevl_r1", "caevl_r@1"),
            "r@16": _rec_pct(rec_d, "caevl_r_at_16", "caevl_r16", "caevl_r@16"),
            "r@24": _rec_pct(rec_d, "caevl_r_at_24", "caevl_r24", "caevl_r@24"),
            "r@28": _rec_pct(rec_d, "caevl_r_at_28", "caevl_r28", "caevl_r@28"),
        }
        pool_rec = {
            "r@1": _rec_pct(rec_d, "dsmac_pool_r_at_1", "dsmac_r_at_1", "pool_r1"),
            "r@16": _rec_pct(rec_d, "dsmac_pool_r_at_16", "dsmac_r_at_16", "pool_r16"),
            "r@24": _rec_pct(rec_d, "dsmac_pool_r_at_24", "dsmac_r_at_24", "pool_r24"),
            "r@28": _rec_pct(rec_d, "dsmac_pool_r_at_28", "dsmac_r_at_28", "pool_r28"),
        }
        rerank_rec = {
            "r@1": _rec_pct(rec_d, "r_at_1", "rerank_r_at_1", "rerank_r1"),
            "r@16": _rec_pct(rec_d, "r_at_16", "rerank_r_at_16", "rerank_r16"),
            "r@24": _rec_pct(rec_d, "r_at_24", "rerank_r_at_24", "rerank_r24"),
            "r@28": _rec_pct(rec_d, "r_at_28", "rerank_r_at_28", "rerank_r28"),
        }

    # Fine stage breakdown (also supports run_dahisar_transfer_gpu.py fine_stage_breakdown)
    fine_counts: Dict[str, Optional[int]] = {b: None for b in FINE_BUCKETS}
    fsb = entry.get("fine_stage_breakdown")
    if isinstance(fsb, dict):
        fine_counts = {b: 0 for b in FINE_BUCKETS}
        for st_name, st_d in (fsb.get("accepted_by_stage") or {}).items():
            if isinstance(st_d, dict):
                bkt = _stage_bucket(st_name, True)
                fine_counts[bkt] = int(fine_counts.get(bkt) or 0) + int(st_d.get("count", 0))
        unans = fsb.get("unanswered")
        if isinstance(unans, dict):
            fine_counts["Rejected"] = int(unans.get("total", 0))
    elif isinstance(entry.get("fine_counts"), dict):
        fine_counts = dict(entry["fine_counts"])

    l11 = entry.get("latency_11stage_s") if isinstance(entry.get("latency_11stage_s"), dict) else {}
    l10 = entry.get("latency_s") if isinstance(entry.get("latency_s"), dict) else {}
    l12 = (
        entry.get("timing_12_stages_s")
        if isinstance(entry.get("timing_12_stages_s"), dict)
        else (entry.get("latency_12stage_s") if isinstance(entry.get("latency_12stage_s"), dict) else {})
    )

    def _st(key: str, *alts: Tuple[Dict[str, Any], str]) -> Dict[str, Optional[float]]:
        for d, k in [(l12, key), *alts]:
            if isinstance(d.get(k), dict):
                raw = d[k]
                return {
                    "mean": _as_float(raw.get("mean")),
                    "median": _as_float(raw.get("median") if raw.get("median") is not None else raw.get("med")),
                    "p90": _as_float(raw.get("p90")),
                    "p95": _as_float(raw.get("p95")),
                    "max": _as_float(raw.get("max")),
                    "n": _as_int(raw.get("n")) or n,
                }
        return {"mean": None, "median": None, "p90": None, "p95": None, "max": None, "n": 0}

    stage_12 = {
        "prepare": _st("prepare", (l11, "prepare"), (l10, "prepare")),
        "caevl_encode": _st("caevl_encode", (l11, "caevl_encode")),
        "caevl_search_nms": _st("caevl_search_nms", (l11, "caevl_search_nms")),
        "flatfield": _st("flatfield", (l11, "flatfield"), (l10, "flatfield")),
        "dsmac_render": _st("dsmac_render"),
        "dsmac_grad_fft": _st("dsmac_grad_fft", (l11, "dsmac_fft")),
        "dsmac_peaks": _st("dsmac_peaks", (l11, "dsmac_peaks")),
        "rerank": _st("rerank", (l11, "rerank"), (l10, "rerank")),
        "t_fine_s1": _st("t_fine_s1", (l10, "t11_s1"), (l12, "t_fine_base")),
        "t_fine_s2": _st("t_fine_s2", (l10, "t11_s2")),
        "b6_stage2e": _st("b6_stage2e", (l11, "b6_stage2e"), (l10, "b6_stage2e")),
        "total": _st("total", (l11, "total"), (l10, "total")),
    }
    le30_d = entry.get("le_30s") if isinstance(entry.get("le_30s"), dict) else {}
    pvram = entry.get("peak_vram_mb")
    cuda_alloc = _as_float(entry.get("cuda_peak_alloc_mb"))
    if cuda_alloc is None and isinstance(pvram, dict):
        cuda_alloc = _as_float(pvram.get("max"))

    return {
        "n_frames": n,
        "answered": _as_int(acc.get("answered")),
        "avail_pct": avail,
        "points": pts,
        "max_pts": max_pts,
        "accuracy_pct": round(100.0 * pts / float(max(1, max_pts)), 2) if max_pts else None,
        "final_score_60": round(60.0 * max(0.0, pts / float(max(1, max_pts))), 2) if max_pts else None,
        "wrong": wrong,
        "le50_pct": le50_pct,
        "med_err_m": med_err,
        "p90_err_m": p90_err,
        "funnel": {
            "caevl": caevl_rec,
            "dsmac_pool": pool_rec,
            "dsmac_pool_source": "summary_json",
            "rerank": rerank_rec,
            "fine_counts": fine_counts,
            "fine_wrong": {},
        },
        "latency_12_s": stage_12,
        "compliance": {
            "cap_s": float(latency_cap_s),
            "n_timed": stage_12["total"].get("n") or 0,
            "n_le_cap": _as_int(le30_d.get("count")),
            "n_over_cap": (n - int(le30_d["count"])) if le30_d.get("count") is not None else None,
            "pct_le_cap": _as_float(entry.get("pct_le_30s")) if entry.get("pct_le_30s") is not None else _as_float(le30_d.get("pct")),
            "p95_s": _as_float(entry.get("p95_s")) or stage_12["total"].get("p95"),
            "max_s": _as_float(entry.get("max_s")) or stage_12["total"].get("max"),
            "mean_s": _as_float(entry.get("mean_s")) or stage_12["total"].get("mean"),
            "med_s": _as_float(entry.get("med_s")) or stage_12["total"].get("median"),
        },
        "peak_ram_gib": _as_float(entry.get("peak_ram_gib")),
        "cuda_peak_alloc_mb": cuda_alloc,
    }


# ---------------------------------------------------------------------------
# Discovery & Ingestion (GPU & Jetson JSONs + JSONLs)
# ---------------------------------------------------------------------------

def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                rows.append(obj)
    return rows


def _extract_ckpt_sweep_rows(doc: Dict[str, Any], src_name: str) -> List[Dict[str, Any]]:
    """Parse checkpoint sweep rows from summary JSONs (supports list or nested dict layouts)."""
    rows: List[Dict[str, Any]] = []

    def _norm_row(comp: str, ckpt: str, d: Dict[str, Any]) -> Dict[str, Any]:
        acc = d.get("accuracy") if isinstance(d.get("accuracy"), dict) else d
        rec = d.get("recall") if isinstance(d.get("recall"), dict) else d
        def _rp(*keys: str) -> Optional[float]:
            for k in keys:
                v = _as_float(rec.get(k))
                if v is not None:
                    return round(v * 100.0, 2) if v <= 1.0001 else round(v, 2)
            return None
        n = _as_int(acc.get("n_frames") or d.get("n_frames")) or 100
        pts = _as_int(acc.get("points") if acc.get("points") is not None else acc.get("pts_sum"))
        max_pts = _as_int(acc.get("max_pts")) or (10 * n)
        wrong = _as_int(acc.get("wrong") if acc.get("wrong") is not None else (acc.get("severe_wrong") if acc.get("severe_wrong") is not None else acc.get("wrong_sum")))
        return {
            "component": comp,
            "checkpoint": ckpt,
            "split": str(d.get("split") or "tune100"),
            "n_frames": n,
            "points": pts,
            "max_pts": max_pts,
            "avail_pct": _as_float(acc.get("avail_pct")),
            "wrong": wrong,
            "med_err_m": _as_float(acc.get("med_err_m")),
            "caevl_r1": _rp("caevl_r_at_1", "caevl_r1", "caevl_r@1", "r_at_1", "r1", "r@1"),
            "caevl_r16": _rp("caevl_r_at_16", "caevl_r16", "caevl_r@16", "r_at_16", "r16", "r@16"),
            "caevl_r24": _rp("caevl_r_at_24", "caevl_r24", "caevl_r@24", "r_at_24", "r24", "r@24"),
            "rerank_r1": _rp("rerank_r_at_1", "rerank_r1", "rerank_r@1"),
            "rerank_r24": _rp("rerank_r_at_24", "rerank_r24", "rerank_r@24"),
            "selected": bool(d.get("selected") or d.get("is_best")),
            "source": src_name,
        }

    # Case 1: explicit nested keys
    for key, default_comp in (
        ("caevl_sweep", "CAEVL"),
        ("coarse_sweep", "CAEVL"),
        ("disk_lg_sweep", "DISK+LightGlue"),
        ("fine_sweep", "DISK+LightGlue"),
        ("ckpt_sweep", ""),
        ("checkpoint_sweep", ""),
    ):
        val = doc.get(key)
        if isinstance(val, list):
            for item in val:
                if not isinstance(item, dict):
                    continue
                comp = str(item.get("component") or item.get("model") or default_comp or "Model")
                ckpt = str(item.get("checkpoint") or item.get("ckpt") or item.get("tag") or item.get("id") or "unknown")
                rows.append(_norm_row(comp, ckpt, item))
        elif isinstance(val, dict):
            for k1, v1 in val.items():
                if isinstance(v1, dict) and any(sub in v1 for sub in ("points", "pts_sum", "accuracy", "caevl_r_at_1", "r_at_1", "avail_pct")):
                    comp = str(v1.get("component") or default_comp or ("CAEVL" if "caevl" in k1.lower() else ("DISK+LightGlue" if ("disk" in k1.lower() or "lg" in k1.lower()) else "Model")))
                    ckpt = str(v1.get("checkpoint") or k1)
                    rows.append(_norm_row(comp, ckpt, v1))
                elif isinstance(v1, dict):
                    comp_label = "CAEVL" if "caevl" in k1.lower() or "coarse" in k1.lower() else ("DISK+LightGlue" if ("disk" in k1.lower() or "lg" in k1.lower() or "fine" in k1.lower()) else k1)
                    for k2, v2 in v1.items():
                        if isinstance(v2, dict):
                            rows.append(_norm_row(comp_label, str(v2.get("checkpoint") or k2), v2))
    # Case 2: run_dahisar_transfer_gpu.py single-run tune100 summary JSON (`split_name == "tune100"`, `tag`, `arms`)
    if str(doc.get("split_name") or "").lower() == "tune100" and isinstance(doc.get("arms"), dict):
        tag = str(doc.get("tag") or src_name.replace("_summary.json", "")).strip()
        tag_low = tag.lower()
        ov = doc.get("overrides") if isinstance(doc.get("overrides"), dict) else {}
        if bool(doc.get("coarse_only")) or "caevl" in tag_low or "coarse" in tag_low:
            comp = "CAEVL"
        elif "disk" in tag_low or "lg" in tag_low or "fine" in tag_low or ov.get("disk_weights") or ov.get("lg_weights"):
            comp = "DISK+LightGlue"
        elif "qm" in tag_low or "query_mean" in tag_low or ov.get("query_mean"):
            comp = "QueryMean"
        else:
            comp = "Pipeline"
        m_ck = re.search(r"(?:^|[_\-])(p33|p66|p100|best|baseline|synth|tune100)(?:$|[_\-])", tag_low)
        ckpt_base = m_ck.group(1) if m_ck else (tag or "run")
        for arm_name, ent in doc["arms"].items():
            if not isinstance(ent, dict):
                continue
            m = _summary_entry_to_metrics(ent)
            ckpt_label = ckpt_base if len(doc["arms"]) == 1 else f"{ckpt_base} ({arm_name})"
            rows.append({
                "component": comp,
                "checkpoint": ckpt_label,
                "split": "tune100",
                "n_frames": m["n_frames"],
                "points": None if bool(doc.get("coarse_only")) else m["points"],
                "max_pts": m["max_pts"],
                "avail_pct": None if bool(doc.get("coarse_only")) else m["avail_pct"],
                "wrong": None if bool(doc.get("coarse_only")) else m["wrong"],
                "med_err_m": None if bool(doc.get("coarse_only")) else m["med_err_m"],
                "caevl_r1": m["funnel"]["caevl"]["r@1"],
                "caevl_r16": m["funnel"]["caevl"]["r@16"],
                "caevl_r24": m["funnel"]["caevl"]["r@24"],
                "rerank_r1": m["funnel"]["rerank"]["r@1"],
                "rerank_r24": m["funnel"]["rerank"]["r@24"],
                "selected": bool(ent.get("selected") or doc.get("selected")),
                "source": src_name,
            })
    return rows


def discover_and_load(
    results_dir: Path,
    *,
    gpu_dir: Optional[Path] = None,
    jetson_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Recursively load GPU & Jetson JSON summaries and per-frame JSONLs."""
    roots: List[Tuple[Path, Optional[str]]] = []
    if gpu_dir is not None:
        roots.append((gpu_dir, "gpu"))
    if jetson_dir is not None:
        roots.append((jetson_dir, "jetson"))
    if not roots:
        roots.append((results_dir, None))

    json_files: List[Tuple[Path, Optional[str]]] = []
    jsonl_files: List[Tuple[Path, Optional[str]]] = []
    seen_paths = set()
    for root, plat_hint in roots:
        if not root.exists():
            continue
        for p in sorted(root.rglob("*.json")):
            rp = p.resolve()
            if rp not in seen_paths and not p.name.endswith("_transfer_summary.json"):
                seen_paths.add(rp)
                json_files.append((p, plat_hint))
        for p in sorted(root.rglob("*.jsonl")):
            rp = p.resolve()
            if rp not in seen_paths:
                seen_paths.add(rp)
                jsonl_files.append((p, plat_hint))

    # Buckets
    ckpt_sweep_rows: List[Dict[str, Any]] = []
    ckpt_sweep_jsonls: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
    weight_records_by_pipe: Dict[Tuple[str, str], Dict[str, Dict[str, Any]]] = {}  # (w_arm, pipe_arm) -> {fn: rec}
    weight_summaries_by_pipe: Dict[Tuple[str, str], Dict[str, Any]] = {}
    triad_records: Dict[str, Dict[str, Dict[str, Dict[str, Any]]]] = {"gpu": {}, "jetson": {}}
    triad_summaries: Dict[str, Dict[str, Dict[str, Any]]] = {"gpu": {}, "jetson": {}}
    jetson_hw: Optional[Dict[str, Any]] = None
    gpu_hw: Optional[Dict[str, Any]] = None
    prebuilt_speedups: Dict[str, Any] = {}
    prebuilt_parity: Dict[str, Any] = {}
    sources_loaded: List[str] = []

    # 1. Load summary JSON files
    for jp, plat_hint in json_files:
        try:
            doc = json.loads(jp.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(doc, dict) or doc.get("schema_version") == "dahisar_transfer_summary_v1":
            continue
        sources_loaded.append(_redact(str(jp)))
        plat = _infer_platform(jp, doc, explicit=plat_hint)
        doc_split = _infer_split(jp, doc)
        doc_tag = str(doc.get("tag") or "")
        doc_w_arm = _canon_weight_arm(doc_tag) or _canon_weight_arm(jp.stem)

        if plat == "jetson" and isinstance(doc.get("hardware"), dict):
            jetson_hw = doc["hardware"]
        elif plat == "gpu" and isinstance(doc.get("hardware"), dict):
            gpu_hw = doc["hardware"]

        # Checkpoint sweep entries
        ckpt_sweep_rows.extend(_extract_ckpt_sweep_rows(doc, jp.name))

        # Prebuilt Jetson speedups/parity fallback
        if plat == "jetson":
            if isinstance(doc.get("speedup_ratios"), dict):
                prebuilt_speedups.update(doc["speedup_ratios"])
            if isinstance(doc.get("regression_parity"), dict):
                prebuilt_parity.update(doc["regression_parity"])

        if doc_split == "tune100":
            continue

        # Extract arm summaries from `configs` (list) or `arms` / `weight_ablation` / `triad` (dict)
        for container_key in ("weight_ablation", "ablation_4arm", "arms_4", "arms", "triad", "pipeline_triad", "configs"):
            cont = doc.get(container_key)
            entries: List[Tuple[str, Dict[str, Any]]] = []
            if isinstance(cont, dict):
                for k, v in cont.items():
                    if isinstance(v, dict):
                        entries.append((str(v.get("config_id") or v.get("arm") or k), v))
            elif isinstance(cont, list):
                for item in cont:
                    if isinstance(item, dict):
                        entries.append((str(item.get("config_id") or item.get("arm") or item.get("id") or ""), item))
            for raw_name, ent in entries:
                w_arm = _canon_weight_arm(raw_name) or doc_w_arm
                t_arm = _canon_triad_arm(raw_name)
                if w_arm is not None and (plat == "gpu" or container_key in ("weight_ablation", "ablation_4arm", "arms_4")):
                    weight_summaries_by_pipe.setdefault((w_arm, t_arm or "default"), ent)
                if t_arm is not None and w_arm in (None, "FT_Full"):
                    triad_summaries[plat].setdefault(t_arm, ent)

    # 2. Load per-frame JSONL files (prefer per-arm JSONLs over combined *_all_frames.jsonl)
    def _jsonl_priority(item: Tuple[Path, Optional[str]]) -> int:
        return 1 if "all_frames" in item[0].name.lower() else 0

    for jlp, plat_hint in sorted(jsonl_files, key=_jsonl_priority):
        raw_rows = _load_jsonl(jlp)
        if not raw_rows:
            continue
        sources_loaded.append(_redact(str(jlp)))
        is_all_file = "all_frames" in jlp.name.lower()

        # Group records by arm_raw inside the file
        by_arm: Dict[str, List[Tuple[Dict[str, Any], Dict[str, Any]]]] = {}
        for r in raw_rows:
            nr = _norm_record(r)
            if nr is None:
                continue
            key = nr["arm_raw"] or jlp.stem
            by_arm.setdefault(key, []).append((r, nr))

        for arm_key, pairs in by_arm.items():
            sample_raw = pairs[0][0]
            plat = _infer_platform(jlp, sample_raw, explicit=plat_hint)
            split = _infer_split(jlp, sample_raw)
            rec_tag = str(sample_raw.get("tag") or "")
            stem_hint = f"{rec_tag}_{jlp.stem}_{arm_key}".strip("_")

            # Check if this is a tune100 checkpoint sweep JSONL
            ckpt_m = re.search(r"(?:^|[_\-])(p33|p66|p100|best|baseline|synth_qm|tune_qm|synth)(?:$|[_\-])", stem_hint.lower())
            if split == "tune100" and ckpt_m:
                comp = (
                    "CAEVL"
                    if (bool(sample_raw.get("coarse_only")) or "caevl" in stem_hint.lower() or "coarse" in stem_hint.lower())
                    else (
                        "DISK+LightGlue"
                        if ("disk" in stem_hint.lower() or "lg" in stem_hint.lower() or "fine" in stem_hint.lower())
                        else "Pipeline"
                    )
                )
                ckpt_tag = ckpt_m.group(1)
                ckpt_sweep_jsonls.setdefault((comp, ckpt_tag), [nr for _, nr in pairs])
                continue

            # Weight ablation arm check (only non-tune100 / held-out; keyed by (w_arm, pipe_arm) to avoid T9+/T12+ collision)
            w_arm = _canon_weight_arm(rec_tag) or _canon_weight_arm(arm_key) or _canon_weight_arm(jlp.stem)
            t_arm = _canon_triad_arm(arm_key) or _canon_triad_arm(jlp.stem)
            if w_arm is not None and split != "tune100":
                bucket = weight_records_by_pipe.setdefault((w_arm, t_arm or "default"), {})
                if not (is_all_file and bucket):
                    for _, nr in pairs:
                        bucket[nr["filename"]] = nr

            # Triad arm check (skip ZeroShot / CoarseOnly / FineOnly from polluting FT triad)
            if t_arm is not None and split != "tune100" and w_arm in (None, "FT_Full"):
                bucket = triad_records[plat].setdefault(t_arm, {})
                if not (is_all_file and bucket):
                    for _, nr in pairs:
                        bucket[nr["filename"]] = nr

    return {
        "sources_loaded": sources_loaded,
        "jetson_hw": jetson_hw,
        "gpu_hw": gpu_hw,
        "ckpt_sweep_rows": ckpt_sweep_rows,
        "ckpt_sweep_jsonls": ckpt_sweep_jsonls,
        "weight_records_by_pipe": {k: list(v.values()) for k, v in weight_records_by_pipe.items()},
        "weight_summaries_by_pipe": weight_summaries_by_pipe,
        "triad_records": {
            p: {a: list(m.values()) for a, m in arms.items()}
            for p, arms in triad_records.items()
        },
        "triad_summaries": triad_summaries,
        "prebuilt_speedups": prebuilt_speedups,
        "prebuilt_parity": prebuilt_parity,
    }


# ---------------------------------------------------------------------------
# Analysis Builders (Sections a..f)
# ---------------------------------------------------------------------------

def build_ckpt_sweep(loaded: Dict[str, Any], latency_cap_s: float) -> List[Dict[str, Any]]:
    rows_map: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for r in loaded["ckpt_sweep_rows"]:
        rows_map[(r["component"], r["checkpoint"])] = r
    for (comp, ckpt), recs in loaded["ckpt_sweep_jsonls"].items():
        s = summarize_records(recs, latency_cap_s=latency_cap_s)
        is_coarse_only = all(str(r.get("stage", "")).lower() == "coarse_only" for r in recs)
        rows_map[(comp, ckpt)] = {
            "component": comp,
            "checkpoint": ckpt,
            "split": "tune100",
            "n_frames": s["n_frames"],
            "points": None if is_coarse_only else s["points"],
            "max_pts": s["max_pts"],
            "avail_pct": None if is_coarse_only else s["avail_pct"],
            "wrong": None if is_coarse_only else s["wrong"],
            "med_err_m": None if is_coarse_only else s["med_err_m"],
            "caevl_r1": s["funnel"]["caevl"]["r@1"],
            "caevl_r16": s["funnel"]["caevl"]["r@16"],
            "caevl_r24": s["funnel"]["caevl"]["r@24"],
            "rerank_r1": s["funnel"]["rerank"]["r@1"],
            "rerank_r24": s["funnel"]["rerank"]["r@24"],
            "selected": rows_map.get((comp, ckpt), {}).get("selected", False),
            "source": "jsonl",
        }
    ckpt_order = {"baseline": 0, "p33": 1, "p66": 2, "p100": 3, "best": 4, "synth_qm": 5, "tune_qm": 6}
    return sorted(
        rows_map.values(),
        key=lambda x: (x["component"], ckpt_order.get(str(x["checkpoint"]).lower(), 99), str(x["checkpoint"])),
    )


def build_weight_ablation(loaded: Dict[str, Any], latency_cap_s: float) -> Dict[str, Any]:
    w_recs = loaded["weight_records_by_pipe"]
    w_sums = loaded["weight_summaries_by_pipe"]
    all_keys = set(w_recs.keys()) | set(w_sums.keys())

    # Select one consistent pipeline arm across all 4 weight arms (preferring ZeroShot's pipeline arm, then T12+ > T11+ > T9+)
    pipe_pref = ("T12+", "T11+", "T9+", "T12", "T11", "T9", "default")
    zs_pipes = {p for (w, p) in all_keys if w == "ZeroShot"}
    avail_pipes = {p for (_, p) in all_keys}
    cand_pipes = zs_pipes if zs_pipes else avail_pipes
    ref_pipe = next((p for p in pipe_pref if p in cand_pipes), next(iter(sorted(cand_pipes)), None))

    arms_out: Dict[str, Dict[str, Any]] = {}
    for arm in WEIGHT_ARMS_ORDER:
        recs = w_recs.get((arm, ref_pipe)) if ref_pipe is not None else None
        hint = w_sums.get((arm, ref_pipe)) if ref_pipe is not None else None
        if recs is None and hint is None:
            # Fallback to any available pipe for this arm if ref_pipe absent
            for p in pipe_pref:
                if (arm, p) in w_recs or (arm, p) in w_sums:
                    recs = w_recs.get((arm, p))
                    hint = w_sums.get((arm, p))
                    break
        if recs:
            arms_out[arm] = summarize_with_slices(recs, latency_cap_s=latency_cap_s, summary_hint=hint)
        elif hint:
            ov = _summary_entry_to_metrics(hint, latency_cap_s=latency_cap_s)
            arms_out[arm] = {"overall": ov, "lt_300m": {"n_frames": 0}, "ge_300m": {"n_frames": 0}}

    base = arms_out.get("ZeroShot", {}).get("overall")
    deltas: Dict[str, Dict[str, Optional[float]]] = {}
    for arm, data in arms_out.items():
        ov = data["overall"]
        def _sub(a: Optional[float], b: Optional[float]) -> Optional[float]:
            if a is None or b is None:
                return None
            return round(float(a) - float(b), 2)
        if base and base.get("n_frames", 0) > 0:
            deltas[arm] = {
                "delta_points": _sub(ov.get("points"), base.get("points")),
                "delta_avail_pct": _sub(ov.get("avail_pct"), base.get("avail_pct")),
                "delta_wrong": _sub(ov.get("wrong"), base.get("wrong")),
                "delta_med_err_m": _sub(ov.get("med_err_m"), base.get("med_err_m")),
                "delta_caevl_r1": _sub(ov["funnel"]["caevl"].get("r@1"), base["funnel"]["caevl"].get("r@1")),
                "delta_caevl_r24": _sub(ov["funnel"]["caevl"].get("r@24"), base["funnel"]["caevl"].get("r@24")),
            }
        else:
            deltas[arm] = {}

    synergy_pts = None
    if all(k in deltas and deltas[k].get("delta_points") is not None for k in ("FT_CoarseOnly", "FT_FineOnly", "FT_Full")):
        synergy_pts = round(
            float(deltas["FT_Full"]["delta_points"])
            - (float(deltas["FT_CoarseOnly"]["delta_points"]) + float(deltas["FT_FineOnly"]["delta_points"])),
            2,
        )
    return {
        "pipeline_arm": ref_pipe,
        "arms": arms_out,
        "deltas_vs_zeroshot": deltas,
        "interaction_synergy_pts": synergy_pts,
    }


def build_pipeline_triad(loaded: Dict[str, Any], latency_cap_s: float) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {"gpu": {}, "jetson": {}}
    for plat in ("gpu", "jetson"):
        for arm in TRIAD_ARMS_ORDER:
            recs = loaded["triad_records"][plat].get(arm)
            hint = loaded["triad_summaries"][plat].get(arm)
            if recs:
                out[plat][arm] = summarize_with_slices(recs, latency_cap_s=latency_cap_s, summary_hint=hint)
            elif hint:
                ov = _summary_entry_to_metrics(hint, latency_cap_s=latency_cap_s)
                out[plat][arm] = {"overall": ov, "lt_300m": {"n_frames": 0}, "ge_300m": {"n_frames": 0}}
    return out


def build_kernel_speedup_and_parity(
    loaded: Dict[str, Any],
    *,
    coord_tol_m: float = 0.5,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []

    def _ratio(a: Optional[float], b: Optional[float]) -> Optional[float]:
        if a is None or b is None or b <= 1e-9:
            return None
        return round(float(a) / float(b), 3)

    for plat in ("jetson", "gpu"):
        t_recs = loaded["triad_records"][plat]
        for base_arm, plus_arm in KERNEL_PAIRS:
            pair_key = f"{base_arm}_to_{plus_arm}"
            par_key = f"{plus_arm}_vs_{base_arm}"
            if base_arm in t_recs and plus_arm in t_recs:
                b_map = {r["filename"]: r for r in t_recs[base_arm]}
                p_map = {r["filename"]: r for r in t_recs[plus_arm]}
                common = sorted(fn for fn in b_map if fn in p_map)
                if not common:
                    continue
                b_list = [b_map[fn] for fn in common]
                p_list = [p_map[fn] for fn in common]
                b_sum = summarize_records(b_list)
                p_sum = summarize_records(p_list)

                ans_match = 0
                exact_coord = 0
                diffs: List[float] = []
                for fn in common:
                    rb, rp = b_map[fn], p_map[fn]
                    if rb["answered"] == rp["answered"]:
                        ans_match += 1
                    if rb["answered"] and rp["answered"] and None not in (rb["est_lat"], rb["est_lon"], rp["est_lat"], rp["est_lon"]):
                        dm = _geodesic_m(rb["est_lat"], rb["est_lon"], rp["est_lat"], rp["est_lon"])
                        diffs.append(dm)
                        if dm < 1e-6:
                            exact_coord += 1

                max_diff = round(max(diffs), 4) if diffs else 0.0
                med_diff = round(float(np.median(diffs)), 4) if diffs else 0.0
                b_st = b_sum["latency_12_s"]
                p_st = p_sum["latency_12_s"]
                passed = bool(
                    ans_match == len(common)
                    and p_sum["points"] == b_sum["points"]
                    and p_sum["wrong"] <= b_sum["wrong"]
                    and max_diff <= coord_tol_m
                )
                rows.append({
                    "platform": plat,
                    "pair": f"{base_arm} -> {plus_arm}",
                    "n_frames": len(common),
                    "speedup_retrieval": _ratio(b_st["caevl_search_nms"]["mean"], p_st["caevl_search_nms"]["mean"]),
                    "speedup_dsmac_render": _ratio(b_st["dsmac_render"]["mean"], p_st["dsmac_render"]["mean"]),
                    "speedup_dsmac_grad_fft": _ratio(b_st["dsmac_grad_fft"]["mean"], p_st["dsmac_grad_fft"]["mean"]),
                    "speedup_dsmac_peaks": _ratio(b_st["dsmac_peaks"]["mean"], p_st["dsmac_peaks"]["mean"]),
                    "speedup_total_mean": _ratio(b_st["total"]["mean"], p_st["total"]["mean"]),
                    "speedup_total_p95": _ratio(b_st["total"]["p95"], p_st["total"]["p95"]),
                    "total_base_mean_s": b_st["total"]["mean"],
                    "total_plus_mean_s": p_st["total"]["mean"],
                    "pts_base": b_sum["points"],
                    "pts_plus": p_sum["points"],
                    "pts_delta": int(p_sum["points"] - b_sum["points"]),
                    "wrong_base": b_sum["wrong"],
                    "wrong_plus": p_sum["wrong"],
                    "ans_match": ans_match,
                    "exact_coord": exact_coord,
                    "med_coord_diff_m": med_diff,
                    "max_coord_diff_m": max_diff,
                    "parity_pass": passed,
                })
            elif plat == "jetson" and pair_key in loaded["prebuilt_speedups"]:
                sp = loaded["prebuilt_speedups"][pair_key].get("overall", {})
                st11 = sp.get("stage_11_speedups", {})
                par = loaded["prebuilt_parity"].get(par_key, {})
                rows.append({
                    "platform": "jetson",
                    "pair": f"{base_arm} -> {plus_arm}",
                    "n_frames": par.get("n_frames") or sp.get("n_frames"),
                    "speedup_retrieval": (st11.get("caevl_search_nms") or {}).get("mean_speedup"),
                    "speedup_dsmac_render": None,
                    "speedup_dsmac_grad_fft": (st11.get("dsmac_fft") or {}).get("mean_speedup"),
                    "speedup_dsmac_peaks": (st11.get("dsmac_peaks") or {}).get("mean_speedup"),
                    "speedup_total_mean": sp.get("mean_speedup"),
                    "speedup_total_p95": sp.get("p95_speedup"),
                    "total_base_mean_s": sp.get("from_mean_s"),
                    "total_plus_mean_s": sp.get("to_mean_s"),
                    "pts_base": par.get("points_base"),
                    "pts_plus": par.get("points_plus"),
                    "pts_delta": par.get("points_delta"),
                    "wrong_base": par.get("severe_wrong_base"),
                    "wrong_plus": par.get("severe_wrong_plus"),
                    "ans_match": par.get("answer_match_count"),
                    "exact_coord": par.get("exact_coord_match_count"),
                    "med_coord_diff_m": par.get("median_coord_diff_m"),
                    "max_coord_diff_m": par.get("max_coord_diff_m"),
                    "parity_pass": par.get("regression_pass"),
                })
    return rows


def build_cross_platform_parity(
    loaded: Dict[str, Any],
    *,
    coord_tol_m: float = 1.0,
) -> Dict[str, Any]:
    arm_summaries: List[Dict[str, Any]] = []
    diverging_frames: List[Dict[str, Any]] = []

    gpu_arms = loaded["triad_records"]["gpu"]
    jet_arms = loaded["triad_records"]["jetson"]

    for arm in TRIAD_ARMS_ORDER:
        if arm not in gpu_arms or arm not in jet_arms:
            continue
        g_map = {r["filename"]: r for r in gpu_arms[arm]}
        j_map = {r["filename"]: r for r in jet_arms[arm]}
        common = sorted(fn for fn in g_map if fn in j_map)
        gpu_only = sorted(fn for fn in g_map if fn not in j_map)
        jet_only = sorted(fn for fn in j_map if fn not in g_map)

        ans_match = 0
        stage_match = 0
        both_ans = 0
        exact_coord = 0
        within_tol = 0
        coord_diffs: List[float] = []
        arm_divs: List[Dict[str, Any]] = []

        for fn in common:
            rg, rj = g_map[fn], j_map[fn]
            same_ans = (rg["answered"] == rj["answered"])
            same_stage = (rg["stage"] == rj["stage"])
            same_pts = (rg["points"] == rj["points"])
            if same_ans:
                ans_match += 1
            if same_stage:
                stage_match += 1

            cdiff: Optional[float] = None
            if rg["answered"] and rj["answered"]:
                both_ans += 1
                if None not in (rg["est_lat"], rg["est_lon"], rj["est_lat"], rj["est_lon"]):
                    cdiff = _geodesic_m(rg["est_lat"], rg["est_lon"], rj["est_lat"], rj["est_lon"])
                    coord_diffs.append(cdiff)
                    if cdiff < 1e-6:
                        exact_coord += 1
                    if cdiff <= coord_tol_m:
                        within_tol += 1

            reasons: List[str] = []
            if not same_ans:
                reasons.append("status_flip")
            if not same_pts:
                reasons.append("points_diff")
            if not same_stage:
                reasons.append("stage_diff")
            if cdiff is not None and cdiff > coord_tol_m:
                reasons.append("coord_diff")

            if reasons:
                err_diff = (
                    round(rj["err_m"] - rg["err_m"], 3)
                    if (rg["err_m"] is not None and rj["err_m"] is not None)
                    else None
                )
                arm_divs.append({
                    "arm": arm,
                    "filename": fn,
                    "alt_m": rg["alt_m"] if rg["alt_m"] is not None else rj["alt_m"],
                    "reason": ",".join(reasons),
                    "gpu_answered": rg["answered"],
                    "jetson_answered": rj["answered"],
                    "gpu_stage": rg["stage"],
                    "jetson_stage": rj["stage"],
                    "gpu_err_m": round(rg["err_m"], 2) if rg["err_m"] is not None else None,
                    "jetson_err_m": round(rj["err_m"], 2) if rj["err_m"] is not None else None,
                    "err_diff_m": err_diff,
                    "coord_diff_m": round(cdiff, 3) if cdiff is not None else None,
                    "gpu_pts": rg["points"],
                    "jetson_pts": rj["points"],
                })

        pts_g = sum(g_map[fn]["points"] for fn in common)
        pts_j = sum(j_map[fn]["points"] for fn in common)
        wr_g = sum(1 for fn in common if g_map[fn]["wrong"])
        wr_j = sum(1 for fn in common if j_map[fn]["wrong"])
        max_cd = round(max(coord_diffs), 4) if coord_diffs else 0.0
        med_cd = round(float(np.median(coord_diffs)), 4) if coord_diffs else 0.0
        p95_cd = round(float(np.percentile(coord_diffs, 95)), 4) if coord_diffs else 0.0

        arm_summaries.append({
            "arm": arm,
            "n_common": len(common),
            "n_gpu_only": len(gpu_only),
            "n_jetson_only": len(jet_only),
            "ans_match": ans_match,
            "stage_match": stage_match,
            "both_answered": both_ans,
            "exact_coord_matches": exact_coord,
            "within_tol_matches": within_tol,
            "coord_tol_m": float(coord_tol_m),
            "coord_diff_med_m": med_cd,
            "coord_diff_p95_m": p95_cd,
            "coord_diff_max_m": max_cd,
            "pts_gpu": int(pts_g),
            "pts_jetson": int(pts_j),
            "pts_delta": int(pts_j - pts_g),
            "wrong_gpu": int(wr_g),
            "wrong_jetson": int(wr_j),
            "n_diverging": len(arm_divs),
            "parity_clean": bool(len(arm_divs) == 0 and len(gpu_only) == 0 and len(jet_only) == 0),
        })
        diverging_frames.extend(arm_divs)

    return {"arm_summaries": arm_summaries, "diverging_frames": diverging_frames}


# ---------------------------------------------------------------------------
# Markdown Formatter (Plain-English + Table Explanation Under Every Table)
# ---------------------------------------------------------------------------

def _fmt(v: Any, suffix: str = "", digits: int = 2, signed: bool = False) -> str:
    if v is None:
        return "—"
    if isinstance(v, bool):
        return "PASS" if v else "FAIL"
    if isinstance(v, int):
        return f"{v:+d}{suffix}" if signed else f"{v}{suffix}"
    if isinstance(v, float):
        fmt = f"{{:{'+' if signed else ''}.{digits}f}}"
        return fmt.format(v) + suffix
    return str(v) + suffix


def _fmt_triple_recall(d: Dict[str, Optional[float]]) -> str:
    vals = [d.get("r@1"), d.get("r@16"), d.get("r@28")]
    if all(v is None for v in vals):
        return "—"
    return " / ".join("—" if v is None else f"{v:.1f}%" for v in vals)


def render_markdown(report: Dict[str, Any], max_parity_rows: int = 50) -> str:
    lines: List[str] = []
    lines.append("# Dahisar Unseen-Region Transfer & Cross-Platform Audit Report")
    lines.append("")
    lines.append(
        f"- **Generated (UTC):** `{report['timestamp_utc']}`\n"
        f"- **Results directory:** `{report['results_dir']}`\n"
        f"- **Files ingested:** `{len(report['sources_loaded'])}`\n"
        f"- **Latency compliance threshold:** `<= {report['latency_cap_s']:.1f} s` (uncapped timing; derived pass rate)\n"
        f"- **Cross-platform coordinate tolerance:** `<= {report['coord_tol_m']:.2f} m`"
    )
    lines.append("")

    # ------------------------------------------------------------------
    # (a) Checkpoint Sweep Table
    # ------------------------------------------------------------------
    lines.append("## (a) Checkpoint Selection Sweep (`tune100`)")
    lines.append("")
    ckpt_rows = report["ckpt_sweep"]
    if ckpt_rows:
        lines.append("| Component | Checkpoint | Frames | Points | Avail | Wrong | Med Err (m) | CAEVL R@1 / R@16 / R@24 | Rerank R@1 / R@24 | Selected |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---|---|---|")
        for r in ckpt_rows:
            pts_s = f"{r['points']}/{r['max_pts']}" if r.get("points") is not None else "—"
            c_rec = " / ".join(_fmt(r.get(k), "%", 1) for k in ("caevl_r1", "caevl_r16", "caevl_r24"))
            rr_rec = " / ".join(_fmt(r.get(k), "%", 1) for k in ("rerank_r1", "rerank_r24"))
            sel = "**YES**" if r.get("selected") else ""
            lines.append(
                f"| {r['component']} | `{r['checkpoint']}` | {r['n_frames']} | {pts_s} | "
                f"{_fmt(r.get('avail_pct'), '%', 1)} | {_fmt(r.get('wrong'), digits=0)} | "
                f"{_fmt(r.get('med_err_m'), '', 2)} | {c_rec} | {rr_rec} | {sel} |"
            )
        lines.append("")
        lines.append(
            "**Table explanation:** Evaluates self-supervised Dahisar fine-tuning checkpoints (`p33`, `p66`, `p100`, and `best`) "
            "strictly on the 100-frame `tune100` tuning split before touching held-out `test400`. `Points` is the total competition "
            "score (`+10/+6/+3/0/-20` per frame based on altitude-scaled tolerance), `Avail` is percentage of frames answered, "
            "`Wrong` counts severe mis-localisations (`-20` points), `Med Err (m)` is median position error among answered frames, "
            "and `CAEVL`/`Rerank R@K` report percentage of frames whose true footprint lies in the top-K coarse candidates."
        )
    else:
        lines.append("_No `tune100` checkpoint sweep summaries or JSONLs were found under `--results-dir`._")
    lines.append("")

    # ------------------------------------------------------------------
    # (b) 4-Arm Weight Ablation Gain Table
    # ------------------------------------------------------------------
    lines.append("## (b) 4-Arm Weight Ablation Gain Table")
    lines.append("")
    wab = report["weight_ablation"]
    w_arms = wab["arms"]
    w_deltas = wab["deltas_vs_zeroshot"]
    if w_arms:
        lines.append("| Weight Arm | Frames | Points | Delta Pts vs ZeroShot | Avail | Wrong | Med Err (m) | CAEVL R@1 (Delta) | CAEVL R@24 (Delta) | Rerank R@1 / R@24 |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---|---|---|")
        for arm in WEIGHT_ARMS_ORDER:
            if arm not in w_arms:
                continue
            ov = w_arms[arm]["overall"]
            dl = w_deltas.get(arm, {})
            d_pts = "baseline" if arm == "ZeroShot" else _fmt(dl.get("delta_points"), "", 0, signed=True)
            r1 = ov["funnel"]["caevl"].get("r@1")
            r24 = ov["funnel"]["caevl"].get("r@24")
            dr1 = "" if arm == "ZeroShot" or dl.get("delta_caevl_r1") is None else f" ({_fmt(dl.get('delta_caevl_r1'), ' pp', 1, signed=True)})"
            dr24 = "" if arm == "ZeroShot" or dl.get("delta_caevl_r24") is None else f" ({_fmt(dl.get('delta_caevl_r24'), ' pp', 1, signed=True)})"
            rr = f"{_fmt(ov['funnel']['rerank'].get('r@1'), '%', 1)} / {_fmt(ov['funnel']['rerank'].get('r@24'), '%', 1)}"
            lines.append(
                f"| `{arm}` | {ov['n_frames']} | {ov['points']}/{ov['max_pts']} | {d_pts} | "
                f"{_fmt(ov.get('avail_pct'), '%', 1)} | {_fmt(ov.get('wrong'), digits=0)} | "
                f"{_fmt(ov.get('med_err_m'), '', 2)} | {_fmt(r1, '%', 1)}{dr1} | {_fmt(r24, '%', 1)}{dr24} | {rr} |"
            )
        lines.append("")
        syn = wab.get("interaction_synergy_pts")
        syn_note = (
            f" Combined interaction term `Delta(FT_Full) - [Delta(FT_CoarseOnly) + Delta(FT_FineOnly)] = {syn:+.1f} pts`."
            if syn is not None
            else ""
        )
        lines.append(
            "**Table explanation:** Isolates how much of the Dahisar transfer gain comes from self-supervised coarse retrieval "
            "adaptation (`FT_CoarseOnly`), fine feature/matcher adaptation (`FT_FineOnly`), and both together (`FT_Full`), measured "
            "against baseline Pokhran weights (`ZeroShot`). `Delta Pts` and `pp` (percentage-point) shifts are strictly relative to "
            "`ZeroShot` on the identical frame list." + syn_note
        )
    else:
        lines.append("_No 4-arm weight ablation results (`ZeroShot`, `FT_CoarseOnly`, `FT_FineOnly`, `FT_Full`) were found._")
    lines.append("")

    # ------------------------------------------------------------------
    # (c) Pipeline Triad Table (GPU & Jetson) + Stagewise Accuracy Funnel
    # ------------------------------------------------------------------
    lines.append("## (c) Pipeline Triad Comparison (`T9+`, `T11+`, `T12+`) & Stagewise Accuracy Funnel")
    lines.append("")
    triad = report["pipeline_triad"]
    triad_rows_written = False
    acc_lines: List[str] = [
        "| Platform | Arm | Slice | Frames | Points | Score /60 | Avail | Wrong | <=50 m | Med Err (m) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    funnel_lines: List[str] = [
        "| Platform | Arm | Slice | CAEVL R@1/16/28 | DSMAC Pool R@1/16/28 | Rerank R@1/16/28 | S1 | S2a | S2b | S2c | S2d | S2e | Rejected |",
        "|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for plat, plat_lbl in (("gpu", "GPU"), ("jetson", "Jetson 15W")):
        for arm in TRIAD_ARMS_ORDER:
            if arm not in triad[plat]:
                continue
            for sl_key, sl_lbl in (("overall", "All"), ("lt_300m", "<300 m"), ("ge_300m", ">=300 m")):
                s = triad[plat][arm].get(sl_key, {})
                if not s or s.get("n_frames", 0) == 0:
                    continue
                triad_rows_written = True
                acc_lines.append(
                    f"| {plat_lbl} | `{arm}` | {sl_lbl} | {s['n_frames']} | {s['points']}/{s['max_pts']} | "
                    f"{_fmt(s.get('final_score_60'), '', 2)} | {_fmt(s.get('avail_pct'), '%', 1)} | "
                    f"{_fmt(s.get('wrong'), digits=0)} | {_fmt(s.get('le50_pct'), '%', 1)} | {_fmt(s.get('med_err_m'), '', 2)} |"
                )
                fnl = s["funnel"]
                fc = fnl["fine_counts"]
                funnel_lines.append(
                    f"| {plat_lbl} | `{arm}` | {sl_lbl} | {_fmt_triple_recall(fnl['caevl'])} | "
                    f"{_fmt_triple_recall(fnl['dsmac_pool'])} | {_fmt_triple_recall(fnl['rerank'])} | "
                    f"{_fmt(fc.get('S1'), digits=0)} | {_fmt(fc.get('S2a'), digits=0)} | {_fmt(fc.get('S2b'), digits=0)} | "
                    f"{_fmt(fc.get('S2c'), digits=0)} | {_fmt(fc.get('S2d'), digits=0)} | {_fmt(fc.get('S2e'), digits=0)} | "
                    f"{_fmt(fc.get('Rejected'), digits=0)} |"
                )
    if triad_rows_written:
        lines.extend(acc_lines)
        lines.append("")
        lines.append(
            "**Table explanation:** Accuracy breakdown of the pipeline triad (`T9+`, `T11+`, `T12+`, plus un-accelerated `T9`/`T11`/`T12` "
            "when evaluated) across overall, low-altitude (`<300 m` above ground), and mid/high-altitude (`>=300 m`) slices on GPU "
            "and Jetson Orin NX 15W. `Score /60` scales the points ratio to the 60-point accuracy rubric, `<=50 m` is the fraction "
            "of all frames localised within 50 metres, and `Wrong` counts severe `-20`-point errors."
        )
        lines.append("")
        lines.extend(funnel_lines)
        lines.append("")
        lines.append(
            "**Table explanation:** Complete stagewise localisation funnel from coarse retrieval (`CAEVL` embedding search), "
            "through gradient-orientation correlation pooling (`DSMAC Pool`) and handcrafted reranking (`Rerank`), into fine "
            "matching acceptance counts (`S1` primary pass, `S2a` 0.65x zoom-out, `S2b` tail candidates, `S2c`/`S2d` 4-corner "
            "shifted crops, `S2e` orientation-guided rescue, and `Rejected` safely refused frames). Tracking recall drops alongside "
            "fine acceptance counts pinpoints whether any missed frame failed in coarse search or fine verification."
        )
    else:
        lines.append("_No pipeline triad (`T9+`, `T11+`, `T12+`) results were found under `--results-dir`._")
    lines.append("")

    # ------------------------------------------------------------------
    # (d) Jetson Orin NX 15W 12-Stage Latency, <=30 s Compliance & Peak RAM
    # ------------------------------------------------------------------
    lines.append("## (d) Jetson Orin NX 15W 12-Stage Latency, Derived `<= 30 s` Compliance & Peak RAM")
    lines.append("")
    jet_arms = triad["jetson"]
    if jet_arms:
        lines.append(
            "| Arm | Prep | CAEVL Enc | CAEVL Srch | Flatfield | DSMAC Rend | DSMAC FFT | DSMAC Pk | Rerank | Fine S1 | Fine S2 | Stage 2e | Total Mean | % <=30 s | p95 | Max | Peak RAM (GiB) | CUDA Alloc (MB) |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for arm in TRIAD_ARMS_ORDER:
            if arm not in jet_arms:
                continue
            ov = jet_arms[arm]["overall"]
            l12 = ov["latency_12_s"]
            comp = ov["compliance"]
            lines.append(
                f"| `{arm}` | "
                + " | ".join(_fmt(l12[k]["mean"], "", 3) for k in STAGE_KEYS_12)
                + f" | {_fmt(comp.get('pct_le_cap'), '%', 1)} | {_fmt(comp.get('p95_s'), ' s', 2)} | "
                f"{_fmt(comp.get('max_s'), ' s', 2)} | {_fmt(ov.get('peak_ram_gib'), '', 2)} | "
                f"{_fmt(ov.get('cuda_peak_alloc_mb'), '', 1)} |"
            )
        lines.append("")
        lines.append(
            "**Table explanation:** Uncapped per-frame mean stage latencies (seconds) measured on Jetson Orin NX in 15 W mode "
            "with all soft/hard time budgets disabled (`DEADLINE_S=1e9`, `RERANK_BUDGET_S=1e9`, `T_OPS_BUDGET=False`). Columns "
            "break down every coarse and fine stage (`Prep` through `Stage 2e` and `Total Mean`), followed by derived compliance "
            "(`% <=30 s`), tail latencies (`p95`, `Max`), peak unified host+GPU memory (`Peak RAM (GiB)`), and peak PyTorch CUDA "
            "tensor allocation (`CUDA Alloc (MB)`)."
        )
    else:
        lines.append("_No Jetson Orin NX 15W latency profiles were found under `--results-dir`._")
    lines.append("")

    # ------------------------------------------------------------------
    # (e) 4-Kernel Speedup & Regression Parity Table
    # ------------------------------------------------------------------
    lines.append("## (e) 4-Kernel Speedup & Regression Parity (`T9/T11/T12` vs `+`)")
    lines.append("")
    k_rows = report["kernel_speedup_parity"]
    if k_rows:
        lines.append(
            "| Platform | Pair | Frames | Retrieval | DSMAC Render | DSMAC Grad+FFT | DSMAC Peaks | Total Mean | Total p95 | Base -> + Mean (s) | Pts Delta | Wrong (Base -> +) | Ans Match | Exact Coord | Max Diff (m) | Parity |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---|---|---:|---|")
        for r in k_rows:
            plat_lbl = "Jetson 15W" if r["platform"] == "jetson" else "GPU"
            b2p = f"{_fmt(r.get('total_base_mean_s'), '', 2)} -> {_fmt(r.get('total_plus_mean_s'), '', 2)}"
            wr = f"{_fmt(r.get('wrong_base'), digits=0)} -> {_fmt(r.get('wrong_plus'), digits=0)}"
            am = f"{r['ans_match']}/{r['n_frames']}" if r.get("ans_match") is not None else "—"
            ec = f"{r['exact_coord']}/{r['n_frames']}" if r.get("exact_coord") is not None else "—"
            lines.append(
                f"| {plat_lbl} | `{r['pair']}` | {r['n_frames']} | {_fmt(r.get('speedup_retrieval'), 'x', 2)} | "
                f"{_fmt(r.get('speedup_dsmac_render'), 'x', 2)} | {_fmt(r.get('speedup_dsmac_grad_fft'), 'x', 2)} | "
                f"{_fmt(r.get('speedup_dsmac_peaks'), 'x', 2)} | {_fmt(r.get('speedup_total_mean'), 'x', 2)} | "
                f"{_fmt(r.get('speedup_total_p95'), 'x', 2)} | {b2p} | {_fmt(r.get('pts_delta'), '', 0, signed=True)} | "
                f"{wr} | {am} | {ec} | {_fmt(r.get('max_coord_diff_m'), '', 4)} | {_fmt(r.get('parity_pass'))} |"
            )
        lines.append("")
        lines.append(
            "**Table explanation:** Paired before-vs-after audit of enabling all four native compiled GPU/C++ acceleration kernels "
            "(`retrieval` cosine+NMS, `dsmac_render` map warp, `dsmac_grad_fft` orientation correlation, and `dsmac_peaks` window NMS). "
            "Speedup ratios (`>1.00x` = faster) are computed on identical matched frames; `Parity` passes only when answer status, "
            "total points, wrong count, and maximum predicted coordinate shift all match within tolerance."
        )
    else:
        lines.append("_No paired base-vs-kernel arms (`T9`/`T9+`, `T11`/`T11+`, `T12`/`T12+`) were found._")
    lines.append("")

    # ------------------------------------------------------------------
    # (f) Cross-Platform GPU vs Jetson Per-Frame Parity Audit
    # ------------------------------------------------------------------
    lines.append("## (f) Cross-Platform GPU vs Jetson Per-Frame Parity Audit")
    lines.append("")
    xp = report["cross_platform_parity"]
    xp_arms = xp["arm_summaries"]
    xp_divs = xp["diverging_frames"]
    if xp_arms:
        lines.append(
            "| Arm | Common Frames | Ans Match | Stage Match | Pts (GPU -> Jetson) | Delta Pts | Wrong (GPU -> Jetson) | Exact Coord | Med / Max Diff (m) | Diverging | Status |"
        )
        lines.append("|---|---:|---:|---:|---|---:|---|---:|---|---:|---|")
        for r in xp_arms:
            n = r["n_common"]
            pts_s = f"{r['pts_gpu']} -> {r['pts_jetson']}"
            wr_s = f"{r['wrong_gpu']} -> {r['wrong_jetson']}"
            cd_s = f"{_fmt(r['coord_diff_med_m'], '', 3)} / {_fmt(r['coord_diff_max_m'], '', 3)}"
            st = "CLEAN" if r["parity_clean"] else "DIFFS"
            lines.append(
                f"| `{r['arm']}` | {n} | {r['ans_match']}/{n} | {r['stage_match']}/{n} | "
                f"{pts_s} | {_fmt(r['pts_delta'], '', 0, signed=True)} | {wr_s} | "
                f"{r['exact_coord_matches']}/{r['both_answered']} | {cd_s} | {r['n_diverging']} | {st} |"
            )
        lines.append("")
        lines.append(
            "**Table explanation:** Frame-by-frame numerical parity audit aligning GPU and Jetson Orin NX 15W outputs strictly by "
            "`filename`. `Ans Match` and `Stage Match` count frames with identical answer/refusal status and identical fine acceptance "
            "stage, `Exact Coord` counts predicted positions differing by `<1e-6 m`, and `Diverging` counts any frame with a status "
            "flip, point delta, stage change, or coordinate offset exceeding the configured tolerance."
        )
        lines.append("")
        if xp_divs:
            shown = xp_divs[:max_parity_rows]
            lines.append(f"### Diverging Frame Details ({len(shown)} of {len(xp_divs)} shown)")
            lines.append("")
            lines.append(
                "| Arm | Filename | Alt (m) | Reason | GPU Stage | Jetson Stage | GPU Err (m) | Jetson Err (m) | Err Diff (m) | Coord Diff (m) | Pts (GPU -> Jet) |"
            )
            lines.append("|---|---|---:|---|---|---|---:|---:|---:|---:|---|")
            for d in shown:
                lines.append(
                    f"| `{d['arm']}` | `{d['filename']}` | {_fmt(d.get('alt_m'), '', 1)} | `{d['reason']}` | "
                    f"`{d['gpu_stage']}` | `{d['jetson_stage']}` | {_fmt(d.get('gpu_err_m'), '', 2)} | "
                    f"{_fmt(d.get('jetson_err_m'), '', 2)} | {_fmt(d.get('err_diff_m'), '', 2, signed=True)} | "
                    f"{_fmt(d.get('coord_diff_m'), '', 3)} | {d['gpu_pts']} -> {d['jetson_pts']} |"
                )
            lines.append("")
            lines.append(
                "**Table explanation:** Lists every individual frame where GPU and Jetson disagreed in answer status, fine cascade "
                "stage, score, or predicted coordinates (`Coord Diff (m)` = geodesic distance between GPU and Jetson estimates), so "
                "platform-specific floating-point drift or kernel discrepancies can be inspected directly. Full unfiltered records "
                "are written to `--out-json`."
            )
        else:
            lines.append("**Parity confirmation:** `0` diverging frames detected across all aligned GPU and Jetson arms.")
    else:
        lines.append("_Cross-platform parity requires matching arm JSONLs on both GPU and Jetson; at least one side is not yet present._")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main Entrypoint
# ---------------------------------------------------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--results-dir", type=Path, required=True, help="Root directory containing GPU and/or Jetson transfer results.")
    ap.add_argument("--gpu-dir", type=Path, default=None, help="Optional explicit GPU results directory.")
    ap.add_argument("--jetson-dir", type=Path, default=None, help="Optional explicit Jetson results directory.")
    ap.add_argument("--out-md", type=Path, default=None, help="Output Markdown report path (default: <results-dir>/dahisar_transfer_summary.md).")
    ap.add_argument("--out-json", type=Path, default=None, help="Output structured JSON path (default: <results-dir>/dahisar_transfer_summary.json).")
    ap.add_argument("--latency-cap-s", type=float, default=30.0, help="Derived latency compliance threshold in seconds (default: 30.0).")
    ap.add_argument("--coord-tol-m", type=float, default=1.0, help="Coordinate parity tolerance in metres for GPU vs Jetson audit (default: 1.0).")
    ap.add_argument("--max-parity-rows", type=int, default=50, help="Max diverging frame rows rendered in Markdown table (full list in JSON).")
    args = ap.parse_args(argv)

    out_md = args.out_md or (args.results_dir / "dahisar_transfer_summary.md")
    out_json = args.out_json or (args.results_dir / "dahisar_transfer_summary.json")

    loaded = discover_and_load(args.results_dir, gpu_dir=args.gpu_dir, jetson_dir=args.jetson_dir)
    report: Dict[str, Any] = {
        "schema_version": "dahisar_transfer_summary_v1",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "results_dir": _redact(str(args.results_dir)),
        "latency_cap_s": float(args.latency_cap_s),
        "coord_tol_m": float(args.coord_tol_m),
        "sources_loaded": loaded["sources_loaded"],
        "hardware": {
            "gpu": loaded["gpu_hw"],
            "jetson": loaded["jetson_hw"],
        },
        "ckpt_sweep": build_ckpt_sweep(loaded, args.latency_cap_s),
        "weight_ablation": build_weight_ablation(loaded, args.latency_cap_s),
        "pipeline_triad": build_pipeline_triad(loaded, args.latency_cap_s),
        "kernel_speedup_parity": build_kernel_speedup_and_parity(loaded),
        "cross_platform_parity": build_cross_platform_parity(loaded, coord_tol_m=args.coord_tol_m),
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    tmp_j = out_json.with_suffix(out_json.suffix + ".part")
    tmp_j.write_text(json.dumps(_safe_json(report), indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    os.replace(tmp_j, out_json)

    md_text = render_markdown(report, max_parity_rows=int(args.max_parity_rows))
    out_md.parent.mkdir(parents=True, exist_ok=True)
    tmp_m = out_md.with_suffix(out_md.suffix + ".part")
    tmp_m.write_text(md_text, encoding="utf-8")
    os.replace(tmp_m, out_md)

    print(
        f"[dahisar-summary] ingested {len(loaded['sources_loaded'])} file(s) -> "
        f"md={_redact(str(out_md))}, json={_redact(str(out_json))}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
