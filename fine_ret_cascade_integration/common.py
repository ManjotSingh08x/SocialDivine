#!/usr/bin/env python3
"""Self-contained shared library for fine_ret_cascade_integration.

Imports cascade selection primitives directly from `coarse-retrieval-explore/fine_retrieval_exp/cascade.py`
(`select_stage1`, `select_stage2_xoftr_with_ratio`, `project_union_cache`, `slice_projected`, `_geom_valid_mask`)
with ZERO runtime dependency on `fine_retrieval_v2/`.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np

INTEGRATION_DIR = Path(__file__).resolve().parent
REPO_ROOT = INTEGRATION_DIR.parent
CRE_ROOT = REPO_ROOT / "coarse-retrieval-explore"
FRE_DIR = CRE_ROOT / "fine_retrieval_exp"
for _p in (
    str(INTEGRATION_DIR),
    str(FRE_DIR),
    str(CRE_ROOT),
    str(CRE_ROOT / "fine_sweep"),
    str(CRE_ROOT / "fine-retrieval-ablation"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cascade import (  # noqa: E402
    _geom_valid_mask,
    project_union_cache,
    select_stage1,
    select_stage2_xoftr,
    select_stage2_xoftr_with_ratio,
    slice_projected,
)

ALT_BANDS = ("<300", "300-800", "800-1200", ">=1200")
ALL_THRS = (15, 20, 25, 30, 40, 60, 80, 100, 120, 150, 180, 220, 260)

# Calibrated Jetson Orin NX 15 W latency constants (ms), anchored to
# coarse-retrieval-explore/fine_match_candidates/RESULTS_splg_breakdown.md & fmc_settings.py
JETSON_COARSE_MS = 6.5
JETSON_QPREP_QFEAT_MS = 70.0
JETSON_DISK_ADAPT_MS = 350.0
JETSON_DISK_NOADAPT_MS = 370.0
JETSON_DISK_UP15_NOADAPT_MS = 400.0
JETSON_XOFTR_FRESH_MS = 709.0
JETSON_XOFTR_REUSE_CROP_MS = 561.0
JETSON_ALIKED_MS = 350.0


@dataclass(frozen=True)
class MergedCascadeConfig:
    """Operating point for Stage 1 -> optional Stage-1 post-check (0 ms) -> Stage 2 (1.5x, k2<=4) -> Stage 3 (XoFTR/ALIKED, k3<=4)."""
    stage1_k: int = 16
    stage1_thr: int = 80
    # Zero-cost Stage-1 pure-logic post-check over already-evaluated stage1_k results (0 ms GPU, 0 MB VRAM)
    s1_b_inside_enabled: bool = False
    s1_b_inside_thr: int = 100
    s1_low_ratio_enabled: bool = False
    s1_low_thr: int = 40
    s1_low_min_ratio: float = 2.0
    # Stage 2: same-model 1.5x full-9-layer fallback (strictly k2 <= 4 for deployment)
    stage2_enabled: bool = False
    stage2_k: int = 4
    stage2_thr: int = 80
    stage2_rank_mode: str = "coarse_top4"   # "coarse_top4" | "inlier_top4"
    # Stage 3: cross-paradigm fallback (XoFTR or ALIKED, strictly k3 <= 4)
    stage3_enabled: bool = False
    stage3_k: int = 4
    stage3_thr: int = 25
    stage3_min_ratio: float = 1.4
    stage3_mode: str = "ratio_gated"        # "ratio_gated" | "first_accepted"
    stage3_rank_mode: str = "coarse_top4"   # "coarse_top4" | "inlier_top4"
    stage3_ratio_spatial_dedup: bool = False


def clopper_pearson_upper95(k: int, n: int) -> float:
    """Exact one-sided 95% Clopper-Pearson upper confidence bound on binomial proportion k/n.

    Example: k=0, n=38 -> 1 - 0.05**(1/38) = 0.0758 (7.58%, ~8% upper bound).
    Pure-Python exact binomial CDF bisection (zero external dependencies).
    """
    if n <= 0:
        return 1.0
    if k >= n:
        return 1.0
    if k <= 0:
        return 1.0 - (0.05 ** (1.0 / float(n)))

    def _binom_cdf(p: float) -> float:
        # P(X <= k | n, p) computed stably via log-probabilities
        lp, lq = math.log(p), math.log(1.0 - p)
        tot = 0.0
        for i in range(k + 1):
            lc = math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1)
            tot += math.exp(lc + i * lp + (n - i) * lq)
        return tot

    lo, hi = float(k) / float(n), 1.0 - 1e-15
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _binom_cdf(mid) > 0.05:
            lo = mid
        else:
            hi = mid
    return hi


def half_tile_sep_m(alt: float, cam_fx: float) -> float:
    """Half of one 256-pixel retrieval tile at the frame's ground scale (metres)."""
    return 128.0 * max(float(alt), 100.0) / max(float(cam_fx), 1.0)


@dataclass(frozen=True)
class CascadeDecision:
    answered: bool
    stage: str              # "stage1" | "stage1_b_inside" | "stage1_low_ratio" | "stage2_up15" | "stage3_xoftr" | "stage3_aliked" | "rejected"
    cand_index: int         # 0-based rank index within stage candidate list (-1 if rejected)
    union_row: int          # union row index into L["pos"] (-1 if rejected / live mode)
    inliers: int
    est_lat: float
    est_lon: float
    n_s1_eval: int = 0
    n_s2_eval: int = 0
    n_s3_eval: int = 0
    top1_top2_ratio: float = float("nan")


# ---------------------------------------------------------------------------
# Self-contained harness loading & I/O utilities
# ---------------------------------------------------------------------------

def _load_mods() -> dict[str, Any]:
    import exp  # noqa: E402
    import live  # noqa: E402
    import run as R  # noqa: E402
    import fine_matchers as FM  # noqa: E402
    import milestone_eval as ME  # noqa: E402
    from cre.vendor import geo, query as vquery  # noqa: E402
    from fine_match_candidates import geometry as FMG  # noqa: E402
    return {
        "repo": REPO_ROOT, "cre": CRE_ROOT, "fre": FRE_DIR,
        "exp": exp, "A": exp.A, "MS": exp.MS, "SC": exp.MS.SC,
        "live": live, "R": R, "FM": FM, "ME": ME,
        "geo": geo, "vquery": vquery, "FMG": FMG,
    }


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def atomic_write_json(path: Path, obj: Mapping[str, Any]) -> None:
    atomic_write_text(path, json.dumps(obj, indent=2, default=str))


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def paired_bootstrap_frame_diff(
    pts_a: np.ndarray, pts_b: np.ndarray, n_boot: int = 2000, seed: int = 42
) -> dict[str, float]:
    """Paired bootstrap over frames (mean points across the two coarse lists per frame)."""
    diff = np.asarray(pts_a, dtype=np.float64) - np.asarray(pts_b, dtype=np.float64)
    n = len(diff)
    if n == 0:
        return {"mean": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0, "p_ge0": 0.5}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "mean": round(float(diff.mean()), 3),
        "ci95_lo": round(float(lo), 3),
        "ci95_hi": round(float(hi), 3),
        "p_ge0": round(float((means >= 0.0).mean()), 4),
    }


def _funnel_from_cache(mods, arm: str, split: str, margin: str, setting: int, out_csv: Path) -> dict[str, Any]:
    """Read true-tile verified inlier coverage (inl_gt12 > 0) directly from cached .npz files (0 GPU cost)."""
    import pandas as pd

    A, MS = mods["A"], mods["MS"]
    rows = []
    for ctx, _ in MS.frames(split):
        fid = str(ctx["frame_id"])
        p = A.cache_file(split, arm, margin, setting, fid)
        if not os.path.exists(p):
            continue
        Z = MS.load_npz(p)
        fj = Z.get("funnel")
        if fj is None:
            continue
        tr = json.loads(str(fj)).get("truth")
        if not tr:
            continue
        rows.append({"arm": arm, "frame_id": fid, "group": MS.GROUPS[ctx["band"]], **tr})
    df = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    if not df.empty:
        df.to_csv(out_csv, index=False)

    n = len(df)
    nz = int((df["inl_gt12"] > 0).sum()) if (n and "inl_gt12" in df) else 0
    ge30 = int((df["inl_gt12"] >= 30).sum()) if (n and "inl_gt12" in df) else 0
    by_band: dict[str, Any] = {}
    for b in ALT_BANDS:
        sub = df[df["group"] == b] if n else df
        nb = len(sub)
        if nb == 0:
            continue
        nzb = int((sub["inl_gt12"] > 0).sum())
        ge30b = int((sub["inl_gt12"] >= 30).sum())
        by_band[b] = {
            "n": nb,
            "nonzero_cnt": nzb,
            "nonzero_pct": round(100.0 * nzb / nb, 1),
            "ge30_cnt": ge30b,
            "ge30_pct": round(100.0 * ge30b / nb, 1),
            "med_inl_gt12": round(float(sub["inl_gt12"].median()), 1),
        }
    return {
        "n_paired": n,
        "nonzero_cnt": nz,
        "nonzero_pct": round(100.0 * nz / max(n, 1), 1),
        "ge30_cnt": ge30,
        "ge30_pct": round(100.0 * ge30 / max(n, 1), 1),
        "med_inl_gt12": round(float(df["inl_gt12"].median()), 1) if (n and "inl_gt12" in df) else 0.0,
        "by_band": by_band,
    }


# ---------------------------------------------------------------------------
# Cascade decision wrappers built directly atop fine_retrieval_exp/cascade.py
# ---------------------------------------------------------------------------

def rank_candidates_by_s1_inliers(
    sub1: Optional[Mapping[str, np.ndarray]],
    sel_s1: Sequence[int],
    k_out: int = 4,
) -> np.ndarray:
    """Order Stage-1 candidates by descending Stage-1 inlier count, tie-broken by coarse rank."""
    arr = np.asarray(sel_s1, dtype=np.int64)
    if len(arr) == 0 or k_out <= 0:
        return np.empty(0, dtype=np.int64)
    if sub1 is None:
        return arr[: min(int(k_out), len(arr))]
    inliers = np.asarray(sub1["inliers"], dtype=np.int64)
    fail = np.asarray(sub1["fail"], dtype=np.int64)
    n = min(len(arr), len(inliers))
    eff_inl = np.where(fail[:n] >= 0, np.maximum(inliers[:n], 0), 0)
    order = sorted(range(n), key=lambda i: (-int(eff_inl[i]), i))
    return arr[order[: min(int(k_out), n)]]


def select_stage1_postcheck(
    sub1: Mapping[str, np.ndarray],
    sel_s1: Sequence[int],
    k_cap: int = 16,
    *,
    b_inside_enabled: bool = True,
    b_inside_thr: int = 100,
    low_ratio_enabled: bool = True,
    low_thr: int = 40,
    low_min_ratio: float = 2.0,
) -> Optional[CascadeDecision]:
    """Zero-cost pure-logic rescue over ALREADY-EVALUATED Stage-1 results (0 ms GPU, 0 MB VRAM).

    1. B_INSIDE rescue: accepts `fail == 8` (only B_INSIDE failed; scale/rot/prior passed) when
       `inliers >= b_inside_thr` (default 100), choosing highest inliers (tie-broken by coarse rank).
    2. Ratio-gated lower threshold: accepts highest geometrically-valid (`(fail & ~1) == 0`) candidate
       when `inliers >= low_thr` (default 40) AND `best_valid / max(1, runner_up_valid) >= low_min_ratio` (2.0).
    """
    n1 = min(int(k_cap), len(sel_s1), len(sub1["inliers"]))
    if n1 <= 0:
        return None
    s1_arr = np.asarray(sel_s1, dtype=np.int64)[:n1]

    if b_inside_enabled:
        fail = np.asarray(sub1["fail"][:n1], dtype=np.int64)
        inl = np.asarray(sub1["inliers"][:n1], dtype=np.float64)
        lat = np.asarray(sub1["est_lat"][:n1], dtype=np.float64)
        lon = np.asarray(sub1["est_lon"][:n1], dtype=np.float64)
        b_inside_mask = (
            np.isfinite(lat) & np.isfinite(lon)
            & (np.abs(lat) <= 90.0) & (np.abs(lon) <= 180.0)
            & np.isfinite(inl)
            & (fail >= 0)
            & ((fail & ~9) == 0)
            & ((fail & 8) != 0)
            & (inl >= float(b_inside_thr))
        )
        idxs = np.flatnonzero(b_inside_mask)
        if len(idxs) > 0:
            best_i = max((int(i) for i in idxs), key=lambda i: (int(inl[i]), -i))
            return CascadeDecision(
                answered=True,
                stage="stage1_b_inside",
                cand_index=best_i,
                union_row=int(s1_arr[best_i]),
                inliers=int(inl[best_i]),
                est_lat=float(lat[best_i]),
                est_lon=float(lon[best_i]),
                n_s1_eval=n1,
            )

    if low_ratio_enabled:
        d_low, ratio = select_stage2_xoftr_with_ratio(
            sub1, k_cap=n1, thr=int(low_thr), min_ratio=float(low_min_ratio)
        )
        if d_low is not None:
            return CascadeDecision(
                answered=True,
                stage="stage1_low_ratio",
                cand_index=d_low.cand_index,
                union_row=int(s1_arr[d_low.cand_index]),
                inliers=d_low.inliers,
                est_lat=d_low.est_lat,
                est_lon=d_low.est_lon,
                n_s1_eval=n1,
                top1_top2_ratio=ratio,
            )

    return None


def decide_merged(
    z1: Optional[Mapping[str, Any]],
    z2: Optional[Mapping[str, Any]],
    z3: Optional[Mapping[str, Any]],
    n_union: int,
    sel_s1: Sequence[int],
    sel_s2: Sequence[int],
    sel_s3: Sequence[int],
    cfg: MergedCascadeConfig = MergedCascadeConfig(),
    stage3_label: str = "stage3_xoftr",
    min_sep_m: float = 0.0,
) -> CascadeDecision:
    """Strict sequential Stage 1 -> optional Stage-1 post-check (0 ms) -> Stage 2 (1.5x) -> Stage 3 (XoFTR/ALIKED)
    delegating directly to `fine_retrieval_exp/cascade.py` selection primitives."""
    # Stage 1: first_accepted over top stage1_k
    s1_arr = np.asarray(sel_s1, dtype=np.int64)
    n1_cap = min(int(cfg.stage1_k), len(s1_arr))
    sub1 = None
    if n1_cap > 0 and z1 is not None:
        sub1 = slice_projected(project_union_cache(z1, n_union), s1_arr[:n1_cap])
        d1 = select_stage1(sub1, k_cap=n1_cap, thr=cfg.stage1_thr)
        if d1 is not None:
            return CascadeDecision(
                answered=True,
                stage="stage1",
                cand_index=d1.cand_index,
                union_row=int(s1_arr[d1.cand_index]),
                inliers=d1.inliers,
                est_lat=d1.est_lat,
                est_lon=d1.est_lon,
                n_s1_eval=d1.cand_index + 1,
            )

        # Zero-cost Stage-1 pure-logic post-check over the exact same n1_cap results (0 ms GPU)
        if cfg.s1_b_inside_enabled or cfg.s1_low_ratio_enabled:
            d_pc = select_stage1_postcheck(
                sub1, s1_arr[:n1_cap], k_cap=n1_cap,
                b_inside_enabled=cfg.s1_b_inside_enabled, b_inside_thr=cfg.s1_b_inside_thr,
                low_ratio_enabled=cfg.s1_low_ratio_enabled, low_thr=cfg.s1_low_thr, low_min_ratio=cfg.s1_low_min_ratio,
            )
            if d_pc is not None:
                return d_pc

    # Stage 2: same-model 1.5x full-9-layer fallback (only if ALL Stage-1 + post-check fail)
    n2_eval = 0
    if cfg.stage2_enabled and z2 is not None:
        if cfg.stage2_rank_mode == "inlier_top4" and sub1 is not None:
            s2_arr = rank_candidates_by_s1_inliers(sub1, s1_arr[:n1_cap], k_out=int(cfg.stage2_k))
        else:
            s2_arr = np.asarray(sel_s2, dtype=np.int64)[: int(cfg.stage2_k)]
        n2_cap = min(int(cfg.stage2_k), len(s2_arr))
        if n2_cap > 0:
            sub2 = slice_projected(project_union_cache(z2, n_union), s2_arr[:n2_cap])
            d2 = select_stage1(sub2, k_cap=n2_cap, thr=cfg.stage2_thr)
            if d2 is not None:
                return CascadeDecision(
                    answered=True,
                    stage="stage2_up15",
                    cand_index=d2.cand_index,
                    union_row=int(s2_arr[d2.cand_index]),
                    inliers=d2.inliers,
                    est_lat=d2.est_lat,
                    est_lon=d2.est_lon,
                    n_s1_eval=n1_cap,
                    n_s2_eval=d2.cand_index + 1,
                )
            n2_eval = n2_cap

    # Stage 3: cross-paradigm fallback (XoFTR or ALIKED) strictly on top stage3_k
    n3_eval = 0
    ratio = float("nan")
    if cfg.stage3_enabled and z3 is not None:
        if cfg.stage3_rank_mode == "inlier_top4" and sub1 is not None:
            s3_arr = rank_candidates_by_s1_inliers(sub1, s1_arr[:n1_cap], k_out=int(cfg.stage3_k))
        else:
            s3_arr = np.asarray(sel_s3, dtype=np.int64)[: int(cfg.stage3_k)]
        n3_cap = min(int(cfg.stage3_k), len(s3_arr))
        if n3_cap > 0:
            sub3 = slice_projected(project_union_cache(z3, n_union), s3_arr[:n3_cap])
            if cfg.stage3_mode == "first_accepted":
                d3 = select_stage1(sub3, k_cap=n3_cap, thr=cfg.stage3_thr)
                n3_eval = (d3.cand_index + 1) if d3 is not None else n3_cap
            else:
                sep_eff = float(min_sep_m) if cfg.stage3_ratio_spatial_dedup else 0.0
                d3, ratio = select_stage2_xoftr_with_ratio(
                    sub3, k_cap=n3_cap, thr=cfg.stage3_thr, min_ratio=cfg.stage3_min_ratio, min_sep_m=sep_eff
                )
                n3_eval = n3_cap
            if d3 is not None:
                return CascadeDecision(
                    answered=True,
                    stage=stage3_label,
                    cand_index=d3.cand_index,
                    union_row=int(s3_arr[d3.cand_index]),
                    inliers=d3.inliers,
                    est_lat=d3.est_lat,
                    est_lon=d3.est_lon,
                    n_s1_eval=n1_cap,
                    n_s2_eval=n2_eval,
                    n_s3_eval=n3_eval,
                    top1_top2_ratio=ratio,
                )

    return CascadeDecision(
        answered=False,
        stage="rejected",
        cand_index=-1,
        union_row=-1,
        inliers=0,
        est_lat=float("nan"),
        est_lon=float("nan"),
        n_s1_eval=n1_cap,
        n_s2_eval=n2_eval,
        n_s3_eval=n3_eval,
        top1_top2_ratio=ratio,
    )


def run_live_merged_cascade(
    candidates: Sequence[Any],
    eval_s1_one: Callable[[Any], Mapping[str, Any]],
    eval_s2_one: Optional[Callable[[Any], Mapping[str, Any]]] = None,
    eval_s3_batch: Optional[Callable[[Sequence[Any]], Mapping[str, np.ndarray]]] = None,
    eval_refine_one: Optional[Callable[[float, float], Optional[Mapping[str, Any]]]] = None,
    cfg: MergedCascadeConfig = MergedCascadeConfig(),
    refine_thr: int = 60,
    refine_stages: Sequence[str] = ("stage1", "stage1_b_inside", "stage1_low_ratio"),
    stage3_label: str = "stage3_xoftr",
    min_sep_m: float = 0.0,
) -> CascadeDecision:
    """Live fail-fast Jetson wrapper delegating geometric gating & ratio logic to `cascade.py`."""
    dec: Optional[CascadeDecision] = None

    # Stage 1
    n1 = min(int(cfg.stage1_k), len(candidates))
    s1_fail, s1_inl, s1_lat, s1_lon = [], [], [], []
    for i in range(n1):
        r = eval_s1_one(candidates[i])
        s1_fail.append(int(r["fail"]))
        s1_inl.append(int(r["inliers"]))
        s1_lat.append(float(r["est_lat"]))
        s1_lon.append(float(r["est_lon"]))
        ok = _geom_valid_mask(
            np.array([r["fail"]]), np.array([r["inliers"]]),
            np.array([r["est_lat"]]), np.array([r["est_lon"]]),
        )[0] and (float(r["inliers"]) >= float(cfg.stage1_thr))
        if bool(ok):
            dec = CascadeDecision(
                answered=True, stage="stage1", cand_index=i, union_row=-1,
                inliers=int(r["inliers"]), est_lat=float(r["est_lat"]), est_lon=float(r["est_lon"]),
                n_s1_eval=i + 1,
            )
            break

    sub1_live = {
        "fail": np.asarray(s1_fail, dtype=np.int32),
        "inliers": np.asarray(s1_inl, dtype=np.int32),
        "est_lat": np.asarray(s1_lat, dtype=np.float64),
        "est_lon": np.asarray(s1_lon, dtype=np.float64),
    }

    # Zero-cost Stage-1 pure-logic post-check over already-evaluated n1 candidates (0 ms GPU)
    if dec is None and n1 > 0 and (cfg.s1_b_inside_enabled or cfg.s1_low_ratio_enabled):
        d_pc = select_stage1_postcheck(
            sub1_live, list(range(n1)), k_cap=n1,
            b_inside_enabled=cfg.s1_b_inside_enabled, b_inside_thr=cfg.s1_b_inside_thr,
            low_ratio_enabled=cfg.s1_low_ratio_enabled, low_thr=cfg.s1_low_thr, low_min_ratio=cfg.s1_low_min_ratio,
        )
        if d_pc is not None:
            dec = CascadeDecision(
                answered=True, stage=d_pc.stage, cand_index=d_pc.cand_index, union_row=-1,
                inliers=d_pc.inliers, est_lat=d_pc.est_lat, est_lon=d_pc.est_lon,
                n_s1_eval=n1, top1_top2_ratio=d_pc.top1_top2_ratio,
            )

    def _select_fb_cands(k_out: int, rank_mode: str) -> list[Any]:
        if rank_mode == "inlier_top4" and n1 > 0:
            idxs = rank_candidates_by_s1_inliers(sub1_live, list(range(n1)), k_out=k_out).tolist()
            return [candidates[i] for i in idxs]
        return list(candidates[: min(int(k_out), len(candidates))])

    # Stage 2 (skipped completely if stage2_enabled=False, e.g. T5)
    n2 = 0
    if dec is None and cfg.stage2_enabled and eval_s2_one is not None:
        cands2 = _select_fb_cands(cfg.stage2_k, cfg.stage2_rank_mode)
        for i, cand in enumerate(cands2):
            n2 = i + 1
            r = eval_s2_one(cand)
            ok = _geom_valid_mask(
                np.array([r["fail"]]), np.array([r["inliers"]]),
                np.array([r["est_lat"]]), np.array([r["est_lon"]]),
            )[0] and (float(r["inliers"]) >= float(cfg.stage2_thr))
            if bool(ok):
                dec = CascadeDecision(
                    answered=True, stage="stage2_up15", cand_index=i, union_row=-1,
                    inliers=int(r["inliers"]), est_lat=float(r["est_lat"]), est_lon=float(r["est_lon"]),
                    n_s1_eval=n1, n_s2_eval=n2,
                )
                break

    # Stage 3 (XoFTR or ALIKED, strictly top stage3_k)
    n3 = 0
    ratio = float("nan")
    if dec is None and cfg.stage3_enabled and eval_s3_batch is not None:
        top_fb = _select_fb_cands(cfg.stage3_k, cfg.stage3_rank_mode)
        if top_fb:
            z3 = eval_s3_batch(top_fb)
            if cfg.stage3_mode == "first_accepted":
                d3 = select_stage1(z3, k_cap=len(top_fb), thr=cfg.stage3_thr)
                n3 = (d3.cand_index + 1) if d3 is not None else len(top_fb)
            else:
                sep_eff = float(min_sep_m) if cfg.stage3_ratio_spatial_dedup else 0.0
                d3, ratio = select_stage2_xoftr_with_ratio(
                    z3, k_cap=len(top_fb), thr=cfg.stage3_thr, min_ratio=cfg.stage3_min_ratio, min_sep_m=sep_eff
                )
                n3 = len(top_fb)
            if d3 is not None:
                dec = CascadeDecision(
                    answered=True, stage=stage3_label, cand_index=d3.cand_index, union_row=-1,
                    inliers=d3.inliers, est_lat=d3.est_lat, est_lon=d3.est_lon,
                    n_s1_eval=n1, n_s2_eval=n2, n_s3_eval=n3, top1_top2_ratio=ratio,
                )

    if dec is None:
        return CascadeDecision(
            answered=False, stage="rejected", cand_index=-1, union_row=-1,
            inliers=0, est_lat=float("nan"), est_lon=float("nan"),
            n_s1_eval=n1, n_s2_eval=n2, n_s3_eval=n3, top1_top2_ratio=ratio,
        )

    # Optional single-candidate tight-crop nadir refinement
    if eval_refine_one is not None and dec.stage in set(refine_stages):
        rr = eval_refine_one(dec.est_lat, dec.est_lon)
        if rr is not None:
            ref_ok = _geom_valid_mask(
                np.array([rr["fail"]]), np.array([rr["inliers"]]),
                np.array([rr["est_lat"]]), np.array([rr["est_lon"]]),
            )[0] and (float(rr["inliers"]) >= float(refine_thr))
            if bool(ref_ok):
                dec = CascadeDecision(
                    answered=True, stage=dec.stage, cand_index=dec.cand_index, union_row=dec.union_row,
                    inliers=int(rr["inliers"]), est_lat=float(rr["est_lat"]), est_lon=float(rr["est_lon"]),
                    n_s1_eval=dec.n_s1_eval, n_s2_eval=dec.n_s2_eval, n_s3_eval=dec.n_s3_eval,
                    top1_top2_ratio=dec.top1_top2_ratio,
                )
    return dec


# ---------------------------------------------------------------------------
# Calibrated Jetson Orin NX 15 W Latency & Unified RAM Model
# ---------------------------------------------------------------------------

def compute_jetson_latency(
    decisions: Sequence[CascadeDecision],
    cfg: MergedCascadeConfig,
    *,
    s1_adaptive: bool = True,
    refine_enabled: bool = False,
    refine_stages: Sequence[str] = ("stage1",),
    stage3_kind: str = "xoftr",   # "xoftr" | "aliked"
) -> dict[str, Any]:
    """Deterministic calibrated Jetson Orin NX 15 W latency (s) and unified RAM (MB)."""
    t_fixed = (JETSON_COARSE_MS + JETSON_QPREP_QFEAT_MS) / 1000.0
    t_s1 = (JETSON_DISK_ADAPT_MS if s1_adaptive else JETSON_DISK_NOADAPT_MS) / 1000.0
    t_s2 = JETSON_DISK_UP15_NOADAPT_MS / 1000.0
    t_s3 = (JETSON_ALIKED_MS if stage3_kind == "aliked" else JETSON_XOFTR_FRESH_MS) / 1000.0
    t_s3_reuse = (JETSON_ALIKED_MS if stage3_kind == "aliked" else JETSON_XOFTR_REUSE_CROP_MS) / 1000.0
    ref_set = set(refine_stages)

    run_times = []
    for d in decisions:
        t = t_fixed + d.n_s1_eval * t_s1 + d.n_s2_eval * t_s2 + d.n_s3_eval * t_s3
        if refine_enabled and d.answered and d.stage in ref_set:
            t += t_s1
        run_times.append(t)

    arr = np.asarray(run_times, dtype=np.float64) if run_times else np.array([t_fixed])
    t_worst = (
        t_fixed
        + cfg.stage1_k * t_s1
        + (cfg.stage2_k * t_s2 if cfg.stage2_enabled else 0.0)
        + (cfg.stage3_k * t_s3 if cfg.stage3_enabled else 0.0)
    )
    t_worst_reuse = (
        t_fixed
        + cfg.stage1_k * t_s1
        + (cfg.stage2_k * t_s2 if cfg.stage2_enabled else 0.0)
        + (cfg.stage3_k * t_s3_reuse if cfg.stage3_enabled else 0.0)
    )
    extra_w = (55.0 if stage3_kind == "aliked" else 43.0) if cfg.stage3_enabled else 0.0
    extra_ram = (500.0 if stage3_kind == "aliked" else 550.0) if cfg.stage3_enabled else 0.0
    return {
        "amortized_mean_s": round(float(arr.mean()), 3),
        "amortized_p95_s": round(float(np.percentile(arr, 95)), 3),
        "worst_case_fresh_s": round(float(t_worst), 3),
        "worst_case_reuse_crops_s": round(float(t_worst_reuse), 3),
        "weights_mb": round(49.0 + extra_w, 1),
        "peak_ram_mb": round(600.0 + extra_ram, 1),
        "within_24s_deadline": bool(t_worst < 24.0),
    }


# ---------------------------------------------------------------------------
# Distractor Stress Test & Deterministic 5-Fold Frame-Level Cross-Validation
# ---------------------------------------------------------------------------

def eval_distractor_stress(
    records: Sequence[Mapping[str, Any]],
    thr: int = 25,
    min_ratio: float = 1.4,
    k_cap: int = 4,
    mode: str = "ratio_gated",
    spatial_dedup: bool = False,
) -> dict[str, Any]:
    """Strict no-GT-in-top-k distractor stress test over all tuning runs, reporting exact 95% Clopper-Pearson upper bounds."""
    n_total, n_any, n_wrong = 0, 0, 0
    ratios_true, ratios_dist = [], []
    n_nv_true, n_nv_dist = 0, 0

    for rec in records:
        sel4 = list(rec["sel4"])[:k_cap]
        truth_row = rec["truth_row"]
        is_dist = (truth_row is None) or (int(truth_row) not in set(int(x) for x in sel4))
        sub = slice_projected(rec["proj_z3"], sel4)
        sep_eff = float(rec.get("half_tile_m", 0.0)) if spatial_dedup else 0.0
        if mode == "first_accepted":
            dec = select_stage1(sub, k_cap=len(sel4), thr=thr)
            ratio = float("nan")
        else:
            dec, ratio = select_stage2_xoftr_with_ratio(
                sub, k_cap=len(sel4), thr=thr, min_ratio=min_ratio, min_sep_m=sep_eff
            )

        if is_dist:
            n_total += 1
            if math.isfinite(ratio):
                ratios_dist.append(float(ratio))
            else:
                n_nv_dist += 1
            if dec is not None:
                n_any += 1
                err_m = float(rec["err_fn"](dec.est_lat, dec.est_lon))
                if err_m > 8.0 * float(rec["sigma_m"]):
                    n_wrong += 1
        else:
            if math.isfinite(ratio):
                ratios_true.append(float(ratio))
            else:
                n_nv_true += 1

    return {
        "mode": mode,
        "spatial_dedup": bool(spatial_dedup),
        "thr": int(thr),
        "min_ratio": float(min_ratio),
        "n_no_gt_in_top4": n_total,
        "distractor_any_accept": n_any,
        "distractor_wrong_accept": n_wrong,
        "distractor_any_ub95_pct": round(100.0 * clopper_pearson_upper95(n_any, n_total), 2),
        "distractor_wrong_ub95_pct": round(100.0 * clopper_pearson_upper95(n_wrong, n_total), 2),
        "ratios_true_top4": ratios_true,
        "ratios_distractor_top4": ratios_dist,
        "n_no_valid_true_top4": n_nv_true,
        "n_no_valid_distractor_top4": n_nv_dist,
    }


def eval_cv5(
    frame_runs: Sequence[Mapping[str, Any]],
    thr_grid: Sequence[int] = (25, 30, 35),
    ratio_grid: Sequence[float] = (1.3, 1.4, 1.5),
    k_cap: int = 4,
    mode: str = "ratio_gated",
    spatial_dedup: bool = False,
) -> dict[str, Any]:
    """Deterministic 5-fold frame-level CV (`fold = frame_index % 5`) for fallback hyperparameters."""
    sorted_frames = sorted(frame_runs, key=lambda r: str(r["frame_id"]))
    n_f = len(sorted_frames)
    pairs = [(int(t), 0.0) for t in thr_grid] if mode == "first_accepted" else [
        (int(t), float(r)) for t in thr_grid for r in ratio_grid
    ]

    pre: list[dict[tuple[int, float], tuple[list[float], list[int]]]] = []
    base_pts_all: list[float] = []
    base_wr_all: list[int] = []
    for fr in sorted_frames:
        for run in fr["runs"]:
            base_pts_all.append(float(run["base_pts"]))
            base_wr_all.append(int(bool(run["base_wrong"])))
        fmap: dict[tuple[int, float], tuple[list[float], list[int]]] = {}
        for t, mr in pairs:
            ps, ws = [], []
            for run in fr["runs"]:
                if run["base_answered"]:
                    ps.append(float(run["base_pts"]))
                    ws.append(int(bool(run["base_wrong"])))
                else:
                    sel4 = list(run["sel4"])[:k_cap]
                    sub = slice_projected(run["proj_z3"], sel4)
                    sep_eff = float(run.get("half_tile_m", 0.0)) if spatial_dedup else 0.0
                    if mode == "first_accepted":
                        dec = select_stage1(sub, k_cap=len(sel4), thr=t)
                    else:
                        dec = select_stage2_xoftr(sub, k_cap=len(sel4), thr=t, min_ratio=mr, min_sep_m=sep_eff)
                    if dec is None:
                        ps.append(0.0); ws.append(0)
                    else:
                        pt, wr = run["pts_fn"](dec.est_lat, dec.est_lon)
                        ps.append(float(pt)); ws.append(int(bool(wr)))
            fmap[(t, mr)] = (ps, ws)
        pre.append(fmap)

    oof_pts, oof_wr, fold_choices = [], [], []
    for fold in range(5):
        val_idx = [i for i in range(n_f) if i % 5 == fold]
        tr_idx = [i for i in range(n_f) if i % 5 != fold]
        base_tr_wr = sum(int(bool(run["base_wrong"])) for i in tr_idx for run in sorted_frames[i]["runs"])
        cands = []
        for t, mr in pairs:
            tr_ps = [p for i in tr_idx for p in pre[i][(t, mr)][0]]
            tr_ws = sum(w for i in tr_idx for w in pre[i][(t, mr)][1])
            if tr_ws <= base_tr_wr:
                cands.append((round(float(np.mean(tr_ps)), 9), mr, t))
        if cands:
            _, best_mr, best_t = max(cands)
        else:
            best_t = max(thr_grid)
            best_mr = 0.0 if mode == "first_accepted" else max(ratio_grid)
        fold_choices.append({"fold": fold, "thr": int(best_t), "min_ratio": float(best_mr)})
        for i in val_idx:
            ps, ws = pre[i][(best_t, best_mr)]
            oof_pts.extend(ps); oof_wr.extend(ws)

    base_mean = float(np.mean(base_pts_all)) if base_pts_all else 0.0
    oof_mean = float(np.mean(oof_pts)) if oof_pts else 0.0
    base_wr_cnt = sum(base_wr_all)
    oof_wr_cnt = sum(oof_wr)
    return {
        "mode": mode,
        "base_avg_pts": round(base_mean, 3),
        "oof_avg_pts": round(oof_mean, 3),
        "oof_delta": round(oof_mean - base_mean, 3),
        "base_wrong_cnt": int(base_wr_cnt),
        "oof_wrong_cnt": int(oof_wr_cnt),
        "oof_new_wrong": int(oof_wr_cnt - base_wr_cnt),
        "oof_wrong_pct": round(100.0 * oof_wr_cnt / max(1, len(oof_wr)), 2),
        "fold_choices": fold_choices,
        "passes_cv_gate": bool((oof_mean > base_mean) and (oof_wr_cnt <= base_wr_cnt)),
    }


# ---------------------------------------------------------------------------
# Manifest Integrity & Hard Latency Cap Verification
# ---------------------------------------------------------------------------

def compute_manifest_sha256(manifest: Mapping[str, Any]) -> str:
    payload = {k: v for k, v in manifest.items() if k != "manifest_sha256"}
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def enforce_fallback_latency_cap(manifest: Mapping[str, Any]) -> None:
    """Enforce hard Jetson budget rule: when Stage 1 runs 16 candidates, all fallback k <= 4."""
    t1 = manifest.get("T1", {})
    if int(t1.get("stage1_k", 16)) >= 16:
        for sec, key in (("T3", "stage2_k"), ("T4", "fallback_k"), ("T5", "fallback_k"), ("T6_aliked", "fallback_k")):
            blk = manifest.get(sec, {})
            if blk.get("enabled") and int(blk.get(key, 0)) > 4:
                raise SystemExit(f"Jetson latency rule violated: {sec}.{key}={blk.get(key)} > 4 when stage1_k={t1.get('stage1_k')}")


def verify_manifest(manifest_path: str, allow_test: bool) -> dict[str, Any]:
    if not allow_test:
        raise SystemExit(2)
    try:
        with open(manifest_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except OSError as exc:
        raise SystemExit(f"missing or unreadable manifest {manifest_path}: {exc}") from exc
    expected = str(data.get("manifest_sha256", ""))
    actual = compute_manifest_sha256(data)
    if not expected or expected != actual:
        raise SystemExit(f"manifest SHA-256 mismatch for {manifest_path}: expected={expected!r} actual={actual!r}")
    enforce_fallback_latency_cap(data)
    return data


# ---------------------------------------------------------------------------
# Arm Registration, Subset Caching, Tight-Crop Refinement & Split Evaluation
# ---------------------------------------------------------------------------

def register_mp_disk(
    mods,
    arm: str,
    ckpt: str,
    *,
    disk_weights: str = "epipolar",
    upsample: float = 1.0,
    adaptive: bool = True,
    fp16: bool = True,
    subpixel: bool = False,
    max_kp: int = 2048,
) -> str:
    A = mods["A"]
    inner = f"fre|disk|official|{ckpt}"
    sets = [
        A.St(
            ov={"match_upsample": float(upsample)},
            kw={
                "adaptive": bool(adaptive),
                "max_kp": int(max_kp),
                "fp16": bool(fp16),
                "subpixel": bool(subpixel),
                "disk_weights": str(disk_weights),
            },
        )
    ]
    A.ARMS[arm] = (inner, sets, f"merged {arm}")
    A.ARM_DOCS[arm] = ("fine_ret_cascade_integration", "", "", "", "")
    return arm


def ensure_arm_cached(mods, arm: str, split: str, margin: str = "m0.10", setting: int = 0) -> None:
    mods["A"].run(split, [arm], [margin], settings={arm: [setting]}, log=print, allow_test=(split == "test"))


def load_split_caches(mods, split: str, arm: str, margin: str = "m0.10", setting: int = 0) -> dict[str, dict[str, Any]]:
    A, MS = mods["A"], mods["MS"]
    out = {}
    for ctx, _ in MS.frames(split):
        fid = str(ctx["frame_id"])
        p = A.cache_file(split, arm, margin, setting, fid)
        if os.path.exists(p):
            out[fid] = MS.load_npz(p)
    return out


def ensure_subset_matcher_cached(
    mods,
    arm: str,
    inner: str,
    kw: dict[str, Any],
    split: str,
    margin: str,
    top_k_union: int = 4,
    frame_ids: Optional[Sequence[str]] = None,
) -> None:
    """Cache XoFTR or ALIKED strictly on the union of top-`top_k_union` candidates per frame."""
    import torch

    A, MS, SC, live, R, vquery, vgeo = (
        mods["A"], mods["MS"], mods["SC"], mods["live"], mods["R"], mods["vquery"], mods["geo"]
    )
    fr = MS.frames(split, frame_ids=list(frame_ids) if frame_ids is not None else None)
    todo = []
    for ctx, L in fr:
        fid = str(ctx["frame_id"])
        out_p = A.cache_file(split, arm, margin, 0, fid)
        if not os.path.exists(out_p):
            todo.append((ctx, L, out_p))
    if not todo:
        print(f"[{arm}] all {len(fr)} frames already cached on {split} ({margin})", flush=True)
        return

    print(f"[{arm}] caching {len(todo)}/{len(fr)} frames on {split} ({margin}, top-{top_k_union} union)...", flush=True)
    m = A.get_matcher(inner, kw)
    st = A.St(ov={"match_upsample": 1.0}, kw=kw)
    ov = A.margins([margin])[margin]
    p = MS.paths()
    render = R.Renderer(p["processed_dir"], p["sat_dir"], "s4_512")

    t0 = time.time()
    warm = [True]
    for idx, (ctx, L, out_p) in enumerate(todo, 1):
        row_set: set[int] = set()
        for c in MS.COARSES:
            row_set.update(int(x) for x in SC._select(L, c, top_k_union).tolist())
        rows = np.array(sorted(row_set), dtype=np.int32)
        pos = L["pos"][rows]
        lats, lons = vgeo.local_to_latlon(pos[:, 0], pos[:, 1], float(ctx["lat_sc"]), float(ctx["lon_sc"]))
        lats = np.atleast_1d(np.asarray(lats, dtype=np.float64))
        lons = np.atleast_1d(np.asarray(lons, dtype=np.float64))
        q = vquery.prepare(ctx["meta"], ctx["image_path"])
        with live.patched(A.arm_patches(m, st, ov)), torch.inference_mode():
            results, t_q, _ = R.process_frame(m, ctx, lats, lons, render, None, 2, warm, None, "single", q)

        os.makedirs(os.path.dirname(out_p), exist_ok=True)
        tmp = f"{out_p}.{os.getpid()}.tmp.npz"
        np.savez(
            tmp,
            rows=rows,
            inliers=np.array([int(r["inliers"]) for r in results], dtype=np.int32),
            fail=np.array([int(r["fail"]) for r in results], dtype=np.int32),
            accepted=np.array([bool(r["accepted"]) for r in results], dtype=bool),
            est_lat=np.array([float(r["est_lat"]) for r in results], dtype=np.float64),
            est_lon=np.array([float(r["est_lon"]) for r in results], dtype=np.float64),
            t_total_ms=np.array([float(r.get("t_total_ms", np.nan)) for r in results], dtype=np.float64),
            n_matches=np.array([int(r.get("n_matches", 0)) for r in results], dtype=np.int32),
            scale=np.array([float(r.get("scale", np.nan)) for r in results], dtype=np.float64),
            rot_deg=np.array([float(r.get("rot_deg", np.nan)) for r in results], dtype=np.float64),
            t_query_ms=np.array(float(t_q), dtype=np.float64),
        )
        os.replace(tmp, out_p)
        if idx % 25 == 0 or idx == len(todo):
            print(f"  [{arm}] {idx}/{len(todo)} ({(time.time() - t0)/idx:.2f} s/frame)", flush=True)


def compute_inlier_top4_rows_by_fid(
    mods,
    split: str,
    z1_map: Mapping[str, Mapping[str, Any]],
    stage1_k: int = 16,
    k_out: int = 4,
) -> dict[str, list[int]]:
    """Compute union of Stage-1 inlier-ranked top-`k_out` rows (tie-broken by coarse rank) across MS.COARSES per frame."""
    MS, SC = mods["MS"], mods["SC"]
    out: dict[str, list[int]] = {}
    for ctx, L in MS.frames(split):
        fid = str(ctx["frame_id"])
        z1 = z1_map.get(fid)
        proj1 = project_union_cache(z1, len(L["pos"])) if z1 is not None else None
        row_set: set[int] = set()
        for c in MS.COARSES:
            sel1 = SC._select(L, c, stage1_k)
            if proj1 is not None:
                sub1 = slice_projected(proj1, sel1)
                top = rank_candidates_by_s1_inliers(sub1, sel1, k_out=k_out)
            else:
                top = sel1[:k_out]
            row_set.update(int(x) for x in top.tolist())
        out[fid] = sorted(row_set)
    return out


def ensure_custom_rows_matcher_cached(
    mods,
    arm: str,
    inner: str,
    kw: dict[str, Any],
    split: str,
    margin: str,
    rows_by_fid: Mapping[str, Sequence[int]],
    *,
    seed_cache_arm: Optional[str] = None,
    frame_ids: Optional[Sequence[str]] = None,
) -> None:
    """Cache XoFTR or ALIKED strictly on custom `rows_by_fid`, reusing any overlapping rows from `seed_cache_arm`."""
    import torch

    A, MS, live, R, vquery, vgeo = (
        mods["A"], mods["MS"], mods["live"], mods["R"], mods["vquery"], mods["geo"]
    )
    fr = MS.frames(split, frame_ids=list(frame_ids) if frame_ids is not None else None)
    todo = []
    for ctx, L in fr:
        fid = str(ctx["frame_id"])
        req = sorted(set(int(x) for x in rows_by_fid.get(fid, ())))
        if not req:
            continue
        out_p = A.cache_file(split, arm, margin, 0, fid)
        if os.path.exists(out_p):
            existing = MS.load_npz(out_p)
            have = set(int(x) for x in np.asarray(existing["rows"]).tolist())
            if set(req).issubset(have):
                continue
        todo.append((ctx, L, out_p, req))
    if not todo:
        print(f"[{arm}] all {len(fr)} frames already cover requested custom rows on {split} ({margin})", flush=True)
        return

    print(f"[{arm}] caching custom rows for {len(todo)}/{len(fr)} frames on {split} ({margin}, seed={seed_cache_arm})...", flush=True)
    m = None
    st = A.St(ov={"match_upsample": 1.0}, kw=kw)
    ov = A.margins([margin])[margin]
    p = MS.paths()
    render = None

    t0 = time.time()
    warm = [True]
    reused_crops, new_crops = 0, 0
    for idx, (ctx, L, out_p, req) in enumerate(todo, 1):
        fid = str(ctx["frame_id"])
        cached_rows: dict[int, dict[str, Any]] = {}
        for src_p in (
            A.cache_file(split, seed_cache_arm, margin, 0, fid) if seed_cache_arm else None,
            out_p if os.path.exists(out_p) else None,
        ):
            if src_p and os.path.exists(src_p):
                z = MS.load_npz(src_p)
                zrows = np.asarray(z["rows"]).tolist()
                for i, rr in enumerate(zrows):
                    cached_rows[int(rr)] = {
                        "inliers": int(z["inliers"][i]),
                        "fail": int(z["fail"][i]),
                        "accepted": bool(z["accepted"][i]) if "accepted" in z else (int(z["fail"][i]) == 0),
                        "est_lat": float(z["est_lat"][i]),
                        "est_lon": float(z["est_lon"][i]),
                        "t_total_ms": float(z["t_total_ms"][i]) if "t_total_ms" in z else float("nan"),
                        "n_matches": int(z["n_matches"][i]) if "n_matches" in z else 0,
                        "scale": float(z["scale"][i]) if "scale" in z else float("nan"),
                        "rot_deg": float(z["rot_deg"][i]) if "rot_deg" in z else float("nan"),
                    }

        missing = [r for r in req if r not in cached_rows]
        reused_crops += len(req) - len(missing)
        t_q = 0.0
        if missing:
            if m is None:
                m = A.get_matcher(inner, kw)
                render = R.Renderer(p["processed_dir"], p["sat_dir"], "s4_512")
            new_crops += len(missing)
            m_arr = np.array(missing, dtype=np.int32)
            pos = L["pos"][m_arr]
            lats, lons = vgeo.local_to_latlon(pos[:, 0], pos[:, 1], float(ctx["lat_sc"]), float(ctx["lon_sc"]))
            lats = np.atleast_1d(np.asarray(lats, dtype=np.float64))
            lons = np.atleast_1d(np.asarray(lons, dtype=np.float64))
            q = vquery.prepare(ctx["meta"], ctx["image_path"])
            with live.patched(A.arm_patches(m, st, ov)), torch.inference_mode():
                results, t_q, _ = R.process_frame(m, ctx, lats, lons, render, None, 2, warm, None, "single", q)
            for rr, r in zip(missing, results):
                cached_rows[int(rr)] = {
                    "inliers": int(r["inliers"]),
                    "fail": int(r["fail"]),
                    "accepted": bool(r["accepted"]),
                    "est_lat": float(r["est_lat"]),
                    "est_lon": float(r["est_lon"]),
                    "t_total_ms": float(r.get("t_total_ms", np.nan)),
                    "n_matches": int(r.get("n_matches", 0)),
                    "scale": float(r.get("scale", np.nan)),
                    "rot_deg": float(r.get("rot_deg", np.nan)),
                }

        all_rows = sorted(set(cached_rows.keys()).union(req))
        os.makedirs(os.path.dirname(out_p), exist_ok=True)
        tmp = f"{out_p}.{os.getpid()}.tmp.npz"
        np.savez(
            tmp,
            rows=np.array(all_rows, dtype=np.int32),
            inliers=np.array([cached_rows[r]["inliers"] for r in all_rows], dtype=np.int32),
            fail=np.array([cached_rows[r]["fail"] for r in all_rows], dtype=np.int32),
            accepted=np.array([cached_rows[r]["accepted"] for r in all_rows], dtype=bool),
            est_lat=np.array([cached_rows[r]["est_lat"] for r in all_rows], dtype=np.float64),
            est_lon=np.array([cached_rows[r]["est_lon"] for r in all_rows], dtype=np.float64),
            t_total_ms=np.array([cached_rows[r]["t_total_ms"] for r in all_rows], dtype=np.float64),
            n_matches=np.array([cached_rows[r]["n_matches"] for r in all_rows], dtype=np.int32),
            scale=np.array([cached_rows[r]["scale"] for r in all_rows], dtype=np.float64),
            rot_deg=np.array([cached_rows[r]["rot_deg"] for r in all_rows], dtype=np.float64),
            t_query_ms=np.array(float(t_q), dtype=np.float64),
        )
        os.replace(tmp, out_p)
        if idx % 25 == 0 or idx == len(todo):
            print(f"  [{arm}] {idx}/{len(todo)} ({(time.time() - t0)/idx:.2f} s/frame, reused={reused_crops}, computed={new_crops})", flush=True)


def run_nadir_refine_for_winners(
    mods,
    split: str,
    tag: str,
    matcher_arm: str,
    winners: Mapping[tuple[str, str], tuple[int, float, float]],
    rmargin: str = "m0.05",
    subpixel: bool = False,
) -> dict[tuple[str, str], dict[str, Any]]:
    """Run single-candidate 5% tight-crop nadir refinement for arbitrary `(fid, coarse)` winners."""
    import torch

    A, MS, live, R, vquery = mods["A"], mods["MS"], mods["live"], mods["R"], mods["vquery"]
    cache_dir = Path(A.OUT) / split / f"{matcher_arm}_mp_refine" / f"{tag}_{rmargin}_subpx{int(subpixel)}"
    cache_dir.mkdir(parents=True, exist_ok=True)

    fr_map = {str(ctx["frame_id"]): (ctx, L) for ctx, L in MS.frames(split)}
    by_fid: dict[str, dict[str, tuple[int, float, float]]] = {}
    for (fid, coarse), tup in winners.items():
        by_fid.setdefault(fid, {})[coarse] = tup

    todo_fids = [fid for fid in sorted(by_fid) if not (cache_dir / f"{fid}.npz").exists()]
    if todo_fids:
        print(f"[refine:{tag}] running {len(todo_fids)}/{len(by_fid)} answered frames (subpixel={subpixel})...", flush=True)
        inner, sets, _ = A.ARMS[matcher_arm]
        st0 = sets[0]
        rkw = {**st0["kw"], "subpixel": bool(subpixel)}
        rst = A.St(ov={**st0["ov"], "match_upsample": 1.0}, kw=rkw, x=st0["x"])
        m = A.get_matcher(inner, rkw)
        rov = A.margins([rmargin])[rmargin]
        p = MS.paths()
        render = R.Renderer(p["processed_dir"], p["sat_dir"], "s4_512")
        t0 = time.time()
        warm = [True]
        for idx, fid in enumerate(todo_fids, 1):
            ctx, _ = fr_map[fid]
            todo_c = by_fid[fid]
            q = vquery.prepare(ctx["meta"], ctx["image_path"])
            uniq = sorted({(v[1], v[2]) for v in todo_c.values()})
            lats = np.array([u[0] for u in uniq], dtype=np.float64)
            lons = np.array([u[1] for u in uniq], dtype=np.float64)
            with live.patched(A.arm_patches(m, rst, rov)), torch.inference_mode():
                res, _, _ = R.process_frame(m, ctx, lats, lons, render, None, 2, warm, None, "single", q)
            by_pos = {u: r for u, r in zip(uniq, res)}
            rec: dict[str, Any] = {"frame_id": fid}
            for c, v in todo_c.items():
                r = by_pos[(v[1], v[2])]
                rec[c] = {
                    "row": int(v[0]),
                    "base_lat": float(v[1]),
                    "base_lon": float(v[2]),
                    "lat": float(r["est_lat"]),
                    "lon": float(r["est_lon"]),
                    "inliers": int(r["inliers"]),
                    "fail": int(r["fail"]),
                    "t_ms": float(r.get("t_total_ms", np.nan)),
                }
            out_p = cache_dir / f"{fid}.npz"
            tmp = cache_dir / f"{fid}.{os.getpid()}.tmp.npz"
            np.savez(tmp, rec=np.array(json.dumps(rec)))
            os.replace(tmp, out_p)
            if idx % 25 == 0 or idx == len(todo_fids):
                print(f"  [refine:{tag}] {idx}/{len(todo_fids)} ({(time.time() - t0)/idx:.2f} s/frame)", flush=True)

    loaded: dict[tuple[str, str], dict[str, Any]] = {}
    for fid in sorted(by_fid):
        cp = cache_dir / f"{fid}.npz"
        if not cp.exists():
            continue
        rec = json.loads(str(np.load(cp, allow_pickle=True)["rec"]))
        for c in by_fid[fid]:
            if c in rec:
                loaded[(fid, c)] = rec[c]
    return loaded


def evaluate_cascade_on_split(
    mods,
    split: str,
    z1_map: Mapping[str, Mapping[str, Any]],
    z2_map: Optional[Mapping[str, Mapping[str, Any]]],
    z3_map: Optional[Mapping[str, Mapping[str, Any]]],
    cfg: MergedCascadeConfig,
    *,
    s1_adaptive: bool = True,
    ref_map: Optional[Mapping[tuple[str, str], Mapping[str, Any]]] = None,
    refine_thr: int = 60,
    refine_stages: Sequence[str] = ("stage1",),
    stage3_kind: str = "xoftr",
) -> dict[str, Any]:
    """Evaluate a merged cascade configuration over all `(frame, coarse)` runs in `split`."""
    MS, SC, FM = mods["MS"], mods["SC"], mods["FM"]
    frames = MS.frames(split)
    ref_set = set(refine_stages)
    s3_label = "stage3_aliked" if stage3_kind == "aliked" else "stage3_xoftr"

    decisions: list[CascadeDecision] = []
    pts_list, ans_list, le1_list, le2_list, wrong_list, err_ans = [], [], [], [], [], []
    by_band_pts: dict[str, list[float]] = {b: [] for b in ALT_BANDS}
    frame_pts_acc: dict[str, list[float]] = {}
    stage_counts = {
        "stage1": 0, "stage1_b_inside": 0, "stage1_low_ratio": 0,
        "stage2_up15": 0, s3_label: 0, "rejected": 0,
    }
    valid_stage_counts = {"stage1_valid": 0, "stage2_valid": 0, "stage3_valid": 0, "wrong": 0, "rejected": 0}
    winners: dict[tuple[str, str], tuple[int, float, float]] = {}
    winner_stages: dict[tuple[str, str], str] = {}
    ref_replaced, ref_eligible = 0, 0

    for ctx, L in frames:
        fid = str(ctx["frame_id"])
        group = MS.GROUPS[ctx["band"]]
        sigma = float(SC.reference_sigma(float(ctx["alt"]), float(ctx["cam_fx"])))
        glat, glon = float(ctx["lat_gt"]), float(ctx["lon_gt"])
        n_union = len(L["pos"])
        z1 = z1_map.get(fid)
        z2 = z2_map.get(fid) if z2_map is not None else None
        z3 = z3_map.get(fid) if z3_map is not None else None
        frame_pts_acc[fid] = []

        for c in MS.COARSES:
            sel1 = SC._select(L, c, cfg.stage1_k)
            sel2 = SC._select(L, c, cfg.stage2_k)
            sel3 = SC._select(L, c, cfg.stage3_k)
            ht_m = half_tile_sep_m(float(ctx["alt"]), float(ctx["cam_fx"])) if cfg.stage3_ratio_spatial_dedup else 0.0
            dec = decide_merged(z1, z2, z3, n_union, sel1, sel2, sel3, cfg, stage3_label=s3_label, min_sep_m=ht_m)
            decisions.append(dec)
            stage_counts[dec.stage] = stage_counts.get(dec.stage, 0) + 1

            if not dec.answered:
                pt, ans, le1, le2, wr = 0.0, False, False, False, False
                valid_stage_counts["rejected"] += 1
            else:
                winners[(fid, c)] = (dec.union_row, dec.est_lat, dec.est_lon)
                winner_stages[(fid, c)] = dec.stage
                lat_u, lon_u = dec.est_lat, dec.est_lon
                if ref_map is not None and dec.stage in ref_set:
                    ref_eligible += 1
                    r = ref_map.get((fid, c))
                    if r is not None and np.isfinite(r["lat"]) and np.isfinite(r["lon"]):
                        other = (int(r["fail"]) & ~int(FM.B_INLIERS)) if int(r["fail"]) >= 0 else 1
                        if other == 0 and int(r["inliers"]) >= int(refine_thr):
                            lat_u, lon_u = float(r["lat"]), float(r["lon"])
                            ref_replaced += 1
                err_m = float(np.asarray(SC.geodesic_m(lat_u, lon_u, glat, glon)).reshape(-1)[0])
                pt = float(SC.points(err_m, sigma))
                ans = True
                le1 = err_m <= sigma
                le2 = err_m <= 2.0 * sigma
                wr = err_m > 8.0 * sigma
                err_ans.append(err_m)
                if wr:
                    valid_stage_counts["wrong"] += 1
                elif dec.stage in ("stage1", "stage1_b_inside", "stage1_low_ratio"):
                    valid_stage_counts["stage1_valid"] += 1
                elif dec.stage == "stage2_up15":
                    valid_stage_counts["stage2_valid"] += 1
                else:
                    valid_stage_counts["stage3_valid"] += 1

            pts_list.append(pt); ans_list.append(ans); le1_list.append(le1); le2_list.append(le2); wrong_list.append(wr)
            by_band_pts[group].append(pt)
            frame_pts_acc[fid].append(pt)

    jetson = compute_jetson_latency(
        decisions, cfg, s1_adaptive=s1_adaptive,
        refine_enabled=(ref_map is not None), refine_stages=refine_stages, stage3_kind=stage3_kind,
    )
    return {
        "n_frames": len(frames),
        "n_runs": len(pts_list),
        "avg_pts": round(float(np.mean(pts_list)), 3),
        "ans_pct": round(100.0 * float(np.mean(ans_list)), 2),
        "le1s_pct": round(100.0 * float(np.mean(le1_list)), 2),
        "le2s_pct": round(100.0 * float(np.mean(le2_list)), 2),
        "wrong_pct": round(100.0 * float(np.mean(wrong_list)), 2),
        "wrong_cnt": int(sum(wrong_list)),
        "med_err_m": round(float(np.median(err_ans)), 2) if err_ans else float("nan"),
        "by_band": {b: round(float(np.mean(by_band_pts[b])), 2) for b in ALT_BANDS if by_band_pts[b]},
        "stage_counts": stage_counts,
        "valid_stage_counts": valid_stage_counts,
        "ref_replaced_pct": round(100.0 * ref_replaced / max(1, ref_eligible), 1) if ref_map is not None else 0.0,
        "jetson": jetson,
        "_frame_pts": {fid: float(np.mean(vs)) for fid, vs in frame_pts_acc.items()},
        "_winners": winners,
        "_winner_stages": winner_stages,
    }


def strip_private(d: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in d.items() if not k.startswith("_")}


def sweep_stage1_thresholds(
    mods,
    split: str,
    z1_map: Mapping[str, Mapping[str, Any]],
    k_cap: int = 16,
    s1_adaptive: bool = True,
) -> dict[str, Any]:
    by_thr: dict[str, dict[str, Any]] = {}
    for t in ALL_THRS:
        ev = evaluate_cascade_on_split(
            mods, split, z1_map, None, None, MergedCascadeConfig(stage1_k=k_cap, stage1_thr=int(t)), s1_adaptive=s1_adaptive
        )
        by_thr[str(t)] = strip_private(ev)
    safe_cands = [t for t in ALL_THRS if by_thr[str(t)]["wrong_pct"] <= 0.5]
    zero_wrong = [t for t in ALL_THRS if by_thr[str(t)]["wrong_cnt"] == 0]
    best_safe = (
        max(safe_cands, key=lambda t: (by_thr[str(t)]["avg_pts"], by_thr[str(t)]["wrong_cnt"] == 0, t))
        if safe_cands else max(ALL_THRS, key=lambda t: by_thr[str(t)]["avg_pts"])
    )
    best_zw = max(zero_wrong, key=lambda t: (by_thr[str(t)]["avg_pts"], t)) if zero_wrong else best_safe
    return {
        "by_thr": by_thr,
        "safe_thr": int(best_safe),
        "safe_summary": by_thr[str(best_safe)],
        "zero_wrong_thr": int(best_zw),
        "zero_wrong_summary": by_thr[str(best_zw)],
    }


# ---------------------------------------------------------------------------
# 5 Diagnostic & Summary Plots (with 5-segment Plot #4 including Severe Wrong)
# ---------------------------------------------------------------------------

def generate_plots(
    plots_dir: Path,
    *,
    split_label: str,
    thr_curves: Mapping[str, Mapping[str, Any]],
    configs_summary: Mapping[str, Mapping[str, Any]],
    coverage_models: Mapping[str, Mapping[str, Any]],
    xoftr_stress: Optional[Mapping[str, Any]] = None,
) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plots_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []

    # Plot 1: Inlier threshold curves
    if thr_curves:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.5, 7.5), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]})
        for name, sweep in thr_curves.items():
            bt = sweep["by_thr"]
            xs = [int(t) for t in ALL_THRS if str(t) in bt]
            ys = [bt[str(t)]["avg_pts"] for t in xs]
            ws = [bt[str(t)]["wrong_pct"] for t in xs]
            ax1.plot(xs, ys, marker="o", linewidth=2.0, markersize=4.5, label=name)
            ax2.plot(xs, ws, marker="s", linewidth=1.8, markersize=4.0, label=name)
        ax1.set_ylabel("Competition Average Score [-20, +10]")
        ax1.set_title(f"Inlier Threshold Sensitivity & Calibration ({split_label})")
        ax1.grid(True, alpha=0.3); ax1.legend(loc="best", fontsize=8.5)
        ax2.axhline(0.5, color="red", linestyle="--", linewidth=1.2, label="0.5% safe ceiling")
        ax2.set_xlabel("Minimum Geometrically Verified Homography Inliers (Threshold)")
        ax2.set_ylabel("Severe Wrong Rate (>8σ, %)")
        ax2.grid(True, alpha=0.3); ax2.legend(loc="upper right", fontsize=8.5)
        fig.tight_layout()
        p1 = plots_dir / "plot_inlier_threshold_curves.png"
        fig.savefig(p1, dpi=160); plt.close(fig); saved.append(str(p1))

    # Plot 2: Altitude-band grouped bar chart across T0..T5
    if configs_summary:
        keys = [k for k in ("T0a", "T0c", "T1", "T2", "T2b", "T3", "T5", "T4", "T6_aliked") if k in configs_summary]
        x = np.arange(len(ALT_BANDS))
        w = 0.84 / max(1, len(keys))
        fig, ax = plt.subplots(figsize=(11.5, 5.4))
        for i, k in enumerate(keys):
            bb = configs_summary[k].get("by_band", {})
            vals = [float(bb.get(b, 0.0)) for b in ALT_BANDS]
            bars = ax.bar(x + (i - (len(keys) - 1) / 2.0) * w, vals, width=w * 0.92, label=f"{k}: {configs_summary[k].get('label', k)}")
            for bar, v in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2.0, v + 0.12, f"{v:.2f}", ha="center", va="bottom", fontsize=6.8, rotation=90)
        ax.set_xticks(x); ax.set_xticklabels(["<300 m", "300–800 m", "800–1,200 m", "≥1,200 m"])
        ax.set_ylabel("Competition Average Score [-20, +10]"); ax.set_ylim(0, 10.6)
        ax.set_title(f"Competition Score by Altitude Band ({split_label})")
        ax.grid(True, axis="y", alpha=0.3); ax.legend(loc="upper right", fontsize=7.5)
        fig.tight_layout()
        p2 = plots_dir / "plot_altitude_band_scores.png"
        fig.savefig(p2, dpi=160); plt.close(fig); saved.append(str(p2))

    # Plot 3: Verified true-point inlier coverage (>=1 inlier within 12 px of GT)
    if coverage_models:
        cats = ["Overall", "<300 m", "300–800 m", "800–1,200 m", "≥1,200 m"]
        mnames = list(coverage_models.keys())
        x = np.arange(len(cats))
        w = 0.84 / max(1, len(mnames))
        fig, ax = plt.subplots(figsize=(11.5, 5.2))
        for i, mname in enumerate(mnames):
            fn = coverage_models[mname]
            bb = fn.get("by_band", {})
            vals = [float(fn.get("nonzero_pct", 0.0))] + [float(bb.get(b, {}).get("nonzero_pct", 0.0)) for b in ALT_BANDS]
            ax.bar(x + (i - (len(mnames) - 1) / 2.0) * w, vals, width=w * 0.92, label=mname)
        ax.set_xticks(x); ax.set_xticklabels(cats)
        ax.set_ylabel("Frames with ≥1 Verified True-Point Inlier (%)"); ax.set_ylim(0, 108)
        ax.set_title(f"Verified True-Point Inlier Frame Coverage (Within 12 px of Ground Truth, {split_label})")
        ax.grid(True, axis="y", alpha=0.3); ax.legend(loc="lower left", fontsize=8.0)
        fig.tight_layout()
        p3 = plots_dir / "plot_verified_inlier_coverage.png"
        fig.savefig(p3, dpi=160); plt.close(fig); saved.append(str(p3))

    # Plot 4: 5-segment stage waterfall (including Severe Wrong > 8σ) + Jetson latency vs score frontier
    if configs_summary:
        keys = [k for k in ("T0a", "T0c", "T1", "T2", "T2b", "T3", "T5", "T4", "T6_aliked") if k in configs_summary]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4))
        s1_v, s2_v, s3_v, wr_v, rej_v = [], [], [], [], []
        for k in keys:
            vsc = configs_summary[k].get("valid_stage_counts", {})
            n = max(1, configs_summary[k].get("n_runs", 1))
            s1_v.append(100.0 * vsc.get("stage1_valid", 0) / n)
            s2_v.append(100.0 * vsc.get("stage2_valid", 0) / n)
            s3_v.append(100.0 * vsc.get("stage3_valid", 0) / n)
            wr_v.append(100.0 * vsc.get("wrong", 0) / n)
            rej_v.append(100.0 * vsc.get("rejected", 0) / n)
        xi = np.arange(len(keys))
        ax1.bar(xi, s1_v, color="#1f77b4", label="Stage 1 Valid (≤ 8σ)")
        ax1.bar(xi, s2_v, bottom=s1_v, color="#ff7f0e", label="Stage 2 1.5× Valid (≤ 8σ)")
        b2 = [a + b for a, b in zip(s1_v, s2_v)]
        ax1.bar(xi, s3_v, bottom=b2, color="#2ca02c", label="Stage 3 Fallback Valid (≤ 8σ)")
        b3 = [a + b for a, b in zip(b2, s3_v)]
        ax1.bar(xi, wr_v, bottom=b3, color="#d62728", label="Severe Wrong (> 8σ)")
        b4 = [a + b for a, b in zip(b3, wr_v)]
        ax1.bar(xi, rej_v, bottom=b4, color="#cccccc", label="Abstained (0 pts)")
        ax1.set_xticks(xi); ax1.set_xticklabels(keys, rotation=15)
        ax1.set_ylabel("Share of Evaluation Runs (%)"); ax1.set_ylim(0, 106)
        ax1.set_title("5-Segment Stage Resolution & Error Breakdown")
        ax1.legend(loc="lower right", fontsize=7.8); ax1.grid(True, axis="y", alpha=0.3)

        for k in keys:
            ev = configs_summary[k]
            j = ev.get("jetson", {})
            if not j:
                continue
            pts, am, wc = ev["avg_pts"], j["amortized_mean_s"], j["worst_case_fresh_s"]
            ax2.scatter([am], [pts], s=75, marker="o", label=f"{k} mean={am:.2f}s / max={wc:.2f}s")
            ax2.scatter([wc], [pts], s=65, marker="x")
            ax2.plot([am, wc], [pts, pts], linestyle=":", alpha=0.6)
            ax2.annotate(k, (am, pts), textcoords="offset points", xytext=(5, 4), fontsize=8.5)
        ax2.axvline(24.0, color="red", linestyle="--", linewidth=1.5, label="24.0 s Orin NX deadline")
        ax2.set_xlabel("Orin NX 15 W Latency (s): ○ = Amortized Mean, × = Worst-Case Miss")
        ax2.set_ylabel("Competition Average Score [-20, +10]")
        ax2.set_title("Jetson Orin NX 15 W Latency vs Accuracy Frontier (fallback_k ≤ 4)")
        ax2.grid(True, alpha=0.3); ax2.legend(loc="lower right", fontsize=7.3)
        fig.tight_layout()
        p4 = plots_dir / "plot_stage_waterfall_and_latency.png"
        fig.savefig(p4, dpi=160); plt.close(fig); saved.append(str(p4))

    # Plot 5: XoFTR valid-competitor ratio separation
    if xoftr_stress is not None:
        fig, ax = plt.subplots(figsize=(9.5, 4.8))
        r_true = [min(r, 8.0) for r in xoftr_stress.get("ratios_true_top4", [])]
        r_dist = [min(r, 8.0) for r in xoftr_stress.get("ratios_distractor_top4", [])]
        bins = np.linspace(1.0, 8.0, 29)
        if r_true:
            ax.hist(r_true, bins=bins, alpha=0.65, label=f"GT in Top-4 (valid hits n={len(r_true)})", color="#2ca02c")
        if r_dist:
            ax.hist(r_dist, bins=bins, alpha=0.70, label=f"No GT in Top-4 Distractors (valid n={len(r_dist)})", color="#d62728")
        mr = float(xoftr_stress.get("min_ratio", 1.4))
        ax.axvline(mr, color="black", linestyle="--", linewidth=1.8, label=f"Ratio cutoff = {mr:.2f}")
        n_dist = int(xoftr_stress.get("n_no_gt_in_top4", 0))
        wr_dist = int(xoftr_stress.get("distractor_wrong_accept", 0))
        ub95 = xoftr_stress.get("distractor_wrong_ub95_pct", round(100.0 * clopper_pearson_upper95(wr_dist, max(1, n_dist)), 1))
        note = (
            f"No Valid Candidate (ratio=NaN):\n"
            f"  GT in Top-4: {xoftr_stress.get('n_no_valid_true_top4', 0)}\n"
            f"  No-GT Distractors: {xoftr_stress.get('n_no_valid_distractor_top4', 0)}\n"
            f"Distractor Wrong (>8σ): {wr_dist}/{n_dist} (95% UB ≤ {ub95:.1f}%)\n"
            f"Distractor Any Accept: {xoftr_stress.get('distractor_any_accept', 0)}/{n_dist}"
        )
        ax.text(0.98, 0.95, note, transform=ax.transAxes, ha="right", va="top", fontsize=8.5,
                bbox=dict(boxstyle="round", facecolor="#f7f7f7", edgecolor="#888888"))
        ax.set_xlabel("XoFTR Valid Winner / Valid Runner-Up Inlier Ratio (capped at 8.0)")
        ax.set_ylabel("Number of Evaluation Runs")
        ax.set_title(f"XoFTR Top-4 Valid-Competitor Ratio Separation ({split_label})")
        ax.grid(True, alpha=0.3); ax.legend(loc="upper center", fontsize=8.5)
        fig.tight_layout()
        p5 = plots_dir / "plot_xoftr_ratio_separation.png"
        fig.savefig(p5, dpi=160); plt.close(fig); saved.append(str(p5))

    return saved
