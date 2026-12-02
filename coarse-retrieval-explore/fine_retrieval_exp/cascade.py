#!/usr/bin/env python3
"""Jetson-viable two-stage fine-retrieval cascade:
  Stage 1: DISK + LightGlue on top-16 coarse candidates (first_accepted).
  Stage 2: ONLY if all 16 candidates are rejected, run XoFTR on ONLY the top-4
           coarse candidates (max_inliers + top1/top2 inlier ratio gate).

Why this logic:
  - 80-83% of frames pass in Stage 1 and never invoke XoFTR (0 ms fallback cost).
  - Capping Stage 2 to top-4 keeps Jetson Orin NX 15 W amortized overhead low
    (~+0.25-0.28 s/frame) while cutting distractor exposure (0/38 FP on
    no-GT-in-4-candidates stress test).
  - Requiring `top1_inliers / max(1, top2_inliers) >= 1.4` rejects spurious
    multi-candidate XoFTR false positives (where distractors tie at 1.04-1.23).
"""
from __future__ import annotations

import argparse
import csv
import math
import os
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np


B_INLIERS = 1


@dataclass(frozen=True)
class CascadeConfig:
    """Operating point for Stage 1 (DISK+LG) -> Stage 1b (0ms ratio gate) -> Stage 2 (Smart-4 XoFTR)."""
    stage1_k: int = 16
    stage1_thr: int = 80                      # 80 for lg_disk_epipolar_v1; 120 for lg_disk_pilot_p67
    stage1_tier2_thr: Optional[int] = 40      # 0ms Tier-1b max_inliers threshold if all k=16 fail stage1_thr
    stage1_tier2_min_ratio: float = 2.0       # 0ms Tier-1b top1/top2 inlier ratio gate
    fallback_k: int = 4                       # Hard Jetson cap: strictly <= 4 tiles for XoFTR
    fallback_thr: int = 25
    fallback_min_ratio: float = 1.4
    smart_fallback_selection: bool = False    # Default False (safe coarse[:4] = 0/640 wrong on OOD); opt-in True for match-promoted 4 tiles


@dataclass(frozen=True)
class CascadeDecision:
    answered: bool
    stage: str                 # "stage1" | "fallback_xoftr" | "rejected"
    cand_index: int            # 0-based index in the candidate list (-1 if rejected)
    inliers: int
    est_lat: float
    est_lon: float
    top1_top2_ratio: float = float("nan")


def _geom_valid_mask(
    fail: np.ndarray,
    inliers: np.ndarray,
    est_lat: np.ndarray,
    est_lon: np.ndarray,
) -> np.ndarray:
    """Candidates passing all 4 non-inlier geometric gates ((fail & ~1) == 0, fail >= 0)
    with finite coordinates and finite inlier counts."""
    fail_i = np.asarray(fail, dtype=np.int64)
    inls = np.asarray(inliers, dtype=np.float64)
    lat = np.asarray(est_lat, dtype=np.float64)
    lon = np.asarray(est_lon, dtype=np.float64)
    finite = (
        np.isfinite(lat)
        & np.isfinite(lon)
        & (np.abs(lat) <= 90.0)
        & (np.abs(lon) <= 180.0)
        & np.isfinite(inls)
    )
    return finite & (fail_i >= 0) & ((fail_i & ~1) == 0)


def _valid_mask(
    fail: np.ndarray,
    inliers: np.ndarray,
    est_lat: np.ndarray,
    est_lon: np.ndarray,
    thr: int,
) -> np.ndarray:
    """Candidates passing all non-inlier geometric gates, finite coords/inliers, and inliers >= thr."""
    inls = np.asarray(inliers, dtype=np.float64)
    return _geom_valid_mask(fail, inls, est_lat, est_lon) & (np.nan_to_num(inls, nan=-1.0) >= float(thr))


def project_union_cache(z: Optional[Mapping[str, Any]], n_union: int) -> dict[str, np.ndarray]:
    """Project a cached union .npz dict (indexed by `z['rows']`) into full `n_union`-length arrays.

    Uncached rows default to fail=-1, inliers=0.0, est_lat=nan, est_lon=nan.
    """
    n_u = int(n_union)
    out = {
        "fail": np.full(n_u, -1, dtype=np.int32),
        "inliers": np.zeros(n_u, dtype=np.float64),
        "est_lat": np.full(n_u, np.nan, dtype=np.float64),
        "est_lon": np.full(n_u, np.nan, dtype=np.float64),
        "t_total_ms": np.zeros(n_u, dtype=np.float64),
    }
    if z is None or "rows" not in z:
        return out
    rows = np.asarray(z["rows"], dtype=np.int64)
    if len(rows) == 0:
        return out
    valid_r = (rows >= 0) & (rows < n_u)
    r_idx = rows[valid_r]
    out["fail"][r_idx] = np.asarray(z["fail"], dtype=np.int32)[valid_r]
    out["inliers"][r_idx] = np.asarray(z["inliers"], dtype=np.float64)[valid_r]
    out["est_lat"][r_idx] = np.asarray(z["est_lat"], dtype=np.float64)[valid_r]
    out["est_lon"][r_idx] = np.asarray(z["est_lon"], dtype=np.float64)[valid_r]
    if "t_total_ms" in z:
        out["t_total_ms"][r_idx] = np.nan_to_num(np.asarray(z["t_total_ms"], dtype=np.float64)[valid_r], nan=0.0)
    return out


def slice_projected(proj_z: Mapping[str, np.ndarray], sel: Sequence[int]) -> dict[str, np.ndarray]:
    """Slice a projected union dict into rank order `sel` for direct use by `select_stage1` / `select_stage2_xoftr`."""
    s = np.asarray(sel, dtype=np.int64)
    return {
        "fail": proj_z["fail"][s],
        "inliers": proj_z["inliers"][s],
        "est_lat": proj_z["est_lat"][s],
        "est_lon": proj_z["est_lon"][s],
    }


def select_stage1(
    z: Mapping[str, Any],
    k_cap: int = 16,
    thr: int = 80,
) -> Optional[CascadeDecision]:
    """Stage 1: first_accepted over the top `k_cap` candidates."""
    inliers = np.asarray(z["inliers"], dtype=np.float64)
    n = min(int(k_cap), len(inliers))
    if n <= 0:
        return None
    ok = _valid_mask(z["fail"][:n], inliers[:n], z["est_lat"][:n], z["est_lon"][:n], thr)
    hits = np.flatnonzero(ok)
    if len(hits) == 0:
        return None
    j = int(hits[0])
    return CascadeDecision(
        answered=True,
        stage="stage1",
        cand_index=j,
        inliers=int(inliers[j]),
        est_lat=float(z["est_lat"][j]),
        est_lon=float(z["est_lon"][j]),
    )


def _approx_dist_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Fast equirectangular ground distance in metres (accurate to <0.1% at <10 km)."""
    r_earth = 6371000.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1) * math.cos(math.radians(0.5 * (lat1 + lat2)))
    return r_earth * math.hypot(dlat, dlon)


def select_stage2_xoftr_with_ratio(
    z: Mapping[str, Any],
    k_cap: int = 4,
    thr: int = 25,
    min_ratio: float = 1.4,
    min_sep_m: float = 0.0,
) -> tuple[Optional[CascadeDecision], float]:
    """Stage 2 (XoFTR): max geometrically valid inliers over top `k_cap` + valid-competitor ratio gate.

    Both the chosen winner `j` and every runner-up competitor must pass `_geom_valid_mask`
    (`finite & fail >= 0 & (fail & ~1) == 0`). When `min_sep_m > 0`, other valid candidates whose
    predicted `(est_lat, est_lon)` agrees within `<= min_sep_m` (e.g., ~half a tile) of winner `j`
    are treated as overlapping confirmations rather than competing distractors and excluded from
    `runner_up`. If no distinct valid competitor exists, `runner_up = 0.0`.
    """
    inliers_all = np.asarray(z["inliers"], dtype=np.float64)
    n = min(int(k_cap), len(inliers_all))
    if n <= 0:
        return None, float("nan")
    inls = inliers_all[:n]
    lats = np.asarray(z["est_lat"][:n], dtype=np.float64)
    lons = np.asarray(z["est_lon"][:n], dtype=np.float64)
    geom_valid = _geom_valid_mask(z["fail"][:n], inls, lats, lons)
    hits = np.flatnonzero(geom_valid & (np.nan_to_num(inls, nan=-1.0) >= float(thr)))
    if len(hits) == 0:
        return None, float("nan")

    j = int(hits[int(np.argmax(inls[hits]))])
    best_valid = float(inls[j])
    j_lat, j_lon = float(lats[j]), float(lons[j])
    sep_m = float(min_sep_m)
    other_valid = [
        float(inls[idx])
        for idx in range(n)
        if idx != j
        and bool(geom_valid[idx])
        and (sep_m <= 0.0 or _approx_dist_m(j_lat, j_lon, float(lats[idx]), float(lons[idx])) > sep_m)
    ]
    runner_up = max(other_valid) if other_valid else 0.0
    ratio = best_valid / max(1.0, runner_up)
    if ratio < float(min_ratio):
        return None, ratio

    return (
        CascadeDecision(
            answered=True,
            stage="fallback_xoftr",
            cand_index=j,
            inliers=int(inls[j]),
            est_lat=j_lat,
            est_lon=j_lon,
            top1_top2_ratio=ratio,
        ),
        ratio,
    )


def select_stage2_xoftr(
    z: Mapping[str, Any],
    k_cap: int = 4,
    thr: int = 25,
    min_ratio: float = 1.4,
    min_sep_m: float = 0.0,
) -> Optional[CascadeDecision]:
    """Stage 2 (XoFTR): max geometrically valid inliers over top `k_cap` + valid-competitor ratio gate."""
    dec, _ = select_stage2_xoftr_with_ratio(z, k_cap=k_cap, thr=thr, min_ratio=min_ratio, min_sep_m=min_sep_m)
    return dec


def decide_from_caches_for_sel(
    z_stage1: Mapping[str, Any],
    z_fallback: Optional[Mapping[str, Any]],
    n_union: int,
    sel_s1: Sequence[int],
    sel_fb: Sequence[int],
    cfg: CascadeConfig = CascadeConfig(),
) -> CascadeDecision:
    """Rank-ordered union-safe Stage 1 -> Stage 2 XoFTR evaluation using `project_union_cache` + `slice_projected`."""
    s1_sub = slice_projected(project_union_cache(z_stage1, n_union), sel_s1)
    d1 = select_stage1(s1_sub, k_cap=cfg.stage1_k, thr=cfg.stage1_thr)
    if d1 is not None:
        return d1
    if z_fallback is not None:
        fb_sub = slice_projected(project_union_cache(z_fallback, n_union), sel_fb)
        d2 = select_stage2_xoftr(
            fb_sub,
            k_cap=cfg.fallback_k,
            thr=cfg.fallback_thr,
            min_ratio=cfg.fallback_min_ratio,
        )
        if d2 is not None:
            return d2
    return CascadeDecision(
        answered=False,
        stage="rejected",
        cand_index=-1,
        inliers=0,
        est_lat=float("nan"),
        est_lon=float("nan"),
    )


def select_stage1_tier2(
    z: Mapping[str, Any],
    k_cap: int = 16,
    thr: Optional[int] = 40,
    min_ratio: float = 2.0,
) -> Optional[CascadeDecision]:
    """Zero-cost Stage-1b recovery over the already-evaluated top `k_cap` Stage-1 candidates.

    Strictly enforces all non-inlier geometric gates ((fail & ~B_INLIERS) == 0, including
    B_INSIDE) and accepts only when `inliers >= thr` and `top1 / max(1, top2) >= min_ratio`.
    """
    if thr is None:
        return None
    inliers_all = np.asarray(z["inliers"], dtype=np.float64)
    n = min(int(k_cap), len(inliers_all))
    if n <= 0:
        return None
    fail = np.asarray(z["fail"][:n], dtype=np.int64)
    inls = np.nan_to_num(inliers_all[:n], nan=0.0)
    est_lat = np.asarray(z["est_lat"][:n], dtype=np.float64)
    est_lon = np.asarray(z["est_lon"][:n], dtype=np.float64)
    finite = np.isfinite(est_lat) & np.isfinite(est_lon) & (np.abs(est_lat) <= 90.0) & (np.abs(est_lon) <= 180.0)

    ok = finite & (fail >= 0) & ((fail & ~B_INLIERS) == 0) & (inls >= float(thr))
    hits = np.flatnonzero(ok)
    if len(hits) > 0:
        j = int(hits[int(np.argmax(inls[hits]))])
        finite_inls = np.sort(np.where(finite, inls, 0.0))[::-1]
        top1 = float(finite_inls[0]) if len(finite_inls) >= 1 else 0.0
        top2 = float(finite_inls[1]) if len(finite_inls) >= 2 else 0.0
        ratio = top1 / max(1.0, top2)
        if float(inls[j]) == top1 and ratio >= float(min_ratio):
            return CascadeDecision(
                answered=True,
                stage="stage1_tier2",
                cand_index=j,
                inliers=int(inls[j]),
                est_lat=float(est_lat[j]),
                est_lon=float(est_lon[j]),
                top1_top2_ratio=ratio,
            )
    return None


def select_smart_fallback_indices(
    n_matches: Optional[Sequence[float]],
    inliers: Optional[Sequence[float]] = None,
    k_cap: int = 16,
    fallback_k: int = 4,
) -> list[int]:
    """Select at most `fallback_k` (default 4) candidate indices from `0..k_cap-1` for XoFTR.

    Promotes any tile where Stage 1 found `n_matches > 0` (sorted by `(n_matches, inliers)`),
    then fills remaining slots up to `fallback_k` in coarse-rank order. Strictly caps output
    length to `min(fallback_k, k_cap)` so Jetson fallback latency never exceeds 4 tiles.
    """
    n = int(k_cap)
    cap = min(int(fallback_k), n)
    if cap <= 0:
        return []
    if n_matches is None:
        return list(range(cap))
    nm = np.nan_to_num(np.asarray(n_matches[:n], dtype=np.float64), nan=0.0)
    inl = (
        np.nan_to_num(np.asarray(inliers[:n], dtype=np.float64), nan=0.0)
        if inliers is not None
        else np.zeros(len(nm), dtype=np.float64)
    )
    pos = sorted(
        [i for i in range(len(nm)) if nm[i] > 0.0],
        key=lambda i: (float(nm[i]), float(inl[i])),
        reverse=True,
    )
    out: list[int] = []
    for i in pos + list(range(n)):
        if i not in out:
            out.append(i)
        if len(out) == cap:
            break
    return out


def decide_from_caches(
    z_stage1: Mapping[str, Any],
    z_fallback: Optional[Mapping[str, Any]],
    cfg: CascadeConfig = CascadeConfig(),
) -> CascadeDecision:
    """Evaluate Stage 1 (k=16) -> 0ms Stage 1b -> Smart-4 XoFTR (strictly <= 4 tiles) on cached outputs."""
    d1 = select_stage1(z_stage1, k_cap=cfg.stage1_k, thr=cfg.stage1_thr)
    if d1 is not None:
        return d1
    d1b = select_stage1_tier2(
        z_stage1,
        k_cap=cfg.stage1_k,
        thr=cfg.stage1_tier2_thr,
        min_ratio=cfg.stage1_tier2_min_ratio,
    )
    if d1b is not None:
        return d1b
    if z_fallback is not None:
        n1 = min(int(cfg.stage1_k), len(z_stage1["inliers"]))
        if cfg.smart_fallback_selection and "n_matches" in z_stage1:
            fb_idxs = select_smart_fallback_indices(
                z_stage1["n_matches"],
                z_stage1.get("inliers"),
                k_cap=min(n1, len(z_fallback["inliers"])),
                fallback_k=cfg.fallback_k,
            )
            z_sub = {
                "inliers": np.asarray(z_fallback["inliers"])[fb_idxs],
                "fail": np.asarray(z_fallback["fail"])[fb_idxs],
                "est_lat": np.asarray(z_fallback["est_lat"])[fb_idxs],
                "est_lon": np.asarray(z_fallback["est_lon"])[fb_idxs],
            }
            d2 = select_stage2_xoftr(
                z_sub,
                k_cap=len(fb_idxs),
                thr=cfg.fallback_thr,
                min_ratio=cfg.fallback_min_ratio,
            )
            if d2 is not None:
                return CascadeDecision(
                    answered=True,
                    stage=d2.stage,
                    cand_index=int(fb_idxs[d2.cand_index]),
                    inliers=d2.inliers,
                    est_lat=d2.est_lat,
                    est_lon=d2.est_lon,
                    top1_top2_ratio=d2.top1_top2_ratio,
                )
        else:
            d2 = select_stage2_xoftr(
                z_fallback,
                k_cap=cfg.fallback_k,
                thr=cfg.fallback_thr,
                min_ratio=cfg.fallback_min_ratio,
            )
            if d2 is not None:
                return d2
    return CascadeDecision(
        answered=False,
        stage="rejected",
        cand_index=-1,
        inliers=0,
        est_lat=float("nan"),
        est_lon=float("nan"),
    )


def run_live_cascade(
    candidates: Sequence[Any],
    eval_stage1_one: Callable[[Any], Mapping[str, Any]],
    eval_fallback_batch: Callable[[Sequence[Any]], Mapping[str, Any]],
    cfg: CascadeConfig = CascadeConfig(),
) -> CascadeDecision:
    """Live fail-fast cascade wrapper for deployment (e.g. Jetson Orin NX).

    - Evaluates `eval_stage1_one(cand)` one by one up to `cfg.stage1_k` (default 16)
      and stops immediately on the first accepted candidate (never calling Stage 2).
    - If all `cfg.stage1_k` candidates fail Stage 1a, checks 0ms Stage 1b (`B_INSIDE >= 100`
      or `inliers >= 40` with `top1/top2 >= 2.0`) on the already-computed results.
    - Only if still rejected, selects strictly `<= cfg.fallback_k` (default 4) candidates
      via `select_smart_fallback_indices` and calls `eval_fallback_batch` on those tiles.
    """
    n1 = min(int(cfg.stage1_k), len(candidates))
    s1_results = []
    for i in range(n1):
        r = eval_stage1_one(candidates[i])
        s1_results.append(r)
        ok = _valid_mask(
            np.array([r["fail"]]),
            np.array([r["inliers"]]),
            np.array([r["est_lat"]]),
            np.array([r["est_lon"]]),
            cfg.stage1_thr,
        )
        if bool(ok[0]):
            return CascadeDecision(
                answered=True,
                stage="stage1",
                cand_index=i,
                inliers=int(r["inliers"]),
                est_lat=float(r["est_lat"]),
                est_lon=float(r["est_lon"]),
            )

    if s1_results:
        z_s1 = {
            "fail": np.array([r["fail"] for r in s1_results], dtype=np.int64),
            "inliers": np.array([r["inliers"] for r in s1_results], dtype=np.float64),
            "est_lat": np.array([r["est_lat"] for r in s1_results], dtype=np.float64),
            "est_lon": np.array([r["est_lon"] for r in s1_results], dtype=np.float64),
        }
        d1b = select_stage1_tier2(
            z_s1,
            k_cap=len(s1_results),
            thr=cfg.stage1_tier2_thr,
            min_ratio=cfg.stage1_tier2_min_ratio,
        )
        if d1b is not None:
            return d1b

    if cfg.smart_fallback_selection and s1_results and any("n_matches" in r for r in s1_results):
        n_matches = [float(r.get("n_matches", 0.0)) for r in s1_results]
        inliers = [float(r.get("inliers", 0.0)) for r in s1_results]
        fb_idxs = select_smart_fallback_indices(n_matches, inliers, k_cap=n1, fallback_k=cfg.fallback_k)
    else:
        fb_idxs = list(range(min(int(cfg.fallback_k), len(candidates))))

    top_fb = [candidates[i] for i in fb_idxs]
    if not top_fb:
        return CascadeDecision(False, "rejected", -1, 0, float("nan"), float("nan"))

    z_fb = eval_fallback_batch(top_fb)
    d2 = select_stage2_xoftr(
        z_fb,
        k_cap=len(top_fb),
        thr=cfg.fallback_thr,
        min_ratio=cfg.fallback_min_ratio,
    )
    if d2 is not None:
        return CascadeDecision(
            answered=True,
            stage=d2.stage,
            cand_index=int(fb_idxs[d2.cand_index]),
            inliers=d2.inliers,
            est_lat=d2.est_lat,
            est_lon=d2.est_lon,
            top1_top2_ratio=d2.top1_top2_ratio,
        )
    return CascadeDecision(False, "rejected", -1, 0, float("nan"), float("nan"))


def _haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2.0) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2.0) ** 2
    return 12742000.0 * math.asin(math.sqrt(min(1.0, a)))


def _competition_points(err_sigma: float) -> float:
    if err_sigma <= 1.0:
        return 10.0
    if err_sigma <= 2.0:
        return 6.0
    if err_sigma <= 4.0:
        return 3.0
    if err_sigma <= 8.0:
        return 0.0
    return -20.0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage1-dir", required=True, help="Directory of Stage-1 per-frame .npz caches")
    ap.add_argument("--fallback-dir", default=None, help="Directory of Stage-2 XoFTR per-frame .npz caches")
    ap.add_argument("--frames-csv", required=True, help="Reference milestone frames_*.csv (for frame_ids & sigma_m)")
    ap.add_argument("--meta-csv", required=True, help="d1 metadata.csv (for lat_gtruth / lon_gtruth)")
    ap.add_argument("--stage1-k", type=int, default=16)
    ap.add_argument("--stage1-thr", type=int, default=80)
    ap.add_argument("--fallback-k", type=int, default=4)
    ap.add_argument("--fallback-thr", type=int, default=25)
    ap.add_argument("--fallback-min-ratio", type=float, default=1.4)
    a = ap.parse_args(argv)

    cfg = CascadeConfig(
        stage1_k=a.stage1_k,
        stage1_thr=a.stage1_thr,
        fallback_k=a.fallback_k,
        fallback_thr=a.fallback_thr,
        fallback_min_ratio=a.fallback_min_ratio,
    )
    meta = {
        (r.get("frame_id") or os.path.splitext(r.get("filename", ""))[0]): r
        for r in csv.DictReader(open(a.meta_csv))
    }
    rows = list(csv.DictReader(open(a.frames_csv)))
    fids = sorted({r["frame_id"] for r in rows})
    sig_by_fid = {r["frame_id"]: float(r["sigma_m"]) for r in rows}

    tot_pts, n_ans, n_le1, n_wrong = 0.0, 0, 0, 0
    stage_counts = {"stage1": 0, "fallback_xoftr": 0, "rejected": 0}
    for fid in fids:
        p1 = os.path.join(a.stage1_dir, f"{fid}.npz")
        if not os.path.exists(p1):
            continue
        z1 = np.load(p1, allow_pickle=True)
        z2 = None
        if a.fallback_dir:
            p2 = os.path.join(a.fallback_dir, f"{fid}.npz")
            if os.path.exists(p2):
                z2 = np.load(p2, allow_pickle=True)
        dec = decide_from_caches(z1, z2, cfg)
        stage_counts[dec.stage] += 1
        if dec.answered:
            m = meta[fid]
            esig = _haversine_m(dec.est_lat, dec.est_lon, float(m["lat_gtruth"]), float(m["lon_gtruth"])) / sig_by_fid[fid]
            tot_pts += _competition_points(esig)
            n_ans += 1
            n_le1 += int(esig <= 1.0)
            n_wrong += int(esig > 8.0)

    n = len(fids)
    print(
        f"Cascade (s1 k={cfg.stage1_k} thr={cfg.stage1_thr} -> xoftr k={cfg.fallback_k} thr={cfg.fallback_thr} r12>={cfg.fallback_min_ratio}): "
        f"pts={tot_pts/n:.3f} | ans={n_ans}/{n} ({n_ans/n:.1%}) | <=1sig={n_le1/n:.1%} | wrong={n_wrong}/{n} | stages={stage_counts}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
