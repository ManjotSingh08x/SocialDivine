#!/usr/bin/env python3
"""Position-consensus answer rule on top of fine_retrieval_exp per-frame caches.

Operates directly on ablate.py / exp.py caches (`A.cache_file(split, arm, margin, setting, fid)`),
with vote-deduped greedy position clustering, a strict `wrong (>8 sigma) <= 0.5%` guard, and
honest 5-fold out-of-fold CV on the tune split before any test evaluation.

  python consensus.py tune --arm F_disk --margin m0.30 --setting 0 --base-thr 12 [--freeze]
  python consensus.py test --arm F_disk --margin m0.30 --setting 0 --allow-test
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import exp  # noqa: E402

A, MS = exp.A, exp.MS
SC = MS.SC

N_LOWS = (6, 8, 10, 12, 16, 20)
TS = (12, 16, 20, 25, 30, 40)
RADII = (1, 2, 4, 6)
CMINS = (2, 3, math.inf)
RULES = ("consensus", "consensus_best")
COARSES = MS.COARSES
OBJ_K = MS.OBJ_K
GUARD_WRONG = 0.005
N_FOLDS = 5


def frozen_path(arm, margin, setting):
    return os.path.join(A.FROZEN, f"consensus_{arm}_{margin}_s{int(setting)}.json")


def test_out_path(arm, margin, setting):
    return os.path.join(A.OUT, f"consensus_test_{arm}_{margin}_s{int(setting)}.json")


# ---- geometry & eligibility ----------------------------------------------------------------------------------------

def _local_xy(lat, lon, lat0, lon0):
    """Metres east/north of (lat0, lon0) (WGS84 degree lengths); NaN where estimate is not finite."""
    p = math.radians(lat0)
    m_lat = 111132.92 - 559.82 * math.cos(2 * p) + 1.175 * math.cos(4 * p)
    m_lon = 111412.84 * math.cos(p) - 93.5 * math.cos(3 * p)
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    ok = np.isfinite(lat) & np.isfinite(lon) & (np.abs(lat) <= 90) & (np.abs(lon) <= 180)
    xy = np.full((len(lat), 2), np.nan)
    xy[ok, 0] = (lon[ok] - lon0) * m_lon
    xy[ok, 1] = (lat[ok] - lat0) * m_lat
    return xy


def _xy_to_latlon(xy, lat0, lon0):
    p = math.radians(lat0)
    m_lat = 111132.92 - 559.82 * math.cos(2 * p) + 1.175 * math.cos(4 * p)
    m_lon = 111412.84 * math.cos(p) - 93.5 * math.cos(3 * p)
    return lat0 + xy[1] / m_lat, lon0 + xy[0] / m_lon


def _geodesic(lat, lon, lat0, lon0):
    """score.geodesic_m, vectorised with 2 dummy points to avoid pyproj 1-element DeprecationWarning."""
    lat, lon = np.atleast_1d(np.asarray(lat, float)), np.atleast_1d(np.asarray(lon, float))
    n = len(lat)
    lat, lon = np.append(lat, [lat0, lat0]), np.append(lon, [lon0, lon0])
    return SC.geodesic_m(lat, lon, lat0, lon0)[:n]


def eligible(Z, n_low):
    """Plausible candidates in cache dict Z: finite est_lat/est_lon, all non-inlier gates pass, inliers >= n_low."""
    lat = np.asarray(Z["est_lat"], float)
    lon = np.asarray(Z["est_lon"], float)
    fail = np.asarray(Z["fail"], np.int64)
    inl = np.nan_to_num(np.asarray(Z["inliers"], float), nan=0.0)
    finite = np.isfinite(lat) & np.isfinite(lon) & (np.abs(lat) <= 90) & (np.abs(lon) <= 180)
    return finite & (fail >= 0) & ((fail & ~1) == 0) & (inl >= float(n_low))


class Frame:
    """One frame: coarse lists L + ablate.py per-frame cache Z expanded to union length U = len(L['pos'])."""

    def __init__(self, L, Z):
        self.L, self.Z = L, Z
        self.fid = str(L["frame_id"])
        self.band = str(L["band"])
        self.group = MS.GROUPS[self.band]
        self.sigma = SC.reference_sigma(float(L["alt"]), float(L["cam_fx"]))
        self.lat0, self.lon0 = float(L["lat_gt"]), float(L["lon_gt"])
        self.tile_m = float(L["tile_m"])

        U = len(L["pos"])
        rows_m = np.asarray(Z["rows"], np.int64) if "rows" in Z else np.arange(U, dtype=np.int64)
        est_lat = np.full(U, np.nan, dtype=np.float64)
        est_lon = np.full(U, np.nan, dtype=np.float64)
        inl = np.zeros(U, dtype=np.float64)
        nm = np.zeros(U, dtype=np.float64)
        fail = np.full(U, -1, dtype=np.int64)
        scale = np.full(U, np.nan, dtype=np.float64)
        rot_deg = np.full(U, np.nan, dtype=np.float64)

        if len(rows_m):
            est_lat[rows_m] = np.asarray(Z["est_lat"], float)
            est_lon[rows_m] = np.asarray(Z["est_lon"], float)
            inl[rows_m] = np.nan_to_num(np.asarray(Z["inliers"], float), nan=0.0)
            fail[rows_m] = np.asarray(Z["fail"], np.int64)
            if "n_matches" in Z:
                nm[rows_m] = np.nan_to_num(np.asarray(Z["n_matches"], float), nan=0.0)
            if "scale" in Z:
                scale[rows_m] = np.asarray(Z["scale"], float)
            if "rot_deg" in Z:
                rot_deg[rows_m] = np.asarray(Z["rot_deg"], float)

        self.full = {
            "est_lat": est_lat, "est_lon": est_lon, "inliers": inl, "n_matches": nm,
            "fail": fail, "scale": scale, "rot_deg": rot_deg,
        }
        self.xy = _local_xy(est_lat, est_lon, self.lat0, self.lon0)
        self.err = np.hypot(self.xy[:, 0], self.xy[:, 1])
        self.finite = np.isfinite(self.err)
        self.gerr = _geodesic(est_lat, est_lon, self.lat0, self.lon0)
        self.inl = inl
        self.nm = nm
        self.fail = fail
        if "cluster" in Z:
            cl = np.full(U, -1, dtype=np.int64)
            if len(rows_m):
                cl[rows_m] = np.asarray(Z["cluster"], np.int64)
            self.cl = cl
        else:
            self.cl = None

    def sel(self, coarse, k=OBJ_K):
        return SC._select(self.L, coarse, k)

    def distinct(self, sel):
        """Drop rows sharing a non-negative `cluster` id with an earlier row."""
        if self.cl is None:
            return sel
        seen, keep = set(), []
        for u in sel:
            c = int(self.cl[u])
            if c >= 0:
                if c in seen:
                    continue
                seen.add(c)
            keep.append(int(u))
        return np.asarray(keep, int)

    def pos_distinct(self, rows, elig, r):
        """Collapse eligible rows whose tile centres are within tile_m/2 AND estimates within r*sigma.
        Keeps higher inliers (tie: earlier rank) in the earlier slot."""
        pos, kept = self.L["pos"], []
        half_tile = self.tile_m / 2.0
        rad = float(r) * self.sigma
        for u in rows:
            u = int(u)
            if elig[u]:
                for j, v in enumerate(kept):
                    if (elig[v] and np.hypot(*(pos[u] - pos[v])) <= half_tile
                            and np.hypot(*(self.xy[u] - self.xy[v])) <= rad):
                        if self.inl[u] > self.inl[v]:
                            kept[j] = u
                        break
                else:
                    kept.append(u)
            else:
                kept.append(u)
        return np.asarray(kept, int)

    def eligible(self, n_low):
        return eligible(self.full, n_low)


# ---- clustering & answers ------------------------------------------------------------------------------------------

def best_cluster(F, sel, n_low, r):
    """Vote-deduped greedy position clustering in coarse rank order within radius r*sigma.
    -> dict(rows, sum, count, mean_xy, best_row) or None."""
    elig = F.eligible(n_low)
    rows = [int(u) for u in F.distinct(sel) if elig[u]]
    if not rows:
        return None
    rows = list(F.pos_distinct(rows, elig, r))
    rad = float(r) * F.sigma
    seeds, members = [], []
    for u in rows:
        for ci, s in enumerate(seeds):
            if np.hypot(*(F.xy[u] - F.xy[s])) <= rad:
                members[ci].append(u)
                break
        else:
            seeds.append(u)
            members.append([u])
    best = None
    for m in members:
        tot = float(F.inl[m].sum())
        if best is None or tot > best[0]:     # strict: ties keep earlier first member
            best = (tot, m)
    tot, m = best
    w = F.inl[m]
    mean = (F.xy[m] * w[:, None]).sum(0) / w.sum() if w.sum() > 0 else F.xy[m].mean(0)
    bi = m[int(np.argmax(w))]                 # first max = earliest rank on tie
    return dict(rows=m, sum=tot, count=len(m), mean_xy=mean, best_row=bi)


def first_accepted_answer(F, sel, base_thr):
    """Baseline first_accepted at min_inliers = base_thr. -> (err_m, row) or None."""
    elig = F.eligible(base_thr)
    ok = elig[sel]
    if not ok.any():
        return None
    u = int(sel[int(np.argmax(ok))])
    return float(F.gerr[u]), u


def consensus_answer(F, sel, params):
    """Apply a consensus parameter dict {rule, n_low, T, r, c_min}. -> (err_m, row, cl) or None."""
    rule = params["rule"]
    if rule not in RULES:
        raise ValueError(f"unknown rule {rule!r}")
    cl = best_cluster(F, sel, params["n_low"], params["r"])
    c_min = float(params["c_min"])
    if cl is None or not (cl["sum"] >= float(params["T"]) or cl["count"] >= c_min):
        return None
    if rule == "consensus":
        lat, lon = _xy_to_latlon(cl["mean_xy"], F.lat0, F.lon0)
        err_m = float(_geodesic(lat, lon, F.lat0, F.lon0)[0])
    else:
        err_m = float(F.gerr[cl["best_row"]])
    return err_m, cl["best_row"], cl


def _pts_err(F, e):
    return SC.points(float(e), F.sigma) if np.isfinite(e) else 0


# ---- CV evaluation & grid selection --------------------------------------------------------------------------------

def oof_folds(fids, n_folds=N_FOLDS):
    """Deterministic fold assignment grouped by sorted frame_id: i % n_folds."""
    u = sorted(set(fids))
    return {f: i % n_folds for i, f in enumerate(u)}


def _metrics_from_arrays(pts, wrong, ans):
    return {
        "mean_points": float(np.mean(pts)) if len(pts) else float("nan"),
        "wrong": float(np.mean(wrong)) if len(wrong) else float("nan"),
        "answered": float(np.mean(ans)) if len(ans) else float("nan"),
    }


def _precompute_grid(ctxs, n_lows=N_LOWS, radii=RADII):
    """Precompute cluster outcomes for every (n_low, r) pair across all contexts once."""
    n = len(ctxs)
    by_frame = {}
    for i, (F, _) in enumerate(ctxs):
        by_frame.setdefault(F.fid, []).append(i)
    pre = {}
    for n_low, r in itertools.product(n_lows, radii):
        sums = np.zeros(n, dtype=np.float64)
        counts = np.zeros(n, dtype=np.int64)
        pm = np.zeros(n, dtype=np.float64)
        pb = np.zeros(n, dtype=np.float64)
        gm = np.zeros(n, dtype=bool)
        gb = np.zeros(n, dtype=bool)
        cls = [best_cluster(F, sel, n_low, r) for F, sel in ctxs]
        for ids in by_frame.values():
            valid = [i for i in ids if cls[i] is not None]
            if not valid:
                continue
            F = ctxs[valid[0]][0]
            lat, lon = _xy_to_latlon(np.array([cls[i]["mean_xy"] for i in valid]).T, F.lat0, F.lon0)
            em = _geodesic(lat, lon, F.lat0, F.lon0)
            for i, e in zip(valid, em):
                pm[i] = _pts_err(F, e)
                gm[i] = bool(np.isfinite(e) and e > 8.0 * F.sigma)
        for i, cl in enumerate(cls):
            if cl is None:
                continue
            F = ctxs[i][0]
            sums[i] = cl["sum"]
            counts[i] = cl["count"]
            eb = float(F.gerr[cl["best_row"]])
            pb[i] = _pts_err(F, eb)
            gb[i] = bool(np.isfinite(eb) and eb > 8.0 * F.sigma)
        pre[(n_low, r)] = (sums, counts, pm, gm, pb, gb)
    return pre


def _select_on_indices(pre, idx, guard_wrong=GUARD_WRONG, ts=TS, cmins=CMINS):
    """Select best (rule, n_low, T, r, c_min) on context subset `idx` subject to wrong <= guard_wrong."""
    best_pass = None
    best_any = None
    for (n_low, r), (sums, counts, pm, gm, pb, gb) in pre.items():
        s_i, c_i = sums[idx], counts[idx]
        pm_i, gm_i = pm[idx], gm[idx]
        pb_i, gb_i = pb[idx], gb[idx]
        has = c_i > 0
        for T, cm in itertools.product(ts, cmins):
            acc = has & ((s_i >= T) | (c_i >= cm))
            ans_rate = float(acc.mean())
            for rule, p_arr, g_arr in (("consensus", pm_i, gm_i), ("consensus_best", pb_i, gb_i)):
                mp = float((p_arr * acc).mean())
                wr = float((g_arr & acc).mean())
                prm = {"rule": rule, "n_low": int(n_low), "T": int(T), "r": int(r), "c_min": float(cm)}
                met = {"mean_points": mp, "wrong": wr, "answered": ans_rate}
                # Conservative tie-break: higher points, lower wrong, higher T, higher n_low, smaller r, larger c_min
                rank_pass = (round(mp, 9), -round(wr, 9), T, n_low, -r, float(cm), 1 if rule == "consensus" else 0)
                if wr <= guard_wrong + 1e-12:
                    if best_pass is None or rank_pass > best_pass[0]:
                        best_pass = (rank_pass, prm, met)
                rank_any = (-round(wr, 9), round(mp, 9), T, n_low, -r, float(cm), 1 if rule == "consensus" else 0)
                if best_any is None or rank_any > best_any[0]:
                    best_any = (rank_any, prm, met)
    if best_pass is not None:
        return best_pass[1], best_pass[2], True
    return best_any[1], best_any[2], False


def _eval_choice_on_indices(pre, choice, idx):
    """Return (pts, wrong, ans) arrays for context indices `idx` under `choice`."""
    sums, counts, pm, gm, pb, gb = pre[(choice["n_low"], choice["r"])]
    s_i, c_i = sums[idx], counts[idx]
    acc = (c_i > 0) & ((s_i >= choice["T"]) | (c_i >= float(choice["c_min"])))
    p_arr, g_arr = (pm[idx], gm[idx]) if choice["rule"] == "consensus" else (pb[idx], gb[idx])
    return p_arr * acc, g_arr & acc, acc


def cv_evaluate(frames, base_thr=12, guard_wrong=GUARD_WRONG, coarses=COARSES, k=OBJ_K,
                n_folds=N_FOLDS, n_lows=N_LOWS, ts=TS, radii=RADII, cmins=CMINS):
    """Run full-tune selection + honest deterministic 5-fold OOF CV on `frames`.

    Returns a dict containing baseline, full_tune, oof, by_band, params, fold_params, and counts.
    """
    ctxs = [(F, F.sel(c, k)) for F in frames for c in coarses if c in F.L["idx"]]
    n = len(ctxs)
    if n == 0:
        raise ValueError("no evaluation contexts (coarse lists missing)")

    base_pts = np.zeros(n, dtype=np.float64)
    base_wrong = np.zeros(n, dtype=bool)
    base_ans = np.zeros(n, dtype=bool)
    for i, (F, sel) in enumerate(ctxs):
        a = first_accepted_answer(F, sel, base_thr)
        if a is not None:
            e, _ = a
            base_pts[i] = _pts_err(F, e)
            base_wrong[i] = bool(np.isfinite(e) and e > 8.0 * F.sigma)
            base_ans[i] = True

    pre = _precompute_grid(ctxs, n_lows=n_lows, radii=radii)
    all_idx = np.arange(n, dtype=np.int64)
    full_params, full_met, full_guard_ok = _select_on_indices(pre, all_idx, guard_wrong=guard_wrong, ts=ts, cmins=cmins)
    full_pts, full_wrong, full_ans = _eval_choice_on_indices(pre, full_params, all_idx)

    fids = [F.fid for F in frames]
    nf = min(int(n_folds), len(set(fids)))
    oof_pts = np.zeros(n, dtype=np.float64)
    oof_wrong = np.zeros(n, dtype=bool)
    oof_ans = np.zeros(n, dtype=bool)
    fold_params = []

    if nf >= 2:
        fold_of = oof_folds(fids, nf)
        ctx_fold = np.array([fold_of[F.fid] for F, _ in ctxs], dtype=np.int64)
        for f in range(nf):
            tr_idx = np.where(ctx_fold != f)[0]
            te_idx = np.where(ctx_fold == f)[0]
            prm, tr_met, g_ok = _select_on_indices(pre, tr_idx, guard_wrong=guard_wrong, ts=ts, cmins=cmins)
            p_te, w_te, a_te = _eval_choice_on_indices(pre, prm, te_idx)
            oof_pts[te_idx] = p_te
            oof_wrong[te_idx] = w_te
            oof_ans[te_idx] = a_te
            fold_params.append({"fold": f, "params": prm, "guard_passed": g_ok, "train": tr_met,
                                "val": _metrics_from_arrays(p_te, w_te, a_te)})
    else:
        oof_pts, oof_wrong, oof_ans = full_pts.copy(), full_wrong.copy(), full_ans.copy()
        fold_params.append({"fold": 0, "params": full_params, "guard_passed": full_guard_ok,
                            "train": full_met, "val": full_met})

    baseline = _metrics_from_arrays(base_pts, base_wrong, base_ans)
    full_tune = {**_metrics_from_arrays(full_pts, full_wrong, full_ans),
                 "delta_points": float(full_pts.mean() - base_pts.mean()),
                 "guard_passed": bool(full_guard_ok)}
    oof = {**_metrics_from_arrays(oof_pts, oof_wrong, oof_ans),
           "delta_points": float(oof_pts.mean() - base_pts.mean()),
           "guard_passed": bool(oof_wrong.mean() <= guard_wrong + 1e-12),
           "n_folds": nf}

    by_band = {}
    for g in MS.GROUP_ORDER:
        g_idx = np.array([i for i, (F, _) in enumerate(ctxs) if F.group == g], dtype=np.int64)
        if len(g_idx) == 0:
            continue
        bp = float(base_pts[g_idx].mean())
        fp = float(full_pts[g_idx].mean())
        op = float(oof_pts[g_idx].mean())
        by_band[g] = {
            "n_frames": len({ctxs[i][0].fid for i in g_idx}),
            "base_points": bp,
            "full_tune_points": fp,
            "full_tune_delta": fp - bp,
            "oof_points": op,
            "oof_delta": op - bp,
            "base_wrong": float(base_wrong[g_idx].mean()),
            "oof_wrong": float(oof_wrong[g_idx].mean()),
            "base_answered": float(base_ans[g_idx].mean()),
            "oof_answered": float(oof_ans[g_idx].mean()),
        }

    return {
        "n_frames": len(frames),
        "n_contexts": n,
        "base_thr": int(base_thr),
        "guard_wrong": float(guard_wrong),
        "coarses": list(coarses),
        "k": int(k),
        "params": full_params,
        "baseline": baseline,
        "full_tune": full_tune,
        "oof": oof,
        "by_band": by_band,
        "fold_params": fold_params,
    }


def paired_bootstrap(a_by_frame, b_by_frame, rng_seed=0, n=4000):
    """Paired bootstrap of mean points (frame = unit) for consensus (a) minus baseline (b)."""
    fids = sorted(set(a_by_frame) & set(b_by_frame))
    dd = np.array([a_by_frame[f] - b_by_frame[f] for f in fids], dtype=np.float64)
    if len(dd) == 0:
        return {"n": 0, "delta": float("nan"), "ci95": [float("nan"), float("nan")], "gained": 0, "lost": 0}
    rng = np.random.default_rng(rng_seed)
    idx = rng.integers(0, len(dd), size=(n, len(dd)))
    bs = dd[idx].mean(axis=1)
    return {
        "n": int(len(dd)),
        "delta": round(float(dd.mean()), 4),
        "ci95": [round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)],
        "gained": int((dd > 0).sum()),
        "lost": int((dd < 0).sum()),
    }


def evaluate_frozen(frames, params, base_thr, coarses=COARSES, k=OBJ_K, rng_seed=0, n_boot=4000):
    """Evaluate a fixed consensus `params` vs baseline `first_accepted` at `base_thr` with paired bootstrap."""
    ctxs = [(F, F.sel(c, k)) for F in frames for c in coarses if c in F.L["idx"]]
    n = len(ctxs)
    if n == 0:
        raise ValueError("no evaluation contexts (coarse lists missing)")

    base_pts = np.zeros(n, dtype=np.float64)
    base_wrong = np.zeros(n, dtype=bool)
    base_ans = np.zeros(n, dtype=bool)
    cons_pts = np.zeros(n, dtype=np.float64)
    cons_wrong = np.zeros(n, dtype=bool)
    cons_ans = np.zeros(n, dtype=bool)

    per_frame_base, per_frame_cons = {}, {}
    for i, (F, sel) in enumerate(ctxs):
        ab = first_accepted_answer(F, sel, base_thr)
        if ab is not None:
            e, _ = ab
            base_pts[i] = _pts_err(F, e)
            base_wrong[i] = bool(np.isfinite(e) and e > 8.0 * F.sigma)
            base_ans[i] = True
        ac = consensus_answer(F, sel, params)
        if ac is not None:
            e, _, _ = ac
            cons_pts[i] = _pts_err(F, e)
            cons_wrong[i] = bool(np.isfinite(e) and e > 8.0 * F.sigma)
            cons_ans[i] = True
        per_frame_base.setdefault(F.fid, []).append(base_pts[i])
        per_frame_cons.setdefault(F.fid, []).append(cons_pts[i])

    a_f = {f: float(np.mean(v)) for f, v in per_frame_cons.items()}
    b_f = {f: float(np.mean(v)) for f, v in per_frame_base.items()}

    by_band = {}
    for g in MS.GROUP_ORDER:
        g_idx = np.array([i for i, (F, _) in enumerate(ctxs) if F.group == g], dtype=np.int64)
        if len(g_idx) == 0:
            continue
        bp = float(base_pts[g_idx].mean())
        cp = float(cons_pts[g_idx].mean())
        by_band[g] = {
            "n_frames": len({ctxs[i][0].fid for i in g_idx}),
            "base_points": bp,
            "consensus_points": cp,
            "delta_points": cp - bp,
            "base_wrong": float(base_wrong[g_idx].mean()),
            "consensus_wrong": float(cons_wrong[g_idx].mean()),
            "base_answered": float(base_ans[g_idx].mean()),
            "consensus_answered": float(cons_ans[g_idx].mean()),
        }

    return {
        "n_frames": len(frames),
        "n_contexts": n,
        "base_thr": int(base_thr),
        "params": dict(params),
        "baseline": _metrics_from_arrays(base_pts, base_wrong, base_ans),
        "consensus": {**_metrics_from_arrays(cons_pts, cons_wrong, cons_ans),
                      "delta_points": float(cons_pts.mean() - base_pts.mean())},
        "paired_bootstrap": paired_bootstrap(a_f, b_f, rng_seed=rng_seed, n=n_boot),
        "by_band": by_band,
    }


# ---- I/O helpers ---------------------------------------------------------------------------------------------------

def _jsonable(o):
    if isinstance(o, dict):
        return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (float, np.floating)) and math.isinf(o):
        return "inf" if o > 0 else "-inf"
    if isinstance(o, np.generic):
        return o.item()
    return o


def _write_json_atomic(path, payload):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as fh:
        json.dump(_jsonable(payload), fh, indent=2)
    os.replace(tmp, path)


def _sha256(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def load_frames(split, arm, margin, setting, limit=None):
    fr = MS.frames(split, limit)
    out, missing = [], []
    for ctx, L in fr:
        p = A.cache_file(split, arm, margin, int(setting), ctx["frame_id"])
        if not os.path.exists(p):
            missing.append(ctx["frame_id"])
            continue
        out.append(Frame(L, MS.load_npz(p)))
    if missing:
        raise SystemExit(f"missing {len(missing)}/{len(fr)} {split} caches for {arm} {margin} s{setting} "
                         f"(e.g. {missing[:3]}); run `exp.py run` first")
    return out


def load_frozen(arm, margin, setting):
    path = frozen_path(arm, margin, setting)
    if not os.path.exists(path):
        raise SystemExit(f"no frozen consensus file {path}; run `python consensus.py tune --arm {arm} "
                         f"--margin {margin} --setting {setting} --freeze` first")
    with open(path) as fh:
        d = json.load(fh)
    try:
        if d["arm"] != arm or d["margin"] != margin or int(d["setting"]) != int(setting):
            raise SystemExit(f"{path}: frozen target ({d['arm']}, {d['margin']}, s{d['setting']}) "
                             f"!= ({arm}, {margin}, s{setting})")
        p = d["params"]
        for k in ("rule", "n_low", "T", "r", "c_min"):
            p[k]
        p["c_min"] = float(p["c_min"])
        int(d["base_thr"])
    except (KeyError, TypeError, ValueError) as e:
        raise SystemExit(f"{path}: invalid frozen json ({e})")
    d["_sha256"] = _sha256(path)
    return d


# ---- CLI entrypoints -----------------------------------------------------------------------------------------------

def _print_tune_summary(arm, margin, setting, res):
    b, ft, oof, prm = res["baseline"], res["full_tune"], res["oof"], res["params"]
    print(f"\n=== Consensus Tune ({arm} {margin} s{setting}, base_thr={res['base_thr']}, "
          f"guard_wrong<={res['guard_wrong']:.3%}, n_frames={res['n_frames']}) ===")
    print(f"Selected (full tune): rule={prm['rule']} n_low={prm['n_low']} T={prm['T']} "
          f"r={prm['r']} c_min={prm['c_min']}")
    print(f"{'Mode':18s} {'Points':>8s} {'Delta':>8s} {'Wrong':>8s} {'Answered':>9s}")
    print("-" * 56)
    print(f"{'baseline (t' + str(res['base_thr']) + ')':18s} {b['mean_points']:8.3f} {0.0:+8.3f} "
          f"{b['wrong']:8.4f} {b['answered']:9.3f}")
    print(f"{'full_tune':18s} {ft['mean_points']:8.3f} {ft['delta_points']:+8.3f} "
          f"{ft['wrong']:8.4f} {ft['answered']:9.3f}")
    print(f"{'oof_5fold':18s} {oof['mean_points']:8.3f} {oof['delta_points']:+8.3f} "
          f"{oof['wrong']:8.4f} {oof['answered']:9.3f}")
    if res["by_band"]:
        print(f"\n{'Band':10s} {'N':>4s} {'Base':>8s} {'Full':>8s} {'OOF':>8s} {'OOF dPts':>9s} {'OOF Wrng':>9s}")
        print("-" * 62)
        for g, row in res["by_band"].items():
            print(f"{g:10s} {row['n_frames']:4d} {row['base_points']:8.3f} {row['full_tune_points']:8.3f} "
                  f"{row['oof_points']:8.3f} {row['oof_delta']:+9.3f} {row['oof_wrong']:9.4f}")
    print()


def _print_test_summary(arm, margin, setting, res):
    b, c, pb = res["baseline"], res["consensus"], res["paired_bootstrap"]
    print(f"\n=== Consensus Test ({arm} {margin} s{setting}, base_thr={res['base_thr']}, n_frames={res['n_frames']}) ===")
    print(f"{'Mode':18s} {'Points':>8s} {'Delta':>8s} {'Wrong':>8s} {'Answered':>9s}")
    print("-" * 56)
    print(f"{'baseline (t' + str(res['base_thr']) + ')':18s} {b['mean_points']:8.3f} {0.0:+8.3f} "
          f"{b['wrong']:8.4f} {b['answered']:9.3f}")
    print(f"{'consensus':18s} {c['mean_points']:8.3f} {c['delta_points']:+8.3f} "
          f"{c['wrong']:8.4f} {c['answered']:9.3f}")
    print(f"Paired bootstrap (n={pb['n']}): delta={pb['delta']:+.4f}, 95% CI={pb['ci95']}, "
          f"gained={pb['gained']}, lost={pb['lost']}")
    if res["by_band"]:
        print(f"\n{'Band':10s} {'N':>4s} {'Base':>8s} {'Cons':>8s} {'dPts':>8s} {'Wrng':>8s}")
        print("-" * 52)
        for g, row in res["by_band"].items():
            print(f"{g:10s} {row['n_frames']:4d} {row['base_points']:8.3f} {row['consensus_points']:8.3f} "
                  f"{row['delta_points']:+8.3f} {row['consensus_wrong']:8.4f}")
    print()


def cmd_tune(arm, margin, setting, base_thr=12, guard_wrong=GUARD_WRONG, freeze=False, force=False, limit=None):
    fz_path = frozen_path(arm, margin, setting)
    if freeze and os.path.exists(fz_path) and not force:
        raise SystemExit(f"refusing to overwrite frozen file {fz_path}; pass --force to refreeze")
    frames = load_frames("tune", arm, margin, setting, limit=limit)
    res = cv_evaluate(frames, base_thr=base_thr, guard_wrong=guard_wrong)
    payload = {"arm": arm, "margin": margin, "setting": int(setting), **res,
               "created": time.strftime("%Y-%m-%d %H:%M:%S")}
    _print_tune_summary(arm, margin, setting, res)
    print(json.dumps(_jsonable(payload), indent=2))
    if freeze:
        _write_json_atomic(fz_path, payload)
        print(f"wrote {fz_path}")
    return payload


def cmd_test(arm, margin, setting, allow_test=False, force=False, limit=None):
    if not allow_test:
        raise SystemExit("refusing to evaluate on test without --allow-test")
    out_path = test_out_path(arm, margin, setting)
    if os.path.exists(out_path) and not force:
        raise SystemExit(f"refusing to overwrite {out_path}; test is scored once (pass --force to rerun)")
    fz = load_frozen(arm, margin, setting)
    frames = load_frames("test", arm, margin, setting, limit=limit)
    res = evaluate_frozen(frames, fz["params"], fz["base_thr"])
    payload = {"arm": arm, "margin": margin, "setting": int(setting), "frozen_sha": fz["_sha256"],
               "created": time.strftime("%Y-%m-%d %H:%M:%S"), **res}
    _write_json_atomic(out_path, payload)
    _print_test_summary(arm, margin, setting, res)
    print(json.dumps(_jsonable(payload), indent=2))
    print(f"wrote {out_path}")
    return payload


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    pt = sub.add_parser("tune", help="grid search + 5-fold OOF CV on tune split")
    pt.add_argument("--arm", default="F_disk")
    pt.add_argument("--margin", default="m0.30")
    pt.add_argument("--setting", type=int, default=0)
    pt.add_argument("--base-thr", type=int, default=12)
    pt.add_argument("--guard-wrong", type=float, default=GUARD_WRONG)
    pt.add_argument("--freeze", action="store_true", help="atomically write frozen/consensus_<arm>_<margin>_s<setting>.json")
    pt.add_argument("--force", action="store_true", help="allow overwriting an existing frozen json")
    pt.add_argument("--limit", type=int, default=None)

    pe = sub.add_parser("test", help="evaluate frozen consensus rule once on test split")
    pe.add_argument("--arm", default="F_disk")
    pe.add_argument("--margin", default="m0.30")
    pe.add_argument("--setting", type=int, default=0)
    pe.add_argument("--allow-test", action="store_true", help="required explicit confirmation to touch test split")
    pe.add_argument("--force", action="store_true", help="allow overwriting an existing test result")
    pe.add_argument("--limit", type=int, default=None)

    a = ap.parse_args(argv)
    if a.cmd == "tune":
        cmd_tune(a.arm, a.margin, a.setting, a.base_thr, a.guard_wrong, a.freeze, a.force, a.limit)
    else:
        cmd_test(a.arm, a.margin, a.setting, a.allow_test, a.force, a.limit)


if __name__ == "__main__":
    main()
