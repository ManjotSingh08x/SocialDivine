#!/usr/bin/env python3
"""Hardening the fine stage against hard extra candidates: two new answer rules on top of the per-candidate caches.

  A. consensus  Cluster the estimated nadir positions of the "plausible" candidates of a coarse@k list and answer with
                the best cluster. Plausible = finite estimate, and the only failed check (if any) is the inlier gate
                (fail bit 1), with inliers >= N_low; scale / rot / outside-crop / far failures always reject. Greedy
                clustering in coarse order, radius r * sigma (sigma = reference_sigma of the frame). A cluster scores
                the sum of inliers over DISTINCT match results (rows sharing a `cluster` id in the cache are one
                result) and the number of distinct results. Answer = cluster with the largest summed inliers (ties:
                earlier first member), accepted if sum >= T or count >= C_min.
                `consensus`      position = inlier-weighted mean of the members' estimates,
                `consensus_best` position = estimate of the member with most inliers.
  B. learned    Logistic regression (numpy only) on tune candidates with a finite estimate; answer = candidate with
                the highest probability if p >= p_thr, position = its estimate. Target: error <= 4 sigma.

Vote dedupe (both rules; the consensus-count feature of B too): candidates sharing a `cluster` id are one result (when
the cache has that array); then, always, an eligible candidate whose tile centre (list `pos`) is within tile_m/2 of an
earlier-ranked already-kept eligible candidate AND whose estimate is within r*sigma of it is collapsed into it (the one
with more inliers is kept, ties: earlier rank), so heavily overlapping neighbouring single crops do not vote several
times for the same look-alike. r is the cluster radius (A) or 2 (the count feature of B).

Both are chosen on the TUNE split only (`--select`), frozen to frozen/harden_<matcher>.json, and applied once to test
(`--frozen`, test split only, which reads only the frozen json + the test caches). Test-once guard: `--select` refuses
to overwrite an existing frozen json and `--frozen` refuses to overwrite existing result csvs unless `--force`. The
sha256 of each frozen json is recorded (column frozen_sha) in harden_results.csv and harden_frames.csv. The frozen json is
validated on load (matcher, feature list, required keys).

Learned p_thr is chosen on out-of-fold probabilities (5 folds grouped by frame, fold = rank of the sorted frame id mod 5)
by tune mean points, then the model is refit on all tune rows (each (frame, candidate row) once). consensus and
consensus_best are selected separately on the grid. All errors are geodesic (score.geodesic_m).

    harden.py --split tune --select [--matchers minimalg2048,splg2048]
    harden.py --split test --frozen [--matchers ...]

Outputs: results/tune/harden_grid.csv; results/<split>/harden_frames.csv, results/harden_results.csv (the columns of
fine_results.csv for rules consensus, consensus_best, learned and the first_accepted baseline, plus frac_gt_8sigma =
true false positives, and the frozen parameters).

Tune objective: mean points over the retrieval lists (H_heldout and I_heldout) x all k, ties -> lower rate of answers
> 8 sigma. One parameter set per matcher (not per coarse method / k).
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import score as S  # noqa: E402
from candidates import COARSE_NAMES, KS, load_lists  # noqa: E402

N_LOWS = (4, 6, 8, 12, 16, 20, 25, 30)
TS = (15, 20, 25, 30, 40, 50, 60, 80)
RADII = (1, 2, 4, 6, 8)
CMINS = (2, 3, math.inf)
P_THRS = tuple(round(x, 2) for x in np.arange(0.1, 0.96, 0.05))
TUNE_COARSE = ("H_heldout", "I_heldout")
RULES = ("consensus", "consensus_best", "learned", "first_accepted")
# score.aggregate only knows its own rule names; our rules are scored through it under these aliases and renamed.
ALIAS = {"consensus": "max_inliers", "consensus_best": "min_unc", "learned": "min_unc_reject",
         "first_accepted": "first_accepted"}
FEATURES = ("log1p_inliers", "log1p_n_matches", "inlier_ratio", "abs_log_scale", "abs_rot_deg", "log_rank",
            "log1p_consensus_2sigma", "accepted")
FROZEN_DIR = "frozen"
N_FOLDS = 5


def frozen_path(root, matcher):
    return os.path.join(root, FROZEN_DIR, f"harden_{matcher}.json")


# ---- data -------------------------------------------------------------------------------------------------------

def _local_xy(lat, lon, lat0, lon0):
    """Metres east/north of (lat0, lon0) (WGS84 degree lengths); NaN where the estimate is not finite."""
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
    """score.geodesic_m, vectorised; two dummy valid points are appended because pyproj's 1-element array path emits
    a numpy DeprecationWarning (when exactly one input is valid)."""
    lat, lon = np.atleast_1d(np.asarray(lat, float)), np.atleast_1d(np.asarray(lon, float))
    n = len(lat)
    lat, lon = np.append(lat, [lat0, lat0]), np.append(lon, [lon0, lon0])
    return S.geodesic_m(lat, lon, lat0, lon0)[:n]


class Frame:
    """One frame of one matcher: lists + cache, with estimates in metres relative to the true position."""

    def __init__(self, L, C):
        self.L, self.C = L, C
        self.fid, self.band = L["frame_id"], L["band"]
        self.sigma = S.reference_sigma(L["alt"], L["cam_fx"])
        self.lat0, self.lon0 = float(L["lat_gt"]), float(L["lon_gt"])
        self.xy = _local_xy(C["est_lat"], C["est_lon"], self.lat0, self.lon0)
        self.err = np.hypot(self.xy[:, 0], self.xy[:, 1])
        self.finite = np.isfinite(self.err)
        self.gerr = _geodesic(C["est_lat"], C["est_lon"], self.lat0, self.lon0)     # geodesic error (m), NaN = none
        self.tile_m = float(L["tile_m"])
        self.inl = np.nan_to_num(np.asarray(C["inliers"], float), nan=0.0)
        self.nm = np.nan_to_num(np.asarray(C["n_matches"], float), nan=0.0)
        self.fail = np.asarray(C["fail"]).astype(int)
        self.cl = np.asarray(C["cluster"]).astype(int) if "cluster" in C else None

    def sel(self, coarse, k):
        return S._select(self.L, coarse, k)

    def distinct(self, sel):
        """Drop rows that share a `cluster` id with an earlier row (one match result is one vote); ids < 0 = none."""
        if self.cl is None:
            return sel
        seen, keep = set(), []
        for u in sel:
            c = int(self.cl[u])
            if c >= 0:
                if c in seen:
                    continue
                seen.add(c)
            keep.append(u)
        return np.asarray(keep, int)

    def pos_distinct(self, rows, elig, r):
        """Collapse eligible rows that overlap an earlier kept eligible row: tile centres within tile_m/2 and
        estimates within r*sigma. The one with more inliers is kept (ties: earlier rank) in the earlier slot."""
        pos, kept = self.L["pos"], []
        for u in rows:
            u = int(u)
            if elig[u]:
                for j, v in enumerate(kept):
                    if (elig[v] and np.hypot(*(pos[u] - pos[v])) <= self.tile_m / 2
                            and np.hypot(*(self.xy[u] - self.xy[v])) <= r * self.sigma):
                        if self.inl[u] > self.inl[v]:
                            kept[j] = u
                        break
                else:
                    kept.append(u)
            else:
                kept.append(u)
        return np.asarray(kept, int)

    def eligible(self, n_low):
        ok = self.finite & (self.fail >= 0) & ((self.fail & ~1) == 0)
        return ok & ((self.fail == 0) | (self.inl >= n_low))


# ---- A. consensus -----------------------------------------------------------------------------------------------

def best_cluster(F, sel, n_low, r):
    """Best position cluster of the plausible candidates in sel (union rows in coarse order), or None.
    -> dict(rows, sum, count, mean_xy, best_row, first_rank)."""
    elig = F.eligible(n_low)
    rows = [u for u in F.distinct(sel) if elig[u]]
    if not rows:
        return None
    rows = list(F.pos_distinct(rows, elig, r))
    rad = r * F.sigma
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
    for m in members:                                    # members are in coarse order, so m[0] is the earliest
        tot = float(F.inl[m].sum())
        if best is None or tot > best[0]:                # strict: ties keep the earlier cluster
            best = (tot, m)
    tot, m = best
    w = F.inl[m]
    mean = (F.xy[m] * w[:, None]).sum(0) / w.sum() if w.sum() > 0 else F.xy[m].mean(0)
    bi = m[int(np.argmax(w))]                            # argmax: first max = earliest
    return dict(rows=m, sum=tot, count=len(m), mean_xy=mean, best_row=bi)


# ---- B. learned acceptance --------------------------------------------------------------------------------------

def candidate_features(F, sel):
    """Features of the candidates with a finite estimate in sel -> (rows, X[len(rows), len(FEATURES)])."""
    sel = F.distinct(sel)
    rank = {int(u): i + 1 for i, u in enumerate(sel)}
    rows = np.array([u for u in sel if F.finite[u]], int)
    if len(rows) == 0:
        return rows, np.zeros((0, len(FEATURES)))
    elig = F.eligible(8)
    el = [u for u in sel if elig[u]]
    pts = F.xy[F.pos_distinct(el, elig, 2)] if el else np.zeros((0, 2))
    X = np.zeros((len(rows), len(FEATURES)))
    for i, u in enumerate(rows):
        cnt = int(np.sum(np.hypot(pts[:, 0] - F.xy[u, 0], pts[:, 1] - F.xy[u, 1]) <= 2 * F.sigma)) if len(pts) else 0
        cnt = max(cnt, 1) if elig[u] else cnt + 1              # always counts the candidate itself once
        sc = float(F.C["scale"][u]) if "scale" in F.C else 1.0
        rot = float(F.C["rot_deg"][u]) if "rot_deg" in F.C else 0.0
        X[i] = (math.log1p(F.inl[u]), math.log1p(F.nm[u]), F.inl[u] / max(F.nm[u], 1.0),
                abs(math.log(sc)) if math.isfinite(sc) and sc > 0 else 0.0,
                abs(rot) if math.isfinite(rot) else 0.0, math.log(rank[int(u)]), math.log1p(cnt),
                float(F.fail[u] == 0))
    return rows, X


def fit_logistic(X, y, l2=1e-2, iters=100):
    """Ridge logistic regression on standardised features (Newton). -> dict(mean, std, coef, intercept)."""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    mean = X.mean(0) if len(X) else np.zeros(X.shape[1])
    std = X.std(0) if len(X) else np.ones(X.shape[1])
    std = np.where(std > 1e-9, std, 1.0)
    Z = np.hstack([(X - mean) / std, np.ones((len(X), 1))])
    d = Z.shape[1]
    w = np.zeros(d)
    if len(y) and 0 < y.sum() < len(y):
        reg = np.eye(d) * l2
        reg[-1, -1] = 0.0
        for _ in range(iters):
            p = 1 / (1 + np.exp(-np.clip(Z @ w, -30, 30)))
            g = Z.T @ (p - y) + reg @ w
            H = (Z * (p * (1 - p))[:, None]).T @ Z + reg + 1e-9 * np.eye(d)
            step = np.linalg.solve(H, g)
            w -= step
            if np.abs(step).max() < 1e-8:
                break
    else:
        w[-1] = -8.0 if not len(y) or y.sum() == 0 else 8.0
    return dict(mean=mean.tolist(), std=std.tolist(), coef=w[:-1].tolist(), intercept=float(w[-1]))


def predict_proba(model, X):
    X = np.asarray(X, float)
    if len(X) == 0:
        return np.zeros(0)
    z = ((X - np.array(model["mean"])) / np.array(model["std"])) @ np.array(model["coef"]) + model["intercept"]
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


def learned_answer(F, sel, model, p_thr):
    """-> (row, p) of the most probable candidate if p >= p_thr, else None."""
    rows, X = candidate_features(F, sel)
    if len(rows) == 0:
        return None
    p = predict_proba(model, X)
    j = int(np.argmax(p))
    return (int(rows[j]), float(p[j])) if p[j] >= p_thr else None


# ---- answers per frame (shared by select and apply) -------------------------------------------------------------

def answer_position(F, sel, rule, params, model=None):
    """-> (xy, row, extra) or None. xy: estimate in metres relative to truth; row: union row for rank / hit."""
    if rule == "first_accepted":
        ok = (F.fail[sel] == 0) & F.finite[sel] & F.C["accepted"][sel]
        if not ok.any():
            return None
        u = int(sel[int(np.argmax(ok))])
        return F.xy[u], u, ""
    if rule in ("consensus", "consensus_best"):
        c = params
        cl = best_cluster(F, sel, c["n_low"], c["r"])
        if cl is None or not (cl["sum"] >= c["T"] or cl["count"] >= c["c_min"]):
            return None
        xy = cl["mean_xy"] if rule == "consensus" else F.xy[cl["best_row"]]
        return xy, cl["best_row"], f"sum={cl['sum']:.0f};n={cl['count']}"
    a = learned_answer(F, sel, model, params["p_thr"])
    if a is None:
        return None
    return F.xy[a[0]], a[0], f"p={a[1]:.3f}"


def _rank_of(sel, row):
    return int(np.where(sel == row)[0][0]) + 1


# ---- select (tune) ----------------------------------------------------------------------------------------------

def load_frames(root, split, matcher):
    base = os.path.join(root, "results", split)
    fids = S._frame_ids(root, split) if os.path.isdir(os.path.join(base, "lists")) else []
    missing = [f for f in fids if not os.path.exists(S.cache_path(root, split, matcher, f))]
    if not fids or missing:
        raise SystemExit(
            f"missing {split} caches for matcher {matcher}: {len(missing)}/{len(fids)} frames under "
            f"{os.path.join(base, 'cache', matcher)}. Run the matching job first, e.g. "
            f"`python fine_sweep/run.py --split {split} --fine {matcher}` (see fine_sweep/README.md), then rerun.")
    return [Frame(load_lists(base, f), S.load_cache(root, split, matcher, f)) for f in fids]


def _pts_err(F, e):
    return S.points(float(e), F.sigma) if np.isfinite(e) else 0


def oof_folds(fids, n_folds=N_FOLDS):
    """Deterministic fold of each frame id: position in the sorted unique ids mod n_folds (whole frames per fold)."""
    u = sorted(set(fids))
    return {f: i % n_folds for i, f in enumerate(u)}


def select_matcher(frames, coarses=TUNE_COARSE):
    """Grid / fit on tune frames. -> (frozen dict, grid rows)."""
    ctxs = [(F, F.sel(c, k)) for F in frames for c in coarses if c in F.L["idx"] for k in KS]
    n = len(ctxs)
    if n == 0:
        raise SystemExit("no tune contexts (coarse lists missing)")
    grid = []
    by_frame = {}
    for i, (F, _) in enumerate(ctxs):
        by_frame.setdefault(F.fid, []).append(i)

    def metrics(pts, gt8, acc):
        return dict(mean_points=float(np.mean(pts)), gt8_rate=float(np.mean(gt8)), accept_rate=float(np.mean(acc)))

    base_pts = np.zeros(n)
    base_gt8 = np.zeros(n)
    base_acc = np.zeros(n)
    for i, (F, sel) in enumerate(ctxs):
        a = answer_position(F, sel, "first_accepted", None)
        if a:
            e = F.gerr[a[1]]
            base_pts[i] = _pts_err(F, e)
            base_gt8[i] = e > 8 * F.sigma
            base_acc[i] = 1
    baseline = metrics(base_pts, base_gt8, base_acc)

    best_mean = best_best = None
    for n_low, r in itertools.product(N_LOWS, RADII):
        sums = np.zeros(n)
        counts = np.zeros(n)
        pm, pb, gm, gb = (np.zeros(n) for _ in range(4))
        cls = [best_cluster(F, sel, n_low, r) for F, sel in ctxs]
        for fid, ids in by_frame.items():                  # one vectorised geodesic call per frame for the mean positions
            ids = [i for i in ids if cls[i] is not None]
            if not ids:
                continue
            F = ctxs[ids[0]][0]
            lat, lon = _xy_to_latlon(np.array([cls[i]["mean_xy"] for i in ids]).T, F.lat0, F.lon0)
            em = _geodesic(lat, lon, F.lat0, F.lon0)
            for i, e in zip(ids, em):
                pm[i], gm[i] = _pts_err(F, e), e > 8 * F.sigma
        for i, cl in enumerate(cls):
            if cl is None:
                continue
            F = ctxs[i][0]
            sums[i], counts[i] = cl["sum"], cl["count"]
            eb = F.gerr[cl["best_row"]]
            pb[i], gb[i] = _pts_err(F, eb), eb > 8 * F.sigma
        has = counts > 0
        for T, cm in itertools.product(TS, CMINS):
            acc = has & ((sums >= T) | (counts >= cm))
            m = metrics(pm * acc, gm * acc, acc)
            mb = metrics(pb * acc, gb * acc, acc)
            grid.append(dict(rule="consensus", n_low=n_low, T=T, r=r, c_min=cm, p_thr="", **m,
                             best_member_mean_points=mb["mean_points"], best_member_gt8_rate=mb["gt8_rate"]))
            prm = dict(n_low=n_low, T=T, r=r, c_min=cm)
            key = (m["mean_points"], -m["gt8_rate"])
            if best_mean is None or key > best_mean[0]:
                best_mean = (key, prm, m)
            keyb = (mb["mean_points"], -mb["gt8_rate"])
            if best_best is None or keyb > best_best[0]:
                best_best = (keyb, prm, mb)
    consensus = dict(params=best_mean[1], tune=best_mean[2])
    consensus_best = dict(params=best_best[1], tune=best_best[2])

    # learned: training rows = each (frame, candidate row) once (first context in order); folds grouped by frame
    per_ctx = [candidate_features(F, sel) for F, sel in ctxs]
    Xs, ys, fs, seen = [], [], [], {}
    for (F, _), (rows, Xc) in zip(ctxs, per_ctx):
        if not len(rows):
            continue
        s_ = seen.setdefault(F.fid, set())
        new = np.array([int(u) not in s_ for u in rows])
        s_.update(int(u) for u in rows)
        if new.any():
            Xs.append(Xc[new])
            ys.append(F.gerr[rows[new]] <= 4 * F.sigma)
            fs += [F.fid] * int(new.sum())
    X = np.vstack(Xs) if Xs else np.zeros((0, len(FEATURES)))
    y = np.concatenate(ys) if ys else np.zeros(0, bool)
    fs = np.array(fs)
    fold_of = oof_folds([F.fid for F in frames])
    nf = min(N_FOLDS, len(fold_of))
    if nf >= 2:
        fold_of = oof_folds([F.fid for F in frames], nf)
        ctx_fold = np.array([fold_of[F.fid] for F, _ in ctxs])
        tr_fold = np.array([fold_of[f] for f in fs], int)
        probs = [None] * n
        for f in range(nf):
            mf = fit_logistic(X[tr_fold != f], y[tr_fold != f])
            for i in np.where(ctx_fold == f)[0]:
                probs[i] = predict_proba(mf, per_ctx[i][1])
    else:
        mf = fit_logistic(X, y)
        probs = [predict_proba(mf, Xc) for _, Xc in per_ctx]
    lbest = None
    for thr in P_THRS:
        pts = np.zeros(n)
        gt8 = np.zeros(n)
        acc = np.zeros(n)
        for i, ((F, _), (rows, _x), p) in enumerate(zip(ctxs, per_ctx, probs)):
            if len(rows) == 0:
                continue
            j = int(np.argmax(p))
            if p[j] >= thr:
                acc[i] = 1
                pts[i] = _pts_err(F, F.gerr[rows[j]])
                gt8[i] = F.gerr[rows[j]] > 8 * F.sigma
        m = metrics(pts, gt8, acc)
        grid.append(dict(rule="learned", n_low="", T="", r="", c_min="", p_thr=thr, **m,
                         best_member_mean_points="", best_member_gt8_rate=""))
        key = (m["mean_points"], -m["gt8_rate"])
        if lbest is None or key > lbest[0]:
            lbest = (key, thr, m)
    model = fit_logistic(X, y)                             # frozen model: refit on all tune rows
    learned = dict(model=dict(model, features=list(FEATURES)), p_thr=lbest[1], oof=dict(lbest[2], n_folds=nf),
                   tune=lbest[2], n_train=int(len(y)), n_positive=int(np.sum(y)))
    frozen = dict(consensus=consensus, consensus_best=consensus_best, learned=learned, baseline_tune=baseline,
                  n_contexts=n, tune_coarse=list(coarses), tune_frames=len(frames))
    return frozen, grid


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


def _sha256(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def _load_frozen(root, matcher):
    """Load + validate frozen/harden_<matcher>.json; adds `_sha256` (of the file bytes)."""
    path = frozen_path(root, matcher)
    if not os.path.exists(path):
        raise SystemExit(f"no frozen file {path}; run `python fine_sweep/harden.py --split tune --select "
                         f"--matchers {matcher}` first")
    with open(path) as fh:
        d = json.load(fh)
    try:
        if d["matcher"] != matcher:
            raise SystemExit(f"{path}: frozen matcher {d['matcher']!r} != {matcher!r}")
        if list(d["learned"]["model"]["features"]) != list(FEATURES):
            raise SystemExit(f"{path}: feature list differs from harden.FEATURES; reselect on tune")
        for key in ("consensus", "consensus_best"):
            p = d[key]["params"]
            for q in ("n_low", "T", "r", "c_min"):
                p[q]
            p["c_min"] = float(p["c_min"])
        d["learned"]["p_thr"]
        for q in ("mean", "std", "coef", "intercept"):
            d["learned"]["model"][q]
    except (KeyError, TypeError) as e:
        raise SystemExit(f"{path}: invalid frozen json, missing/odd key {e}; reselect on tune")
    d["_sha256"] = _sha256(path)
    return d


def run_select(root, split, matchers, force=False):
    if split != "tune":
        raise SystemExit("--select only runs on the tune split (the test split is scored once, with --frozen)")
    if not matchers:
        matchers = S.find_matchers(root, "tune")
    if not matchers:
        raise SystemExit(f"no tune caches under {os.path.join(root, 'results', 'tune', 'cache')}. Run the tune-split "
                         "matching job first, e.g. `python fine_sweep/run.py --split tune --fine minimalg2048,splg2048`.")
    exist = [frozen_path(root, m) for m in matchers if os.path.exists(frozen_path(root, m))]
    if exist and not force:
        raise SystemExit(f"refusing to overwrite frozen file(s) {exist}: the frozen rules are selected once on tune "
                         "and applied once to test; pass --force to reselect")
    loaded = {m: load_frames(root, "tune", m) for m in matchers}       # fail early, before selecting anything
    grid = []
    for m, frames in loaded.items():
        frozen, g = select_matcher(frames)
        frozen["matcher"] = m
        path = frozen_path(root, m)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path + ".tmp", "w") as fh:
            json.dump(_jsonable(frozen), fh, indent=1)
        os.replace(path + ".tmp", path)
        grid += [dict(r, matcher=m) for r in g]
        print(f"{m}: consensus {frozen['consensus']['params']} tune {frozen['consensus']['tune']}; "
              f"consensus_best {frozen['consensus_best']['params']} tune {frozen['consensus_best']['tune']}; "
              f"learned p_thr {frozen['learned']['p_thr']} oof {frozen['learned']['oof']}; "
              f"baseline {frozen['baseline_tune']}\n  wrote {path}")
    cols = ["matcher", "rule", "n_low", "T", "r", "c_min", "p_thr", "mean_points", "gt8_rate", "accept_rate",
            "best_member_mean_points", "best_member_gt8_rate"]
    S.write_csv(os.path.join(root, "results", "tune", "harden_grid.csv"), grid, cols)
    return grid


# ---- apply (test) -----------------------------------------------------------------------------------------------

def frame_rows(F, matcher, fz):
    """All (coarse, k, rule) answer rows of one frame, in the layout of score.score_matcher rows."""
    rows = []
    params = {"consensus": fz["consensus"]["params"], "consensus_best": fz["consensus_best"]["params"],
              "learned": fz["learned"]}
    for coarse in F.L["idx"]:
        if "@" in coarse:
            continue
        for k in KS:
            sel = F.sel(coarse, k)
            cov = bool(F.L["hit"][sel].any())
            for rule in RULES:
                a = answer_position(F, sel, rule, params.get(rule), fz["learned"]["model"])
                row = {"frame_id": F.fid, "band": F.band, "coarse": coarse, "k": k, "matcher": matcher, "rule": rule,
                       "coarse_hit_at_k": int(cov), "sigma": F.sigma, "unc_threshold_sigma": "", "unc_sigma": "",
                       "rejected": 0, "detail": "", "frozen_sha": fz["_sha256"]}
                if a is None:
                    row.update(answered=0, chosen_rank="", chosen_hit=0, err_m="", err_sigma="", points=0)
                else:
                    xy, u, detail = a
                    lat, lon = _xy_to_latlon(xy, F.lat0, F.lon0)
                    e = float(_geodesic(lat, lon, F.lat0, F.lon0)[0])
                    row.update(answered=1, chosen_rank=_rank_of(sel, u), chosen_hit=int(F.L["hit"][u]), err_m=e,
                               err_sigma=e / F.sigma, points=S.points(e, F.sigma), detail=detail)
                rows.append(row)
    return rows


def run_frozen(root, split, matchers, force=False):
    if split != "test":
        raise SystemExit("--frozen applies the frozen rules to the test split only (use --select for tune)")
    out = os.path.join(root, "results", "harden_results.csv")
    frames_csv = os.path.join(root, "results", split, "harden_frames.csv")
    have = [p for p in (out, frames_csv) if os.path.exists(p)]
    if have and not force:
        raise SystemExit(f"refusing to overwrite {have}: test is scored once; pass --force to rerun")
    cache_root = os.path.join(root, "results", split, "cache")
    if not matchers:
        matchers = [m for m in S.find_matchers(root, split) if os.path.exists(frozen_path(root, m))]
    if not matchers:
        raise SystemExit(f"no frozen harden_<matcher>.json under {os.path.join(root, FROZEN_DIR)} for the matchers "
                         f"cached in {cache_root}; run `python fine_sweep/harden.py --split tune --select` first")
    fz = {m: _load_frozen(root, m) for m in matchers}
    all_rows, lists, caches, machine = [], {}, {}, {}
    for m in matchers:
        frames = load_frames(root, split, m)
        caches[m] = {F.fid: F.C for F in frames}
        machine[m] = ",".join(sorted({str(F.C.get("machine", "")) for F in frames}))
        for F in frames:
            lists[F.fid] = F.L
            all_rows += frame_rows(F, m, fz[m])
    S.write_csv(frames_csv, all_rows)
    aliased = [dict(r, rule=ALIAS[r["rule"]]) for r in all_rows]
    res = S.aggregate(aliased, lists, caches, machine)
    inv = {v: k for k, v in ALIAS.items()}
    groups = {}
    for r in all_rows:
        groups.setdefault((r["coarse"], r["k"], r["matcher"], r["rule"]), []).append(r)
    for r in res:
        r["rule"] = inv[r["rule"]]
        rs = groups[(r["coarse"], r["k"], r["matcher"], r["rule"])]
        r["frac_gt_8sigma"] = float(np.mean([bool(x["answered"]) and x["err_sigma"] > 8 for x in rs]))
        r["unc_threshold_sigma"] = r["reject_rate"] = ""
        z = fz[r["matcher"]]
        r["frozen_sha"] = z["_sha256"]
        r["frozen_params"] = (
            "" if r["rule"] == "first_accepted" else
            f"p_thr={z['learned']['p_thr']}" if r["rule"] == "learned" else
            "n_low={n_low};T={T};r={r};c_min={c_min}".format(
                **z["consensus_best" if r["rule"] == "consensus_best" else "consensus"]["params"]))
    res.sort(key=lambda r: (COARSE_NAMES.index(r["coarse"]), r["k"], r["matcher"], RULES.index(r["rule"])))
    cols = list(res[0]) if res else None
    if res:
        S.write_csv(out, res, cols)
    print(f"wrote {len(res)} rows to {out} and {frames_csv}")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test")
    ap.add_argument("--root", default=_HERE)
    ap.add_argument("--matchers", default=None, help="comma separated; default all found (select) / all frozen (apply)")
    ap.add_argument("--force", action="store_true", help="overwrite an existing frozen json / test results")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--select", action="store_true", help="tune only: grid + fit, write frozen/harden_<matcher>.json")
    g.add_argument("--frozen", action="store_true", help="apply the frozen json to a held-out split")
    a = ap.parse_args(argv)
    ms = a.matchers.split(",") if a.matchers else None
    if a.select:
        run_select(a.root, a.split, ms, a.force)
    else:
        run_frozen(a.root, a.split, ms, a.force)


if __name__ == "__main__":
    main()
