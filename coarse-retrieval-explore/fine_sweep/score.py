"""Score the fine-retrieval benchmark from the per-matcher caches.

Inputs  (root = fine_sweep):
  results/<split>/lists/<fid>.npz              from candidates.save_lists (union positions + per-coarse index arrays)
  results/<split>/cache/<matcher>/<fid>.npz    from run.py, arrays aligned to the union positions (length U):
      n_matches, inliers, accepted, fail, scale, rot_deg, est_lat, est_lon (estimated UAV nadir, NaN if none),
      conf (inliers; NaN for sthn), t_render_ms, t_feat_ms, t_match_ms, t_ransac_ms, t_total_ms;
      scalars t_query_ms, matcher, machine.
Outputs: results/<split>/pairs.csv, results/<split>/frames.csv, results/fine_results.csv (no absolute coordinates).

Answer rules, for the first k entries of a coarse list (an entry that merged with an earlier one keeps its union row):
  first_accepted: the first accepted candidate (finite estimate) in coarse order.
  max_inliers:    the accepted candidate with the largest conf, ties to the earlier coarse rank. If no accepted
                  candidate has a finite conf (sthn), it is identical to first_accepted (both rows are emitted).
No accepted candidate -> no answer, 0 points.

sigma / points / geodesic error are copied from geoloc/score.py (reference_sigma, points, geodesic_error_m).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from candidates import COARSE_NAMES, KS, load_lists  # noqa: E402

BANDS = ("lt150", "150-300", "300-500", "500-800", "800-1200", "ge1200")
RULES = ("max_inliers", "first_accepted")
# uncertainty rules (matchers whose cache has unc_m_mean, i.e. uasthn). They replace max_inliers for that matcher
# (conf = -unc_m_mean there, so max_inliers == min_unc). *_reject drops the answer when unc_m_mean / sigma exceeds a
# threshold frozen on the tune split (see select_unc); gating uses unc_sigma = unc_m_mean / sigma so a single
# threshold works across altitudes.
UNC_RULES = ("min_unc", "first_accepted", "min_unc_reject", "first_accepted_reject")
REJECT_BASE = {"min_unc_reject": "min_unc", "first_accepted_reject": "first_accepted"}
ALL_RULES = ("max_inliers", "first_accepted", "min_unc", "min_unc_reject", "first_accepted_reject")
FROZEN_REL = os.path.join("frozen", "uasthn_unc.json")
TIMES = ("total", "render", "feat", "match", "ransac")


# ---- scoring definition, copied from geoloc/score.py -------------------------------------------------------------

def reference_sigma(altitude_m: float, focal_px: float) -> float:
    if not math.isfinite(altitude_m) or not math.isfinite(focal_px) or focal_px <= 0:
        raise ValueError("finite altitude and positive finite focal length required")
    return math.hypot(8, 3 * max(altitude_m, 100) / focal_px)


def points(error_m, sigma_m: float) -> int:
    if not math.isfinite(sigma_m) or sigma_m <= 0:
        raise ValueError("sigma must be positive and finite")
    if error_m is None:
        return 0
    if not math.isfinite(error_m) or error_m < 0:
        raise ValueError("error must be finite and nonnegative")
    for bound, value in ((1, 10), (2, 6), (4, 3), (8, 0)):
        if error_m <= bound * sigma_m:
            return value
    return -20


def geodesic_m(lat, lon, lat_t, lon_t):
    """WGS84 geodesic distance (m), vectorised over lat/lon; NaN where the estimate is not finite."""
    from pyproj import Geod
    lat, lon = np.atleast_1d(np.asarray(lat, float)), np.atleast_1d(np.asarray(lon, float))
    out = np.full(lat.shape, np.nan)
    ok = np.isfinite(lat) & np.isfinite(lon) & (np.abs(lat) <= 90) & (np.abs(lon) <= 180)
    if ok.any():
        _, _, d = Geod(ellps="WGS84").inv(lon[ok], lat[ok], np.full(ok.sum(), lon_t), np.full(ok.sum(), lat_t))
        out[ok] = d
    return out


# ---- io ---------------------------------------------------------------------------------------------------------

def cache_path(root, split, matcher, fid):
    return os.path.join(root, "results", split, "cache", matcher, f"{fid}.npz")


def load_cache(root, split, matcher, fid):
    with np.load(cache_path(root, split, matcher, fid), allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    for k in ("matcher", "machine"):
        if k in d:
            d[k] = str(d[k])
    d["accepted"] = d["accepted"].astype(bool)
    return d


def find_matchers(root, split):
    base = os.path.join(root, "results", split, "cache")
    return sorted(d for d in os.listdir(base) if os.path.isdir(os.path.join(base, d))) if os.path.isdir(base) else []


def _frame_ids(root, split):
    d = os.path.join(root, "results", split, "lists")
    return sorted(f[:-4] for f in os.listdir(d) if f.endswith(".npz") and ".tmp" not in f)


# ---- answer selection -------------------------------------------------------------------------------------------

def choose(rule, sel, accepted, conf, est_ok, unc=None):
    """sel: union rows in coarse order. Returns position within sel of the answer, or None."""
    ok = accepted[sel] & est_ok[sel]
    if not ok.any():
        return None
    if rule == "first_accepted":
        return int(np.argmax(ok))
    if rule == "min_unc":
        u = np.where(ok & np.isfinite(unc[sel]), unc[sel], np.inf)
        return int(np.argmin(u)) if np.isfinite(u).any() else int(np.argmax(ok))
    c = np.where(ok & np.isfinite(conf[sel]), conf[sel], -np.inf)
    if not np.isfinite(c).any():
        return int(np.argmax(ok))
    return int(np.argmax(c))


# ---- main scoring -----------------------------------------------------------------------------------------------

def _pct(x, q):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.percentile(x, q)) if len(x) else float("nan")


def _select(L, coarse, k):
    """Union rows of the first k entries of a coarse list (per-k order for the oracle), first occurrence only."""
    idx = L["idx"].get(f"oracle@{k}") if coarse == "oracle" else None
    if idx is None:
        idx = L["idx"][coarse]
    idx = idx[:k]
    _, first = np.unique(idx, return_index=True)
    return idx[np.sort(first)]


def score_matcher(L, C, matcher, thresholds=None):
    """L: lists dict, C: cache dict (one frame) -> (err, sigma, frame rows).
    thresholds: {base_rule: {coarse: {k: s_c}}} for the *_reject rules (None -> they are skipped)."""
    sigma = reference_sigma(L["alt"], L["cam_fx"])
    err = geodesic_m(C["est_lat"], C["est_lon"], L["lat_gt"], L["lon_gt"])
    est_ok = np.isfinite(err)
    unc = np.asarray(C["unc_m_mean"], float) if "unc_m_mean" in C else None
    rules = UNC_RULES if unc is not None else RULES
    rows = []
    for coarse, idx in L["idx"].items():
        if "@" in coarse:
            continue
        for k in KS:
            sel = _select(L, coarse, k)
            cov = bool(L["hit"][sel].any())
            for rule in rules:
                base_rule = REJECT_BASE.get(rule, rule)
                s_c = None
                if rule in REJECT_BASE:
                    s_c = ((thresholds or {}).get(base_rule, {}).get(coarse, {}) or {}).get(str(k))
                    if s_c is None:
                        continue
                j = choose(base_rule, sel, C["accepted"], C["conf"], est_ok, unc)
                row = {"frame_id": L["frame_id"], "band": L["band"], "coarse": coarse, "k": k, "matcher": matcher,
                       "rule": rule, "coarse_hit_at_k": int(cov), "sigma": sigma,
                       "unc_threshold_sigma": "" if s_c is None else s_c, "unc_sigma": "", "rejected": ""}
                if rule in REJECT_BASE:
                    row["rejected"] = 0
                if j is not None and unc is not None:
                    row["unc_sigma"] = float(unc[sel[j]]) / sigma
                if j is not None and s_c is not None and not row["unc_sigma"] <= s_c:
                    row["rejected"] = 1
                    j = None
                if j is None:
                    row.update(answered=0, chosen_rank="", chosen_hit=0, err_m="", err_sigma="", points=0)
                else:
                    u = sel[j]
                    e = float(err[u])
                    row.update(answered=1, chosen_rank=j + 1, chosen_hit=int(L["hit"][u]), err_m=e,
                               err_sigma=e / sigma, points=points(e, sigma))
                rows.append(row)
    return err, sigma, rows


def aggregate(frame_rows, lists, caches, matcher_machine, timing=None):
    """frame_rows: list of dicts (all matchers). -> fine_results rows."""
    groups = {}
    for r in frame_rows:
        groups.setdefault((r["coarse"], r["k"], r["matcher"], r["rule"]), []).append(r)
    out = []
    for coarse in COARSE_NAMES:
        for k in KS:
            for matcher in sorted({m for (_, _, m, _) in groups}):
                for rule in ALL_RULES:
                    rs = groups.get((coarse, k, matcher, rule))
                    if not rs:
                        continue
                    n = len(rs)
                    ans = np.array([r["answered"] for r in rs], bool)
                    chit = np.array([r["chosen_hit"] for r in rs], bool)
                    es = np.array([r["err_sigma"] if r["answered"] else np.nan for r in rs], float)
                    em = np.array([r["err_m"] if r["answered"] else np.nan for r in rs], float)
                    pts = np.array([r["points"] for r in rs], float)
                    row = {"coarse": coarse, "k": k, "matcher": matcher, "rule": rule, "n_frames": n,
                           "coarse_R@k": np.mean([r["coarse_hit_at_k"] for r in rs]),
                           "accept_rate": ans.mean(), "correct_tile_rate": (ans & chit).mean(),
                           "false_accept_rate": (ans & ~chit).mean(),
                           "err_sigma_p50": _pct(es, 50), "err_sigma_p90": _pct(es, 90)}
                    for b in (1, 2, 4, 8):
                        row[f"frac_le_{b}sigma"] = float(np.mean(ans & (np.nan_to_num(es, nan=np.inf) <= b)))
                    uns = np.array([r["unc_sigma"] if r["answered"] and r["unc_sigma"] != "" else np.nan
                                    for r in rs], float)
                    row["unc_threshold_sigma"] = rs[0]["unc_threshold_sigma"]
                    row["unc_sigma_p50"] = _pct(uns, 50)
                    row["reject_rate"] = float(np.mean([r["rejected"] for r in rs])) if rule in REJECT_BASE else ""
                    row["err_m_p50"] = _pct(em, 50)
                    row["mean_points"] = float(pts.mean())
                    mm, ff, mt, rs_, pf = [], [], [], [], []
                    for r in rs:
                        fid = r["frame_id"]
                        sel = _select(lists[fid], coarse, k)
                        C = caches[matcher][fid]
                        m_ms = C["t_feat_ms"][sel] + C["t_match_ms"][sel] + C["t_ransac_ms"][sel]
                        mm.append(m_ms)
                        ff.append(C["t_feat_ms"][sel])
                        mt.append(C["t_match_ms"][sel])
                        rs_.append(C["t_ransac_ms"][sel])
                        pf.append(float(np.nansum(m_ms)) + float(C["t_query_ms"]))
                    rend = []
                    for fid, T in (timing or {}).get(matcher, {}).items():
                        if fid in lists:
                            rend.append(T["t_render_ms"][_select(lists[fid], coarse, k)])
                    cat = lambda v: np.concatenate(v) if v else np.zeros(0)  # noqa: E731
                    row["matcher_ms_p50"], row["matcher_ms_p90"] = _pct(cat(mm), 50), _pct(cat(mm), 90)
                    row["feat_ms_p50"], row["match_ms_p50"] = _pct(cat(ff), 50), _pct(cat(mt), 50)
                    row["ransac_ms_p50"] = _pct(cat(rs_), 50)
                    row["render_ms_p50"], row["render_ms_p90"] = _pct(cat(rend), 50), _pct(cat(rend), 90)
                    row["per_frame_matcher_ms_p50"], row["per_frame_matcher_ms_p90"] = _pct(pf, 50), _pct(pf, 90)
                    row["per_frame_render_ms_p50"] = k * row["render_ms_p50"]
                    row["latency_source"] = "matcher=main_run;render=timing_run" if rend else "matcher=main_run;render=none"
                    for b in BANDS:
                        sub = [i for i, r in enumerate(rs) if r["band"] == b]
                        row[f"correct_tile_rate_{b}"] = float((ans & chit)[sub].mean()) if sub else float("nan")
                    for b in BANDS:
                        sub = [i for i, r in enumerate(rs) if r["band"] == b]
                        row[f"frac_le_1sigma_{b}"] = (float((ans & (np.nan_to_num(es, nan=np.inf) <= 1))[sub].mean())
                                                      if sub else float("nan"))
                    row["machine"] = matcher_machine.get(matcher, "")
                    out.append(row)
    return out


def write_csv(path, rows, cols=None):
    cols = cols or list(rows[0])
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(cols)
        for r in rows:
            w.writerow([_fmt(r.get(c, "")) for c in cols])
    os.replace(tmp, path)


def _fmt(v):
    if isinstance(v, (float, np.floating)):
        return "inf" if math.isinf(v) and v > 0 else ("" if not math.isfinite(v) else f"{v:.6g}")
    if isinstance(v, (bool, np.bool_)):
        return int(v)
    return v


def _load_thresholds(root):
    path = os.path.join(root, FROZEN_REL)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def select_unc(frame_rows, root, split):
    """Choose the reject threshold s_c (on unc_sigma) per (rule, coarse, k) on the TUNE split only.
    Grid: quantiles 0, 0.05 .. 1 of unc_sigma over the answered frames, plus inf (= no rejection). Keeping answers with
    unc_sigma <= s_c; objective mean_points over all frames, ties -> lower false_accept_rate, then larger s_c.
    Writes frozen/uasthn_unc.json ({base_rule: {coarse: {k: s_c}}}, inf stored as the string "inf" -> read as float)
    and results/tune/unc_curve.csv."""
    if split != "tune":
        raise SystemExit("--select-unc only runs on the tune split")
    groups = {}
    for r in frame_rows:
        if r["rule"] in ("min_unc", "first_accepted"):
            groups.setdefault((r["rule"], r["coarse"], r["k"]), []).append(r)
    curve, chosen = [], {}
    for (rule, coarse, k), rs in sorted(groups.items()):
        n = len(rs)
        ans = np.array([r["answered"] for r in rs], bool)
        unc = np.array([r["unc_sigma"] if r["answered"] else np.nan for r in rs], float)
        chit = np.array([r["chosen_hit"] for r in rs], bool)
        pts = np.array([r["points"] for r in rs], float)
        vals = unc[ans]
        grid = sorted(set(np.quantile(vals, np.linspace(0, 1, 21)).tolist() if len(vals) else []) | {math.inf})
        best = None
        for sc in grid:
            keep = ans & (np.nan_to_num(unc, nan=np.inf) <= sc)
            m = dict(coarse=coarse, k=k, rule=rule + "_reject", s_c=sc, mean_points=float((pts * keep).sum() / n),
                     accept_rate=float(keep.mean()), correct_tile_rate=float((keep & chit).mean()),
                     false_accept_rate=float((keep & ~chit).mean()))
            curve.append(m)
            key = (m["mean_points"], -m["false_accept_rate"], sc)
            if best is None or key > best[0]:
                best = (key, sc)
        chosen.setdefault(rule, {}).setdefault(coarse, {})[str(k)] = "inf" if math.isinf(best[1]) else best[1]
    os.makedirs(os.path.join(root, "frozen"), exist_ok=True)
    path = os.path.join(root, FROZEN_REL)
    with open(path + ".tmp", "w") as f:
        json.dump(chosen, f, indent=1)
    os.replace(path + ".tmp", path)
    if curve:
        write_csv(os.path.join(root, "results", split, "unc_curve.csv"), curve)
    return chosen


def run(root, split="test", matchers=None, timing_root=None, do_select_unc=False):
    matchers = matchers or find_matchers(root, split)
    if do_select_unc:
        matchers = [m for m in matchers if "uasthn" in m]
    if not matchers:
        raise SystemExit(f"no matcher caches under {root}/results/{split}/cache")
    fids = _frame_ids(root, split)
    lists = {f: load_lists(os.path.join(root, "results", split), f) for f in fids}
    if do_select_unc and split != "tune":
        raise SystemExit("--select-unc only runs on the tune split")
    thresholds = None
    if split != "tune" and not do_select_unc:
        thresholds = _load_thresholds(root)
        thresholds = None if thresholds is None else {
            r: {c: {k: float(v) for k, v in ks.items()} for c, ks in cs.items()} for r, cs in thresholds.items()}
    caches, machine, frame_rows, pair_rows = {}, {}, [], []
    for m in matchers:
        caches[m] = {}
        for f in fids:
            if os.path.exists(cache_path(root, split, m, f)):
                caches[m][f] = load_cache(root, split, m, f)
        missing = len(fids) - len(caches[m])
        if missing:
            print(f"warning: matcher {m}: {missing}/{len(fids)} frames missing, scored on the rest", file=sys.stderr)
        machine[m] = ",".join(sorted({str(C.get("machine", "")) for C in caches[m].values()}))
        for f, C in caches[m].items():
            L = lists[f]
            err, sigma, rows = score_matcher(L, C, m, thresholds)
            frame_rows += rows
            ranks = {}
            for coarse, idx in L["idx"].items():
                rk = np.full(len(L["pos"]), 0, int)
                for r, u in reversed(list(enumerate(idx))):
                    rk[u] = r + 1
                ranks[coarse] = rk
            for u in range(len(L["pos"])):
                p = {"frame_id": f, "matcher": m, "cand_idx": u, "e": L["pos"][u, 0], "n": L["pos"][u, 1],
                     "hit": bool(L["hit"][u])}
                for c in COARSE_NAMES:
                    p[f"in_{c}_rank"] = int(ranks[c][u]) if c in ranks and ranks[c][u] else ""
                for k in ("n_matches", "inliers", "accepted", "fail", "scale", "rot_deg"):
                    p[k] = C[k][u]
                p["err_m"] = err[u]
                p["err_sigma"] = err[u] / sigma
                p["unc_m_mean"] = C["unc_m_mean"][u] if "unc_m_mean" in C else ""
                for t in TIMES:
                    p[f"t_{t}_ms"] = C[f"t_{t}_ms"][u]
                pair_rows.append(p)
    base = os.path.join(root, "results", split)
    if pair_rows:
        write_csv(os.path.join(base, "pairs.csv"), pair_rows)
    if frame_rows:
        write_csv(os.path.join(base, "frames.csv"), frame_rows)
    if timing_root is None and os.path.isdir(os.path.join(root, "results_timing")):
        timing_root = os.path.join(root, "results_timing")
    timing = {}
    if timing_root:
        for m in matchers:
            d = os.path.join(timing_root, split, "cache", m)
            if os.path.isdir(d):
                timing[m] = {}
                for fn in os.listdir(d):
                    if fn.endswith(".npz") and ".tmp" not in fn:
                        with np.load(os.path.join(d, fn), allow_pickle=False) as z:
                            timing[m][fn[:-4]] = {"t_render_ms": z["t_render_ms"]}
    if do_select_unc:
        select_unc(frame_rows, root, split)
        return [], None
    if split == "test" and any("unc_m_mean" in next(iter(c.values())) for c in caches.values() if c) \
            and thresholds is None:
        print(f"warning: {FROZEN_REL} not found: *_reject rules skipped", file=sys.stderr)
    res = aggregate(frame_rows, lists, caches, machine, timing)
    out_path = None
    if res:
        out = "fine_results.csv" if split == "test" else f"fine_results_{split}.csv"
        out_path = os.path.join(root, "results", out)
        write_csv(out_path, res)
    return res, out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--root", default=_HERE)
    ap.add_argument("--timing-root", default=None,
                    help="dir with <split>/cache/<matcher>/<fid>.npz from an inline (--render-threads 0) run; render "
                         "latency is taken only from there. Default <root>/results_timing if it exists.")
    ap.add_argument("--select-unc", action="store_true",
                    help="tune only: pick the uasthn reject thresholds, write frozen/uasthn_unc.json + unc_curve.csv")
    ap.add_argument("--matchers", default=None, help="comma separated; default all found")
    a = ap.parse_args()
    res, out_path = run(a.root, a.split, a.matchers.split(",") if a.matchers else None, a.timing_root, a.select_unc)
    if a.select_unc:
        print(f"wrote {os.path.join(a.root, 'results', a.split, 'unc_curve.csv')} and {os.path.join(a.root, FROZEN_REL)}")
    elif out_path:
        print(f"wrote {len(res)} rows to {out_path}")
    else:
        print("no rows written")


if __name__ == "__main__":
    main()
