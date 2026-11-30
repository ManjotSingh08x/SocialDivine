#!/usr/bin/env python3
"""Summarise bench runs: RESULTS_DIR/<method>__<map>/cands.csv -> RESULTS_DIR/report.md (also printed).

    python report.py RESULTS_DIR [--ref xoftr640__rgbmean]

Per method x map variant, over the frames every run finished (paired comparison):
  pos@1s/2s/4s  share of frames whose TRUE candidate gives an estimate within 1/2/4 sigma (matching ceiling)
  AUC           P(score of a correct row > score of a wrong row); correct = err <= 2 sigma; rows failing the
                geometric checks score -inf. Score = inliers (point matchers), -unc_m (UASTHN), none (STHN)
  pts@def       official points / (10 N) with the submission's own reject (geo checks + MIN_INLIERS=40)
  pts@cv        same, inlier / uncertainty threshold chosen on the other half of the frames (2-fold)
  wrong@cv      answers scored -20 at the CV threshold
  t50/t90       per-candidate matcher latency on this GPU (s)
  vs ref        per-frame points at CV threshold against --ref: wins / losses, sign-test p
A frame answers with its highest-scoring accepted candidate; ties go to a hash order, never to the true one.
"""
import argparse
import csv
import glob
import hashlib
import math
import os
from collections import defaultdict

import numpy as np
from scipy.stats import binomtest

from common import FAR_POINTS
from sd import settings

ALT_BANDS = [(0, 300), (300, 1000), (1000, 2000), (2000, 1e9)]


def h(s):
    return int(hashlib.sha256(s.encode()).hexdigest()[:12], 16)


def load(path):
    frames = defaultdict(list)
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            ok = r["geo_ok"] == "True" and r["err_m"] not in ("", "nan")
            unc = float(r["unc_m"]) if r["unc_m"] not in ("", "nan") else float("nan")
            score = -unc if math.isfinite(unc) else (float(r["inliers"]) if r["method"] not in ("sthn",) else 0.0)
            frames[r["filename"]].append({
                "cand": r["cand"], "ok": ok, "score": score if ok else -math.inf, "inl": int(r["inliers"]),
                "err": float(r["err_m"]) if r["err_m"] not in ("", "nan") else math.inf,
                "sig": float(r["sigma_m"]), "alt": float(r["alt"]), "pts": int(r["pts"]) if r["pts"] else FAR_POINTS,
                "t": float(r["t_s"]), "tie": h(r["filename"] + r["cand"])})
    return frames


def frame_points(rows, thr, default=False):
    acc = [r for r in rows if r["ok"] and (r["inl"] >= settings.MIN_INLIERS if default else r["score"] >= thr)]
    if not acc:
        return 0
    return max(acc, key=lambda r: (r["score"], r["tie"]))["pts"]


def total(frames, names, thr, default=False):
    return sum(frame_points(frames[n], thr, default) for n in names)


def best_thr(frames, names):
    cands = sorted({r["score"] for n in names for r in frames[n] if math.isfinite(r["score"])}) or [0.0]
    tot = {t: total(frames, names, t) for t in cands}
    opt = [t for t in cands if tot[t] == max(tot.values())]
    return (opt[0] + opt[-1]) / 2  # middle of the best plateau, not its edge: an edge overfits the fold


def cv_points(frames, names):
    """Per-frame points with the threshold fitted on the other fold."""
    folds = [[n for n in names if h(n) % 2 == k] for k in (0, 1)]
    out = {}
    for k in (0, 1):
        thr = best_thr(frames, folds[1 - k])
        out.update({n: frame_points(frames[n], thr) for n in folds[k]})
    return out


def auc(frames, names):
    pos, neg = [], []
    for n in names:
        for r in frames[n]:
            (pos if r["err"] <= 2 * r["sig"] else neg).append(r["score"])
    if not pos or not neg:
        return float("nan")
    p, q = np.array(pos), np.array(neg)
    p[np.isneginf(p)], q[np.isneginf(q)] = -1e18, -1e18
    gt = (p[:, None] > q[None, :]).mean() + 0.5 * (p[:, None] == q[None, :]).mean()
    return float(gt)


def pos_within(frames, names, k):
    hit = sum(1 for n in names for r in frames[n] if r["cand"] == "pos" and r["err"] <= k * r["sig"])
    return hit / len(names)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results")
    ap.add_argument("--ref", default="xoftr640__rgbmean")
    a = ap.parse_args()
    runs = {os.path.basename(os.path.dirname(p)): load(p)
            for p in sorted(glob.glob(os.path.join(a.results, "*__*", "cands.csv")))}
    runs = {k: v for k, v in runs.items() if v}
    if not runs:
        raise SystemExit(f"no runs under {a.results}")
    names = sorted(set.intersection(*(set(v) for v in runs.values())))
    N = len(names)
    cv = {k: cv_points(v, names) for k, v in runs.items()}
    ref = cv.get(a.ref)

    lines = [f"# Fine-matching bench: {N} frames common to {len(runs)} runs", "",
             "| run | pos@1s | pos@2s | pos@4s | AUC | pts@def | pts@cv | wrong@cv | t50 s | t90 s | vs ref (W/L, p) |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, fr in sorted(runs.items(), key=lambda kv: -sum(cv[kv[0]].values())):
        t = np.array([r["t"] for n in names for r in fr[n]])
        pc = cv[k]
        wrong = sum(1 for v in pc.values() if v == FAR_POINTS)
        vs = ""
        if ref is not None and k != a.ref:
            w = sum(pc[n] > ref[n] for n in names)
            l = sum(pc[n] < ref[n] for n in names)
            vs = f"{w}/{l}, {binomtest(w, w + l).pvalue:.3g}" if w + l else "0/0"
        lines.append(f"| {k} | {pos_within(fr, names, 1):.3f} | {pos_within(fr, names, 2):.3f} | "
                     f"{pos_within(fr, names, 4):.3f} | {auc(fr, names):.3f} | "
                     f"{total(fr, names, 0, default=True) / (10 * N):.3f} | {sum(pc.values()) / (10 * N):.3f} | "
                     f"{wrong} | {np.median(t):.3f} | {np.percentile(t, 90):.3f} | {vs} |")

    lines += ["", "## pts@cv by altitude band (frames)", "",
              "| run | " + " | ".join(f"{lo:.0f}-{hi:.0f} m" if hi < 1e8 else f">={lo:.0f} m" for lo, hi in ALT_BANDS) + " |",
              "|---|" + "---|" * len(ALT_BANDS)]
    for k, fr in sorted(runs.items()):
        cells = []
        for lo, hi in ALT_BANDS:
            sel = [n for n in names if lo <= fr[n][0]["alt"] < hi]
            cells.append(f"{sum(cv[k][n] for n in sel) / (10 * len(sel)):.3f} ({len(sel)})" if sel else "-")
        lines.append(f"| {k} | " + " | ".join(cells) + " |")
    text = "\n".join(lines) + "\n"
    print(text)
    with open(os.path.join(a.results, "report.md"), "w") as f:
        f.write(text)


if __name__ == "__main__":
    main()
