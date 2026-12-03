#!/usr/bin/env python3
"""Replay alternative accept rules on the per-candidate logs of harness runs (no GPU needed).

    python3 accept_replay.py --score-py KIT/harness/score.py RUN:METADATA [RUN:METADATA ...]

Every rule sees only what the solution sees at run time: the candidates it tried (rank, inliers, ratio, scale,
rotation, failed checks, lat, lon) and the frame's metadata (alt, attitude); the ground truth is used only to
score. Prints points / answered / wrong per rule and run.
"""
import argparse
import csv
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ablation import load_score, read_info  # noqa: E402


def dist_m(a, b):
    la = math.radians((a[0] + b[0]) / 2)
    return math.hypot((a[0] - b[0]) * 111320.0, (a[1] - b[1]) * 111320.0 * math.cos(la))


MAX_RANK = 10 ** 9


def cands(info):
    out = []
    for rank, inl, ratio, scale, rot, fail, lat, lon in info.get("tried", []):
        if lat is None or rank >= MAX_RANK:
            continue
        out.append(dict(rank=rank, inl=inl, ratio=ratio, scale=scale, rot=rot, fail=set(fail), pos=(lat, lon)))
    return out


def geom_ok(c, smin=0.7, smax=1.4, rmax=30.0):
    return smin <= c["scale"] <= smax and abs(c["rot"]) <= rmax and "inside" not in c["fail"] and "prior" not in c["fail"]


# ---- rules: cs (candidates), meta row -> (lat, lon) or None ---------------------------------------------------
def rule_threshold(T):
    def f(cs, m):
        ok = [c for c in cs if geom_ok(c) and c["inl"] >= T]
        return max(ok, key=lambda c: c["inl"])["pos"] if ok else None
    f.__name__ = f"T{T}"
    return f


def rule_consensus(T, T2, R, need=2, geom2=True, scale_r=False):
    """Accept the best candidate passing T; else a candidate with >= T2 inliers (+ geometry) that agrees within R m
    (R in sigma units if scale_r) with `need`-1 other candidates (any inliers >= T2) whose crops differ."""
    def f(cs, m):
        ok = [c for c in cs if geom_ok(c) and c["inl"] >= T]
        if ok:
            return max(ok, key=lambda c: c["inl"])["pos"]
        r = R * sig(m) if scale_r else R
        pool = [c for c in cs if c["inl"] >= T2 and (geom_ok(c) or not geom2)]
        best = None
        for c in pool:
            if not geom_ok(c):
                continue
            agree = [d for d in pool if d is not c and dist_m(c["pos"], d["pos"]) <= r]
            if len(agree) + 1 >= need:
                s = c["inl"] + sum(d["inl"] for d in agree)
                if best is None or s > best[0]:
                    best = (s, c)
        return best[1]["pos"] if best else None
    f.__name__ = f"T{T}|cons{need}:{T2}:{R}{'s' if scale_r else 'm'}{'' if geom2 else ':anygeom'}"
    return f


def rule_tiered(tiers, name=None):
    """tiers: [(T, smin, smax, rmax)]: accept a candidate if it passes ANY tier (inside/prior always required);
    pick the accepted candidate with most inliers."""
    def f(cs, m):
        ok = [c for c in cs if any(c["inl"] >= T and geom_ok(c, a, b, r) for T, a, b, r in tiers)]
        return max(ok, key=lambda c: c["inl"])["pos"] if ok else None
    f.__name__ = name or "|".join(f"{T}:{a}-{b}:{r}" for T, a, b, r in tiers)
    return f


SC = None


def sig(m):
    return SC.sigma_m(float(m["alt"]), float(m["cam_fx"]))


def score(rule, frames):
    pts = ans = wrong = 0
    for info, m in frames:
        p = rule(cands(info), m)
        if p is None:
            pts += SC.NO_MATCH_POINTS
            continue
        ans += 1
        e = SC.haversine_m(p[0], p[1], float(m["lat_gtruth"]), float(m["lon_gtruth"]))
        q = SC.points(e, sig(m))
        pts += q
        wrong += q == SC.FAR_POINTS
    return pts, ans, wrong


def main():
    global SC
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="RUN_DIR:METADATA.csv")
    ap.add_argument("--score-py", required=True)
    ap.add_argument("--max-rank", type=int, nargs="+", default=[10 ** 9], help="replay only the first K candidates")
    ap.add_argument("--rules", default="all", choices=["all", "basic"])
    a = ap.parse_args()
    SC = load_score(a.score_py)
    data = {}
    for spec in a.runs:
        run, meta = spec.split(":")
        info = read_info(run)
        rows = [r for r in csv.DictReader(open(meta)) if r["filename"] in info]
        data[os.path.basename(run.rstrip("/"))] = [(info[r["filename"]], r) for r in rows]
    rules = [rule_threshold(t) for t in (40, 30, 25)]
    base = (30, 0.7, 1.4, 30.0)
    for T2 in (15, 18, 20, 22, 25):
        for a_, b_ in ((0.9, 1.3), (0.95, 1.25), (1.0, 1.2)):
            for r_ in (5.0, 10.0):
                rules.append(rule_tiered([base, (T2, a_, b_, r_)]))
    for T2 in (12,):
        for R in (20.0,):
            rules.append(rule_consensus(30, T2, R))

    if a.rules == "basic":
        rules = [rule_threshold(30), rule_consensus(30, 12, 20.0),
                 rule_tiered([(30, 0.7, 1.4, 30.0), (22, 0.95, 1.25, 10.0)]),
                 rule_tiered([(30, 0.7, 1.4, 30.0), (25, 0.9, 1.3, 10.0)])]
    global MAX_RANK
    for K in a.max_rank:
        MAX_RANK = K
        print(f"--- first {K} candidates")
        print(f"{'rule':34}" + "".join(f"{k[:22]:>24}" for k in data))
        for r in rules:
            print(f"{r.__name__:34}" + "".join("{:>9} {:>4} {:>3}w      ".format(*score(r, fr)) for fr in data.values()))


if __name__ == "__main__":
    main()
