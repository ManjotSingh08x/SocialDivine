#!/usr/bin/env python3
"""Paired comparison: uncentred (baseline frames.csv) vs centred (results/fine_centred/frames.csv), same 440 frames.

Writes results/fine.md, results/fine.json and results/fine_*.png.
  serve      points as Localiser.localise answers (deadline, early stop, MIN_INLIERS = 40)
  replay     every top-K candidate scored offline at threshold T (altitude_threshold.py maths), incl. 2-fold CV
  causes     one cause per frame, pipeline order (as diagnosis summary.md)
"""
import csv
import json
import math
import os
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))  # repo root
WORK = os.environ.get("FI_WORK", os.path.join(ROOT, "refdata", "final_ironing"))  # data + results (git-ignored)
sys.path.insert(0, os.path.join(ROOT, "submission", "scripts"))
import altitude_threshold as at  # noqa: E402

BASE = os.path.join(ROOT, "refdata", "diagnostics", "heldout440", "frames.csv")
CENT = os.path.join(WORK, "results", "fine_centred", "frames.csv")
OUT = os.path.join(WORK, "results")


def rows(p):
    with open(p, newline="") as f:
        return {r["filename"]: r for r in csv.DictReader(f)}


def cause(r):
    if r["status"] == "match":
        return "answered right" if int(r["points"]) > 0 else ("answered wrong" if int(r["points"]) < 0 else "answered, 0 pts")
    if not r["coarse_rank_topk"]:
        return "retrieval miss"
    if not r["fine_first_within_4sig"]:
        return "matching failed"
    return "rejected by checks"


def paired(a, b, n_boot=2000, seed=0):
    d = [x - y for x, y in zip(a, b)]
    rng = random.Random(seed)
    boots = sorted(sum(rng.choices(d, k=len(d))) for _ in range(n_boot))
    lo, hi = boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1]
    win, loss = sum(x > 0 for x in d), sum(x < 0 for x in d)
    k, n = min(win, loss), win + loss
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return {"diff": sum(d), "ci95": [lo, hi], "a_better": win, "b_better": loss, "sign_p": p,
            "verdict": "tie" if lo <= 0 <= hi else ("variant better" if lo > 0 else "deployed better")}


def replay(path):
    return {f["filename"]: f for f in at.load(path)}


def cv_points(frames, seed):
    names = sorted(frames)
    random.Random(seed).shuffle(names)
    A, B = names[::2], names[1::2]
    tot = {"points": 0, "wrong": 0, "answered": 0}
    for cal, test in ((A, B), (B, A)):
        T = at.best_T([frames[x] for x in cal])[0]
        for x in test:
            p = at.frame_points(frames[x], T)
            tot["points"] += p
            tot["wrong"] += p == -20
            tot["answered"] += at._answered(frames[x], T)
    return tot


def main():
    global CENT, OUT, NAME
    if len(sys.argv) > 1:  # 4-4_table_8_paired_comparison.py VARIANT_FRAMES.csv OUT_PREFIX "variant label"
        CENT, prefix, NAME = sys.argv[1], sys.argv[2], sys.argv[3]
    else:
        prefix, NAME = os.path.join(OUT, "fine"), "centred"
    base, cent = rows(BASE), rows(CENT)
    names = [n for n in base if n in cent]
    n = len(names)
    L = [f"# {NAME}: paired against the deployed pipeline", "",
         f"{n} held-out frames, RTX 3050 GPU, XoFTR fp32. Variant frames: {CENT}. Baseline: "
         f"refdata/diagnostics/heldout440/frames.csv (TOP_K 8, MIN_INLIERS 40; reproduced field for field on 12 frames).", ""]

    # serve
    res = {}
    L += ["## 1. Serve (what the submission would answer)", "",
          "| variant | answered | wrong | points | accuracy | right tile in top-8 | candidate within 4 sigma passes checks |",
          "|---|---|---|---|---|---|---|"]
    for tag, d in (("uncentred (deployed)", base), (NAME, cent)):
        rr = [d[x] for x in names]
        s = {"answered": sum(r["status"] == "match" for r in rr), "wrong": sum(int(r["points"]) == -20 for r in rr),
             "points": sum(int(r["points"]) for r in rr), "topk": sum(bool(r["coarse_rank_topk"]) for r in rr),
             "good_pass": sum(int(r["fine_good_passing"]) > 0 for r in rr)}
        s["accuracy"] = s["points"] / (10 * n)
        res[tag] = s
        L.append(f"| {tag} | {s['answered']} | {s['wrong']} | {s['points']} | {s['accuracy']:.3f} | {s['topk']} | {s['good_pass']} |")
    pt = paired([int(cent[x]["points"]) for x in names], [int(base[x]["points"]) for x in names])
    res["paired_serve"] = pt
    L += ["", f"Paired (variant - deployed): {pt['diff']:+d} points, 95 % CI [{pt['ci95'][0]}, {pt['ci95'][1]}] "
          f"(paired bootstrap); frames better {pt['a_better']} / worse {pt['b_better']}, sign test p = {pt['sign_p']:.3g}; "
          f"verdict **{pt['verdict']}**.", ""]

    # causes
    cs = ["answered right", "answered, 0 pts", "answered wrong", "retrieval miss", "matching failed", "rejected by checks"]
    L += ["## 2. Where frames are lost (one cause per frame)", "", f"| cause | deployed | {NAME} |", "|---|---|---|"]
    res["causes"] = {}
    for c in cs:
        a, b = sum(cause(base[x]) == c for x in names), sum(cause(cent[x]) == c for x in names)
        res["causes"][c] = [a, b]
        L.append(f"| {c} | {a} ({100 * a / n:.1f} %) | {b} ({100 * b / n:.1f} %) |")
    L.append("")

    # replay
    rb, rc = replay(BASE), replay(CENT)
    rb = {k: v for k, v in rb.items() if k in cent}
    rc = {k: v for k, v in rc.items() if k in base}
    L += ["## 3. Replay of all candidates (no deadline): threshold sensitivity", "",
          "| variant | points T=28 | points T=40 (wrong) | best T (in-sample) | 2-fold CV points (wrong), median of 20 splits |",
          "|---|---|---|---|---|"]
    res["replay"] = {}
    for tag, fr in (("uncentred (deployed)", rb), (NAME, rc)):
        F = list(fr.values())
        p28 = sum(at.frame_points(f, 28) for f in F)
        p40 = sum(at.frame_points(f, 40) for f in F)
        w40 = sum(at.frame_points(f, 40) == -20 for f in F)
        bt = at.best_T(F)
        cvs = [cv_points(fr, s) for s in range(20)]
        med = sorted(c["points"] for c in cvs)[10]
        medw = sorted(c["wrong"] for c in cvs)[10]
        res["replay"][tag] = {"T28": p28, "T40": p40, "T40_wrong": w40, "best_T": bt[0], "best_plateau": bt[1],
                              "best_points": bt[2], "cv_median": med, "cv_median_wrong": medw,
                              "curve": {T: sum(at.frame_points(f, T) for f in F) for T in at.T_GRID}}
        L.append(f"| {tag} | {p28} | {p40} ({w40}) | {bt[0]} ({bt[2]} pts) | {med} ({medw}) |")
    pr = paired([at.frame_points(rc[x], 40) for x in names], [at.frame_points(rb[x], 40) for x in names])
    res["paired_replay_T40"] = pr
    L += ["", f"Paired replay at T = 40: {pr['diff']:+d} points, 95 % CI [{pr['ci95'][0]}, {pr['ci95'][1]}], verdict "
          f"**{pr['verdict']}**.", ""]

    # by altitude
    bands = [("<150 m", 0, 150), ("150-300 m", 150, 300), (">=300 m", 300, 1e9)]
    L += ["## 4. Serve by altitude band", "", "| band | frames | uncentred pts (right tile in top-8) | centred pts (right tile in top-8) |",
          "|---|---|---|---|"]
    for b, lo, hi in bands:
        sel = [x for x in names if lo <= float(base[x]["alt"]) < hi]
        f = lambda d: (sum(int(d[x]["points"]) for x in sel), sum(bool(d[x]["coarse_rank_topk"]) for x in sel))  # noqa: E731
        (pa, ta), (pb, tb) = f(base), f(cent)
        L.append(f"| {b} | {len(sel)} | {pa} ({ta}) | {pb} ({tb}) |")
    st = [float(cent[x]["serve_seconds"]) for x in names]
    sb = [float(base[x]["serve_seconds"]) for x in names]
    L += ["", f"Serve time on the workstation (not the Orin): deployed mean {np.mean(sb):.2f} s, {NAME} {np.mean(st):.2f} s.", ""]

    with open(prefix + ".md", "w") as f:
        f.write("\n".join(L) + "\n")
    with open(prefix + ".json", "w") as f:
        json.dump(res, f, indent=1)
    print("\n".join(L))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for tag, c in (("uncentred (deployed)", "#9AA5B1"), (NAME, "#2667A5")):
        cv = res["replay"][tag]["curve"]
        ax.plot(list(cv), list(cv.values()), color=c, lw=2, label=tag)
    ax.axvline(40, color="#E07B39", ls="--", lw=1)
    ax.set(xlabel="Minimum inliers T", ylabel=f"Total points ({n} frames)", ylim=(0, None),
           title="Replay: points against the accept threshold")
    ax.grid(color="#e5e5e5"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(prefix + "_points_vs_T.png", dpi=200)


if __name__ == "__main__":
    main()
