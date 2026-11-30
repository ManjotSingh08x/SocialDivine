#!/usr/bin/env python3
"""Tune on the 60 tuning frames, test on the 440 held-out frames (no frame in both).

    python3 4-4_table_9_tune60_threshold.py TEST_DIR TUNE_DIR [--out TEST_DIR/analysis_tune60]

TEST_DIR / TUNE_DIR: profiling dirs with runs/<variant>/candidates.jsonl (MIN_INLIERS=10 floor, so any T >= 10
replays exactly). The 60 tuning frames are the ones the frozen MIN_INLIERS=40 was chosen on.
For each variant run on both: MIN_INLIERS tuned on the 60 (middle of the plateau of equally good T; the plateau is
reported, 60 frames give wide ones), and T + scale/rotation/ratio limits tuned jointly on the 60; both scored on
the 440 next to the frozen rule (T=40). Paired per-frame tests on the 440 compare variants, each with its own
60-tuned T. Score as harness/score.py: accuracy = points / (10 * frames), final = 60 * max(0, accuracy).
"""
import argparse
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sibling import load  # noqa: E402
AC = load("4-4_figure_5_threshold_calibration.py", "accuracy_calib")
AE = load("4-2_table_5_orin_accuracy.py", "accuracy_extra")


def plateau(frames, grid):
    scored = [((s["points"], -s["wrong"]), r["T"]) for r in grid for s in [AE.total(frames, r)]]
    top = max(k for k, _ in scored)
    Ts = [T for k, T in scored if k == top]
    return min(Ts), max(Ts)


def result(frames, rule):
    t = AE.total(frames, rule)
    acc = t["points"] / (10 * len(frames))
    bins = {"le1": 0, "le2": 0, "le4": 0, "le8": 0, "wrong": 0}
    es = []
    for f in frames:
        c = AE.decide(f, rule)
        if c is None:
            continue
        x = c["err"] / f["sigma_m"]
        es.append(x)
        bins["le1" if x <= 1 else "le2" if x <= 2 else "le4" if x <= 4 else "le8" if x <= 8 else "wrong"] += 1
    es.sort()
    return {**t, "frames": len(frames), "accuracy": round(acc, 4), "final": round(60 * max(0.0, acc), 2), "bins": bins,
            "median_err_sigma": round(es[len(es) // 2], 3) if es else None,
            "p90_err_sigma": round(es[int(0.9 * (len(es) - 1))], 3) if es else None}


def rule_str(r):
    s = f"T={r['T']}"
    if (r["scale"], r["rot"], r["ratio"]) != (AE.FROZEN["scale"], AE.FROZEN["rot"], AE.FROZEN["ratio"]):
        s += f" scale={tuple(r['scale'])} rot={r['rot']:g} ratio={r['ratio']:g}"
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("test_dir")
    ap.add_argument("tune_dir")
    ap.add_argument("--out")
    a = ap.parse_args()
    out = a.out or os.path.join(a.test_dir, "analysis_tune60")
    os.makedirs(out, exist_ok=True)
    jl = lambda d, v: os.path.join(d, "runs", v, "candidates.jsonl")  # noqa: E731
    names = sorted(v for v in os.listdir(os.path.join(a.test_dir, "runs"))
                   if os.path.isfile(jl(a.test_dir, v)) and os.path.isfile(jl(a.tune_dir, v)))
    order = [v for v in AE.ORDER if v in names] + [v for v in names if v not in AE.ORDER]
    res, per_frame = {}, {}
    for v in order:
        test, tune = AE.load(jl(a.test_dir, v)), AE.load(jl(a.tune_dir, v))
        overlap = {f["filename"] for f in test} & {f["filename"] for f in tune}
        if overlap:
            raise SystemExit(f"{v}: {len(overlap)} frames in both the tuning and the test set")
        rT = AE.calibrate(tune, AE.grid_T())
        rL = AE.calibrate(tune, AE.grid_limits())
        frozen = {**AE.FROZEN}
        res[v] = {"tune_frames": len(tune), "test_frames": len(test), "T60": rT["T"],
                  "T60_plateau": plateau(tune, AE.grid_T()), "limits60": rule_str(rL),
                  "tune_T60": result(tune, rT), "tune_T40": result(tune, frozen),
                  "test_T40": result(test, frozen), "test_T60": result(test, rT), "test_limits60": result(test, rL)}
        per_frame[v] = {"T60": {f["filename"]: AE.frame_points(f, rT) for f in test},
                        "T40": {f["filename"]: AE.frame_points(f, frozen) for f in test},
                        "limits60": {f["filename"]: AE.frame_points(f, rL) for f in test}}
        print(v, json.dumps({k: res[v][k] for k in ("T60", "T60_plateau", "limits60")}), flush=True)

    L = ["# Tuned on the 60 tuning frames, tested on the 440 held-out frames (Orin 15 W runs)", "",
         "Score as harness/score.py: accuracy = points / (10 x frames); final = 60 x max(0, accuracy).", "",
         "## MIN_INLIERS tuned on the 60", "",
         "| variant | T from 60 | plateau on 60 | 60: points at T / at 40 | **440: answered / wrong / points at T** | "
         "440 accuracy | **440 final /60** | 440 at frozen T=40: points, final | 440 with T+limits from 60 (rule): points, final |",
         "|---|---|---|---|---|---|---|---|---|"]
    for v in order:
        r = res[v]
        t, z, l = r["test_T60"], r["test_T40"], r["test_limits60"]
        L.append(f"| {v} | {r['T60']} | {r['T60_plateau'][0]}-{r['T60_plateau'][1]} | {r['tune_T60']['points']} / "
                 f"{r['tune_T40']['points']} | {t['answered']} / {t['wrong']} / {t['points']} | {t['accuracy']:.4f} | "
                 f"**{t['final']:.2f}** | {z['points']}, {z['final']:.2f} | {l['points']}, {l['final']:.2f} ({r['limits60']}) |")
    L += ["", "## Answers by error band on the 440", "",
          "| variant | rule | answered | <=1 sigma | 1-2 sigma | 2-4 sigma | 4-8 sigma (0 pts) | >8 sigma (wrong) | no answer | "
          "median err (sigma) | p90 err (sigma) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for v in order:
        for key, lab in (("test_T40", "frozen T=40"), ("test_T60", f"T={res[v]['T60']} from 60"),
                         ("test_limits60", "T+limits from 60")):
            t = res[v][key]; b = t["bins"]
            L.append(f"| {v} | {lab} | {t['answered']} | {b['le1']} | {b['le2']} | {b['le4']} | {b['le8']} | {b['wrong']} | "
                     f"{t['frames'] - t['answered']} | {t['median_err_sigma']} | {t['p90_err_sigma']} |")
    L += ["", "## Paired per-frame tests on the 440 (each side with its own rule tuned on the 60)", "",
          "| A vs B | points A | points B | A - B | 95 % CI | frames A better / B better | sign test p | verdict |",
          "|---|---|---|---|---|---|---|---|"]
    tests = [(f"{x} vs {y} (T from 60)", per_frame[x]["T60"], per_frame[y]["T60"]) for x, y in AE.PAIRS
             if x in per_frame and y in per_frame]
    tests += [(f"{v}: T from 60 vs frozen 40", per_frame[v]["T60"], per_frame[v]["T40"]) for v in order]
    tests += [(f"{v}: T+limits from 60 vs T from 60", per_frame[v]["limits60"], per_frame[v]["T60"]) for v in order]
    pairs_out = {}
    for name, pa, pb in tests:
        p = AE.paired(pa, pb)
        pairs_out[name] = p
        L.append(f"| {name} | {p['points_a']} | {p['points_b']} | {p['diff']} | [{p['ci95'][0]}, {p['ci95'][1]}] | "
                 f"{p['frames_a_better']} / {p['frames_b_better']} | {p['sign_test_p']} | **{p['verdict']}** |")
    L += ["", "A tie: the 440 frames cannot tell the two apart. 60 tuning frames hold only ~10-15 answered frames, so the "
          "tuned T is coarse; read the plateau."]
    open(os.path.join(out, "tune60.md"), "w").write("\n".join(L) + "\n")
    json.dump({"variants": res, "paired": pairs_out}, open(os.path.join(out, "tune60.json"), "w"), indent=1, default=list)

    # chart: final score on the 440 per variant, frozen 40 vs T from 60 vs T+limits from 60
    fig, ax = plt.subplots(figsize=(max(6, 1.3 * len(order) + 2), 3.8))
    w = 0.26
    for j, (key, lab) in enumerate((("test_T40", "frozen T = 40"), ("test_T60", "T tuned on 60"),
                                    ("test_limits60", "T + limits tuned on 60"))):
        xs = [i + (j - 1) * w for i in range(len(order))]
        ys = [res[v][key]["final"] for v in order]
        ax.bar(xs, ys, width=w - 0.03, color=AE.C[j] if hasattr(AE, "C") else AC.C[j], label=lab)
        for x, y in zip(xs, ys):
            ax.text(x, y + 0.15, f"{y:.1f}", ha="center", fontsize=7)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([f"{v}\nT={res[v]['T60']}" for v in order], fontsize=8)
    ax.set_ylabel("final score on 440 held-out (/60)")
    ax.set_title("Tuned on the 60 tuning frames, scored on the 440 held-out", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper left", bbox_to_anchor=(0, -0.18))
    fig.tight_layout(); fig.savefig(os.path.join(out, "acc_tune60_final.png"), dpi=150); plt.close(fig)

    # chart: the threshold sweep on the 440 (as acc_points_vs_threshold.png) with the T tuned on the 60 marked
    fig, ax = plt.subplots(figsize=(9, 4.4))
    for i, v in enumerate(order):
        test = AE.load(jl(a.test_dir, v))
        ys = [AE.total(test, r)["points"] for r in AE.grid_T()]
        col = AC.C[i % len(AC.C)]
        ax.plot(AC.T_GRID, ys, color=col, lw=2, label=f"{v} (T from 60 = {res[v]['T60']})")
        ax.plot(res[v]["T60"], res[v]["test_T60"]["points"], marker="o", ms=8, color=col, mec=AC.SURF, mew=2)
    ax.axvline(AC.FROZEN_T, color=AC.INK2, ls=":", lw=1)
    ax.text(AC.FROZEN_T + 1, ax.get_ylim()[0], " frozen T=40", fontsize=8, color=AC.INK2, va="bottom")
    ax.axhline(0, color=AC.INK2, lw=0.8)
    ax.set_xlabel("MIN_INLIERS (T)"); ax.set_ylabel("total points (440 held-out frames)")
    ax.set_title("Score vs inlier threshold on the 440 (dots: T tuned on the 60 tuning frames)", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8, ncol=min(3, len(order)), loc="upper center", bbox_to_anchor=(0.5, -0.15))
    fig.tight_layout(); fig.savefig(os.path.join(out, "acc_points_vs_threshold_tune60.png"), dpi=150); plt.close(fig)
    print("\n".join(L)); print("->", out)


if __name__ == "__main__":
    main()
