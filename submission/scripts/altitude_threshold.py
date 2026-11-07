#!/usr/bin/env python3
"""Best MIN_INLIERS per altitude band, replayed from diagnose_stages.py output (no GPU, no re-run).

    python3 altitude_threshold.py DIAG_DIR [--out DIAG_DIR/report] [--seeds 20]

frames.csv's fine_detail lists every top-K candidate (no deadline, no early stop) with its inliers, error in
sigma and failed checks at the frozen settings. For a threshold T a candidate is accepted when its only
failed check could be 'inliers' and inliers >= T; the answer is the best by (accepted, inliers), as in
Localiser.localise. Points use the SPEC bins on the error in sigma.

Per band: the points-vs-T curve, the best T (middle of the plateau of equally good T) and that plateau, and a
2-fold cross-validated comparison (repeated over --seeds splits) of per-band thresholds against one global
threshold. Small bands give wide plateaus: read the plateau, not just the point.
"""
import argparse
import csv
import os
import random
import re
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True})
DETAIL = re.compile(r"#(\d+):(-|\d+)inl/(-|[\d.]+)sig(?:\(x:([^)]*)\))?")
BANDS = [(0, 105), (105, 150), (150, 250), (250, 300), (300, 10 ** 6)]
T_GRID = list(range(10, 121, 2))
FROZEN_T = 40


def pts_sigma(es):
    for k, p in ((1, 10), (2, 6), (4, 3), (8, 0)):
        if es <= k:
            return p
    return -20


def load(path):
    frames = []
    for r in csv.DictReader(open(path)):
        cands = []
        for k, inl, es, fail in DETAIL.findall(r["fine_detail"] or ""):
            if inl == "-" or es == "-":
                continue  # no fit
            fails = [x for x in fail.split(",") if x] if fail else []
            cands.append({"rank": int(k), "inliers": int(inl), "es": float(es), "other": [x for x in fails if x != "inliers"]})
        frames.append({"filename": r["filename"], "alt": float(r["alt"]), "cands": cands})
    return frames


def frame_points(f, T):
    best = None
    for c in f["cands"]:
        ok = not c["other"] and c["inliers"] >= T
        if best is None or (ok, c["inliers"]) > (best[0], best[1]["inliers"]):
            best = (ok, c)
    return pts_sigma(best[1]["es"]) if best and best[0] else 0


def _answered(f, T):
    return any(not c["other"] and c["inliers"] >= T for c in f["cands"])


def best_T(frames):
    cur = [(sum(frame_points(f, T) for f in frames), -sum(frame_points(f, T) == -20 for f in frames), T) for T in T_GRID]
    top = max((p, w) for p, w, _ in cur)
    plateau = [T for p, w, T in cur if (p, w) == top]
    return plateau[len(plateau) // 2], (plateau[0], plateau[-1]), top[0]


def band_of(alt):
    return next(i for i, (lo, hi) in enumerate(BANDS) if lo <= alt < hi)


def label(i):
    lo, hi = BANDS[i]
    return f"{lo}-{hi} m" if hi < 10 ** 6 else f">={lo} m"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("diag_dir")
    ap.add_argument("--out")
    ap.add_argument("--seeds", type=int, default=20)
    a = ap.parse_args()
    out = a.out or os.path.join(a.diag_dir, "report")
    os.makedirs(out, exist_ok=True)
    frames = load(os.path.join(a.diag_dir, "frames.csv"))
    by = {i: [f for f in frames if band_of(f["alt"]) == i] for i in range(len(BANDS))}
    by = {i: fs for i, fs in by.items() if fs}

    rows = []
    gT, gplat, gpts = best_T(frames)
    for i, fs in by.items():
        T, plat, p = best_T(fs)
        fz = sum(frame_points(f, FROZEN_T) for f in fs)
        gp = sum(frame_points(f, gT) for f in fs)
        rows.append({"band": label(i), "frames": len(fs), "alt_med": statistics.median(f["alt"] for f in fs),
                     "best_T": T, "plateau": plat, "points_best": p, "points_T40": fz, "points_global": gp,
                     "answered_best": sum(_answered(f, T) for f in fs),
                     "wrong_best": sum(frame_points(f, T) == -20 for f in fs),
                     "answered_T40": sum(_answered(f, FROZEN_T) for f in fs)})

    # cross-validated: per-band T vs one global T (calibrated on the same training half), repeated splits
    cv = []
    for s in range(a.seeds):
        names = sorted(f["filename"] for f in frames)
        random.Random(s).shuffle(names)
        half = set(names[: len(names) // 2])
        tot_band = tot_glob = tot_fz = 0
        for cal_in in (True, False):
            cal = [f for f in frames if (f["filename"] in half) == cal_in]
            test = [f for f in frames if (f["filename"] in half) != cal_in]
            Tg = best_T(cal)[0]
            Tb = {i: best_T([f for f in cal if band_of(f["alt"]) == i] or cal)[0] for i in by}
            tot_glob += sum(frame_points(f, Tg) for f in test)
            tot_band += sum(frame_points(f, Tb[band_of(f["alt"])]) for f in test)
            tot_fz += sum(frame_points(f, FROZEN_T) for f in test)
        cv.append((tot_band, tot_glob, tot_fz))
    med = lambda k: statistics.median(c[k] for c in cv)  # noqa: E731
    wins = sum(c[0] > c[1] for c in cv); losses = sum(c[0] < c[1] for c in cv)

    L = [f"# Best MIN_INLIERS vs altitude ({len(frames)} frames, replay of {os.path.abspath(a.diag_dir)}/frames.csv)", "",
         "In-sample per band (the plateau = every T with the same best points and wrong count):", "",
         "| band | frames | median alt | best T | plateau | points at best T | points at T=40 | points at global best T "
         f"({gT}) | answered best / T=40 | wrong at best T |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['band']} | {r['frames']} | {r['alt_med']:.0f} | **{r['best_T']}** | {r['plateau'][0]}-{r['plateau'][1]} | "
                 f"{r['points_best']} | {r['points_T40']} | {r['points_global']} | {r['answered_best']} / {r['answered_T40']} | "
                 f"{r['wrong_best']} |")
    L += ["", f"Global best T (all frames): {gT} (plateau {gplat[0]}-{gplat[1]}), {gpts} points vs "
          f"{sum(frame_points(f, FROZEN_T) for f in frames)} at T=40.", "",
          f"Cross-validated over {a.seeds} random 2-fold splits (each frame scored by thresholds tuned on the other half):",
          f"per-band T median {med(0):g} points, one global T median {med(1):g}, frozen T=40 {med(2):g}; per-band beat global "
          f"in {wins}/{a.seeds} splits, lost in {losses}.", ""]
    open(os.path.join(out, "altitude_threshold.md"), "w").write("\n".join(L) + "\n")

    # chart 1: best T vs altitude with the plateau as a range bar
    fig, ax = plt.subplots(figsize=(8, 4))
    xs = [r["alt_med"] for r in rows]
    for r in rows:
        ax.plot([r["alt_med"]] * 2, r["plateau"], color=C[0], lw=6, alpha=0.3, solid_capstyle="round")
    ax.plot(xs, [r["best_T"] for r in rows], color=C[0], lw=2, marker="o", ms=9, mec=SURF, mew=2, label="best T (middle of plateau)")
    for r in rows:
        ax.annotate(f"{r['best_T']}  ({r['band']}, n={r['frames']})", (r["alt_med"], r["best_T"]), textcoords="offset points",
                    xytext=(8, 4), fontsize=8)
    ax.axhline(FROZEN_T, color=INK2, ls=":", lw=1); ax.text(xs[0], FROZEN_T + 1.5, "frozen T = 40", fontsize=8, color=INK2)
    ax.axhline(gT, color=C[1], ls="--", lw=1); ax.text(xs[-1], gT + 1.5, f"global best {gT}", fontsize=8, color=C[1], ha="right")
    ax.set_xlabel("altitude (median of band, m)"); ax.set_ylabel("MIN_INLIERS")
    ax.set_ylim(0, max(T_GRID[-1] * 0.6, max(r["plateau"][1] for r in rows) + 10))
    ax.set_title("Tuned MIN_INLIERS vs altitude (shaded: equally good range)", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout(); fig.savefig(os.path.join(out, "altitude_best_min_inliers.png"), dpi=150); plt.close(fig)

    # chart 2: points vs T per band (small multiples, own y scale)
    fig, axs = plt.subplots(1, len(rows), figsize=(3.1 * len(rows), 3.2), squeeze=False)
    for ax, (i, fs), r, col in zip(axs[0], by.items(), rows, C):
        ys = [sum(frame_points(f, T) for f in fs) for T in T_GRID]
        ax.plot(T_GRID, ys, color=col, lw=2)
        ax.axvspan(*r["plateau"], color=col, alpha=0.15)
        ax.axvline(FROZEN_T, color=INK2, ls=":", lw=1)
        ax.set_title(f"{r['band']} (n={r['frames']})", loc="left", fontsize=10); ax.set_xlabel("MIN_INLIERS")
    axs[0][0].set_ylabel("points")
    fig.suptitle("Points vs threshold per altitude band (shaded: best plateau, dotted: frozen 40)", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(out, "altitude_points_vs_T.png"), dpi=150); plt.close(fig)
    print("\n".join(L)); print("->", out)


if __name__ == "__main__":
    main()
