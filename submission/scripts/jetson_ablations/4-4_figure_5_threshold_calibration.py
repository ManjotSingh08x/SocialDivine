#!/usr/bin/env python3
"""Calibrate the accept rule per variant on half the held-out frames, score it on the other half (2-fold).

    python3 4-4_figure_5_threshold_calibration.py ACC_DIR [--out ACC_DIR/analysis] [--seed 0]

ACC_DIR/runs/<variant>/candidates.jsonl comes from profile_run.py, run with a LOW MIN_INLIERS (the run's
value is the floor of the grid). Every tried candidate is logged with its inliers and failed checks, and the
answer is the best candidate by (passes checks, inliers), so any MIN_INLIERS >= the run's value gives
exactly the answer the pipeline would have given. The 120-inlier early stop and the deadline don't depend
on MIN_INLIERS.

Rules replayed:
  inliers           accept if inliers >= T (the frozen rule, T = 40 in mid1)
  inliers+distinct  also require best / second-best inliers >= R, where the second-best candidate comes from
                    a different place (> SEP_M away); "nofit" counts as 0 inliers. Implementable in localise.

Protocol: frames split 50/50 at random (seed). Fold 1 calibrates on A and tests on B; fold 2 calibrates on B
and tests on A. Objective: total points (SPEC bins: <=1 sigma 10, <=2 6, <=4 3, <=8 0, else -20), ties ->
fewer wrong answers, then the middle of the tied plateau. Reported "CV" numbers = both test halves together: every
frame is scored by a threshold that was not tuned on it.
"""
import argparse
import csv
import json
import math
import os
import random
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BINS = [(1, 10), (2, 6), (4, 3), (8, 0)]
SEP_M = 150.0
T_GRID = list(range(10, 61, 1)) + list(range(62, 151, 2))
R_GRID = [1.0, 1.1, 1.2, 1.3, 1.5, 1.75, 2.0, 2.5, 3.0]
FROZEN_T = 40
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True})


def haversine_m(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6371008.8 * math.asin(math.sqrt(a))


def points(err, sig):
    for k, p in BINS:
        if err <= k * sig:
            return p
    return -20


def load(path):
    frames = []
    for line in open(path):
        f = json.loads(line)
        if f.get("lat_gt") is None or not f.get("sigma_m"):
            continue
        cands = []
        for k, inl, ratio, scale, rot, fail, lat, lon in f["tried"]:
            fail = fail if isinstance(fail, list) else [fail]
            c = {"rank": k, "inliers": inl, "fit": lat is not None, "other_fail": [x for x in fail if x != "inliers"]}
            if lat is not None:
                c.update(lat=lat, lon=lon, err=haversine_m(lat, lon, f["lat_gt"], f["lon_gt"]))
            cands.append(c)
        f["cands"] = cands
        frames.append(f)
    return frames


def decide(f, T, R=1.0):
    """The pipeline's choice: best by (ok, inliers), first wins ties; ok also needs the distinctiveness R."""
    best = None
    for c in f["cands"]:
        ok = c["fit"] and not c["other_fail"] and c["inliers"] >= T
        if best is None or (ok, c["inliers"]) > (best[0], best[1]["inliers"]):
            best = (ok, c)
    if best is None or not best[0]:
        return None
    b = best[1]
    if R > 1.0:
        second = max([c["inliers"] for c in f["cands"] if c is not b and
                      (not c["fit"] or haversine_m(c["lat"], c["lon"], b["lat"], b["lon"]) > SEP_M)] or [0])
        if b["inliers"] < R * max(second, 1):
            return None
    return b


def score(frames, T, R=1.0):
    s = {"frames": len(frames), "answered": 0, "points": 0, "wrong": 0, "le1": 0, "le2": 0, "le4": 0, "zero": 0}
    for f in frames:
        b = decide(f, T, R)
        if b is None:
            continue
        p = points(b["err"], f["sigma_m"])
        s["answered"] += 1; s["points"] += p
        s["wrong"] += p == -20; s["le1"] += p == 10; s["le2"] += p == 6; s["le4"] += p == 3; s["zero"] += p == 0
    s["points_per_frame"] = round(s["points"] / max(1, s["frames"]), 3)
    return s


def calibrate(frames, rule):
    grid = [(T, 1.0) for T in T_GRID] if rule == "inliers" else [(T, R) for T in T_GRID for R in R_GRID]
    scored = [((s["points"], -s["wrong"]), T, R) for T, R in grid for s in [score(frames, T, R)]]
    top = max(k for k, _, _ in scored)
    tied = [(T, R) for k, T, R in scored if k == top]
    # a plateau of equally good settings: take its middle (robust), not an extreme of the grid
    T = sorted({T for T, _ in tied})[len({T for T, _ in tied}) // 2]
    Rs = sorted(R for t, R in tied if t == T)
    return T, Rs[len(Rs) // 2]


def ceiling(frames):
    """Upper bounds: some tried candidate fitted within 1/4 sigma of the truth (a perfect accept rule)."""
    out = {}
    for k in (1, 4, 8):
        out[f"any_tried_within_{k}sigma"] = sum(any(c["fit"] and c["err"] <= k * f["sigma_m"] for c in f["cands"])
                                                for f in frames)
    out["oracle_points"] = sum(max([0] + [points(c["err"], f["sigma_m"]) for c in f["cands"] if c["fit"]])
                               for f in frames)
    return out


def timing(run_dir):
    rows = list(csv.DictReader(open(os.path.join(run_dir, "per_image.csv"))))
    t = sorted(float(r["total_s"]) for r in rows)
    info = json.load(open(os.path.join(run_dir, "run_info.json")))
    xs = sum(float(r["xoftr_s"]) for r in rows); nx = sum(int(r["n_xoftr"]) for r in rows)
    return {"images": len(t), "mean_s": round(statistics.mean(t), 2), "p90_s": round(t[int(0.9 * (len(t) - 1))], 2),
            "max_s": round(t[-1], 2), "xoftr_s_per_pair": round(xs / max(1, nx), 3),
            "deadline_stops": sum(1 for r in rows if r["stopped_at"] not in ("", None)),
            "startup_s": info.get("startup_s"), "contaminated": sum(int(r["foreign_gpu_job"]) for r in rows),
            "backend_used": info.get("xoftr_backend", {}).get("used"), "per_image_s": t}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("acc_dir")
    ap.add_argument("--out")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = a.out or os.path.join(a.acc_dir, "analysis")
    os.makedirs(out, exist_ok=True)
    rdir = os.path.join(a.acc_dir, "runs")
    variants = sorted(v for v in os.listdir(rdir) if os.path.isfile(os.path.join(rdir, v, "candidates.jsonl")))
    order = ["fp32_k8", "fp16_k8", "bf16_k8", "bf16_k12"]
    variants = [v for v in order if v in variants] + [v for v in variants if v not in order]
    res, curves, data = {}, {}, {}
    for v in variants:
        frames = load(os.path.join(rdir, v, "candidates.jsonl"))
        data[v] = frames
        names = sorted(f["filename"] for f in frames)
        random.Random(a.seed).shuffle(names)
        half = set(names[: len(names) // 2])
        A = [f for f in frames if f["filename"] in half]; B = [f for f in frames if f["filename"] not in half]
        r = {"frames": len(frames), "ceiling": ceiling(frames), "frozen_T40_all": score(frames, FROZEN_T)}
        try:
            r["timing"] = timing(os.path.join(rdir, v))
        except (OSError, KeyError, ValueError) as e:  # run still going / failed: per_image.csv written at the end
            r["timing"] = {"error": repr(e)}
        last = {}
        try:
            with open(os.path.join(rdir, v, "candidates.jsonl")) as fh:
                for line in fh:
                    last = json.loads(line)
        except OSError:
            pass
        r["nonfinite_matches"] = last.get("nonfinite_total", 0)
        for rule in ("inliers", "inliers+distinct"):
            folds = []
            for cal, test in ((A, B), (B, A)):
                T, R = calibrate(cal, rule)
                folds.append({"T": T, "R": R, "calib": score(cal, T, R), "test": score(test, T, R)})
            cv = {k: folds[0]["test"][k] + folds[1]["test"][k] for k in
                  ("frames", "answered", "points", "wrong", "le1", "le2", "le4", "zero")}
            cv["points_per_frame"] = round(cv["points"] / max(1, cv["frames"]), 3)
            Tall, Rall = calibrate(frames, rule)
            r[rule] = {"folds": folds, "cv_test": cv, "frozen_T40_test_halves": score(frames, FROZEN_T),
                       "final_T_R_all_frames": (Tall, Rall), "in_sample_all": score(frames, Tall, Rall)}
        res[v] = r
        curves[v] = [score(frames, T) for T in T_GRID]

    # ------------------------------------------------------------------ tables
    lines = ["# Accuracy and accept-rule calibration (held-out frames, Orin 15 W)", "",
             f"Split: 50/50 random (seed {a.seed}), 2-fold. CV = both test halves, each scored with the threshold "
             "calibrated on the other half. Points: SPEC bins (<=1 sigma 10, <=2 6, <=4 3, <=8 0, else -20).", ""]
    hdr = ("| variant | frames | rule | T (fold1/fold2) | R | CV answered | CV wrong | CV points | points/frame "
           "| frozen T=40: answered / wrong / points |")
    lines += ["## Cross-validated accuracy", "", hdr, "|" + "---|" * 10]
    for v in variants:
        r = res[v]; fz = r["frozen_T40_all"]
        for rule in ("inliers", "inliers+distinct"):
            x = r[rule]; cv = x["cv_test"]
            lines.append(f"| {v} | {r['frames']} | {rule} | {x['folds'][0]['T']}/{x['folds'][1]['T']} | "
                         f"{x['folds'][0]['R']}/{x['folds'][1]['R']} | {cv['answered']} | {cv['wrong']} | {cv['points']} | "
                         f"{cv['points_per_frame']} | {fz['answered']} / {fz['wrong']} / {fz['points']} |")
    lines += ["", "## Error bins of the CV answers (inliers rule)", "",
              "| variant | <=1 sigma | <=2 | <=4 | <=8 (0 pts) | wrong (-20) |", "|---|---|---|---|---|---|"]
    for v in variants:
        cv = res[v]["inliers"]["cv_test"]
        lines.append(f"| {v} | {cv['le1']} | {cv['le2']} | {cv['le4']} | {cv['zero']} | {cv['wrong']} |")
    lines += ["", "## Ceiling (perfect accept rule on the candidates actually tried)", "",
              "| variant | any tried candidate <=1 sigma | <=4 sigma | <=8 sigma | oracle points |", "|---|---|---|---|---|"]
    for v in variants:
        c = res[v]["ceiling"]
        lines.append(f"| {v} | {c['any_tried_within_1sigma']} | {c['any_tried_within_4sigma']} | "
                     f"{c['any_tried_within_8sigma']} | {c['oracle_points']} |")
    lines += ["", "## Timing (full run)", "",
              "| variant | images | mean s | p90 s | max s | XoFTR s/pair | deadline stops | start-up s | contaminated | non-finite matches |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for v in variants:
        t = res[v]["timing"]
        if "error" in t:
            lines.append(f"| {v} | timing unavailable: {t['error']} |"); continue
        lines.append(f"| {v} | {t['images']} | {t['mean_s']} | {t['p90_s']} | {t['max_s']} | {t['xoftr_s_per_pair']} | "
                     f"{t['deadline_stops']} | {t['startup_s']} | {t['contaminated']} | {res[v]['nonfinite_matches']} |")
    lines += ["", "## Thresholds to freeze (calibrated on all frames: use only after the CV numbers above justify the rule)",
              "", "| variant | rule | T | R | in-sample answered / wrong / points |", "|---|---|---|---|---|"]
    for v in variants:
        for rule in ("inliers", "inliers+distinct"):
            x = res[v][rule]; s = x["in_sample_all"]; T, R = x["final_T_R_all_frames"]
            lines.append(f"| {v} | {rule} | {T} | {R} | {s['answered']} / {s['wrong']} / {s['points']} |")
    open(os.path.join(out, "summary.md"), "w").write("\n".join(lines) + "\n")
    json.dump({v: {k: (x if k != "timing" else {kk: vv for kk, vv in x.items() if kk != "per_image_s"})
                   for k, x in r.items()} for v, r in res.items()},
              open(os.path.join(out, "summary.json"), "w"), indent=1)
    with open(os.path.join(out, "threshold_curves.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["variant", "T", "answered", "wrong", "points", "le1", "le2", "le4", "zero"])
        for v in variants:
            for T, s in zip(T_GRID, curves[v]):
                w.writerow([v, T, s["answered"], s["wrong"], s["points"], s["le1"], s["le2"], s["le4"], s["zero"]])

    # ------------------------------------------------------------------ charts
    col = {v: C[i % len(C)] for i, v in enumerate(variants)}

    def save(fig, name):
        fig.tight_layout(); fig.savefig(os.path.join(out, name), dpi=150); plt.close(fig)

    # 1 points vs threshold (all frames, in-sample curve) with each fold's calibrated T marked
    fig, ax = plt.subplots(figsize=(9, 4.4))
    for v in variants:
        ax.plot(T_GRID, [s["points"] for s in curves[v]], color=col[v], lw=2, label=v)
        for fo in res[v]["inliers"]["folds"]:
            s = score(data[v], fo["T"])
            ax.plot(fo["T"], s["points"], marker="o", ms=8, color=col[v], mec=SURF, mew=2)
    ax.axvline(FROZEN_T, color=INK2, ls=":", lw=1); ax.text(FROZEN_T + 1, ax.get_ylim()[0], " frozen T=40", fontsize=8, color=INK2, va="bottom")
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xlabel("MIN_INLIERS (T)"); ax.set_ylabel("total points (all held-out frames)")
    ax.set_title("Score vs inlier threshold (dots: thresholds calibrated on each half)", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=9, ncol=len(variants), loc="upper center", bbox_to_anchor=(0.5, -0.15))
    save(fig, "acc_points_vs_threshold.png")

    # 2 answered and wrong vs threshold (two panels)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
    for v in variants:
        a1.plot(T_GRID, [s["answered"] for s in curves[v]], color=col[v], lw=2, label=v)
        a2.plot(T_GRID, [s["wrong"] for s in curves[v]], color=col[v], lw=2, label=v)
    for axx, t in ((a1, "answered frames"), (a2, "wrong answers (> 8 sigma, -20 each)")):
        axx.axvline(FROZEN_T, color=INK2, ls=":", lw=1); axx.set_xlabel("MIN_INLIERS (T)")
        axx.set_title(t, loc="left", fontsize=11)
    a2.legend(frameon=False, fontsize=9)
    save(fig, "acc_answered_wrong_vs_threshold.png")

    # 3 CV points per variant: frozen T=40 vs calibrated rules (grouped bars)
    fig, ax = plt.subplots(figsize=(9, 4))
    w = 0.26
    groups = [("frozen T=40", lambda r: r["frozen_T40_all"]["points"], INK2),
              ("calibrated T (CV)", lambda r: r["inliers"]["cv_test"]["points"], C[0]),
              ("T + distinctiveness (CV)", lambda r: r["inliers+distinct"]["cv_test"]["points"], C[1])]
    for j, (lab, fn, c) in enumerate(groups):
        xs = [i + (j - 1) * w for i in range(len(variants))]
        ys = [fn(res[v]) for v in variants]
        ax.bar(xs, ys, w * 0.92, color=c, label=lab)
        for x, y in zip(xs, ys):
            ax.text(x, y + (2 if y >= 0 else -2), str(y), ha="center", va="bottom" if y >= 0 else "top", fontsize=8)
    ax.axhline(0, color=INK2, lw=0.8)
    ax.set_xticks(range(len(variants)), variants); ax.grid(axis="x", visible=False)
    ax.set_ylabel("total points on held-out frames")
    ax.set_title("Score per variant: frozen rule vs rules calibrated on the other half", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=9, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    save(fig, "acc_points_by_variant.png")

    # 4 separability: inliers of the chosen candidate, correct (<= 4 sigma) vs wrong (> 8 sigma), small multiples
    fig, axs = plt.subplots(1, len(variants), figsize=(3.2 * len(variants), 3.4), sharey=True, squeeze=False)
    for ax, v in zip(axs[0], variants):
        good, bad = [], []
        for f in data[v]:
            b = decide(f, 10)
            if b is None:
                continue
            (good if b["err"] <= 4 * f["sigma_m"] else bad if b["err"] > 8 * f["sigma_m"] else []).append(b["inliers"])
        bins = list(range(10, 260, 10))
        ax.hist([min(x, 250) for x in bad], bins=bins, color=C[7], alpha=0.85, label=f"wrong > 8 sigma ({len(bad)})")
        ax.hist([min(x, 250) for x in good], bins=bins, color=C[2], alpha=0.85, label=f"correct <= 4 sigma ({len(good)})")
        ax.axvline(FROZEN_T, color=INK2, ls=":", lw=1)
        ax.set_title(v, loc="left", fontsize=10); ax.set_xlabel("inliers of the chosen candidate")
        ax.legend(frameon=False, fontsize=7)
    axs[0][0].set_ylabel("frames")
    fig.suptitle("Do inliers separate right from wrong answers? (T = 10, every frame with a fit)", x=0.01, ha="left", fontsize=11)
    save(fig, "acc_inlier_separability.png")

    # 5 timing per image (box per variant)
    tv = [v for v in variants if "per_image_s" in res[v]["timing"]]
    if tv:
        fig, ax = plt.subplots(figsize=(8, 3.8))
        ax.boxplot([res[v]["timing"]["per_image_s"] for v in tv], showfliers=True,
                   medianprops={"color": C[1], "lw": 2}, flierprops={"ms": 3})
        ax.set_xticks(range(1, len(tv) + 1), tv)
        ax.axhline(24, color=INK2, ls=":", lw=1); ax.text(len(tv) + 0.45, 24.3, "DEADLINE_S 24", fontsize=8, ha="right")
        ax.axhline(30, color=INK, ls=":", lw=1); ax.text(len(tv) + 0.45, 30.3, "SPEC 30 s", fontsize=8, ha="right")
        ax.set_ylim(0, 33); ax.set_ylabel("s per image"); ax.grid(axis="x", visible=False)
        ax.set_title("Time per image over the held-out run", loc="left", fontsize=11)
        save(fig, "acc_time_per_image.png")
    print(open(os.path.join(out, "summary.md")).read())
    print("->", out)


if __name__ == "__main__":
    main()
