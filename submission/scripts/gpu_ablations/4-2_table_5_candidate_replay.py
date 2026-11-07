#!/usr/bin/env python3
"""Points for TOP_K = 8, 12, 16 replayed from one TOP_K = 16 workstation run, with and without the Orin's time limit.

    python3 4-2_table_5_candidate_replay.py [FRAMES.csv] [OUT_PREFIX] [--orin RUN]     (RUN: fp16_k8 | bf16_k8 | bf16_k12 | fp32_k8)

A candidate counts for K when its retrieval rank is <= K; answers follow altitude_threshold.py (accepted at
T = 40 when inliers is the only possible failed check, best by inliers), no early stop.

Orin limit (estimate): Localiser.localise tries the next candidate only while elapsed + slowest <= DEADLINE_S.
Per frame, the Orin time before matching (base) and per candidate (render + XoFTR + MAGSAC, mean over the
candidates tried) come from the Orin held-out run RUN (refdata/profiling/jetson_accuracy/runs/RUN/per_image.csv,
same frame), and candidate k (1-based) is tried when k = 1 or base + k * per_candidate <= 24 s. Frames missing
from RUN use the run's median times. Slowest is taken as the mean, so the cut is slightly optimistic.
Writes OUT_PREFIX.md and OUT_PREFIX.json.
"""
import csv
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))  # repo root
WORK = os.environ.get("FI_WORK", os.path.join(ROOT, "refdata", "final_ironing"))  # data + results (git-ignored)
sys.path.insert(0, HERE)
from sibling import load  # noqa: E402
cmp = load("4-4_table_8_paired_comparison.py", "compare")
at = cmp.at
DEADLINE_S = 24.0

args = [a for a in sys.argv[1:] if not a.startswith("--")]
run = sys.argv[sys.argv.index("--orin") + 1] if "--orin" in sys.argv else "fp16_k8"
args = [a for a in args if a != run]
src = args[0] if args else os.path.join(WORK, "results", "n3_k16", "frames.csv")
out = args[1] if len(args) > 1 else os.path.join(WORK, "results", "n3_k_replay")
frames = at.load(src)
raw = {r["filename"]: r for r in csv.DictReader(open(src))}
names = sorted(f["filename"] for f in frames)

timing = {}
for r in csv.DictReader(open(os.path.join(ROOT, "refdata", "profiling", "jetson_accuracy", "runs", run, "per_image.csv"))):
    m = float(r["render_s"]) + float(r["xoftr_s"]) + float(r["ransac_s"])
    if int(r["n_tried"]):
        timing[r["filename"]] = (float(r["total_s"]) - m, m / int(r["n_tried"]))
med = (statistics.median(b for b, _ in timing.values()), statistics.median(c for _, c in timing.values()))


def orin_k(name):
    base, per = timing.get(name, med)
    return max(1, int((DEADLINE_S - base) // per))


def cut(K, orin=False):
    return {f["filename"]: dict(f, cands=[c for c in f["cands"]
                                          if c["rank"] <= (min(K, orin_k(f["filename"])) if orin else K)])
            for f in frames}


res, per = {}, {}
for K in (8, 12, 16):
    for orin in (False, True):
        fr = cut(K, orin)
        pts = [at.frame_points(fr[n], at.FROZEN_T) for n in names]
        cv = [cmp.cv_points(fr, s) for s in range(20)]
        key = f"K{K}" + ("_orin" if orin else "")
        per[key] = pts
        res[key] = {"points_T40": sum(pts), "answered_T40": sum(at._answered(fr[n], at.FROZEN_T) for n in names),
                    "wrong_T40": sum(p == -20 for p in pts),
                    "cv_points": statistics.median(c["points"] for c in cv),
                    "cv_wrong": statistics.median(c["wrong"] for c in cv),
                    "frames_cut": sum(orin_k(n) < K for n in names) if orin else 0,
                    "right_in_topK": sum(1 for n in names if raw[n]["coarse_rank_all"] and int(raw[n]["coarse_rank_all"]) <= K)}
for key in res:
    if key != "K8":
        res[key]["paired_vs_k8"] = cmp.paired(per[key], per["K8"])

est = [base + 16 * c for base, c in timing.values()]
lines = [f"# TOP_K replay from {os.path.relpath(src, WORK)} (440 held-out frames, workstation matches)", "",
         f"Orin limit estimated from runs/{run} timing: per candidate median {med[1]:.2f} s; "
         f"K = 16 would take median {statistics.median(est):.1f} s, max {max(est):.1f} s per image without the limit.", "",
         "| K | Orin 24 s limit | frames cut | right tile in top K | answered (T=40) | wrong | points (T=40) | 2-fold CV points (wrong) | paired vs K=8 |",
         "|---|---|---|---|---|---|---|---|---|"]
for key, r in res.items():
    p = r.get("paired_vs_k8")
    pv = f"{p['diff']:+d}, CI [{p['ci95'][0]}, {p['ci95'][1]}], {p['a_better']}/{p['b_better']}, p={p['sign_p']:.2g}, {p['verdict']}" if p else "-"
    K = key.split("_")[0][1:]
    lines.append(f"| {K} | {'yes' if key.endswith('orin') else 'no'} | {r['frames_cut']} | {r['right_in_topK']} | "
                 f"{r['answered_T40']} | {r['wrong_T40']} | {r['points_T40']} | {r['cv_points']:.0f} ({r['cv_wrong']:.0f}) | {pv} |")
open(out + ".md", "w").write("\n".join(lines) + "\n")
json.dump(res, open(out + ".json", "w"), indent=1)
print("\n".join(lines))
