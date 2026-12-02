#!/usr/bin/env python3
"""SP+LG accuracy per satellite-render strategy (cre/render_fast.py), oracle coarse lists, paired against s0.

    python fine_sweep/compare_render.py [--base fine_sweep/results/render_acc] [--matcher splg2048] [--ref s0]

Reads, per strategy directory <base>/<s>/ (from run.py --render-impl <s> --out <base>/<s>/results, then
score.py --root <base>/<s>): results/fine_results.csv, results/test/frames.csv, results/test/pairs.csv.

Writes <base>/compare.md (and prints it):
  1. aggregate per strategy, oracle@k x rule: accept, correct tile, false accept, err_sigma p50/p90, mean points
  2. paired vs --ref per (k, rule): frames whose answer / correct-tile flag / points changed, mean delta points,
     wins-losses with a two-sided sign test, median |delta err_m| on frames where both chose the same candidate
  3. the true tile itself (oracle: always in the list): inliers on it (paired delta mean, p5, p95, sign counts) and
     its accept rate
  4. correct-tile rate and mean points by altitude band (oracle@64, max_inliers)
"""
from __future__ import annotations

import argparse
import math
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BANDS = ("lt150", "150-300", "300-500", "500-800", "800-1200", "ge1200")


def sign_test(wins, losses):
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def load(base, s, matcher):
    d = os.path.join(base, s, "results")
    fr = pd.read_csv(os.path.join(d, "fine_results.csv"))
    fr = fr[(fr.matcher == matcher) & (fr.coarse == "oracle")]
    frames = pd.read_csv(os.path.join(d, "test", "frames.csv"))
    frames = frames[(frames.matcher == matcher) & (frames.coarse == "oracle")]
    pairs = pd.read_csv(os.path.join(d, "test", "pairs.csv"))
    pairs = pairs[pairs.matcher == matcher]
    return fr, frames, pairs


def md_table(df, floatfmt=3):
    cols = list(df.columns)
    out = ["| " + " | ".join(str(c) for c in cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            cells.append(f"{v:.{floatfmt}f}" if isinstance(v, (float, np.floating)) and not float(v).is_integer()
                         else (str(int(v)) if isinstance(v, (float, np.floating)) and math.isfinite(v) else str(v)))
        out.append("| " + " | ".join(cells) + " |")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default=os.path.join(HERE, "results", "render_acc"))
    ap.add_argument("--matcher", default="splg2048")
    ap.add_argument("--ref", default="s0")
    a = ap.parse_args(argv)
    strategies = sorted(s for s in os.listdir(a.base)
                        if os.path.exists(os.path.join(a.base, s, "results", "fine_results.csv")))
    if a.ref not in strategies:
        raise SystemExit(f"reference {a.ref} not scored under {a.base}")
    strategies = [a.ref] + [s for s in strategies if s != a.ref]
    data = {s: load(a.base, s, a.matcher) for s in strategies}
    out = [f"# SP+LG ({a.matcher}) accuracy per render strategy, oracle coarse lists, test split",
           f"Paired against `{a.ref}`. Frames per strategy: "
           + ", ".join(f"{s} {data[s][1].frame_id.nunique()}" for s in strategies) + "."]

    # 1. aggregate
    rows = []
    for s in strategies:
        fr = data[s][0]
        for _, r in fr.iterrows():
            rows.append({"strategy": s, "k": int(r.k), "rule": r.rule, "accept": r.accept_rate,
                         "correct_tile": r.correct_tile_rate, "false_accept": r.false_accept_rate,
                         "err_sigma_p50": r.err_sigma_p50, "err_sigma_p90": r.err_sigma_p90,
                         "mean_points": r.mean_points})
    agg = pd.DataFrame(rows).sort_values(["rule", "k", "strategy"])
    out += ["## 1. Aggregate (oracle@k)", md_table(agg)]

    # 2. paired answers
    ref_f = data[a.ref][1]
    prow = []
    for s in strategies[1:]:
        f = data[s][1]
        m = ref_f.merge(f, on=["frame_id", "k", "rule"], suffixes=("_0", "_1"))
        for (k, rule), g in m.groupby(["k", "rule"]):
            dp = g.points_1 - g.points_0
            same = (g.answered_0 == 1) & (g.answered_1 == 1) & (g.chosen_rank_0 == g.chosen_rank_1)
            de = (pd.to_numeric(g.err_m_1, errors="coerce") - pd.to_numeric(g.err_m_0, errors="coerce"))[same].abs()
            wins, losses = int((dp > 0).sum()), int((dp < 0).sum())
            prow.append({"strategy": s, "k": int(k), "rule": rule, "frames": len(g),
                         "answer_changed": int(((g.answered_0 != g.answered_1)
                                                | ((g.answered_0 == 1) & (g.chosen_rank_0 != g.chosen_rank_1))).sum()),
                         "correct_tile_changed": int((g.chosen_hit_0 != g.chosen_hit_1).sum()),
                         "points_changed": int((dp != 0).sum()), "mean_dpoints": float(dp.mean()),
                         "wins": wins, "losses": losses, "sign_p": sign_test(wins, losses),
                         "median_abs_derr_m_same_cand": float(de.median()) if len(de) else float("nan")})
    out += [f"## 2. Paired vs {a.ref} (same frames)", md_table(pd.DataFrame(prow).sort_values(["rule", "k", "strategy"]))]

    # 3. true tile
    def truth(pairs):
        h = pairs[pairs.hit == 1]
        return h.groupby("frame_id").agg(inl=("inliers", "max"), acc=("accepted", "max"))
    t0 = truth(data[a.ref][2])
    trow = [{"strategy": a.ref, "truth_accept": float(t0.acc.mean()), "truth_inliers_median": float(t0.inl.median()),
             "d_inl_mean": 0.0, "d_inl_p5": 0.0, "d_inl_p95": 0.0, "more": 0, "fewer": 0, "sign_p": 1.0,
             "accept_flips_+": 0, "accept_flips_-": 0}]
    for s in strategies[1:]:
        t1 = truth(data[s][2])
        m = t0.join(t1, lsuffix="_0", rsuffix="_1", how="inner")
        d = m.inl_1 - m.inl_0
        more, fewer = int((d > 0).sum()), int((d < 0).sum())
        trow.append({"strategy": s, "truth_accept": float(m.acc_1.mean()), "truth_inliers_median": float(m.inl_1.median()),
                     "d_inl_mean": float(d.mean()), "d_inl_p5": float(np.percentile(d, 5)),
                     "d_inl_p95": float(np.percentile(d, 95)), "more": more, "fewer": fewer,
                     "sign_p": sign_test(more, fewer),
                     "accept_flips_+": int(((m.acc_0 == 0) & (m.acc_1 == 1)).sum()),
                     "accept_flips_-": int(((m.acc_0 == 1) & (m.acc_1 == 0)).sum())})
    out += ["## 3. The true tile (always in the oracle list)", md_table(pd.DataFrame(trow), 2)]

    # 4. by band
    brow = []
    for s in strategies:
        f = data[s][1]
        f = f[(f.k == 64) & (f.rule == "max_inliers")]
        r = {"strategy": s}
        for b in BANDS:
            g = f[f.band == b]
            r[b] = f"{(g.answered * g.chosen_hit).mean():.3f} / {g.points.mean():.2f} (n={len(g)})" if len(g) else ""
        brow.append(r)
    out += ["## 4. By band, oracle@64 max_inliers: correct-tile rate / mean points", md_table(pd.DataFrame(brow))]

    text = "\n\n".join(out) + "\n"
    with open(os.path.join(a.base, "compare.md"), "w") as f:
        f.write(text)
    pd.DataFrame(prow).to_csv(os.path.join(a.base, "paired.csv"), index=False)
    print(text)


if __name__ == "__main__":
    main()
