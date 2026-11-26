#!/usr/bin/env python3
"""pairs.csv (bench.py) -> report.md + latency_vs_k.png. LATENCY ONLY, not accuracy.

    python report.py results/jetson [--budget-k 16] [--deadline-s 24] [--coarse-ms 6.5] [--k-cap 256]

Per frame and variant, the worst-case fine-stage time for the first K candidates (every candidate tried):
    T(K) = query_prep + qfeat + sum_{k<=K} (render + feat + match + ransac)
Beyond the measured candidates T grows by the frame's mean per-candidate cost (flagged "extrapolated").
Over frames, T(K) is summarised at the median, p90 and max. Then:
    K_equal    largest K with T_splg(K) <= T_xoftr(budget_k), at the same statistic (same per-frame cost as today)
    K_deadline largest K with coarse_ms + T(K) <= deadline, at that statistic
The `hit` column (coarse candidate is the true tile) only splits the per-pair cost, it is not an accuracy number.
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

STATS = {"median": 50, "p90": 90, "max": 100}
PER_PAIR = ["render_ms", "feat_ms", "match_ms", "ransac_ms"]
# fixed categorical order (dataviz reference palette, light), one colour per plotted variant
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
PLOT_VARIANTS = ["xoftr_fp16", "splg_1024_adapt_cache", "splg_2048_adapt_cache", "splg_4096_adapt_cache",
                 "splg_2048_noadapt_cache", "splg_2048_adapt_nocache", "splg_2048_adapt_cache_b8"]


def frame_curves(df: pd.DataFrame, k_cap: int):
    """-> {variant: (frames x k_cap) T(K) in ms}, {variant: measured K per frame}, {variant: K_max of the run}.

    A frame with fewer candidates than the variant's K_max ran out of candidates (small search disc at high
    altitude): like the serve, it has nothing more to try, so T stays flat. Only beyond K_max is T extrapolated
    (the frame's mean per-candidate cost)."""
    curves, measured, kmax_of = {}, {}, {}
    for v, dv in df.groupby("variant", sort=False):
        rows, kms = [], []
        kmax = int(dv.groupby("frame_id").size().max())
        for _, d in dv.groupby("frame_id", sort=False):
            d = d.sort_values("rank")
            per = d[PER_PAIR].sum(axis=1).to_numpy()
            fixed = float(d["query_prep_ms"].iloc[0] + d["qfeat_ms"].iloc[0])
            n = len(per)
            ext = np.zeros(k_cap) if n < kmax else np.full(k_cap, per.mean())
            ext[:min(n, k_cap)] = per[:k_cap]
            rows.append(fixed + np.cumsum(ext))
            kms.append(n)
        curves[v], measured[v], kmax_of[v] = np.vstack(rows), np.array(kms), kmax
    return curves, measured, kmax_of


def largest_k(curve: np.ndarray, limit_ms: float) -> int:
    ok = np.flatnonzero(curve <= limit_ms)
    return int(ok[-1] + 1) if ok.size else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--budget-k", type=int, default=16, help="XoFTR candidate count of today's serve")
    ap.add_argument("--deadline-s", type=float, default=24.0)
    ap.add_argument("--coarse-ms", type=float, default=6.5, help="p0_cls coarse stage per frame (Orin NX 15 W)")
    ap.add_argument("--k-cap", type=int, default=256)
    ap.add_argument("--baseline", default="xoftr_fp16")
    a = ap.parse_args(argv)

    df = pd.read_csv(os.path.join(a.run_dir, "pairs.csv"))
    run = {}
    runs = sorted(f for f in os.listdir(a.run_dir) if f.startswith("run") and f.endswith(".json"))
    if runs:
        with open(os.path.join(a.run_dir, runs[-1])) as f:
            run = json.load(f)
    # compare on the frames every variant finished
    nvar = df["variant"].nunique()
    full = df.groupby("frame_id")["variant"].nunique()
    df = df[df["frame_id"].isin(full[full == nvar].index)]
    n_frames = df["frame_id"].nunique()
    if n_frames == 0:
        raise SystemExit("no frame has every variant")
    df["pair_ms"] = df[PER_PAIR].sum(axis=1)
    variants = list(dict.fromkeys(df["variant"]))
    curves, measured, kmax_of = frame_curves(df, a.k_cap)
    if a.baseline not in curves:
        raise SystemExit(f"baseline {a.baseline} not in pairs.csv")

    L = [f"# Fine-match latency: XoFTR vs SP+LightGlue on `p0_cls` candidates", "",
         f"**Timing only, not accuracy.** {run.get('guard', {}).get('label', '?')} "
         f"({run.get('gpu') or run.get('device', '?')}, torch {run.get('torch', '?')}), "
         f"power mode {run.get('guard', {}).get('power_mode')}, {n_frames} frames, "
         f"temperature {run.get('temp_c_start')} → {run.get('temp_c_end')} °C, peak CUDA "
         f"{run.get('cuda_peak_mb')} MB, peak RSS {run.get('peak_rss_mb')} MB.", "",
         "T(K) = query prep + query features + Σ over the first K candidates of (render + features + match + "
         "MAGSAC), every candidate tried (worst case, no early exit).", "",
         "## Per candidate (ms)", "",
         "| variant | pairs | render | feat | match | MAGSAC | **total median** | total p90 | true tile median "
         "| distractor median | query prep + qfeat (median/frame) | LG layers (median) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for v in variants:
        d = df[df["variant"] == v]
        fixed = d.groupby("frame_id")[["query_prep_ms", "qfeat_ms"]].first().sum(axis=1).median()
        hit = d.loc[d["hit"] == 1, "pair_ms"].median()
        miss = d.loc[d["hit"] == 0, "pair_ms"].median()
        lgl = d["lg_layers"].median() if d["lg_layers"].notna().any() else float("nan")
        L.append(f"| `{v}` | {len(d)} | " + " | ".join(f"{d[c].median():.1f}" for c in PER_PAIR) +
                 f" | **{d['pair_ms'].median():.1f}** | {d['pair_ms'].quantile(0.9):.1f} | "
                 f"{'–' if np.isnan(hit) else f'{hit:.1f}'} | {miss:.1f} | {fixed:.1f} | "
                 f"{'–' if np.isnan(lgl) else f'{lgl:.0f}'} |")

    base = curves[a.baseline]
    bk = a.budget_k
    budget = {s: float(np.percentile(base[:, bk - 1], q)) for s, q in STATS.items()}
    ext_base = bk > kmax_of[a.baseline]
    L += ["", f"## How many candidates fit", "",
          f"Budget = `{a.baseline}` at K = {bk}: T median {budget['median'] / 1e3:.2f} s, p90 "
          f"{budget['p90'] / 1e3:.2f} s, max {budget['max'] / 1e3:.2f} s"
          + (" (extrapolated: K above the measured K_max)" if ext_base else "") +
          f". Deadline = {a.deadline_s:.0f} s minus coarse {a.coarse_ms} ms.", "",
          "| variant | K_equal median | K_equal p90 | K_equal max | K_deadline p90 | K_deadline max | measured K_max | frames that ran out of candidates |",
          "|---|---|---|---|---|---|---|---|"]
    lim_dead = a.deadline_s * 1e3 - a.coarse_ms
    summary = {}
    for v in variants:
        c = curves[v]
        kmeas = kmax_of[v]
        cells, summary[v] = [], {}
        for s, q in STATS.items():
            stat_curve = np.percentile(c, q, axis=0)
            summary[v][f"k_equal_{s}"] = largest_k(stat_curve, budget[s])
            summary[v][f"k_deadline_{s}"] = largest_k(stat_curve, lim_dead)

        def fmt(k):
            if k >= a.k_cap:
                return f"≥{a.k_cap}*"
            return f"{k}*" if k > kmeas else str(k)
        L.append(f"| `{v}` | " + " | ".join(fmt(summary[v][k]) for k in
                 ("k_equal_median", "k_equal_p90", "k_equal_max", "k_deadline_p90", "k_deadline_max")) +
                 f" | {kmeas} | {int((measured[v] < kmeas).sum())}/{len(measured[v])} |")
    L += ["", "\\* above the measured K_max: extrapolated at the frame's mean per-candidate cost. A frame that ran out "
          "of candidates (fewer than K_max exist in its search disc) stays flat, as the serve has nothing more to try.", ""]

    # by altitude band: median per-candidate total
    bands = sorted(df["band"].unique(), key=lambda b: df.loc[df["band"] == b, "alt"].median())
    L += ["## Per candidate by altitude band (median ms, crop size median)", "",
          "| variant | " + " | ".join(bands) + " |", "|---|" + "---|" * len(bands)]
    for v in variants:
        d = df[df["variant"] == v]
        L.append(f"| `{v}` | " + " | ".join(f"{d.loc[d['band'] == b, 'pair_ms'].median():.0f}" for b in bands) + " |")
    crop = df.groupby("band")[["crop_w", "crop_h"]].median()
    L.append("| crop (px) | " + " | ".join(f"{int(crop.loc[b, 'crop_w'])}×{int(crop.loc[b, 'crop_h'])}" for b in bands) + " |")

    with open(os.path.join(a.run_dir, "report.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    with open(os.path.join(a.run_dir, "k_summary.json"), "w") as f:
        json.dump({"n_frames": n_frames, "budget_ms": budget, "budget_k": bk, "deadline_ms": lim_dead,
                   "variants": summary}, f, indent=1)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    kk = np.arange(1, a.k_cap + 1)
    x_hi = min(a.k_cap, 96)
    plot_v = [v for v in PLOT_VARIANTS if v in curves]
    for ax, s in zip(axes, ("median", "p90")):
        for i, v in enumerate(plot_v):
            c = np.percentile(curves[v], STATS[s], axis=0) / 1e3
            km = kmax_of[v]
            ax.plot(kk[:km], c[:km], color=PALETTE[i], lw=2, label=v)
            ax.plot(kk[km - 1:], c[km - 1:], color=PALETTE[i], lw=1.2, ls=":")
        ax.axhline(budget[s] / 1e3, color="#666666", lw=1, ls="--")
        ax.text(x_hi, budget[s] / 1e3, f" XoFTR K={bk}", va="bottom", ha="right", color="#666666", fontsize=8)
        ax.axhline(lim_dead / 1e3, color="#191919", lw=1, ls="--")
        ax.text(x_hi, lim_dead / 1e3, " deadline", va="bottom", ha="right", color="#191919", fontsize=8)
        ax.set_xlim(1, x_hi)
        ax.set_ylim(0, lim_dead / 1e3 * 1.15)
        ax.set_title(f"{s} frame", color="#191919", fontsize=10)
        ax.set_xlabel("candidates tried (K)", color="#666666")
        ax.grid(color="#e6e6e6", lw=0.6)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("fine stage per frame (s)", color="#666666")
    axes[1].legend(fontsize=8, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    fig.suptitle(f"Fine-stage latency vs K (timing only, {n_frames} frames; dotted = extrapolated)",
                 fontsize=11, color="#191919")
    fig.tight_layout()
    fig.savefig(os.path.join(a.run_dir, "latency_vs_k.png"), dpi=130)
    print("\n".join(L))
    print(f"\nwrote {a.run_dir}/report.md, k_summary.json, latency_vs_k.png")


if __name__ == "__main__":
    main()
