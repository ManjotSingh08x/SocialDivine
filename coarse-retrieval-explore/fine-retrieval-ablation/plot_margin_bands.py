#!/usr/bin/env python3
"""Mean points vs crop margin, one curve per altitude band (+ all frames).

Two sources of per-frame scores:
  python plot_margin_bands.py --csv ../fine_sweep/results/margin/tune_minimalg2048_frames.csv --out results/x.png
      a margin_sweep frames CSV (columns config, group, points, rule, k), scored at the production threshold
  python plot_margin_bands.py --arm T10_disk_up1 --split tune [--setting 0] [--thr 30] --out results/x.png
      the ablation caches results/<split>/<arm>/<margin>/s<setting>/, scored here with ablate.score at --thr

Margin configs: plain `mX` (resolution follows the margin) is drawn solid; `mX_g0.50` (resolution held at margin
0.5's) dashed in the same colour; any other suffix is skipped. Shading is +-1 standard error of the band mean.
Objective as everywhere: first_accepted, k = 32, mean over H_heldout and I_heldout.
"""
from __future__ import annotations

import argparse
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
BANDS = ["<300", "300-800", "800-1200", ">=1200"]
BAND_LABEL = {"<300": "< 300 m", "300-800": "300–800 m", "800-1200": "800–1,200 m", ">=1200": "≥ 1,200 m"}
# ordinal one-hue ramp (light -> dark = low -> high altitude), steps 250/400/550/700 of the reference blue
BAND_COLOR = {"<300": "#84b9f3", "300-800": "#338ced", "800-1200": "#1b64be", ">=1200": "#0e3d7e"}
BAND_MARKER = {"<300": "o", "300-800": "s", "800-1200": "^", ">=1200": "D"}
ALL_COLOR = "#8a8a8a"
INK, GRID = "#1f1f1f", "#e6e6e6"
RULE, K = "first_accepted", 32


def parse_config(c):
    m = re.fullmatch(r"m(\d+\.\d+)(?:_g(\d+\.\d+))?", str(c))
    if not m:
        return None, None
    return float(m.group(1)), m.group(2)


def from_csv(path):
    d = pd.read_csv(path)
    return d[(d.rule == RULE) & (d.k == K)][["config", "frame_id", "group", "points"]]


def from_ablation(split, arm, setting, thr):
    sys.path.insert(0, HERE)
    import ablate  # noqa: E402  (heavy: pulls the matching stack)
    base = os.path.join(ablate.OUT, split, arm)
    if not os.path.isdir(base):
        raise SystemExit(f"no caches at {base}")
    fr = ablate.MS.frames(split)
    parts = []
    for margin in sorted(os.listdir(base)):
        d = ablate.score(split, arm, margin, settings=[setting], thresholds=[thr], frames=fr)
        if d.empty:
            continue
        d = d[(d.rule == RULE) & (d.k == K)]
        n = d.frame_id.nunique()
        if n < len(fr):
            print(f"warning: {arm} {margin} covers {n} of {len(fr)} {split} frames")
        parts.append(d.assign(config=margin)[["config", "frame_id", "group", "points"]])
    if not parts:
        raise SystemExit(f"nothing scored under {base}")
    return pd.concat(parts, ignore_index=True)


def summarise(d):
    """-> rows (margin, g, band, mean, se, n_frames); points averaged over the two coarse lists per frame first."""
    pf = d.groupby(["config", "group", "frame_id"]).points.mean().reset_index()
    rows = []
    for cfg, g in pf.groupby("config"):
        m, gtag = parse_config(cfg)
        if m is None or gtag not in (None, "0.50"):
            print(f"skipped config {cfg}")
            continue
        for band, b in list(g.groupby("group")) + [("all", g)]:
            x = b.points.to_numpy(float)
            rows.append({"config": cfg, "margin": m, "g": gtag or "native", "band": band, "mean": x.mean(),
                         "se": x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else 0.0, "n": len(x)})
    return pd.DataFrame(rows).sort_values(["band", "g", "margin"])


def plot(S, title, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK, "xtick.color": INK,
                         "ytick.color": INK, "text.color": INK})
    fig, ax = plt.subplots(figsize=(8.6, 5.2), dpi=150)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    series = [(b, BAND_COLOR[b], BAND_MARKER[b], BAND_LABEL[b]) for b in BANDS if b in set(S.band)]
    series.append(("all", ALL_COLOR, "o", "all frames"))
    xmax = S.margin.max()
    for band, col, mk, lab in series:
        n = int(S[(S.band == band)].n.max())
        for gtag, ls in (("native", "-"), ("0.50", "--")):
            t = S[(S.band == band) & (S.g == gtag)].sort_values("margin")
            if t.empty:
                continue
            lw = 1.4 if band == "all" else 2.0
            ax.plot(t.margin, t["mean"], ls=ls, color=col, lw=lw, marker=mk, ms=6 if gtag == "native" else 7,
                    mfc=col if gtag == "native" else "white", mec=col, mew=1.6, zorder=3,
                    label=f"{lab} (n={n})" if gtag == "native" else None)
            if gtag == "native" and band != "all":
                ax.fill_between(t.margin, t["mean"] - t.se, t["mean"] + t.se, color=col, alpha=0.12, lw=0, zorder=1)
        last = S[(S.band == band) & (S.g == "native")].sort_values("margin").iloc[-1]
        ax.annotate(lab, (last.margin, last["mean"]), xytext=(8, 0), textcoords="offset points", va="center",
                    fontsize=9, color=INK)
    ax.set_xlim(-0.02, xmax + 0.12)
    ax.set_xlabel("crop margin (tiles per side)")
    ax.set_ylabel("mean points per frame (first_accepted, k = 32)")
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
    h, l = ax.get_legend_handles_labels()
    if (S.g == "0.50").any():
        from matplotlib.lines import Line2D
        h += [Line2D([], [], color=INK, ls="-", marker="o", lw=1.4), Line2D([], [], color=INK, ls="--", marker="o",
                                                                             mfc="white", lw=1.4)]
        l += ["resolution follows margin (mX)", "resolution held at margin 0.5 (mX_g0.50)"]
    ax.legend(h, l, frameon=False, fontsize=8.5, loc="upper right", ncol=1)
    fig.text(0.01, 0.005, "shading: ±1 standard error of the band mean", fontsize=7.5, color="#6b6b6b")
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    fig.savefig(out)
    print(f"wrote {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--csv")
    src.add_argument("--arm")
    ap.add_argument("--split", default="tune")
    ap.add_argument("--setting", type=int, default=0)
    ap.add_argument("--thr", type=int, default=30)
    ap.add_argument("--title", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = from_csv(a.csv) if a.csv else from_ablation(a.split, a.arm, a.setting, a.thr)
    S = summarise(d)
    csv_out = os.path.splitext(a.out)[0] + ".csv"
    S.round(4).to_csv(csv_out, index=False)
    print(f"wrote {csv_out}")
    print(S.pivot_table(index=["g", "margin"], columns="band", values="mean").round(2).to_string())
    title = a.title or (f"{a.arm} ({a.split}, s{a.setting}, thr {a.thr})" if a.arm else os.path.basename(a.csv))
    plot(S, title, a.out)


if __name__ == "__main__":
    main()
