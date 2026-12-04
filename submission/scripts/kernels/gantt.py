#!/usr/bin/env python3
"""Per-frame Gantt chart of the pipeline's stages from harness runs (serve.stderr.log), one panel per run.

Each served frame logs `<name>.png: <status> <secs>s {info}` with info["tl"] = [(stage, start_s, end_s), ...]
(Localiser._mark, seconds since the frame arrived). Stages are grouped into the pipeline's five steps:

    prepare    sd.query.prepare
    retrieval  CAEVL encode + search (sd/kernels retrieval)
    dsmac      DSMAC correlation + peaks (sd/kernels dsmac_peaks)
    rerank     CFOG / RIFT rerank of the pool
    fine       everything after (T-tier stages t_*, renders, matching, PnP)

    python3 gantt.py --run "kernels ON=RUN_DIR" --run "kernels OFF=RUN_DIR" --metadata DATASET/metadata.csv \
        --out OUT_PREFIX [--n 40]

Writes OUT_PREFIX.png (Gantt panels for --n frames spread over altitude + mean stage time per run over every frame
the runs share) and OUT_PREFIX.md (the same numbers as a table, plus per-run latency and answers).
"""
import argparse
import ast
import csv
import json
import os
import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

STAGES = ["prepare", "retrieval", "dsmac", "rerank", "fine"]
LABEL = {"prepare": "prepare", "retrieval": "CAEVL retrieval", "dsmac": "DSMAC", "rerank": "rerank",
         "fine": "fine matching"}
# categorical slots 1-5 of the validated reference palette, fixed order (follows the stage, never its rank)
COLOR = {"prepare": "#257de0", "retrieval": "#f47230", "dsmac": "#00b894", "rerank": "#f2a600", "fine": "#ee7fac"}
SURFACE, TEXT, TEXT_2, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
LINE = re.compile(r"^(\S+\.png): (\w+) ([\d.]+)s (\{.*\})\s*$")
TL = re.compile(r"'tl': (\[.*?\)\])")


def group(stage):
    if stage == "start":
        return None
    if stage == "prepare":
        return "prepare"
    if stage in ("encode", "search"):
        return "retrieval"
    if stage in ("dsmac", "rerank"):
        return stage
    return "fine"


def parse(run_dir):
    """{frame: (status, secs, [(group, start, end), ...])} from serve.stderr.log (or stderr.log)."""
    path = next(p for p in (os.path.join(run_dir, "serve.stderr.log"), os.path.join(run_dir, "stderr.log"))
                if os.path.isfile(p))
    out = {}
    for line in open(path, errors="replace"):
        m = LINE.match(line)
        if not m:
            continue
        t = TL.search(m.group(4))
        tl = ast.literal_eval(t.group(1)) if t else []
        segs = []
        for s, a_, b in tl:
            g = group(s)
            if g is None or b <= a_:
                continue
            if segs and segs[-1][0] == g and a_ - segs[-1][2] < 0.01:   # touching parts of one stage: one block
                segs[-1] = (g, segs[-1][1], float(b))
            else:
                segs.append((g, float(a_), float(b)))
        out[m.group(1)] = (m.group(2), float(m.group(3)), segs)
    return out


def stage_seconds(segs):
    d = dict.fromkeys(STAGES, 0.0)
    for g, a, b in segs:
        d[g] += b - a
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, help="LABEL=RUN_DIR (repeat; panels in this order)")
    ap.add_argument("--metadata", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=40)
    a = ap.parse_args()
    runs = [(s.split("=", 1)[0], parse(s.split("=", 1)[1]), s.split("=", 1)[1]) for s in a.run]
    alt = {r["filename"]: float(r["alt"]) for r in csv.DictReader(open(a.metadata))}
    common = sorted(set.intersection(*[set(r[1]) for r in runs]) & set(alt), key=lambda f: (alt[f], f))
    if not common:
        raise SystemExit("no frame common to every run")
    pick = [common[i] for i in np.unique(np.linspace(0, len(common) - 1, min(a.n, len(common))).round().astype(int))]

    xmax = max(r[1][f][1] for r in runs for f in pick) * 1.04
    nr = len(runs)
    fig = plt.figure(figsize=(6.2 * nr + 1.2, 0.2 * len(pick) + 4.6), facecolor=SURFACE)
    gs = fig.add_gridspec(2, nr, height_ratios=[0.2 * len(pick) + 0.6, 1.6], hspace=0.32, wspace=0.06)
    ylab = [f"{alt[f]:.0f} m" for f in pick]
    for k, (label, data, _) in enumerate(runs):
        ax = fig.add_subplot(gs[0, k])
        for y, f in enumerate(pick):
            status, secs, segs = data[f]
            for g, s0, s1 in segs:
                ax.barh(y, s1 - s0, left=s0, height=0.72, color=COLOR[g], edgecolor=SURFACE, linewidth=1.0)
            ax.plot([secs, secs], [y - 0.42, y + 0.42], color=TEXT, linewidth=1.2)      # answer sent
            if status != "match":
                ax.text(secs + xmax * 0.008, y, "no match", va="center", fontsize=6.5, color=TEXT_2)
        ax.set_ylim(len(pick) - 0.5, -0.5)
        ax.set_xlim(0, xmax)
        ax.set_yticks(range(len(pick)))
        ax.set_yticklabels(ylab if k == 0 else [], fontsize=7, color=TEXT_2)
        ax.tick_params(axis="x", labelsize=8, colors=TEXT_2, length=0)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_xlabel("seconds since the frame arrived", fontsize=8, color=TEXT_2)
        ax.set_title(label, fontsize=10, color=TEXT, loc="left", fontweight="bold")
        if k == 0:
            ax.set_ylabel(f"{len(pick)} of {len(common)} frames, by flight altitude", fontsize=8, color=TEXT_2)

    # mean seconds per stage over every common frame: one stacked bar per run, shared axis
    means = {label: {g: float(np.mean([stage_seconds(data[f][2])[g] for f in common])) for g in STAGES}
             for label, data, _ in runs}
    ax = fig.add_subplot(gs[1, :])
    for y, (label, _, _) in enumerate(runs):
        left = 0.0
        for g in STAGES:
            v = means[label][g]
            ax.barh(y, v, left=left, height=0.6, color=COLOR[g], edgecolor=SURFACE, linewidth=2)
            if v >= 0.45:
                ax.text(left + v / 2, y, f"{v:.2f}", ha="center", va="center", fontsize=7.5, color=TEXT)
            left += v
        ax.text(left + 0.08, y, f"{left:.2f} s", va="center", fontsize=8, color=TEXT)
    ax.set_yticks(range(nr))
    ax.set_yticklabels([r[0] for r in runs], fontsize=8.5, color=TEXT)
    ax.set_ylim(nr - 0.5, -0.5)
    ax.tick_params(axis="x", labelsize=8, colors=TEXT_2, length=0)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.set_xlabel(f"mean seconds per frame, by stage (all {len(common)} frames)", fontsize=8, color=TEXT_2)
    handles = [plt.Rectangle((0, 0), 1, 1, color=COLOR[g]) for g in STAGES]
    handles.append(plt.Line2D([0], [0], color=TEXT, linewidth=1.2))
    fig.legend(handles, [LABEL[g] for g in STAGES] + ["answer sent"], loc="upper center", ncol=6, frameon=False,
               fontsize=8.5, bbox_to_anchor=(0.5, 1.0))
    fig.savefig(a.out + ".png", dpi=150, bbox_inches="tight", facecolor=SURFACE)

    # table
    lines = [f"# Stage timing: {', '.join(r[0] for r in runs)}", "",
             f"{len(common)} frames common to every run; Gantt panels show {len(pick)} of them spread over altitude.",
             "", "| stage | " + " | ".join(f"{r[0]} mean s" for r in runs) + " |",
             "|---|" + "---:|" * nr]
    for g in STAGES:
        lines.append(f"| {LABEL[g]} | " + " | ".join(f"{means[r[0]][g]:.3f}" for r in runs) + " |")
    lines.append("| **sum of stages** | " + " | ".join(f"**{sum(means[r[0]].values()):.3f}**" for r in runs) + " |")
    lines += ["", "| run | frames | answered match | latency mean s | p50 | p90 | max | score.json |",
              "|---|---:|---:|---:|---:|---:|---:|---|"]
    for label, data, d in runs:
        secs = np.array([data[f][1] for f in common])
        n_match = sum(data[f][0] == "match" for f in common)
        sj = os.path.join(d, "score.json")
        score = json.dumps(json.load(open(sj)))[:200] if os.path.isfile(sj) else "-"
        lines.append(f"| {label} | {len(common)} | {n_match} | {secs.mean():.2f} | {np.median(secs):.2f} | "
                     f"{np.percentile(secs, 90):.2f} | {secs.max():.2f} | `{score}` |")
    open(a.out + ".md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
