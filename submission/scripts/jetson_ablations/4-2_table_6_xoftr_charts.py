#!/usr/bin/env python3
"""Charts for the XoFTR optimisation experiments (Jetson Orin NX, 15 W), from the pulled outputs.

    python3 4-2_table_6_xoftr_charts.py PROFILING_DIR OUT_DIR
PROFILING_DIR holds jetson_queue/ (breakdown_all_modes.txt, batch_check.csv), trt/ (bench_compare.txt,
compile/bench_compile.txt) and jetson_compile/report/summary.csv (see jetson_sync.sh pull).
"""
import csv
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]  # validated categorical order
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True})


def breakdown(path):
    modes, cur = {}, None
    for line in open(path):
        m = re.match(r"== (\S+): median total (\d+) ms/pair", line)
        if m:
            cur = m.group(1); modes[cur] = {}
            continue
        m = re.match(r"\s+(\w+)\s+([\d.]+) ms", line)
        if m and cur:
            modes[cur][m.group(1)] = float(m.group(2))
    return modes


def bench(path):
    out = {}
    for line in open(path):
        m = re.match(r"(torch_\w+|trt_\w+|compile_\w+)\s+(\d+)\s+([\d.]+)x", line)
        if m:
            out[m.group(1)] = int(m.group(2))
    return out


def save(fig, out, name):
    fig.tight_layout()
    fig.savefig(os.path.join(out, name), dpi=150)
    plt.close(fig)
    print("->", os.path.join(out, name))


def main():
    src, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)

    # 1. per-module breakdown, stacked horizontal bars per precision
    bd = breakdown(os.path.join(src, "jetson_queue", "breakdown_all_modes.txt"))
    parts = ["backbone", "coarse_transformer", "coarse_matching", "fine_process", "fine_matching"]
    names = {"fp32": "fp32", "autocast_fp16": "fp16 autocast", "autocast_bf16": "bf16 autocast"}
    order = [m for m in ["fp32", "autocast_bf16", "autocast_fp16"] if m in bd]
    fig, ax = plt.subplots(figsize=(9, 3.4))
    for i, mode in enumerate(order):
        left = 0
        for j, p in enumerate(parts):
            v = bd[mode][p]
            ax.barh(i, v, left=left, color=(C + [INK2])[j], height=0.6, edgecolor=SURF, linewidth=2,
                    label=p.replace("_", " ") if i == 0 else None)
            if v > 90:
                ax.text(left + v / 2, i, f"{v:.0f}", ha="center", va="center", fontsize=8, color=INK)
            left += v
        ax.text(left + 15, i, f"{left:.0f} ms/pair (sum of module medians)", va="center", fontsize=9, color=INK)
    ax.set_yticks(range(len(order)), [names[m] for m in order])
    ax.invert_yaxis(); ax.set_xlabel("ms per (query, crop) pair"); ax.grid(axis="y", visible=False)
    ax.set_xlim(0, max(sum(bd[m].values()) for m in order) * 1.45)
    ax.set_title("XoFTR time per module (6 real pairs, median, Orin 15 W)", loc="left", fontsize=11)
    ax.legend(ncol=5, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.25), frameon=False)
    save(fig, out, "xoftr_breakdown.png")

    # 2. backends per pair
    b = {**bench(os.path.join(src, "trt", "bench_compare.txt")),
         **bench(os.path.join(src, "trt", "compile", "bench_compile.txt"))}
    lab = {"torch_fp32": "PyTorch fp32 (submitted)", "torch_autocast_bf16": "PyTorch bf16 autocast",
           "trt_fp32": "TensorRT fp32", "trt_bf16": "TensorRT bf16", "compile_inductor": "torch.compile fp32",
           "compile_inductor_bf16": "torch.compile + bf16"}
    keys = [k for k in ["torch_fp32", "torch_autocast_bf16", "compile_inductor_bf16", "compile_inductor",
                        "trt_fp32", "trt_bf16"] if k in b]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    ref = b["torch_fp32"]
    for i, k in enumerate(keys):
        ax.barh(i, b[k], color=C[0] if k == "torch_autocast_bf16" else INK2, height=0.6)
        ax.text(b[k] + 25, i, f"{b[k]} ms  ({ref / b[k]:.2f}x)", va="center", fontsize=9)
    ax.set_yticks(range(len(keys)), [lab[k] for k in keys]); ax.invert_yaxis()
    ax.set_xlim(0, max(b.values()) * 1.3); ax.grid(axis="y", visible=False)
    ax.set_xlabel("ms per pair (24 pairs: 12 frames x true place / top-1)")
    ax.set_title("XoFTR backends, ms per pair (lower is better)", loc="left", fontsize=11)
    save(fig, out, "xoftr_backends.png")

    # 3. batching: ms/pair and peak memory, two panels (one axis each)
    rows = [r for r in csv.DictReader(open(os.path.join(src, "jetson_queue", "batch_check.csv")))
            if r["oom"] == "False"]
    B = [int(r["B"]) for r in rows]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9, 3.2))
    ms = [float(r["ms_per_pair"]) for r in rows]
    a1.plot(B, ms, color=C[0], lw=2, marker="o", ms=8, mec=SURF, mew=2)
    for x, y in zip(B, ms):
        a1.text(x, y + 12, f"{y:.0f}", ha="center", fontsize=9)
    a1.set_ylim(0, max(ms) * 1.2); a1.set_xticks(B); a1.set_xlabel("batch size B (candidates per XoFTR call)")
    a1.set_title("ms per pair (bf16)", loc="left", fontsize=11)
    pk = [float(r["peak_mb"]) / 1024 for r in rows]
    a2.plot(B, pk, color=C[1], lw=2, marker="o", ms=8, mec=SURF, mew=2)
    for x, y in zip(B, pk):
        a2.text(x, y + 0.2, f"{y:.1f}", ha="center", fontsize=9)
    a2.set_ylim(0, max(pk) * 1.3); a2.set_xticks(B); a2.set_xlabel("batch size B")
    a2.set_title("peak GPU memory, GB", loc="left", fontsize=11)
    fig.suptitle("Batching candidates: no speed-up, ~1 GB per extra candidate (8 frames x 8 candidates)",
                 x=0.01, ha="left", fontsize=11)
    save(fig, out, "batching.png")

    # 4. image time vs candidates per image, with the deadline and the SPEC limit
    s = {r["variant"]: r for r in csv.DictReader(open(os.path.join(src, "jetson_compile", "report", "summary.csv")))}
    fig, ax = plt.subplots(figsize=(8, 4.6))
    series = [("PyTorch fp32 (submitted)", ["torch_k8"], INK2, -0.18), ("bf16 autocast", ["bf16_k8"], C[0], 0.18),
              ("torch.compile + bf16", ["cbf16_k4", "cbf16_k8", "cbf16_k12"], C[1], 0)]
    for name, vs, col, dx in series:
        vs = [v for v in vs if v in s]
        k = [int(v.split("_k")[1]) + dx for v in vs]
        mean = [float(s[v]["mean_s"]) for v in vs]; mx = [float(s[v]["max_s"]) for v in vs]
        ax.plot(k, mean, color=col, lw=2, marker="o", ms=8, mec=SURF, mew=2, label=f"{name}: mean")
        ax.plot(k, mx, color=col, lw=1.2, ls="--", marker="^", ms=6, label=f"{name}: max")
    ax.axhline(24, color=INK2, lw=1, ls=":"); ax.text(12.75, 24.4, "DEADLINE_S 24 s", fontsize=8, color=INK2, ha="right")
    ax.axhline(30, color=INK, lw=1, ls=":"); ax.text(12.75, 30.4, "SPEC limit 30 s", fontsize=8, color=INK, ha="right")
    ax.set_xticks([4, 8, 12]); ax.set_xlim(3.5, 12.8); ax.set_ylim(0, 33)
    ax.set_xlabel("candidates per image (TOP_K)"); ax.set_ylabel("s per image")
    ax.set_title("Full pipeline time per image (20 frames, timing only)", loc="left", fontsize=11)
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False, ncol=3)
    save(fig, out, "pipeline_time_vs_k.png")


if __name__ == "__main__":
    main()
