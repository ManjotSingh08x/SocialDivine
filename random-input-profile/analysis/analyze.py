"""Merge benchmark CSVs and produce a summary table, checks and plots (run on the laptop).

Usage: python analyze.py [data_dir] [out_dir]
  data_dir  folder searched recursively for results.csv (default: analysis/data, filled by pull_results.sh)
  out_dir   default: analysis/out
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
# Categorical slots in fixed order (dataviz reference palette, light mode); colour follows the
# precision, never its rank, so a run without bf16 does not repaint fp16.
PRECISION_COLOR = {"fp32": "#2a78d6", "fp16": "#eb6834", "bf16": "#1baf7a", "amp_fp16": "#6250d6"}
SURFACE, TEXT, TEXT_2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
THROTTLE_DROP = 0.9  # flag runs whose min GPU clock fell below 90% of their mean

SUMMARY_COLS = [
    "model", "input_hw", "precision", "params_M", "mean_ms", "std_ms", "median_ms", "p99_ms",
    "iters_run", "num_images", "weights_MB", "peak_alloc_MB", "activation_MB", "peak_reserved_MB",
    "sys_ram_used_max_MB", "gpu_util_mean", "gpu_util_max", "cpu_util_mean", "power_in_mean_mW",
    "energy_per_inf_mJ", "gpu_temp_max_C", "gpu_freq_mean_mhz", "run",
]


def load(data_dir):
    frames = []
    for path in sorted(Path(data_dir).rglob("results.csv")):
        df = pd.read_csv(path)
        df["run"] = path.parent.name
        frames.append(df)
    if not frames:
        sys.exit(f"no results.csv under {data_dir}; run pull_results.sh first")
    return pd.concat(frames, ignore_index=True)


def checks(df):
    """Rows that should not be trusted: wrong power mode or a GPU clock drop (throttling)."""
    issues = []
    for _, r in df.iterrows():
        if r.get("power_mode") != "15W":
            issues.append((r["run"], r["model"], r["precision"], r["input_hw"], f"power_mode={r.get('power_mode')}"))
        mean, low = r.get("gpu_freq_mean_mhz"), r.get("gpu_freq_min_mhz")
        if pd.notna(mean) and pd.notna(low) and low < THROTTLE_DROP * mean:
            issues.append((r["run"], r["model"], r["precision"], r["input_hw"],
                           f"GPU clock dipped to {low:.0f} MHz (mean {mean:.0f})"))
    return pd.DataFrame(issues, columns=["run", "model", "precision", "input_hw", "issue"])


def style(ax, xlabel):
    ax.set_facecolor(SURFACE)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT_2, length=0)
    ax.set_xlabel(xlabel, color=TEXT_2)


def sizes_order(df):
    return sorted(df["input_hw"].unique(), key=lambda s: int(s.split("x")[0]) * int(s.split("x")[1]))


def bars(df, value, err, xlabel, title, path):
    """Small multiples by input size; grouped horizontal bars per model, one per precision."""
    sizes, precisions = sizes_order(df), [p for p in PRECISION_COLOR if p in set(df["precision"])]
    models = list(dict.fromkeys(df.sort_values("params_M")["model"]))
    fig, axes = plt.subplots(1, len(sizes), figsize=(4.5 * len(sizes) + 1, 0.45 * len(models) * len(precisions) + 1.5),
                             sharey=True, squeeze=False, facecolor=SURFACE)
    height = 0.8 / len(precisions)
    for ax, size in zip(axes[0], sizes):
        sub = df[df["input_hw"] == size].set_index(["model", "precision"])
        for j, prec in enumerate(precisions):
            ys, xs, es = [], [], []
            for i, m in enumerate(models):
                if (m, prec) in sub.index:
                    ys.append(i + (j - (len(precisions) - 1) / 2) * height)
                    xs.append(sub.loc[(m, prec), value])
                    es.append(sub.loc[(m, prec), err] if err else 0)
            ax.barh(ys, xs, height=height * 0.85, color=PRECISION_COLOR[prec], label=prec,
                    xerr=es if err else None, error_kw={"ecolor": TEXT_2, "elinewidth": 1, "capsize": 2})
        ax.set_yticks(range(len(models)), models, color=TEXT)
        ax.invert_yaxis()
        ax.set_title(size, color=TEXT, loc="left", fontsize=11)
        style(ax, xlabel)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", frameon=False, ncol=len(precisions), labelcolor=TEXT)
    fig.suptitle(title, color=TEXT, x=0.01, ha="left", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def pareto(pts):
    """Rows not beaten on both peak memory and median latency by another row."""
    best, keep = float("inf"), []
    for idx, r in pts.sort_values(["peak_alloc_MB", "median_ms"]).iterrows():
        if r["median_ms"] < best:
            best = r["median_ms"]
            keep.append(idx)
    return pts.loc[keep]


def scatter(df, path):
    """Latency vs peak memory per input size (log-log); one colour per precision.

    Only the Pareto-optimal models are labelled, to keep labels readable; summary.csv has all.
    """
    sizes = sizes_order(df)
    fig, axes = plt.subplots(1, len(sizes), figsize=(5.5 * len(sizes), 5), squeeze=False, facecolor=SURFACE)
    for ax, size in zip(axes[0], sizes):
        sub = df[df["input_hw"] == size].dropna(subset=["peak_alloc_MB", "median_ms"])
        for prec, color in PRECISION_COLOR.items():
            pts = sub[sub["precision"] == prec]
            if pts.empty:
                continue
            ax.scatter(pts["peak_alloc_MB"], pts["median_ms"], s=64, color=color, label=prec,
                       edgecolors=SURFACE, linewidths=2, zorder=3)
            front = pareto(pts)
            ax.plot(front["peak_alloc_MB"], front["median_ms"], color=color, linewidth=1, alpha=0.5, zorder=2)
            for _, r in front.iterrows():
                ax.annotate(r["model"], (r["peak_alloc_MB"], r["median_ms"]), xytext=(5, 4),
                            textcoords="offset points", fontsize=7, color=TEXT_2)
        ax.set_xscale("log")
        ax.set_yscale("log")
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(LogLocator(subs=(1, 2, 5)))
            axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            axis.set_minor_formatter(NullFormatter())
        ax.set_title(size, color=TEXT, loc="left", fontsize=11)
        style(ax, "peak GPU memory allocated (MB, log)")
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_ylabel("median latency (ms, log)", color=TEXT_2)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.005, 0.95), frameon=False,
               ncol=len(labels), labelcolor=TEXT)
    fig.suptitle("Latency vs memory, batch 1, Orin NX 15 W (lower-left is better; Pareto front labelled)",
                 color=TEXT, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    data_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "data"
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "out"
    out.mkdir(parents=True, exist_ok=True)

    df = load(data_dir)
    failed = df[df["status"] != "ok"]
    ok = df[df["status"] == "ok"].copy()
    if not failed.empty:
        failed[["run", "model", "precision", "input_hw", "error"]].to_csv(out / "failed.csv", index=False)
        print(f"{len(failed)} failed runs -> {out / 'failed.csv'}")
        print(failed[["model", "precision", "input_hw", "error"]].to_string(index=False))
    if ok.empty:
        sys.exit("no successful runs to analyse")

    issues = checks(ok)
    if not issues.empty:
        issues.to_csv(out / "issues.csv", index=False)
        print(f"\n{len(issues)} rows flagged -> {out / 'issues.csv'}")
        print(issues.to_string(index=False))

    # Latest run wins when the same configuration was benchmarked more than once.
    ok = ok.sort_values("timestamp").drop_duplicates(["model", "precision", "input_hw"], keep="last")
    summary = ok[[c for c in SUMMARY_COLS if c in ok]].sort_values(["input_hw", "precision", "median_ms"])
    summary.to_csv(out / "summary.csv", index=False)
    print(f"\nsummary -> {out / 'summary.csv'}")
    print(summary[["model", "input_hw", "precision", "mean_ms", "std_ms", "p99_ms", "peak_alloc_MB",
                   "gpu_util_mean", "energy_per_inf_mJ"]].to_string(index=False))

    bars(ok, "mean_ms", "std_ms", "latency per image (ms), mean ± std",
         "Encoder latency, batch 1, Orin NX 15 W", out / "latency.png")
    bars(ok, "peak_alloc_MB", None, "peak GPU memory allocated (MB)",
         "Encoder peak memory, batch 1", out / "memory.png")
    if ok["gpu_util_mean"].notna().any():
        bars(ok, "gpu_util_mean", None, "mean GPU utilisation during timing (%)",
             "GPU utilisation", out / "gpu_util.png")
    if ok["energy_per_inf_mJ"].notna().any():
        bars(ok, "energy_per_inf_mJ", None, "energy per image (mJ, VDD_IN)",
             "Energy per inference", out / "energy.png")
    scatter(ok, out / "latency_vs_memory.png")
    print(f"plots -> {out}")


if __name__ == "__main__":
    main()
