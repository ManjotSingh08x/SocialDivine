"""Charts for analyze.py (laptop). Static PNGs via matplotlib.

Generic charts work for any pipeline. Encoder charts are drawn when component names follow
<model>.<precision>.<hw> (as written by examples/encoder_pipeline.py / encoder_sweep.sh).

Colours: categorical slots in fixed order from the dataviz reference palette (light mode); a
colour follows its entity (a precision, or RAM vs GPU), never its rank. One measure per chart.
"""
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter  # noqa: E402

SLOT = ["#2a78d6", "#eb6834", "#1baf7a", "#6250d6"]  # blue, orange, aqua, violet
PRECISION_COLOR = {"fp32": SLOT[0], "fp16": SLOT[1], "bf16": SLOT[2], "amp_fp16": SLOT[3]}
RAM, GPU = SLOT[0], SLOT[1]
SURFACE, TEXT, TEXT_2, GRID, SPAN = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#ecebe7"
ENCODER_RE = re.compile(r"^(?P<model>.+)\.(?P<precision>fp32|fp16|bf16|amp_fp16)\.(?P<hw>\d+)$")


def style(ax, xlabel=None, ylabel=None, grid_axis="x"):
    ax.set_facecolor(SURFACE)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT_2, length=0)
    if xlabel:
        ax.set_xlabel(xlabel, color=TEXT_2)
    if ylabel:
        ax.set_ylabel(ylabel, color=TEXT_2)


def figure(ncols, height, width_per=5.0):
    fig, axes = plt.subplots(1, ncols, figsize=(width_per * ncols + 1.5, height), squeeze=False, facecolor=SURFACE)
    return fig, axes[0]


def finish(fig, title, path, legend_handles=None, note=None):
    fig.suptitle(title, color=TEXT, x=0.01, ha="left", fontsize=13)
    top = 0.93
    if legend_handles:
        fig.legend(*legend_handles, loc="upper left", bbox_to_anchor=(0.005, 0.955), frameon=False,
                   ncol=len(legend_handles[0]), labelcolor=TEXT)
        top = 0.89
    if note:
        fig.text(0.01, 0.005, note, color=TEXT_2, fontsize=8, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.02 if note else 0, 1, top))
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def hbar_with_p99(ax, labels, median, p99, color):
    """Horizontal bars of the median with a thin whisker out to p99."""
    y = np.arange(len(labels))
    ax.barh(y, median, height=0.6, color=color)
    ax.hlines(y, median, p99, color=TEXT_2, linewidth=1)
    ax.plot(p99, y, "|", color=TEXT_2, markersize=8)
    ax.set_yticks(y, labels, color=TEXT)
    ax.invert_yaxis()


# ----------------------------------------------------------------------------- generic charts

def components_latency(summary, out):
    if "latency_ms_median" not in summary:
        return
    s = summary.dropna(subset=["latency_ms_median"]).sort_values("latency_ms_median")
    if s.empty:
        return
    for label, grp in s.groupby("label"):
        fig, (ax,) = figure(1, 0.35 * len(grp) + 1.8, width_per=8)
        hbar_with_p99(ax, grp["component"], grp["latency_ms_median"], grp["latency_ms_p99"], SLOT[0])
        style(ax, "latency per item (ms): bar = median, whisker = p99")
        finish(fig, f"Latency per component: {label}", out / f"latency_{label}.png")


def components_memory(summary, out):
    if not {"load_rss_mb_median", "load_sum_mb_median"} <= set(summary):
        return
    s = summary.dropna(subset=["load_rss_mb_median"])
    if s.empty:
        return
    for label, grp in s.groupby("label"):
        grp = grp.sort_values("load_sum_mb_median")
        y = np.arange(len(grp))
        rss = grp["load_rss_mb_median"].clip(lower=0).to_numpy()
        gpu = (grp["load_gpu_mb_median"] if "load_gpu_mb_median" in grp else pd.Series(0.0, index=grp.index)) \
            .fillna(0).clip(lower=0).to_numpy()
        fig, (ax,) = figure(1, 0.35 * len(grp) + 1.8, width_per=8)
        h1 = ax.barh(y, rss, height=0.6, color=RAM, edgecolor=SURFACE, linewidth=2)
        h2 = ax.barh(y, gpu, left=rss, height=0.6, color=GPU, edgecolor=SURFACE, linewidth=2)
        ax.set_yticks(y, grp["component"], color=TEXT)
        ax.invert_yaxis()
        style(ax, "memory added while loading (MB, median over repeats)")
        legend = ([h1, h2], ["RAM (RSS)", "GPU (nvmap)"]) if gpu.any() else ([h1], ["RAM (RSS); no GPU data"])
        finish(fig, f"Load footprint per component: {label}", out / f"load_memory_{label}.png", legend,
               note="Single process: peaks are shared, so per-component memory is what each component adds while loading.")


def components_startup(summary, out):
    if not {"startup_s_median", "first_result_s_median"} <= set(summary):
        return
    s = summary.dropna(subset=["startup_s_median"])
    if s.empty:
        return
    for label, grp in s.groupby("label"):
        grp = grp.sort_values("startup_s_median")
        y = np.arange(len(grp))
        fig, (ax,) = figure(1, 0.45 * len(grp) + 1.8, width_per=8)
        h1 = ax.barh(y - 0.18, grp["startup_s_median"], height=0.34, color=SLOT[0])
        h2 = ax.barh(y + 0.18, grp["first_result_s_median"], height=0.34, color=SLOT[1])
        ax.set_yticks(y, grp["component"], color=TEXT)
        ax.invert_yaxis()
        style(ax, "seconds from process start (median over repeats)")
        finish(fig, f"Startup per component: {label}", out / f"startup_{label}.png",
               ([h1, h2], ["ready", "first result (time to first result)"]))


def timeline(run_dir, out, max_rows=24):
    """Last repeat of one run: a Gantt row per component (loading, then each item it processed),
    above memory, GPU load and module power on the same time axis."""
    ev = pd.read_csv(run_dir / "events.csv", dtype={"component": str, "item": str, "extra": str})
    sys_s = pd.read_csv(run_dir / "samples_sys.csv")
    proc = pd.read_csv(run_dir / "samples_proc.csv")
    if sys_s.empty:
        return
    marks = ev[ev["kind"] == "mark"]
    starts = marks[marks["component"] == "run_start"]
    t0, t1 = sys_s["t_ns"].min(), sys_s["t_ns"].max()
    if not starts.empty:
        t0 = starts["t_ns"].max()
        ends = marks[(marks["component"] == "run_end") & (marks["t_ns"] > t0)]
        t1 = ends["t_ns"].min() if not ends.empty else t1
    sys_w = sys_s[(sys_s["t_ns"] >= t0) & (sys_s["t_ns"] <= t1)]
    proc_w = proc[(proc["t_ns"] >= t0) & (proc["t_ns"] <= t1)]
    ev_w = ev[(ev["t_ns"] >= t0) & (ev["t_ns"] <= t1)]
    if sys_w.empty:
        return
    sec = lambda t: (np.asarray(t) - t0) / 1e9  # noqa: E731

    comps = list(ev_w[ev_w["kind"].isin(["load_start", "span_end"])].sort_values("t_ns")["component"].unique())
    gantt = 0 < len(comps) <= max_rows
    panels = ["gantt"] if gantt else []
    panels.append("memory")
    if sys_w["gpu_load_pct"].notna().any():
        panels.append("gpu_load_pct")
    if sys_w["power_in_mw"].notna().any():
        panels.append("power_in_mw")
    ratios = [max(1.2, 0.28 * len(comps)) if p == "gantt" else 1.6 for p in panels]
    fig, axes = plt.subplots(len(panels), 1, figsize=(12, sum(ratios) + 1.4), sharex=True, squeeze=False,
                             facecolor=SURFACE, gridspec_kw={"height_ratios": ratios})
    axes = dict(zip(panels, axes[:, 0]))
    handles, labels = [], []

    if gantt:
        ax = axes["gantt"]
        for row, comp in enumerate(comps):
            mine = ev_w[ev_w["component"] == comp]
            ls, rd = mine[mine["kind"] == "load_start"], mine[mine["kind"] == "ready"]
            if not ls.empty and not rd.empty:
                h = ax.broken_barh([(sec(ls["t_ns"].iloc[0]), (rd["t_ns"].iloc[0] - ls["t_ns"].iloc[0]) / 1e9)],
                                   (row - 0.35, 0.7), color="#c3c2b7")
                if not labels:
                    handles.append(h)
                    labels.append("loading")
            spans = mine[(mine["kind"] == "span_end") & mine["span_ns"].notna()]
            if not spans.empty:
                bars = [(sec(t - d), d / 1e9) for t, d in zip(spans["t_ns"], spans["span_ns"])]
                h = ax.broken_barh(bars, (row - 0.35, 0.7), color=SLOT[0])
                if "processing an item" not in labels:
                    handles.append(h)
                    labels.append("processing an item")
        ax.set_yticks(range(len(comps)), comps, color=TEXT, fontsize=8)
        ax.set_ylim(len(comps) - 0.5, -0.5)
        style(ax, grid_axis="x")

    ax = axes["memory"]
    total = proc_w.groupby("t_ns")[["rss_kb", "nvmap_kb"]].sum(min_count=1)
    handles.append(ax.plot(sec(total.index), total["rss_kb"] / 1024, color=RAM, linewidth=2)[0])
    labels.append("RAM (RSS) of tracked processes")
    if total["nvmap_kb"].notna().any():
        handles.append(ax.plot(sec(total.index), total["nvmap_kb"] / 1024, color=GPU, linewidth=2)[0])
        labels.append("GPU memory (nvmap)")
    style(ax, ylabel="memory (MB)", grid_axis="y")
    for col, ylabel, scale in (("gpu_load_pct", "GPU load (%)", 1), ("power_in_mw", "module power (W)", 1000)):
        if col in axes:
            axes[col].plot(sec(sys_w["t_ns"]), sys_w[col] / scale, color=TEXT_2, linewidth=1.2)
            style(axes[col], ylabel=ylabel, grid_axis="y")
    axes[panels[-1]].set_xlabel("seconds since the start of the repeat", color=TEXT_2)
    note = None if gantt else f"{len(comps)} components: Gantt rows omitted (more than {max_rows})."
    finish(fig, f"Timeline of the last repeat: {run_dir.name}", out / f"timeline_{run_dir.name}.png",
           (handles, labels), note=note)


# ----------------------------------------------------------------------------- encoder charts

def encoder_table(summary):
    rows = []
    for r in summary.itertuples():
        m = ENCODER_RE.match(str(r.component))
        if m:
            rows.append({**r._asdict(), "model": m["model"], "precision": m["precision"], "hw": int(m["hw"])})
    return pd.DataFrame(rows).drop(columns=["Index"], errors="ignore")


def encoder_bars(enc, value, p99, xlabel, title, path, note=None):
    """Small multiples per input size; grouped horizontal bars per model, one colour per precision."""
    if value not in enc or (p99 and p99 not in enc):
        return  # e.g. no power sensors -> no energy column
    enc = enc.dropna(subset=[value])
    if enc.empty:
        return
    sizes = sorted(enc["hw"].unique())
    precisions = [p for p in PRECISION_COLOR if p in set(enc["precision"])]
    order = enc.sort_values(value).drop_duplicates("model")["model"].tolist()  # fastest/smallest first
    height = 0.8 / len(precisions)
    fig, axes = figure(len(sizes), 0.42 * len(order) * len(precisions) + 2.0)
    for ax, hw in zip(axes, sizes):
        sub = enc[enc["hw"] == hw].set_index(["model", "precision"])
        for j, prec in enumerate(precisions):
            ys, xs, ps = [], [], []
            for i, model in enumerate(order):
                if (model, prec) in sub.index:
                    ys.append(i + (j - (len(precisions) - 1) / 2) * height)
                    xs.append(sub.loc[(model, prec), value])
                    ps.append(sub.loc[(model, prec), p99] if p99 else np.nan)
            ax.barh(ys, xs, height=height * 0.85, color=PRECISION_COLOR[prec], label=prec)
            if p99:
                ax.hlines(ys, xs, ps, color=TEXT_2, linewidth=1)
        ax.set_yticks(range(len(order)), order, color=TEXT)
        ax.invert_yaxis()
        ax.set_title(f"{hw}×{hw}", color=TEXT, loc="left", fontsize=11)
        style(ax, xlabel)
    finish(fig, title, path, axes[0].get_legend_handles_labels(), note=note)


def pareto(pts, x, y):
    best, keep = float("inf"), []
    for idx, r in pts.sort_values([x, y]).iterrows():
        if r[y] < best:
            best = r[y]
            keep.append(idx)
    return pts.loc[keep]


def encoder_scatter(enc, path):
    if not {"peak_run_sum_mb_median", "latency_ms_median"} <= set(enc):
        return
    enc = enc.dropna(subset=["peak_run_sum_mb_median", "latency_ms_median"])
    if enc.empty:
        return
    sizes = sorted(enc["hw"].unique())
    fig, axes = figure(len(sizes), 5, width_per=5.5)
    for ax, hw in zip(axes, sizes):
        sub = enc[enc["hw"] == hw]
        labelled = set()  # label each model once per panel, even if it is on both precisions' fronts
        for prec, color in PRECISION_COLOR.items():
            pts = sub[sub["precision"] == prec]
            if pts.empty:
                continue
            ax.scatter(pts["peak_run_sum_mb_median"], pts["latency_ms_median"], s=64, color=color, label=prec,
                       edgecolors=SURFACE, linewidths=2, zorder=3)
            front = pareto(pts, "peak_run_sum_mb_median", "latency_ms_median")
            ax.plot(front["peak_run_sum_mb_median"], front["latency_ms_median"], color=color, linewidth=1, alpha=0.5)
            for _, r in front.iterrows():
                if r["model"] in labelled:
                    continue
                labelled.add(r["model"])
                ax.annotate(r["model"], (r["peak_run_sum_mb_median"], r["latency_ms_median"]), xytext=(5, 4),
                            textcoords="offset points", fontsize=7, color=TEXT_2)
        ax.set_xscale("log")
        ax.set_yscale("log")
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(LogLocator(subs=(1, 2, 5)))
            axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            axis.set_minor_formatter(NullFormatter())
        ax.set_title(f"{hw}×{hw}", color=TEXT, loc="left", fontsize=11)
        style(ax, "peak memory under load, RAM + GPU (MB, log)", "median latency (ms, log)", grid_axis="both")
    finish(fig, "Latency vs peak memory (lower-left is better; Pareto front labelled)", path,
           axes[0].get_legend_handles_labels())


def encoder_charts(summary, out):
    enc = encoder_table(summary)
    if enc.empty:
        return None
    enc.to_csv(out / "encoder_summary.csv", index=False)
    note = "Each configuration ran in its own fresh container; values are medians over repeats or items."
    encoder_bars(enc, "latency_ms_median", "latency_ms_p99", "latency per image (ms): bar = median, whisker = p99",
                 "Encoder latency, batch 1, Orin NX 15 W", out / "encoder_latency.png", note)
    encoder_bars(enc, "peak_run_sum_mb_median", None, "peak memory under load, RAM + GPU (MB)",
                 "Encoder peak memory (whole process: model + torch + CUDA context)", out / "encoder_memory.png", note)
    encoder_bars(enc, "first_result_s_median", None, "seconds from process start to the first vector",
                 "Encoder time to first result (imports, CUDA init, model build, warmup, first query)",
                 out / "encoder_startup.png", note)
    encoder_bars(enc, "energy_mj_median", None, "energy per image (mJ, module power × latency)",
                 "Encoder energy per image", out / "encoder_energy.png", note)
    encoder_bars(enc, "gpu_util_pct_median", None, "mean GPU load during the forward pass (%)",
                 "Encoder GPU utilisation", out / "encoder_gpu_util.png", note)
    encoder_scatter(enc, out / "encoder_latency_vs_memory.png")
    return enc


def make_all(summary, run_dirs, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    enc = encoder_charts(summary, out)
    generic = summary if enc is None else summary[~summary["component"].isin(enc["component"])]
    components_latency(generic, out)
    components_memory(generic, out)
    components_startup(generic, out)
    if run_dirs:
        timeline(Path(run_dirs[-1]), out)
    return sorted(p.name for p in out.glob("*.png"))
