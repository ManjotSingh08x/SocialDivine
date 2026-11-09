#!/usr/bin/env python3
"""Charts and tables from a sweep.sh output folder (run on the workstation after jetson_sync.sh pull).

    python3 4-2_figure_1_timing_report.py OUT_DIR [--zoom-images 3]

Reads OUT/runs/<variant>/{per_image,spans}.csv, run_info.json, gpu_samples.csv (workstation) and
OUT/pipemon/<variant>/<host>_<stamp>/{samples_sys,samples_proc,events}.csv (Jetson: GPU load, VDD_IN power,
RAM, GPU memory). Writes OUT/report/:

  timeline_<variant>.png        whole run: Gantt row per stage, then memory, CPU, GPU load, power
  timeline_<variant>_zoom.png   the same for a few images after the first (detail of one image)
  stage_breakdown.png           mean seconds per image by stage, per variant (where the time goes)
  per_image_<variant>.png       stacked stage times for every image
  sweep_tradeoff.png            TOP_K sweep: latency, accuracy / availability / wrong answers, energy
  torch_ops.png                 torch.profiler: top kernels/ops by GPU time, and GPU time per stage
  summary.csv, summary.md       one row per variant
  pipemon/                      pipemon/analysis/analyze.py output for the same runs (if found)
Images with torch.profiler on are left out of every latency statistic.
"""
import argparse
import glob
import json
import os
import subprocess
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SURFACE, TEXT, TEXT_2, GRID, LOAD = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df", "#c3c2b7"
# one colour per stage, fixed order (follows the entity, not the rank)
STAGE_COLOR = {"query": "#1baf7a", "coarse": "#6250d6", "coarse_rank": "#6250d6", "dino": "#9a8ce6",
               "render": "#eb6834", "xoftr": "#2a78d6", "ransac": "#d6a82a", "other": "#a9a8a0", "image": "#0b0b0b"}
ROWS = ["load:startup", "load:dino", "load:xoftr", "load:warmup", "image", "query", "coarse", "dino", "render",
        "xoftr", "ransac"]
EXCL = ["query", "coarse_rank", "dino", "render", "xoftr", "ransac", "other"]
EXCL_LABEL = {"query": "query prep", "coarse_rank": "coarse ranking (excl. DINOv3)", "dino": "DINOv3 forward",
              "render": "satellite crop render", "xoftr": "XoFTR match", "ransac": "MAGSAC homography",
              "other": "other (checks, bookkeeping)"}


def style(ax, xlabel=None, ylabel=None, grid_axis="x"):
    ax.set_facecolor(SURFACE)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT_2, length=0)
    if xlabel:
        ax.set_xlabel(xlabel, color=TEXT_2)
    if ylabel:
        ax.set_ylabel(ylabel, color=TEXT_2)


def save(fig, title, path, note=None, handles=None):
    fig.suptitle(title, color=TEXT, x=0.01, ha="left", fontsize=13)
    top = 0.94
    if handles:
        fig.legend(*handles, loc="upper left", bbox_to_anchor=(0.005, 0.955), frameon=False, ncol=min(6, len(handles[0])),
                   labelcolor=TEXT, fontsize=9)
        top = 0.9
    if note:
        fig.text(0.01, 0.005, note, color=TEXT_2, fontsize=8, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.025 if note else 0, 1, top))
    fig.savefig(path, dpi=140, facecolor=SURFACE)
    plt.close(fig)


def load_variant(out, name):
    d = os.path.join(out, "runs", name)
    v = {"name": name, "dir": d, "per_image": pd.read_csv(os.path.join(d, "per_image.csv")),
         "spans": pd.read_csv(os.path.join(d, "spans.csv")), "info": json.load(open(os.path.join(d, "run_info.json")))}
    g = os.path.join(d, "gpu_samples.csv")
    v["smi"] = pd.read_csv(g) if os.path.isfile(g) and os.path.getsize(g) > 60 else None
    runs = sorted(glob.glob(os.path.join(out, "pipemon", name, "*", "samples_sys.csv")))
    v["sys"] = v["proc"] = v["events"] = None
    if runs:
        rd = os.path.dirname(runs[-1])
        v["pm_dir"] = rd
        v["sys"] = pd.read_csv(os.path.join(rd, "samples_sys.csv"))
        v["proc"] = pd.read_csv(os.path.join(rd, "samples_proc.csv"))
        v["events"] = pd.read_csv(os.path.join(rd, "events.csv"), dtype={"component": str, "item": str, "extra": str})
    return v


def metrics_series(v):
    """Time series (t_ns -> value) for the panels, from pipemon (Jetson) or nvidia-smi (workstation)."""
    s = {}
    if v["proc"] is not None and not v["proc"].empty:
        tot = v["proc"].groupby("t_ns")[["rss_kb", "nvmap_kb"]].sum(min_count=1)
        s["RAM of process (MB)"] = (tot.index.values, tot["rss_kb"].values / 1024)
        if tot["nvmap_kb"].notna().any() and tot["nvmap_kb"].max() > 0:
            s["GPU memory, nvmap (MB)"] = (tot.index.values, tot["nvmap_kb"].values / 1024)
    sysd = v["sys"]
    if sysd is not None and not sysd.empty:
        if sysd["cpu_util_pct"].notna().any():
            s["CPU (%)"] = (sysd["t_ns"].values, sysd["cpu_util_pct"].values)
        if sysd["gpu_load_pct"].notna().any():
            s["GPU load (%)"] = (sysd["t_ns"].values, sysd["gpu_load_pct"].values)
        if sysd["power_in_mw"].notna().any():
            s["module power VDD_IN (W)"] = (sysd["t_ns"].values, sysd["power_in_mw"].values / 1000)
    smi = v["smi"]
    if smi is not None:
        s.setdefault("GPU memory, nvidia-smi (MB)", (smi["t_ns"].values, smi["gpu_mem_mb"].values))
        s.setdefault("GPU load (%)", (smi["t_ns"].values, smi["gpu_util_pct"].values))
        p = pd.to_numeric(smi["power_w"], errors="coerce")
        if p.notna().any():
            s.setdefault("GPU power, nvidia-smi (W)", (smi["t_ns"].values, p.values))
    return s


def timeline(v, path, t_window=None, title_extra=""):
    sp = v["spans"]
    t0 = v["info"]["t_process_start_ns"]
    lo, hi = (t_window if t_window else (sp["t0_ns"].min(), sp["t1_ns"].max()))
    sp = sp[(sp["t1_ns"] >= lo) & (sp["t0_ns"] <= hi)]
    rows = [r for r in ROWS if r in set(sp["stage"])]
    series = metrics_series(v)
    order = ["RAM of process (MB)", "GPU memory, nvmap (MB)", "GPU memory, nvidia-smi (MB)", "CPU (%)",
             "GPU load (%)", "module power VDD_IN (W)", "GPU power, nvidia-smi (W)"]
    panels = [k for k in order if k in series]
    mem = [k for k in panels if "(MB)" in k]
    others = [k for k in panels if k not in mem]
    n_pan = 1 + (1 if mem else 0) + len(others)
    ratios = [max(2.0, 0.32 * len(rows))] + [1.5] * (n_pan - 1)
    fig, axes = plt.subplots(n_pan, 1, figsize=(13, sum(ratios) + 1.6), sharex=True, squeeze=False, facecolor=SURFACE,
                             gridspec_kw={"height_ratios": ratios})
    axes = axes[:, 0]
    sec = lambda t: (np.asarray(t, dtype=np.float64) - t0) / 1e9  # noqa: E731
    ax = axes[0]
    for i, r in enumerate(rows):
        m = sp[sp["stage"] == r]
        col = LOAD if r.startswith("load:") else STAGE_COLOR.get(r, "#2a78d6")
        ax.broken_barh([(sec(a), (b - a) / 1e9) for a, b in zip(m["t0_ns"], m["t1_ns"])], (i - 0.36, 0.72),
                       color=col, linewidth=0)
    labels = {"load:startup": "startup (imports, index, map)", "load:dino": "DINOv3 load", "load:xoftr": "XoFTR load",
              "load:warmup": "warm-up", "image": "one image (serve)", "query": "query prep", "coarse": "coarse retrieval",
              "dino": "DINOv3 forward", "render": "crop render", "xoftr": "XoFTR match", "ransac": "MAGSAC"}
    ax.set_yticks(range(len(rows)), [labels.get(r, r) for r in rows], color=TEXT, fontsize=9)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    style(ax, grid_axis="x")
    k = 1
    if mem:
        for name, c in zip(mem, ("#2a78d6", "#eb6834", "#eb6834")):
            t, y = series[name]
            sel = (t >= lo) & (t <= hi)
            axes[k].plot(sec(t[sel]), y[sel], color=c, linewidth=1.6, label=name)
        axes[k].legend(frameon=False, fontsize=8, loc="upper left", labelcolor=TEXT)
        style(axes[k], ylabel="memory (MB)", grid_axis="y")
        k += 1
    for name in others:
        t, y = series[name]
        sel = (t >= lo) & (t <= hi)
        axes[k].plot(sec(t[sel]), y[sel], color=TEXT_2, linewidth=1.0)
        style(axes[k], ylabel=name, grid_axis="y")
        k += 1
    axes[-1].set_xlabel("seconds since the profiling process started", color=TEXT_2)
    axes[-1].set_xlim(sec(lo), sec(hi))  # spans that only touch the window must not widen the axis
    info = v["info"]
    src = "pipemon (Jetson sysfs)" if v["sys"] is not None and v["sys"]["gpu_load_pct"].notna().any() else \
        ("nvidia-smi sampler + pipemon RAM/CPU" if v["smi"] is not None else "own timers only")
    save(fig, f"Timeline {v['name']}{title_extra} | {info['host']} ({info.get('gpu') or 'cpu'})", path,
         note=f"overrides {info['overrides']} | metrics: {src} | Gantt from the solution's wrapped functions")


def energy_per_image(v):
    """Mean energy per image (J) from the power series integrated over each 'image' span."""
    s = metrics_series(v)
    key = "module power VDD_IN (W)" if "module power VDD_IN (W)" in s else (
        "GPU power, nvidia-smi (W)" if "GPU power, nvidia-smi (W)" in s else None)
    if key is None:
        return None, None, None, None
    t, p = s[key]
    ok = np.isfinite(p)
    t, p = t[ok], p[ok]
    im = v["spans"][v["spans"]["stage"] == "image"]
    prof = set(v["per_image"].loc[v["per_image"]["torch_profiled"] == 1, "filename"])
    es, ps, gl = [], [], []
    g = s.get("GPU load (%)")
    for a, b, item in zip(im["t0_ns"], im["t1_ns"], im["item"]):
        if item in prof:
            continue
        sel = (t >= a) & (t <= b)
        if sel.sum() >= 2:
            es.append(getattr(np, "trapezoid", getattr(np, "trapz", None))(p[sel], t[sel] / 1e9))
            ps.append(p[sel].mean())
        if g is not None:
            gs = (g[0] >= a) & (g[0] <= b)
            if gs.any():
                gl.append(np.nanmean(g[1][gs]))
    return (np.mean(es) if es else None), (np.mean(ps) if ps else None), (np.mean(gl) if gl else None), key


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--zoom-images", type=int, default=3)
    a = ap.parse_args()
    rep = os.path.join(a.out, "report")
    os.makedirs(rep, exist_ok=True)
    names = sorted(os.path.basename(p) for p in glob.glob(os.path.join(a.out, "runs", "*")) if
                   os.path.isfile(os.path.join(p, "per_image.csv")))
    if not names:
        sys.exit(f"no runs/<variant>/per_image.csv under {a.out}")
    vs = [load_variant(a.out, n) for n in names]

    summary = []
    for v in vs:
        pi = v["per_image"]
        clean = pi[pi["torch_profiled"] == 0]
        timeline(v, os.path.join(rep, f"timeline_{v['name']}.png"))
        im = v["spans"][v["spans"]["stage"] == "image"].reset_index(drop=True)
        if len(im) > 1:
            j0, j1 = 1, min(len(im) - 1, a.zoom_images)
            timeline(v, os.path.join(rep, f"timeline_{v['name']}_zoom.png"),
                     (im.loc[j0, "t0_ns"] - 2e8, im.loc[j1, "t1_ns"] + 2e8), f", images {j0 + 1}-{j1 + 1}")
        # per-image stacked bars
        fig, ax = plt.subplots(figsize=(max(8, 0.45 * len(pi) + 3), 4.6), facecolor=SURFACE)
        bottom = np.zeros(len(pi))
        for s in EXCL:
            ax.bar(range(len(pi)), pi[f"{s}_s"], bottom=bottom, color=STAGE_COLOR[s], label=EXCL_LABEL[s], width=0.75)
            bottom += pi[f"{s}_s"].values
        for x, (n_x, st) in enumerate(zip(pi["n_xoftr"], pi["status"])):
            ax.text(x, bottom[x], f"{n_x}" + ("✓" if st == "match" else ""), ha="center", va="bottom", fontsize=7, color=TEXT_2)
        ax.set_xticks(range(len(pi)), [f[:6] for f in pi["filename"]], rotation=90, fontsize=7)
        style(ax, ylabel="seconds", grid_axis="y")
        save(fig, f"Per-image stage times: {v['name']} (number above = XoFTR pairs, ✓ = match)",
             os.path.join(rep, f"per_image_{v['name']}.png"),
             handles=ax.get_legend_handles_labels())
        e, pw, gl, pkey = energy_per_image(v)
        sysd, proc = v["sys"], v["proc"]
        row = {"variant": v["name"], "overrides": json.dumps(v["info"]["overrides"]), "host": v["info"]["host"],
               "images": len(clean), "startup_s": v["info"]["startup_s"],
               "mean_s": clean["total_s"].mean(), "median_s": clean["total_s"].median(),
               "p90_s": clean["total_s"].quantile(0.9), "max_s": clean["total_s"].max(),
               "xoftr_pairs_mean": clean["n_xoftr"].mean(),
               "contaminated_images": int(clean["foreign_gpu_job"].sum()) if "foreign_gpu_job" in clean else 0}
        for s in EXCL:
            row[f"{s}_mean_s"] = clean[f"{s}_s"].mean()
            row[f"{s}_share"] = clean[f"{s}_s"].sum() / max(clean["total_s"].sum(), 1e-9)
        row["xoftr_per_pair_s"] = clean["xoftr_s"].sum() / max(clean["n_xoftr"].sum(), 1)
        row["render_per_crop_s"] = clean["render_s"].sum() / max(clean["n_render"].sum(), 1)
        row.update(answered=int((clean["status"] == "match").sum()),
                   wrong=int((clean["points"] == -20).sum()),
                   accuracy=clean["points"].sum() / (10 * max(len(clean), 1)),
                   energy_J_per_image=e, mean_power_W=pw, power_source=pkey, gpu_load_pct=gl,
                   peak_gpu_alloc_mb=pd.to_numeric(clean["gpu_peak_alloc_mb"], errors="coerce").max(),
                   peak_rss_mb=(proc.groupby("t_ns")["rss_kb"].sum().max() / 1024) if proc is not None and not proc.empty else None,
                   peak_nvmap_mb=(proc.groupby("t_ns")["nvmap_kb"].sum().max() / 1024) if proc is not None and not proc.empty and proc["nvmap_kb"].notna().any() else None,
                   ram_used_peak_mb=sysd["ram_used_mb"].max() if sysd is not None and not sysd.empty else None)
        summary.append(row)
    sm = pd.DataFrame(summary)
    sm.to_csv(os.path.join(rep, "summary.csv"), index=False)

    # where the time goes, per variant
    fig, ax = plt.subplots(figsize=(12, 0.55 * len(sm) + 2.2), facecolor=SURFACE)
    left = np.zeros(len(sm))
    for s in EXCL:
        ax.barh(range(len(sm)), sm[f"{s}_mean_s"], left=left, color=STAGE_COLOR[s], label=EXCL_LABEL[s], height=0.66)
        left += sm[f"{s}_mean_s"].values
    for y, (tot, p90) in enumerate(zip(sm["mean_s"], sm["p90_s"])):
        ax.text(tot, y, f"  {tot:.2f} s (p90 {p90:.2f})", va="center", fontsize=8, color=TEXT_2)
    ax.set_yticks(range(len(sm)), sm["variant"], color=TEXT)
    ax.set_ylim(len(sm) - 0.5, -0.5)
    ax.set_xlim(0, left.max() * 1.25)
    style(ax, xlabel="mean seconds per image", grid_axis="x")
    save(fig, f"Where the time goes, per variant | {sm['host'].iloc[0]}", os.path.join(rep, "stage_breakdown.png"),
         handles=ax.get_legend_handles_labels(),
         note="Stages are exclusive (coarse ranking excludes the DINOv3 forward). Torch-profiled images excluded.")

    # TOP_K sweep: variants named k<K> (one backend) or <backend>_k<K> (one line per backend)
    m = sm["variant"].str.extract(r"^(?:(?P<backend>[a-z0-9]+)_)?k(?P<K>\d+)$")
    k = sm[m["K"].notna()].copy()
    if len(k) >= 2:
        k["K"] = m.loc[k.index, "K"].astype(int)
        k["backend"] = m.loc[k.index, "backend"].fillna("solution")
        k["tried_mean"] = [load_variant(a.out, v)["per_image"].query("torch_profiled == 0")["n_tried"].mean()
                           for v in k["variant"]]
        k = k.sort_values(["backend", "K"])
        colors = {"torch": "#2a78d6", "bf16": "#1baf7a", "trt": "#eb6834", "solution": "#2a78d6"}
        has_e = k["energy_J_per_image"].notna().any()
        n_pan = 4 if has_e else 3
        fig, axes = plt.subplots(1, n_pan, figsize=(4.8 * n_pan + 1, 4.6), facecolor=SURFACE)
        for be, g in k.groupby("backend", sort=False):
            c = colors.get(be, "#6250d6")
            axes[0].plot(g["K"], g["mean_s"], "o-", color=c, label=f"{be} mean")
            axes[0].plot(g["K"], g["max_s"], "o:", color=c, alpha=0.5, label=f"{be} max")
            axes[1].plot(g["K"], g["tried_mean"], "o-", color=c, label=be)
            axes[2].plot(g["K"], g["accuracy"], "o-", color=c, label=f"{be} accuracy")
            axes[2].plot(g["K"], g["answered"] / g["images"], "o--", color=c, alpha=0.5, label=f"{be} availability")
            for x, wr in zip(g["K"], g["wrong"]):
                if wr:
                    axes[2].annotate(f"{wr} wrong", (x, 0), color="#d03b3b", fontsize=7, ha="center")
            if has_e:
                axes[3].plot(g["K"], g["energy_J_per_image"], "o-", color=c, label=be)
        axes[0].axhline(30, color="#d03b3b", linewidth=1, label="30 s limit")
        axes[0].axhline(24, color="#a9a8a0", linewidth=1, linestyle="--", label="24 s budget (DEADLINE_S)")
        kmax = int(k["K"].max())
        axes[1].plot([0, kmax], [0, kmax], color="#a9a8a0", linewidth=1, linestyle="--", label="all TOP_K tried")
        for ax, yl in zip(axes, ["seconds per image", "candidates matched per image (mean)",
                                 "fraction (accuracy = points / 10n)", "energy per image (J)"]):
            ax.legend(frameon=False, fontsize=7)
            style(ax, "TOP_K", yl, "y")
        axes[2].set_ylim(0, max(0.3, float(np.nanmax([k["accuracy"].max(), (k["answered"] / k["images"]).max()])) * 1.2))
        save(fig, f"TOP_K sweep per XoFTR backend ({int(k['images'].iloc[0])} images each) | {k['host'].iloc[0]}",
             os.path.join(rep, "sweep_tradeoff.png"),
             note="Candidates matched < TOP_K means the 24 s budget (or the strong-match early stop) cut the loop. "
                  "Accuracy needs an offset dev set (perturb_sc.py); 20 images are noisy.")

    # torch.profiler
    tops = sorted(glob.glob(os.path.join(a.out, "runs", "*", "torch_ops.csv")))
    for tp in tops[:1]:
        ops = pd.read_csv(tp)
        # a record_function label appears twice (CPU range + its GPU mirror): one row per stage, max of each
        stg = (ops[ops["name"].str.startswith("stage::")].groupby("name", as_index=False)
               [["cpu_total_ms", "device_total_ms"]].max().sort_values("device_total_ms", ascending=False))
        k_ops = ops[~ops["name"].str.startswith("stage::") & (ops["self_device_ms"] > 0)].sort_values(
            "self_device_ms", ascending=False).head(18)
        fig, axes = plt.subplots(1, 2, figsize=(15, 6.5), facecolor=SURFACE, gridspec_kw={"width_ratios": [2.3, 1]})
        ax = axes[0]
        ax.barh(range(len(k_ops)), k_ops["self_device_ms"], color="#2a78d6")
        ax.set_yticks(range(len(k_ops)), [n[:70] for n in k_ops["name"]], fontsize=7, color=TEXT)
        ax.set_ylim(len(k_ops) - 0.5, -0.5)
        style(ax, "self GPU time (ms) over the profiled images", None, "x")
        ax = axes[1]
        ax.barh(range(len(stg)), stg["device_total_ms"], color=[STAGE_COLOR.get(n[7:], "#888") for n in stg["name"]])
        ax.barh(range(len(stg)), stg["cpu_total_ms"], color="none", edgecolor=TEXT_2, hatch="//", label="CPU time")
        ax.set_yticks(range(len(stg)), [n[7:] for n in stg["name"]], color=TEXT)
        ax.set_ylim(len(stg) - 0.5, -0.5)
        ax.legend(frameon=False, fontsize=8)
        style(ax, "ms per stage: GPU (filled) vs CPU wall (hatched)", None, "x")
        save(fig, f"torch.profiler: {os.path.basename(os.path.dirname(tp))}", os.path.join(rep, "torch_ops.png"),
             note="Chrome trace: runs/<variant>/torch_trace.json (open in chrome://tracing or ui.perfetto.dev)")

    # markdown summary
    cols = ["variant", "images", "contaminated_images", "mean_s", "p90_s", "max_s", "xoftr_pairs_mean", "xoftr_per_pair_s", "render_per_crop_s",
            "xoftr_share", "render_share", "dino_share", "answered", "wrong", "accuracy", "energy_J_per_image",
            "mean_power_W", "gpu_load_pct", "startup_s"]
    md = sm[[c for c in cols if c in sm]].copy()
    with open(os.path.join(rep, "summary.md"), "w") as f:
        f.write(f"# Profiling summary ({sm['host'].iloc[0]})\n\n")
        try:
            f.write(md.to_markdown(index=False, floatfmt=".3f"))
        except ImportError:  # pandas needs `tabulate` for markdown
            f.write("```\n" + md.to_string(index=False, float_format=lambda x: f"{x:.3f}") + "\n```")
        f.write("\n")

    # pipemon's own analysis of the same runs
    pa = None
    for cand in (os.path.join(os.path.dirname(os.path.abspath(__file__)), "pipemon", "analysis", "analyze.py"),
                 os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "pipemon", "analysis", "analyze.py")):
        if os.path.isfile(cand):
            pa = cand
            break
    if pa and glob.glob(os.path.join(a.out, "pipemon", "*", "*", "events.csv")):
        subprocess.run([sys.executable, pa, os.path.join(a.out, "pipemon"), os.path.join(rep, "pipemon")],
                       stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT, check=False)
    print(sm[[c for c in cols if c in sm]].to_string(index=False))
    print(f"\n-> {rep}")


if __name__ == "__main__":
    main()
