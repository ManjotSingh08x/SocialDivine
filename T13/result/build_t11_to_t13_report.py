#!/usr/bin/env python3
"""Generate self-contained FINAL HTML report: Journey from T11+ to T13+ with matplotlib plots,
DSMAC Jetson cuFFT study, stacked ablations, Welch t-test generalization, finalized stratified
T11+/T12+/T13+ benchmarks (Dahisar 500/500, Pokhran <400m 144/144, Pokhran FULL 500/500),
Dahisar multi-seed reproducibility (Seed 42 vs Seed 69), live Jetson Orin NX 15W stagewise
latencies & 0023e3b1c5 NVMe stall root-cause audit, and the refreshed 8-chart Candidate-Level
Gantt Matrix (Pokhran & Dahisar x Correct/Wrong-Missed x >=200m/<200m).
"""
import argparse
import base64
import datetime
import html
import io
import json
import math
import statistics
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({
    "figure.facecolor": "#ffffff",
    "axes.facecolor": "#fafbfc",
    "axes.edgecolor": "#cbd5e1",
    "axes.grid": True,
    "grid.color": "#e2e8f0",
    "grid.linestyle": "--",
    "grid.linewidth": 0.7,
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
})


def fig_to_b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def file_to_b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def load_json(path: Path):
    if path and path.exists():
        return json.loads(path.read_text())
    return None


def load_jsonl(path: Path):
    if path and path.exists():
        return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    return []


def compute_band_stats(rows: list) -> dict:
    """Compute summary-compatible band statistics from raw frame JSONL records."""
    n = len(rows)
    if n == 0:
        return {}
    pts = sum(float(r.get("points", 0.0)) for r in rows)
    corr = sum(1 for r in rows if r.get("status") == "match" and float(r.get("points", 0.0)) > 0)
    wrong = sum(1 for r in rows if r.get("status") == "match" and float(r.get("points", 0.0)) < 0)
    errs = [float(r["err_m"]) for r in rows if r.get("status") == "match" and float(r.get("points", 0.0)) > 0 and r.get("err_m") is not None]
    t_gpu = [float(r.get("total_s", 0.0)) for r in rows]
    t_orin = [float(r.get("orin_fine_s", 0.0)) for r in rows]
    fates = {}
    for r in rows:
        k = r.get("gt_fate", "UNKNOWN")
        fates[k] = fates.get(k, 0) + 1
    return {
        "n": n,
        "points": round(pts, 2),
        "max_points": n * 10,
        "pts_out_of_10": round(pts / n, 3),
        "correct_n": corr,
        "correct_pct": round(100.0 * corr / n, 1),
        "avail_pct": round(100.0 * corr / n, 1),
        "wrong_n": wrong,
        "med_err_m": round(statistics.median(errs), 2) if errs else None,
        "mean_s": round(statistics.mean(t_gpu), 3),
        "orin_fine_mean_s": round(statistics.mean(t_orin), 3),
        "recall": {
            "caevl_128": round(100.0 * sum(1 for r in rows if r.get("hit_caevl")) / n, 1),
            "dsmac_all": round(100.0 * sum(1 for r in rows if r.get("hit_dsmac")) / n, 1),
            "union": round(100.0 * sum(1 for r in rows if r.get("hit_union")) / n, 1),
            "pool": round(100.0 * sum(1 for r in rows if r.get("hit_pool")) / n, 1),
            "rerank_topk": round(100.0 * sum(1 for r in rows if r.get("hit_rerank_topk")) / n, 1),
            "s1_pass": round(100.0 * sum(1 for r in rows if r.get("gt_s1_pass")) / n, 1),
            "final_correct": round(100.0 * corr / n, 1),
        },
        "gt_fate": fates,
    }


def enrich_high_alt_bands(summary: dict, frames_path: Path) -> dict:
    """Attach 400-500, 500-1000, >=1000 bands from raw JSONL for Pokhran FULL summaries."""
    if not summary:
        return summary
    rows = load_jsonl(frames_path)
    if not rows:
        return summary
    out = json.loads(json.dumps(summary))
    for lbl, lo, hi in [("400-500", 400.0, 500.0), ("500-1000", 500.0, 1000.0), (">=1000", 1000.0, 1e9)]:
        sub = [r for r in rows if lo <= float(r["alt"]) < hi]
        if sub:
            out["bands"][lbl] = compute_band_stats(sub)
    return out


def exact_mcnemar_p(b: int, c: int) -> float:
    """Two-sided exact binomial McNemar p-value for discordant counts (b, c)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    # Sum_{i=0..k} C(n, i) * 0.5^n * 2
    p_tail = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * p_tail)


def compute_seed_comparison(gpu_dir: Path, seed69_dir: Path) -> dict:
    """Compute exact Seed 42 vs Seed 69 Dahisar T12/T13 comparison from raw JSONLs."""
    if not seed69_dir or not seed69_dir.exists():
        return None
    data = {}
    for sp in ("tune100", "test400"):
        for tier in ("t12", "t13"):
            r42 = load_jsonl(gpu_dir / f"frames_{sp}_{tier}.jsonl")
            r69 = load_jsonl(seed69_dir / f"frames_dahisar_{sp}_{tier}.jsonl")
            if not r42 or not r69:
                return None
            data[("seed42", sp, tier)] = r42
            data[("seed69", sp, tier)] = r69
    for seed in ("seed42", "seed69"):
        for tier in ("t12", "t13"):
            data[(seed, "all500", tier)] = data[(seed, "tune100", tier)] + data[(seed, "test400", tier)]

    summary = {}
    for sp in ("tune100", "test400", "all500"):
        summary[sp] = {}
        for band, pred in [("all", lambda a: True), ("lt200", lambda a: a < 200.0), ("ge200", lambda a: a >= 200.0)]:
            summary[sp][band] = {}
            for tier in ("t12", "t13"):
                summary[sp][band][tier] = {}
                for seed in ("seed42", "seed69"):
                    sub = [r for r in data[(seed, sp, tier)] if pred(float(r["alt"]))]
                    summary[sp][band][tier][seed] = compute_band_stats(sub)

    def cls(r):
        if r.get("status") == "match":
            return "correct" if float(r.get("points", 0.0)) > 0 else "wrong"
        return "no_match"

    paired = {}
    for tier in ("t12", "t13"):
        m42 = {r["frame_id"]: r for r in data[("seed42", "all500", tier)]}
        m69 = {r["frame_id"]: r for r in data[("seed69", "all500", tier)]}
        common = sorted(set(m42.keys()) & set(m69.keys()))
        trans = {}
        same = 0
        diffs = []
        for fid in common:
            c42, c69 = cls(m42[fid]), cls(m69[fid])
            k = f"{c42}->{c69}"
            trans[k] = trans.get(k, 0) + 1
            if c42 == c69:
                same += 1
            if c42 == "correct" and c69 == "correct" and m42[fid].get("err_m") is not None and m69[fid].get("err_m") is not None:
                diffs.append(abs(float(m69[fid]["err_m"]) - float(m42[fid]["err_m"])))
        diffs.sort()
        paired[tier] = {
            "n": len(common),
            "same_n": same,
            "same_pct": round(100.0 * same / max(1, len(common)), 1),
            "transitions": trans,
            "err_diff_med_m": round(statistics.median(diffs), 3) if diffs else None,
            "err_diff_p90_m": round(diffs[int(0.9 * (len(diffs) - 1))], 3) if diffs else None,
        }

    mcnemar = {}
    for seed in ("seed42", "seed69"):
        m12 = {r["frame_id"]: r for r in data[(seed, "all500", "t12")]}
        m13 = {r["frame_id"]: r for r in data[(seed, "all500", "t13")]}
        common = sorted(set(m12.keys()) & set(m13.keys()))
        gained = sum(1 for f in common if cls(m12[f]) != "correct" and cls(m13[f]) == "correct")
        lost = sum(1 for f in common if cls(m12[f]) == "correct" and cls(m13[f]) != "correct")
        mcnemar[seed] = {
            "gained": gained,
            "lost": lost,
            "net": gained - lost,
            "p_exact": exact_mcnemar_p(gained, lost),
        }

    # Tune overlap between seed 42 and seed 69
    t42_ids = {r["frame_id"] for r in data[("seed42", "tune100", "t13")]}
    t69_ids = {r["frame_id"] for r in data[("seed69", "tune100", "t13")]}

    return {
        "summary": summary,
        "paired": paired,
        "mcnemar": mcnemar,
        "tune_overlap_n": len(t42_ids & t69_ids),
    }


def make_fig_oracle() -> str:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.7), gridspec_kw={"width_ratios": [1.35, 1.0]})
    labels = [
        "E1: T9+\n(End-to-End)", "E2: T11+\n(End-to-End)", "E3: T12+ FT\n(End-to-End)",
        "O3a: Base\n(Grid @ R0)", "O3a: FT\n(Grid @ R0)", "O3b: FT\n(@ R8 behind 8)", "O3c: FT\n(Exact GT Ctr)",
    ]
    all_acc = [46.4, 46.4, 60.4, 87.2, 91.6, 90.0, 97.6]
    lt200 = [21.0, 21.0, 39.5, 82.7, 87.0, 84.6, 96.3]
    x = np.arange(len(labels))
    w = 0.36
    b1 = ax1.bar(x - w / 2, all_acc, w, label="ALL 250 frames (%)", color="#1d4ed8", alpha=0.9)
    b2 = ax1.bar(x + w / 2, lt200, w, label="< 200 m (n=162) (%)", color="#0ea5e9", alpha=0.9)
    ax1.axvline(2.5, color="#dc2626", linestyle=":", linewidth=1.4)
    ax1.text(2.55, 99, "← Live End-to-End | Pre-Fine Oracle →", color="#dc2626", fontsize=8.5, fontweight="bold")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=7.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8.3)
    ax1.set_ylim(0, 109)
    ax1.set_ylabel("Localization Availability / Accuracy (%)")
    ax1.set_title("A. Fine Matcher Is NOT the Bottleneck (dahisar_dev250, n=250)")
    ax1.legend(loc="lower right", fontsize=8.5)

    r_labels = [
        "Default (1,1,1)\nFloor cos (DSMAC peak)", "Default (1,1,1)\nReal CAEVL cos",
        "CFOG + RIFT (0,1,1)\nDrop weak z_cos", "CFOG + RIFT (0,1,1)\n< 125 m subset",
    ]
    r_vals = [43.2, 70.4, 78.4, 85.1]
    r_cols = ["#dc2626", "#f59e0b", "#059669", "#047857"]
    y = np.arange(len(r_labels))
    bars = ax2.barh(y, r_vals, color=r_cols, height=0.55)
    for bar, v in zip(bars, r_vals):
        ax2.text(v + 1.2, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%", va="center", fontweight="bold", fontsize=9)
    ax2.annotate("-35.2% killed by\nweak z_cos (-0.81σ)", xy=(43.2, 0), xytext=(55, 0.55),
                 arrowprops=dict(arrowstyle="->", color="#dc2626", lw=1.3),
                 fontsize=8.5, color="#b91c1c", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.3", fc="#fef2f2", ec="#fca5a5"))
    ax2.set_yticks(y)
    ax2.set_yticklabels(r_labels, fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 102)
    ax2.set_xlabel("Lift into Top-28 from Bottom Slot #127 (%)")
    ax2.set_title("B. Reranker Cosine Penalty Attribution (< 200 m, n=162)")
    fig.tight_layout()
    return fig_to_b64(fig)


def make_fig_stack() -> str:
    arms = [
        ("S0\nT12 Base", 2.30, 3.26, 5.59, 15.0, 23.4, 4),
        ("S1\n+DSMAC1.6\ne3 sk9", 4.94, 5.61, 7.12, 11.8, 23.4, 0),
        ("S2\n+Drop cos\n(CFOG+RIFT)", 5.17, 5.80, 7.24, 11.1, 24.8, 1),
        ("S3\n+Coarser\nCAEVL", 5.52, 6.11, 7.44, 10.7, 23.4, 0),
        ("S4\n+FP\nGuards", 5.52, 6.11, 7.44, 10.7, 23.4, 0),
        ("S5a\nNo-FB\nk=28", 5.40, 5.86, 7.28, 6.1, 11.1, 0),
        ("S5b\nNo-FB\nk=48", 5.75, 6.10, 7.43, 9.1, 18.5, 0),
        ("S5c\nNo-FB\nk=64", 5.86, 6.23, 7.51, 11.4, 24.4, 0),
        ("S5d\nGuard-FB\nk=36", 5.63, 6.23, 7.51, 11.7, 26.3, 0),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.8), gridspec_kw={"width_ratios": [1.35, 1.0]})
    x = np.arange(len(arms))
    ax1.plot(x, [a[3] for a in arms], "o-", lw=2.3, ms=7, color="#1d4ed8", label="ALL 250 (/10)")
    ax1.plot(x, [a[2] for a in arms], "s-", lw=2.1, ms=6.5, color="#0ea5e9", label="< 200 m (n=162) (/10)")
    ax1.plot(x, [a[1] for a in arms], "^-", lw=2.0, ms=6.5, color="#059669", label="< 125 m (n=87) (/10)")
    for i, a in enumerate(arms):
        ax1.text(i, a[3] + 0.16, f"{a[3]:.2f}", ha="center", fontsize=8, fontweight="bold", color="#1e3a8a")
        ax1.text(i, a[1] - 0.36, f"{a[1]:.2f}", ha="center", fontsize=7.6, color="#065f46")
    ax1.set_xticks(x)
    ax1.set_xticklabels([a[0] for a in arms], fontsize=8)
    ax1.set_ylim(1.5, 8.3)
    ax1.set_ylabel("Competition Score (out of 10)")
    ax1.set_title("A. Stacked Low-Altitude Ablation Progression (dahisar_dev250)")
    ax1.legend(loc="lower right", fontsize=8.5)

    cols = ["#dc2626", "#2563eb", "#0284c7", "#7c3aed", "#6d28d9", "#059669", "#10b981", "#047857", "#d97706"]
    for i, a in enumerate(arms):
        ax2.scatter(a[4], a[2], s=110, color=cols[i], edgecolors="#0f172a", linewidth=0.9, zorder=5)
        dx, dy = 0.22, 0.08
        if a[0].startswith("S0"): dx, dy = -2.3, 0.14
        elif a[0].startswith("S3"): dx, dy = -1.6, 0.14
        elif a[0].startswith("S4"): dx, dy = 0.25, -0.22
        elif a[0].startswith("S5c"): dx, dy = -1.7, 0.14
        elif a[0].startswith("S5d"): dx, dy = 0.22, -0.18
        ax2.annotate(f"{a[0].splitlines()[0]} (p95={a[5]:.0f}s)", (a[4], a[2]),
                     xytext=(a[4] + dx, a[2] + dy), fontsize=8, fontweight="bold", color=cols[i])
    ax2.annotate("2.5× faster fine stage\nwith Fallbacks OFF!", xy=(6.1, 5.86), xytext=(6.2, 4.35),
                 arrowprops=dict(arrowstyle="->", color="#059669", lw=1.5),
                 fontsize=8.5, color="#065f46", fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.35", fc="#ecfdf5", ec="#6ee7b7"))
    ax2.set_xlim(5.0, 16.5)
    ax2.set_ylim(2.8, 6.7)
    ax2.set_xlabel("Modelled Jetson Orin NX 15W Fine Latency (< 200 m, mean s)")
    ax2.set_ylabel("< 200 m Score (out of 10)")
    ax2.set_title("B. Accuracy vs. Edge Fine-Stage Latency Pareto")
    fig.tight_layout()
    return fig_to_b64(fig)


def make_fig_ttest(ttest_data: dict) -> str:
    all_p = {r["param"]: r for r in ttest_data["all_100"]["params"]}
    ge2_p = {r["param"]: r for r in ttest_data["ge_200m"]["params"]}
    params = list(all_p.keys())
    cats, neg_log_all, neg_log_ge2 = [], [], []
    for k in params:
        pa = max(float(all_p[k]["p_welch"]), 1e-12)
        pg = max(float(ge2_p[k]["p_welch"]), 1e-12)
        neg_log_all.append(min(-math.log10(pa), 12.0))
        neg_log_ge2.append(min(-math.log10(pg), 12.0))
        cats.append("universal" if float(all_p[k]["p_welch"]) >= 0.05 else ("altitude" if float(ge2_p[k]["p_welch"]) >= 0.05 else "terrain"))
    order = sorted(range(len(params)), key=lambda i: ({"universal": 0, "altitude": 1, "terrain": 2}[cats[i]], neg_log_all[i]))
    p_ord = [params[i] for i in order]
    v_all = [neg_log_all[i] for i in order]
    v_ge2 = [neg_log_ge2[i] for i in order]
    c_ord = [cats[i] for i in order]
    cmap = {"universal": "#059669", "altitude": "#f59e0b", "terrain": "#dc2626"}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.8), sharey=True)
    y = np.arange(len(p_ord))
    thr = -math.log10(0.05)
    for ax, vals, title in [
        (ax1, v_all, "A. ALL 100 Pokhran vs. ALL 100 Dahisar (-log10 p)"),
        (ax2, v_ge2, "B. Altitude-Matched >= 200 m (-log10 p)"),
    ]:
        bars = ax.barh(y, vals, color=[cmap[c] for c in c_ord], height=0.62, alpha=0.88)
        ax.axvline(thr, color="#0f172a", linestyle="--", lw=1.4)
        ax.set_xlim(0, 13.5)
        ax.set_xlabel("-log10(p_welch)  [capped at 12; left of dashed line = generalizes]")
        ax.set_title(title)
        for bar, v in zip(bars, vals):
            lbl = "p<1e-12" if v >= 11.99 else (f"p={10**(-v):.3f}" if v < 2.5 else f"p={10**(-v):.1e}")
            ax.text(min(v + 0.18, 12.15), bar.get_y() + bar.get_height() / 2, lbl, va="center", fontsize=7.6)
    ax1.set_yticks(y)
    ax1.set_yticklabels(p_ord, fontsize=8.8)
    from matplotlib.patches import Patch
    fig.legend(handles=[
        Patch(facecolor="#059669", label="Universal (5 params: p >= 0.05 overall)"),
        Patch(facecolor="#f59e0b", label="Altitude-driven (3 params: generalize at >= 200 m!)"),
        Patch(facecolor="#dc2626", label="Terrain / Sensor-dependent (8 params: p < 0.05)"),
    ], loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.02), fontsize=8.8)
    fig.tight_layout(rect=[0, 0.05, 1, 1])
    return fig_to_b64(fig)


def make_fig_tier_comparison(summaries: dict, title_prefix: str, band_list: list = None, funnel_band: str = "cum_<200", funnel_label: str = "< 200 m") -> str:
    s11, s12, s13 = summaries.get("t11"), summaries.get("t12"), summaries.get("t13")
    if not (s11 and s12 and s13):
        return ""
    default_bands = ["<125", "125-175", "175-200", "200-250", "250-300", "300-350", "350-400"]
    bands = [b for b in (band_list or default_bands) if b in s13["bands"]]
    wide = len(bands) > 7
    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3,
        figsize=(16.0 if wide else 15.2, 4.9 if wide else 4.7),
        gridspec_kw={"width_ratios": [1.55 if wide else 1.28, 1.12, 1.0]},
    )
    x = np.arange(len(bands))
    w = 0.26
    for off, (s, lbl, col) in [(-w, (s11, "T11+", "#94a3b8")), (0.0, (s12, "T12+", "#2563eb")), (w, (s13, "T13+", "#059669"))]:
        vals = [s["bands"][b]["pts_out_of_10"] if b in s["bands"] else 0.0 for b in bands]
        ax1.bar(x + off, vals, w, label=lbl, color=col)
    if "<125" in bands and "200-250" in bands:
        gate_x = bands.index("200-250") - 0.5
        ax1.axvline(gate_x, color="#dc2626", linestyle=":", lw=1.3)
        ax1.text(gate_x + 0.08, 10.35, "200 m gate →", color="#dc2626", fontsize=7.8, fontweight="bold")
    ax1.set_xticks(x)
    if wide:
        ax1.set_xticklabels([f"{b}\n(n={s13['bands'][b]['n']})" for b in bands], fontsize=7.5, rotation=24, ha="right")
    else:
        ax1.set_xticklabels([f"{b}\n(n={s13['bands'][b]['n']})" for b in bands], fontsize=8.0)
    ax1.set_ylim(0, 11.2)
    ax1.set_ylabel("Competition Score (out of 10)")
    ax1.set_title(f"A. {title_prefix}: Score by Altitude", fontsize=10.5)
    ax1.legend(loc="lower right", fontsize=8.3)

    stages = ["caevl_128", "dsmac_all", "union", "pool", "rerank_topk", "s1_pass", "final_correct"]
    st_lbls = ["CAEVL\n@128", "DSMAC\nPeaks", "Union\n(C∪D)", "Rerank\nPool", "Rerank\nTop-K", "Stage-1\nPass", "Final\nCorrect"]
    xf = np.arange(len(stages))
    for s, lbl, col, mk in [(s11, "T11+", "#64748b", "o--"), (s12, "T12+", "#2563eb", "s-"), (s13, "T13+", "#059669", "^-")]:
        b2 = s["bands"].get(funnel_band, s["bands"].get("ALL", {}))
        rec = b2.get("recall", {})
        ys = [rec.get(k, 0.0) for k in stages]
        ax2.plot(xf, ys, mk, lw=2.2, ms=6.5, color=col, label=lbl)
        if lbl == "T13+":
            for xi, yi in zip(xf, ys):
                ax2.text(xi, yi + 2.2, f"{yi:.0f}%", ha="center", fontsize=7.8, fontweight="bold", color="#065f46")
    ax2.set_xticks(xf)
    ax2.set_xticklabels(st_lbls, fontsize=8)
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("Frames Retained / Solved (%)")
    ax2.set_title(f"B. {funnel_label} Recall Funnel", fontsize=10.5)
    ax2.legend(loc="lower left" if funnel_band == "ALL" else "upper right", fontsize=8.3)

    b2_13 = s13["bands"].get(funnel_band, s13["bands"].get("ALL", {}))
    fates = b2_13.get("gt_fate", {})
    grouped = {
        "Solved (Win)": 0, "Wrong Answer": 0, "Coarse Miss (Both C&D)": 0, "Dropped: DSMAC-Only": 0,
        "Stage-1 NoFit": 0, "Stage-1 Scale/Geom": 0, "Stage-1 Low Inliers": 0, "Other / Rerank / Verify": 0,
    }
    for k, cnt in fates.items():
        if k.startswith("WIN_WRONG") or k.startswith("WRONG"): grouped["Wrong Answer"] += cnt
        elif k.startswith("WIN:"): grouped["Solved (Win)"] += cnt
        elif k == "COARSE_MISS_ALL": grouped["Coarse Miss (Both C&D)"] += cnt
        elif k == "DROPPED_BY_DSMAC_ONLY": grouped["Dropped: DSMAC-Only"] += cnt
        elif "nofit" in k: grouped["Stage-1 NoFit"] += cnt
        elif "scale" in k or "rot" in k or "inside" in k: grouped["Stage-1 Scale/Geom"] += cnt
        elif "inliers" in k: grouped["Stage-1 Low Inliers"] += cnt
        else: grouped["Other / Rerank / Verify"] += cnt
    f_items = [(k, v) for k, v in grouped.items() if v > 0]
    f_cols = {
        "Solved (Win)": "#059669", "Wrong Answer": "#991b1b", "Coarse Miss (Both C&D)": "#dc2626", "Dropped: DSMAC-Only": "#f59e0b",
        "Stage-1 NoFit": "#7c3aed", "Stage-1 Scale/Geom": "#0284c7", "Stage-1 Low Inliers": "#ec4899", "Other / Rerank / Verify": "#64748b",
    }
    fy = np.arange(len(f_items))
    f_vals = [v for _, v in f_items]
    n_tot = max(1, b2_13.get("n", 1))
    bars = ax3.barh(fy, f_vals, color=[f_cols[k] for k, _ in f_items], height=0.58)
    for bar, v in zip(bars, f_vals):
        ax3.text(v + max(f_vals) * 0.02, bar.get_y() + bar.get_height() / 2, f"{v} ({100*v/n_tot:.1f}%)", va="center", fontsize=8.2, fontweight="bold")
    ax3.set_yticks(fy)
    ax3.set_yticklabels([k for k, _ in f_items], fontsize=8.3)
    ax3.invert_yaxis()
    ax3.set_xlim(0, max(f_vals) * 1.42)
    ax3.set_xlabel(f"Frames ({funnel_label})")
    ax3.set_title(f"C. T13+ {funnel_label} GT Fate (n={n_tot})", fontsize=10.5)
    fig.tight_layout(w_pad=2.0)
    return fig_to_b64(fig)


def make_fig_seed_comparison(seed_cmp: dict) -> str:
    if not seed_cmp:
        return ""
    s = seed_cmp["summary"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 4.7), gridspec_kw={"width_ratios": [1.35, 1.0]})

    groups = [
        ("tune100\nALL (100)", "tune100", "all"),
        ("tune100\n<200m (65)", "tune100", "lt200"),
        ("test400\nALL (400)", "test400", "all"),
        ("test400\n<200m (257)", "test400", "lt200"),
        ("ALL 500\nALL (500)", "all500", "all"),
        ("ALL 500\n>=200m (178)", "all500", "ge200"),
    ]
    x = np.arange(len(groups))
    w = 0.19
    series = [
        (-1.5 * w, "t12", "seed42", "T12+ Seed 42", "#93c5fd"),
        (-0.5 * w, "t12", "seed69", "T12+ Seed 69", "#2563eb"),
        (0.5 * w, "t13", "seed42", "T13+ Seed 42", "#6ee7b7"),
        (1.5 * w, "t13", "seed69", "T13+ Seed 69", "#059669"),
    ]
    for off, tier, seed, lbl, col in series:
        vals = [s[sp][bd][tier][seed]["pts_out_of_10"] for _, sp, bd in groups]
        bars = ax1.bar(x + off, vals, w, label=lbl, color=col, edgecolor="#0f172a", linewidth=0.35)
        for bar, v in zip(bars, vals):
            ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.12, f"{v:.2f}", ha="center", va="bottom", fontsize=6.7, rotation=90)
    ax1.set_xticks(x)
    ax1.set_xticklabels([g[0] for g in groups], fontsize=8.3)
    ax1.set_ylim(0, 11.4)
    ax1.set_ylabel("Competition Score (out of 10)")
    ax1.set_title("A. Dahisar Cross-Seed Reproducibility: Seed 42 vs. Seed 69 (T12+ vs. T13+)")
    ax1.legend(loc="upper left", ncol=2, fontsize=8.0)

    # Panel B: Paired frame-level outcome agreement across all 500 identical Dahisar frames
    p12, p13 = seed_cmp["paired"]["t12"], seed_cmp["paired"]["t13"]
    mc42, mc69 = seed_cmp["mcnemar"]["seed42"], seed_cmp["mcnemar"]["seed69"]
    cats = [
        "Both Correct\n(Seed42 & Seed69)",
        "Both No-Match\n(Seed42 & Seed69)",
        "Flip Correct ↔ No-Match",
        "Wrong Answer\n(Either Seed)",
    ]
    def counts(p):
        tr = p["transitions"]
        bc = tr.get("correct->correct", 0)
        bn = tr.get("no_match->no_match", 0)
        fl = tr.get("correct->no_match", 0) + tr.get("no_match->correct", 0)
        wr = sum(v for k, v in tr.items() if "wrong" in k)
        return [bc, bn, fl, wr]

    y = np.arange(len(cats))
    h = 0.34
    c12, c13 = counts(p12), counts(p13)
    b12 = ax2.barh(y - h / 2, c12, h, label=f"T12+ (Same: {p12['same_pct']}%)", color="#2563eb", alpha=0.88)
    b13 = ax2.barh(y + h / 2, c13, h, label=f"T13+ (Same: {p13['same_pct']}%, 0 Wrong!)", color="#059669", alpha=0.92)
    for bars in (b12, b13):
        for bar in bars:
            v = int(bar.get_width())
            ax2.text(v + 5, bar.get_y() + bar.get_height() / 2, f"{v}", va="center", fontsize=8.2, fontweight="bold")
    ax2.set_yticks(y)
    ax2.set_yticklabels(cats, fontsize=8.3)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 420)
    ax2.set_xlabel("Frames (out of 500 identical Dahisar frames, 4.6 km shifted priors)")
    ax2.set_title("B. Paired Frame-Level Stability & Exact McNemar Lift")
    ax2.legend(loc="lower right", fontsize=8.1)
    ax2.text(
        180, 2.35,
        f"Paired T13+ vs T12+ Lift:\n"
        f"• Seed 42: +{mc42['gained']} / -{mc42['lost']} (Net +{mc42['net']}, p={mc42['p_exact']:.1e})\n"
        f"• Seed 69: +{mc69['gained']} / -{mc69['lost']} (Net +{mc69['net']}, p={mc69['p_exact']:.1e})",
        fontsize=7.8, color="#065f46", fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.38", fc="#ecfdf5", ec="#6ee7b7"),
    )
    fig.tight_layout()
    return fig_to_b64(fig)


def render_altitude_table(summaries: dict, target_n: int, bands_order: list) -> str:
    s11, s12, s13 = summaries.get("t11"), summaries.get("t12"), summaries.get("t13")
    if not any([s11, s12, s13]):
        return "<p><em>Waiting for data...</em></p>"
    ref = s13 or s12 or s11
    rows_html = []
    for b in bands_order:
        if b not in ref["bands"]:
            continue
        is_bold = b in ("cum_<200", "ge_200", "ALL")
        tr_cls = ' class="highlight-row"' if is_bold else ""
        n_b = ref["bands"][b]["n"]

        def cell(s):
            if not s or b not in s["bands"]:
                return "—"
            v = s["bands"][b]
            w_cls = " style='color:#dc2626;font-weight:700;'" if v["wrong_n"] > 0 else ""
            return f"<strong>{v['pts_out_of_10']:.2f}</strong> ({v['avail_pct']:.1f}%, <span{w_cls}>{v['wrong_n']}W</span>)"

        v13 = s13["bands"][b] if (s13 and b in s13["bands"]) else None
        if v13:
            r = v13["recall"]
            med = f"{v13['med_err_m']:.2f} m" if v13["med_err_m"] is not None else "—"
            lat = f"{v13['mean_s']:.2f}s / {v13['orin_fine_mean_s']:.2f}s"
            rfun = f"{r['caevl_128']:.0f} / {r['dsmac_all']:.0f} / {r['union']:.0f} / {r['pool']:.0f} / {r['rerank_topk']:.0f} / {r['s1_pass']:.0f}"
        else:
            med, lat, rfun = "—", "—", "—"

        lbl_map = {"cum_<200": "< 200 m (Cumulative)", "ge_200": ">= 200 m (Cumulative)", "ALL": f"ALL (n={ref['n_done']}/{target_n})"}
        bl = lbl_map.get(b, f"{b} m")
        rows_html.append(
            f"<tr{tr_cls}><td>{html.escape(bl)}</td><td>{n_b}</td>"
            f"<td>{cell(s11)}</td><td>{cell(s12)}</td><td>{cell(s13)}</td>"
            f"<td>{med}</td><td>{lat}</td><td class='mono'>{rfun}</td></tr>"
        )
    return (
        "<table><thead><tr>"
        "<th>Altitude Band</th><th>n</th><th>T11+ Pts/10 (Avail, W)</th><th>T12+ Pts/10 (Avail, W)</th>"
        "<th>T13+ Pts/10 (Avail, W)</th><th>T13+ Med Err</th><th>T13+ GPU / Orin Fine</th>"
        "<th>T13+ Recall % (C / D / U / Pool / RR / S1)</th>"
        "</tr></thead><tbody>" + "\n".join(rows_html) + "</tbody></table>"
    )


def render_seed_table(seed_cmp: dict) -> str:
    if not seed_cmp:
        return ""
    s = seed_cmp["summary"]
    rows = []
    for sp, sp_lbl in [("tune100", "Dahisar tune100 (100)"), ("test400", "Dahisar test400 (400)"), ("all500", "Combined ALL 500")]:
        for bd, bd_lbl in [("all", "ALL"), ("lt200", "< 200 m"), ("ge200", ">= 200 m")]:
            t12_42 = s[sp][bd]["t12"]["seed42"]
            t12_69 = s[sp][bd]["t12"]["seed69"]
            t13_42 = s[sp][bd]["t13"]["seed42"]
            t13_69 = s[sp][bd]["t13"]["seed69"]
            g42 = t13_42["pts_out_of_10"] - t12_42["pts_out_of_10"]
            g69 = t13_69["pts_out_of_10"] - t12_69["pts_out_of_10"]
            d13 = t13_69["pts_out_of_10"] - t13_42["pts_out_of_10"]
            tr_cls = ' class="highlight-row"' if bd == "all" else ""
            rows.append(
                f"<tr{tr_cls}><td>{sp_lbl} — {bd_lbl}</td><td>{t13_42['n']}</td>"
                f"<td>{t12_42['pts_out_of_10']:.2f} ({t12_42['avail_pct']:.1f}%, {t12_42['wrong_n']}W)</td>"
                f"<td>{t12_69['pts_out_of_10']:.2f} ({t12_69['avail_pct']:.1f}%, {t12_69['wrong_n']}W)</td>"
                f"<td><strong>{t13_42['pts_out_of_10']:.2f}</strong> ({t13_42['avail_pct']:.1f}%, {t13_42['wrong_n']}W)</td>"
                f"<td><strong>{t13_69['pts_out_of_10']:.2f}</strong> ({t13_69['avail_pct']:.1f}%, {t13_69['wrong_n']}W)</td>"
                f"<td class='mono'>{d13:+.2f}/10</td>"
                f"<td class='mono' style='color:#166534;font-weight:700;'>+{g42:.2f} / +{g69:.2f}</td></tr>"
            )
    return (
        "<table><thead><tr>"
        "<th>Split &amp; Band</th><th>n</th>"
        "<th>T12+ Seed 42</th><th>T12+ Seed 69</th>"
        "<th>T13+ Seed 42</th><th>T13+ Seed 69</th>"
        "<th>T13+ Δ (69−42)</th><th>T13+ Gain vs T12+ (S42 / S69)</th>"
        "</tr></thead><tbody>" + "\n".join(rows) + "</tbody></table>"
    )


def render_stagewise_latency_table(summary: dict, title: str) -> str:
    if not summary:
        return f"<div class='card'><h4>{html.escape(title)}</h4><p><em>Pending stagewise latency data...</em></p></div>"
    b_all = summary["bands"].get("ALL", {})
    b_lt2 = summary["bands"].get("cum_<200", {})
    b_ge2 = summary["bands"].get("ge_200", {})
    sl_all = b_all.get("stage_latencies_s") or {}
    sl_lt2 = b_lt2.get("stage_latencies_s") or {}
    sl_ge2 = b_ge2.get("stage_latencies_s") or {}
    keys = sorted(set(sl_all.keys()) | set(sl_lt2.keys()) | set(sl_ge2.keys()))
    if not keys:
        return (
            f"<div class='card'><h4>{html.escape(title)} (n={summary['n_done']})</h4>"
            f"<p>Total mean=<strong>{b_all.get('mean_s',0):.2f}s</strong>, p95=<strong>{b_all.get('p95_s',0):.2f}s</strong></p></div>"
        )
    rows = []
    for k in keys:
        sa = sl_all.get(k, {})
        sl = sl_lt2.get(k, {})
        sg = sl_ge2.get(k, {})
        rows.append(
            f"<tr><td class='mono'>{html.escape(k)}</td>"
            f"<td>{sa.get('mean_all_s',0):.3f}s</td><td>{sa.get('p50_all_s',0):.3f}s</td>"
            f"<td>{sa.get('p95_all_s',0):.3f}s</td><td>{sa.get('max_s',0):.3f}s</td>"
            f"<td>{sl.get('mean_all_s',0):.3f}s</td><td>{sg.get('mean_all_s',0):.3f}s</td>"
            f"<td>{sa.get('n_active',0)}/{b_all.get('n',0)}</td></tr>"
        )
    rows.append(
        f"<tr class='highlight-row'><td><strong>TOTAL END-TO-END</strong></td>"
        f"<td><strong>{b_all.get('mean_s',0):.3f}s</strong></td><td><strong>{b_all.get('p50_s',0):.3f}s</strong></td>"
        f"<td><strong>{b_all.get('p95_s',0):.3f}s</strong></td><td><strong>{b_all.get('max_s',0):.3f}s</strong></td>"
        f"<td><strong>{b_lt2.get('mean_s',0):.3f}s</strong></td><td><strong>{b_ge2.get('mean_s',0):.3f}s</strong></td>"
        f"<td>&ge;29.5s: {b_all.get('hard_deadline_n',0)}</td></tr>"
    )
    return (
        f"<h4>{html.escape(title)} (n={summary['n_done']})</h4>"
        "<table><thead><tr>"
        "<th>Stage</th><th>Mean (ALL)</th><th>p50 (ALL)</th><th>p95 (ALL)</th><th>Max</th>"
        "<th>Mean (&lt;200m)</th><th>Mean (&ge;200m)</th><th>Active Frames</th>"
        "</tr></thead><tbody>" + "\n".join(rows) + "</tbody></table>"
        "<div class='table-exp'><strong>Table explanation:</strong> Exact measured stagewise wall-clock latencies recorded from <code>Localiser.info['tl']</code>, split by overall percentiles and altitude regime (<code>&lt; 200 m</code> vs. <code>&ge; 200 m</code>).</div>"
    )


def render_gantt_8grid(gantt_dir: Path) -> str:
    mpath = gantt_dir / "manifest.json"
    if not mpath.exists():
        return "<p><em>8-chart Gantt matrix not yet generated.</em></p>"
    man = json.loads(mpath.read_text())
    order = [
        ("pokhran_correct_ge200", "+ Pokhran Correct Tile (&ge; 200 m)", "green"),
        ("pokhran_correct_lt200", "+ Pokhran Correct Tile (&lt; 200 m)", "green"),
        ("pokhran_wrong_ge200",   "- Pokhran Wrong / Missed Tile (&ge; 200 m)", "red"),
        ("pokhran_wrong_lt200",   "- Pokhran Wrong / Missed Tile (&lt; 200 m)", "red"),
        ("dahisar_correct_ge200", "+ Dahisar Correct Tile (&ge; 200 m)", "green"),
        ("dahisar_correct_lt200", "+ Dahisar Correct Tile (&lt; 200 m)", "green"),
        ("dahisar_wrong_ge200",   "- Dahisar Wrong / Missed Tile (&ge; 200 m)", "red"),
        ("dahisar_wrong_lt200",   "- Dahisar Wrong / Missed Tile (&lt; 200 m)", "red"),
    ]
    blocks = []
    for key, hdr, tone in order:
        item = man.get(key)
        if not item or not item.get("png"):
            continue
        p = Path(item["png"])
        if not p.exists():
            continue
        b64 = file_to_b64(p)
        diff_cls = "git-add" if tone == "green" else "git-del"
        pill_cls = "pill-green" if tone == "green" else "pill-red"
        extra_banner = ""
        if key == "pokhran_wrong_lt200":
            extra_banner = (
                "<div class='git-add-inline'><strong>+ ZERO WRONG / ZERO MISSED ON T13+ (Pokhran &lt; 200 m):</strong> "
                "T13+ solved <strong>61/61 (100.0%, 0 W)</strong> across both stratified Pokhran tune100 (12/12) and test400 (49/49)! "
                "Shown below is a <code>T11+</code> baseline miss (<code>ba428765c8</code>, 112 m, <code>COARSE_MISS_ALL</code>) that T13+ completely eliminated.</div>"
            )
        err_str = f"err {item['err_m']:.1f} m" if item.get("err_m") is not None and item["status"] == "match" else item["gt_fate"]
        blocks.append(f"""
        <div class="gantt-card {diff_cls}">
          <div class="gantt-hdr">
            <span class="pill {pill_cls}">{hdr}</span>
            <span class="mono">{item['frame_id'][:10]} &bull; alt {item['alt']:.1f} m &bull; {item['total_s']:.2f} s &bull; {item['status']} ({err_str})</span>
          </div>
          {extra_banner}
          <div class="fig" style="margin:10px 0 4px;">
            <img src="data:image/png;base64,{b64}" alt="{html.escape(item['label'])}">
          </div>
          <div class="cap" style="font-size:0.82rem;color:#334155;"><strong>Hardware:</strong> {html.escape(item['hw'])}</div>
        </div>""")
    return "\n".join(blocks)


def build_html(data_dir: Path, dsmac_png: Path, out_html: Path, jetson_dir: Path = None, gantt_dir: Path = None, seed69_dir: Path = None):
    ttest = load_json(data_dir / "param_bagging_ttest_report.json")
    dah_tune = {t: load_json(data_dir / f"summary_tune100_{t}.json") for t in ("t11", "t12", "t13")}
    dah_test = {t: load_json(data_dir / f"summary_test400_{t}.json") for t in ("t11", "t12", "t13")}
    pok_tune_full = {
        t: enrich_high_alt_bands(load_json(data_dir / f"summary_pokhran_tune100_{t}.json"), data_dir / f"frames_pokhran_tune100_{t}.jsonl")
        for t in ("t11", "t12", "t13")
    }
    pok_test_full = {
        t: enrich_high_alt_bands(load_json(data_dir / f"summary_pokhran_test400_{t}.json"), data_dir / f"frames_pokhran_test400_{t}.jsonl")
        for t in ("t11", "t12", "t13")
    }
    pok_tune = {t: load_json(data_dir / f"summary_tune100_lt400_{t}.json") for t in ("t11", "t12", "t13")}
    pok_test = {t: load_json(data_dir / f"summary_test400_lt400_{t}.json") for t in ("t11", "t12", "t13")}

    seed_cmp = compute_seed_comparison(data_dir, seed69_dir) if seed69_dir else None

    jet_pok_sw = load_json(jetson_dir / "pokhran_stagewise/summary_pokhran_tune100_t13.json") if jetson_dir else None
    jet_pok_p1 = load_json(jetson_dir / "pokhran/summary_pokhran_tune100_t13.json") if jetson_dir else None
    jet_dah = load_json(jetson_dir / "dahisar/summary_dahisar_tune100_t13.json") if jetson_dir else None

    all_final = (
        all(dah_test[t] and dah_test[t]["n_done"] >= 400 for t in ("t11", "t12", "t13"))
        and all(pok_test_full[t] and pok_test_full[t]["n_done"] >= 400 for t in ("t11", "t12", "t13"))
        and (jet_dah is not None and jet_dah["n_done"] >= 100)
        and (jet_pok_sw is not None and jet_pok_sw["n_done"] >= 100)
    )
    status_badge = (
        '<span class="badge badge-green">FINAL — ALL RUNS 100% COMPLETE (GPU + MULTI-SEED + JETSON 15W)</span>'
        if all_final
        else '<span class="badge badge-amber">IN PROGRESS</span>'
    )

    bands_dah = ["<125", "125-175", "175-200", "cum_<200", "200-250", "250-300", "300-350", "350-400", "ge_200", "ALL"]
    bands_pok_full = ["<125", "125-175", "175-200", "cum_<200", "200-250", "250-300", "300-350", "350-400", "400-500", "500-1000", ">=1000", "ge_200", "ALL"]
    bands_pok_chart = ["<125", "125-175", "175-200", "200-250", "250-300", "300-350", "350-400", "400-500", "500-1000", ">=1000"]

    fig1_b64 = make_fig_oracle()
    fig2_b64 = file_to_b64(dsmac_png) if dsmac_png.exists() else ""
    fig3_b64 = make_fig_stack()
    fig4_b64 = make_fig_ttest(ttest) if ttest else ""
    fig5_tune_b64 = make_fig_tier_comparison(dah_tune, "Dahisar tune100 (100/100 FINAL)")
    fig5_test_b64 = make_fig_tier_comparison(dah_test, f"Dahisar test400 ({dah_test['t13']['n_done']}/400 FINAL)")
    fig5_pok_b64 = make_fig_tier_comparison(pok_test, f"Pokhran <400m test ({pok_test['t13']['n_done']}/115 FINAL)")
    fig5_pok_full_b64 = make_fig_tier_comparison(
        pok_test_full,
        f"Pokhran FULL test400 ({pok_test_full['t13']['n_done']}/400 FINAL)",
        band_list=bands_pok_chart,
        funnel_band="ALL",
        funnel_label="ALL 400",
    )
    fig5_seed_b64 = make_fig_seed_comparison(seed_cmp) if seed_cmp else ""
    gantt_8_html = render_gantt_8grid(gantt_dir) if gantt_dir else ""

    param_docs = {
        "dsmac_min_gsd": ("Minimum map resolution (m/px) for edge search", "Universal (p=1.0) — freeze 2.0/1.6 m/px below 200 m"),
        "fine_verify_min_inl": ("Minimum 3D PnP inliers to accept match", "Universal (p=1.0) — freeze 100"),
        "fine_verify_max_reproj": ("Max median 3D reprojection error (px)", "Universal (p=1.0) — freeze 1.4 px"),
        "canny_lo": ("Low edge threshold for neural encoder input", "Universal (p=0.59) — freeze ~55"),
        "qmean_cross_cos": ("Cosine alignment of Pokhran vs Dahisar query means", "Near-orthogonal (-0.048)! Never transfer query_mean across sites"),
        "qmean_norm": ("Tightness of drone fingerprints around site mean", "Sensor bias — use map-only centring or online test-time mean"),
        "centring_alpha": ("Strength of average-fingerprint subtraction", "Generalizes >= 200 m (p=0.35); estimate from map tile cosine crowding"),
        "b3_before_caevl": ("Run edge search before neural retrieval (0/1)", "Measure synthetic edge-correlation Peak-to-Sidelobe Ratio (PSR)"),
        "b2_sweep_k": ("Scale/angle sweeps in map-wide edge search", "Measure DEM height variance & jitter sensitivity (or fix 9 < 200 m)"),
        "dsmac_interleave_k": ("Number of edge-search peaks mixed into pool", "Measure how many synthetic neural misses edge search rescues"),
        "rerank_w_cos": ("Weight on neural cosine score in reranker", "Near zero on both sites; safely freeze 0.0 below 200 m"),
        "rerank_w_cfog": ("Weight on dense edge-orientation matching (CFOG)", "Set from synthetic contrast-inverted true-vs-distractor margin [0.25–0.75]"),
        "rerank_w_rift": ("Weight on phase-congruency matching (RIFT)", "Set from synthetic blurred/inverted true-vs-distractor margin [0.25–0.75]"),
        "fine_s1_thr": ("Stage-1 minimum keypoint inliers to stop early", "Generalizes >= 200 m (p=1.0); calibrate < 200 m on wrong look-alike tiles"),
        "fine_verify_min_occ": ("Min fraction of image covered by matched points", "Generalizes >= 200 m (p=1.0); calibrate < 200 m on wrong tiles + map density"),
        "fine_verify_alt_rel_tol": ("Allowed % gap between solved & reported altitude", "Tiny shift (0.10–0.13); freeze conservative constant ~0.12–0.15"),
    }

    ttest_rows = []
    if ttest:
        ge2_map = {r["param"]: r for r in ttest["ge_200m"]["params"]}
        for r in ttest["all_100"]["params"]:
            k = r["param"]
            rg = ge2_map[k]
            role, sat_est = param_docs.get(k, ("—", "—"))
            v_html = ('<span class="pill pill-green">Generalizes</span>' if r["p_welch"] >= 0.05
                      else ('<span class="pill pill-amber">Altitude-driven (OK &ge;200m)</span>' if rg["p_welch"] >= 0.05
                            else '<span class="pill pill-red">Terrain / Sensor</span>'))
            ttest_rows.append(
                f"<tr><td class='mono'>{k}</td><td>{role}</td>"
                f"<td>{r['pokhran_mean']:.3f} vs {r['dahisar_mean']:.3f}</td>"
                f"<td>{rg['pokhran_mean']:.3f} vs {rg['dahisar_mean']:.3f}</td>"
                f"<td>{r['p_welch']:.4g} / {rg['p_welch']:.4g}</td>"
                f"<td>{v_html}</td><td>{sat_est}</td></tr>"
            )

    t11_e = dah_test["t11"]["bands"]["ALL"]
    t12_e = dah_test["t12"]["bands"]["ALL"]
    t13_e = dah_test["t13"]["bands"]["ALL"]
    t13_e_lt2 = dah_test["t13"]["bands"]["cum_<200"]
    t12_e_lt2 = dah_test["t12"]["bands"]["cum_<200"]
    pok_f11 = pok_test_full["t11"]["bands"]["ALL"]
    pok_f12 = pok_test_full["t12"]["bands"]["ALL"]
    pok_f13 = pok_test_full["t13"]["bands"]["ALL"]
    pok_f13_lt2 = pok_test_full["t13"]["bands"]["cum_<200"]

    s69_t13_test = seed_cmp["summary"]["test400"]["all"]["t13"]["seed69"] if seed_cmp else None
    s69_mc = seed_cmp["mcnemar"]["seed69"] if seed_cmp else None

    now_ist = datetime.datetime.now().strftime("%Y-%m-%d %H:%M IST")

    jetson_blocks = []
    for lbl, jd, tgt in [
        ("Dahisar Stratified tune100 (Jetson Orin NX 15W, sm_87 CUDA — FINAL 100/100)", jet_dah, 100),
        ("Pokhran Stratified tune100 (Jetson Orin NX 15W, sm_87 CUDA — Stagewise Pass 2 FINAL 100/100)", jet_pok_sw, 100),
        ("Pokhran Stratified tune100 (Jetson Orin NX 15W, sm_87 CUDA — Pass 1 FINAL 100/100)", jet_pok_p1, 100),
    ]:
        if jd:
            ba = jd["bands"]["ALL"]
            b2 = jd["bands"].get("cum_<200")
            bg = jd["bands"].get("ge_200")
            lt_str = f" | &lt;200 m: <strong>{b2['correct_n']}/{b2['n']} ({b2['correct_pct']}%, {b2['pts_out_of_10']:.2f}/10, mean {b2['mean_s']:.2f}s)</strong>" if b2 else ""
            ge_str = f" | &ge;200 m: <strong>{bg['correct_n']}/{bg['n']} ({bg['correct_pct']}%, {bg['pts_out_of_10']:.2f}/10, mean {bg['mean_s']:.2f}s)</strong>" if bg else ""
            jetson_blocks.append(
                f"<div class='card git-add'><h4>+ {lbl} — {jd['n_done']}/{tgt} frames</h4>"
                f"<p><strong>ALL:</strong> {ba['points']:.1f}/{ba['max_points']} (<strong>{ba['pts_out_of_10']:.2f}/10</strong>), "
                f"Avail {ba['avail_pct']}%, Wrong={ba['wrong_n']}, Med Err={ba['med_err_m']} m, "
                f"<strong>Live 15W Mean={ba['mean_s']:.2f}s, p95={ba['p95_s']:.2f}s</strong>{lt_str}{ge_str}</p></div>"
            )

    seed69_section_html = ""
    if seed_cmp:
        p12, p13 = seed_cmp["paired"]["t12"], seed_cmp["paired"]["t13"]
        mc42, mc69 = seed_cmp["mcnemar"]["seed42"], seed_cmp["mcnemar"]["seed69"]
        seed69_section_html = f"""
  <h3>6E. Multi-Seed Reproducibility Audit: Dahisar Seed 42 vs. Independent Seed 69 (T12+ &amp; T13+, 1,000 Runs — FINAL)</h3>
  <div class="git-add">
    <div class="gantt-hdr">
      <span class="pill pill-green">+ NEW SECTION 6E: INDEPENDENT SEED-69 VERIFICATION (100/100 + 400/400 FINAL)</span>
      <span class="mono">test400 T13+: 7.28 (S42) vs 7.30 (S69) &bull; 0 Wrong across 1,000 T13+ evals &bull; McNemar p=1.87e-13</span>
    </div>
    <p style="margin:6px 0 8px;font-size:0.9rem;">
      To confirm that Dahisar's T13+ gains are not a split or search-prior fluke, we generated a fresh altitude-stratified
      <code>seed = 69</code> split (only <strong>{seed_cmp['tune_overlap_n']}/100</strong> tune frames overlapping Seed 42),
      re-perturbed every frame's &le; 5 km search prior independently (median shift <strong>4,648 m</strong> from Seed 42),
      and set runtime <code>SEED = 69</code>. Across all 500 identical Dahisar frames, T13+ agreed on
      <strong>{p13['same_n']}/{p13['n']} ({p13['same_pct']}%)</strong> outcome classes (median error difference <strong>{p13['err_diff_med_m']:.2f} m</strong>)
      with <strong>0 wrong answers</strong> on both seeds (vs. 3 wrong on Seed 42 and 2 wrong on Seed 69 for T12+).
    </p>
    <div class="fig" style="margin:8px 0 4px;"><img src="data:image/png;base64,{fig5_seed_b64}" alt="Dahisar Seed 42 vs Seed 69 reproducibility"></div>
    <div class="cap"><strong>Figure 5E (FINAL):</strong> Side-by-side Seed 42 vs. Seed 69 scores on Dahisar (Left) and paired frame-level stability across all 500 frames with exact McNemar p-values (Right).</div>
  </div>
  {render_seed_table(seed_cmp)}
  <div class="table-exp"><strong>Table explanation:</strong> Direct Seed 42 vs. Seed 69 comparison for T12+ and T13+ across Dahisar <code>tune100</code>, held-out <code>test400</code>, and combined <code>500</code> frames. Held-out <code>test400</code> T13+ is virtually identical (<strong>7.28/10</strong> vs. <strong>7.30/10</strong>, <code>+0.02/10</code>, <strong>0 wrong on both seeds</strong>), and paired T13+ vs. T12+ gains are statistically decisive on both seeds (<code>+{mc42['net']}</code> frames, <code>p = {mc42['p_exact']:.2e}</code> on Seed 42; <code>+{mc69['net']}</code> frames, <code>p = {mc69['p_exact']:.2e}</code> on Seed 69).</div>
"""

    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SocialDivine: T11+ to T13+ Engineering Journey, Full Results, Multi-Seed Audit &amp; Candidate Gantts</title>
<style>
  :root {{
    --bg: #f8fafc; --card: #ffffff; --ink: #0f172a; --muted: #475569;
    --line: #e2e8f0; --blue: #1d4ed8; --teal: #0284c7; --green: #16a34a;
    --amber: #d97706; --red: #dc2626;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
         background: var(--bg); color: var(--ink); line-height: 1.55; }}
  .wrap {{ max-width: 1340px; margin: 0 auto; padding: 24px 20px 64px; }}
  header {{ background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 60%, #0369a1 100%);
            color: #fff; padding: 30px 28px; border-radius: 16px; margin-bottom: 20px; }}
  header h1 {{ margin: 0 0 8px; font-size: 1.82rem; }}
  header p {{ margin: 4px 0; color: #dbeafe; max-width: 1020px; }}
  .nav {{ display: flex; flex-wrap: wrap; gap: 8px; margin: 14px 0 22px; position: sticky; top: 0;
          background: rgba(248,250,252,0.96); backdrop-filter: blur(6px); padding: 10px 0; z-index: 20; border-bottom: 1px solid var(--line); }}
  .nav a {{ text-decoration: none; font-size: 0.85rem; font-weight: 600; color: #1e3a8a;
            background: #eff6ff; border: 1px solid #bfdbfe; padding: 6px 12px; border-radius: 999px; }}
  .nav a.nav-updated {{ background: #fef2f2; color: #991b1b; border-color: #dc2626; }}
  .nav a:hover {{ filter: brightness(0.95); }}
  /* Git-diff red border around updated/new sections + green/red highlights */
  .section-updated {{ border: 2.5px solid #dc2626 !important; box-shadow: 0 0 0 4px rgba(220,38,38,0.09) !important; position: relative; }}
  .diff-ribbon {{ display: flex; flex-wrap: wrap; align-items: center; gap: 8px; background: #fef2f2;
                  border-bottom: 1px solid #fecaca; margin: -24px -26px 16px; padding: 8px 20px; border-radius: 11px 11px 0 0; font-size: 0.82rem; font-weight: 700; }}
  .diff-old {{ background: #fee2e2; color: #991b1b; padding: 2px 8px; border-radius: 6px; text-decoration: line-through; }}
  .diff-new {{ background: #dcfce7; color: #166534; padding: 2px 8px; border-radius: 6px; }}
  .git-add {{ background: #f0fdf4 !important; border: 2px solid #16a34a !important; border-left: 7px solid #16a34a !important; border-radius: 10px; padding: 14px 16px; margin: 14px 0; }}
  .git-del {{ background: #fef2f2 !important; border: 2px solid #dc2626 !important; border-left: 7px solid #dc2626 !important; border-radius: 10px; padding: 14px 16px; margin: 14px 0; }}
  .git-add-inline {{ background: #dcfce7; border: 1px solid #86efac; color: #166534; padding: 8px 12px; border-radius: 8px; font-size: 0.86rem; margin: 8px 0; }}
  .gantt-hdr {{ display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; margin-bottom: 6px; }}
  .kpi-wrap {{ background: #fff; border: 2.5px solid #dc2626; box-shadow: 0 0 0 4px rgba(220,38,38,0.08); border-radius: 14px; padding: 16px 20px 18px; margin: 16px 0 24px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 14px; margin-top: 10px; }}
  .kpi {{ background: #f0fdf4; border: 1.5px solid #86efac; border-left: 5px solid #16a34a; border-radius: 10px; padding: 14px 16px; }}
  .kpi .lbl {{ font-size: 0.76rem; text-transform: uppercase; letter-spacing: 0.04em; color: #166534; font-weight: 700; }}
  .kpi .val {{ font-size: 1.54rem; font-weight: 800; margin: 4px 0; color: var(--ink); }}
  .kpi .sub {{ font-size: 0.81rem; color: var(--muted); }}
  section {{ background: var(--card); border: 1px solid var(--line); border-radius: 14px; padding: 24px 26px; margin-bottom: 26px; box-shadow: 0 1px 4px rgba(15,23,42,0.04); }}
  h2 {{ margin: 0 0 12px; font-size: 1.35rem; color: #0f172a; border-bottom: 2px solid #e2e8f0; padding-bottom: 8px; }}
  h3 {{ margin: 20px 0 8px; font-size: 1.06rem; color: #1e3a8a; }}
  h4 {{ margin: 0 0 6px; color: #0f172a; }}
  .card {{ background: #f8fafc; border: 1px solid var(--line); border-radius: 10px; padding: 14px 16px; margin: 10px 0; }}
  .badge {{ display: inline-block; padding: 4px 11px; border-radius: 999px; font-size: 0.76rem; font-weight: 700; letter-spacing: 0.03em; }}
  .badge-green {{ background: #dcfce7; color: #166534; }}
  .badge-amber {{ background: #fef3c7; color: #92400e; }}
  .pill {{ display: inline-block; padding: 3px 10px; border-radius: 999px; font-size: 0.78rem; font-weight: 700; white-space: nowrap; }}
  .pill-green {{ background: #dcfce7; color: #166534; border: 1px solid #86efac; }}
  .pill-amber {{ background: #fef3c7; color: #92400e; border: 1px solid #fcd34d; }}
  .pill-red {{ background: #fee2e2; color: #991b1b; border: 1px solid #fca5a5; }}
  .fig {{ text-align: center; margin: 14px 0; }}
  .fig img {{ max-width: 100%; height: auto; border: 1px solid var(--line); border-radius: 8px; background: #fff; }}
  .fig .cap {{ font-size: 0.85rem; color: var(--muted); margin-top: 6px; text-align: left; }}
  table {{ width: 100%; border-collapse: collapse; margin: 12px 0 8px; font-size: 0.84rem; }}
  th, td {{ padding: 7px 9px; border-bottom: 1px solid var(--line); text-align: left; vertical-align: top; }}
  th {{ background: #f1f5f9; font-weight: 700; color: #0f172a; }}
  tr:hover {{ background: #f8fafc; }}
  tr.highlight-row {{ background: #eff6ff; font-weight: 600; }}
  .table-exp {{ background: #f8fafc; border-left: 3px solid var(--teal); padding: 10px 14px; font-size: 0.85rem; color: #334155; margin: 0 0 16px; border-radius: 0 8px 8px 0; }}
  .mono {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.80rem; }}
  .flow {{ background: #0f172a; color: #e2e8f0; padding: 16px 18px; border-radius: 10px; overflow-x: auto; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.82rem; line-height: 1.45; }}
  .callout {{ background: #eff6ff; border: 1px solid #bfdbfe; border-radius: 10px; padding: 12px 16px; margin: 12px 0; font-size: 0.9rem; }}
  .callout-warn {{ background: #fffbeb; border: 1.5px solid #fcd34d; border-left: 5px solid #d97706; border-radius: 10px; padding: 12px 16px; margin: 14px 0; font-size: 0.88rem; }}
  @media print {{ .nav {{ display: none; }} section, .gantt-card {{ break-inside: avoid; }} }}
</style>
</head>
<body>
<div class="wrap">

<header>
  <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px;">
    <h1>SocialDivine UAV Thermal-to-Satellite Localization: T11+ &rarr; T13+ Full Report</h1>
    {status_badge}
  </div>
  <p>Complete engineering record from <strong>T11+</strong> &rarr; <strong>T12+</strong> &rarr; <strong>T13+</strong> (default): oracle diagnosis, Jetson Orin NX 15W cuFFT cliff discovery, stacked ablations, Welch t-test generalization, <strong>100% finalized</strong> Dahisar (500 + 500 multi-seed) &amp; Pokhran FULL (500) stratified benchmarks, live Jetson 15W stagewise latencies, and the refreshed <strong>8-chart candidate-level Gantt matrix</strong>.</p>
  <p style="font-size:0.82rem; opacity:0.88;">Branch: <code style="color:#fff;">T13_improvements</code> (<code>6065abc</code> / <code>c281d26</code>) &bull; Updated: {now_ist} &bull; <span class="diff-new">+ Green = Finalized / Added / Correct</span> &nbsp; <span class="diff-old" style="text-decoration:none;">- Red Border = Updated Section / Wrong-Missed Tile</span></p>
</header>

<div class="nav">
  <a href="#journey">1. T11 &rarr; T13 Changes</a>
  <a href="#oracle">2. Oracle Diagnosis</a>
  <a href="#dsmac">3. DSMAC &amp; cuFFT Cliff</a>
  <a href="#stack">4. Stacked Ablations</a>
  <a href="#ttest">5. Welch t-Test</a>
  <a href="#bench" class="nav-updated">6. Final T11/T12/T13 + Seed 69 ★</a>
  <a href="#jetson" class="nav-updated">7. Jetson 15W &amp; Stagewise Latency ★</a>
  <a href="#gantt8" class="nav-updated">8. 8-Chart Candidate Gantts ★</a>
</div>

<div class="kpi-wrap">
  <div style="display:flex;flex-wrap:wrap;gap:8px;align-items:center;font-size:0.82rem;font-weight:700;">
    <span style="color:#991b1b;">@@ FINALIZED EXECUTIVE KPIs (100% COMPLETE) @@</span>
    <span class="diff-old">- Old: Pokhran FULL test400 partial (50/400) &amp; Seed 42 only</span>
    <span class="diff-new">+ Now FINAL: Dahisar 500/500 (S42 + S69), Pokhran FULL 500/500 (400/400 test), Live Jetson 15W 100/100 both sites</span>
  </div>
  <div class="kpi-grid">
    <div class="kpi">
      <div class="lbl">+ Dahisar Held-Out test400 (FINAL)</div>
      <div class="val" style="color:var(--green);">{t13_e['pts_out_of_10']:.2f} / 10</div>
      <div class="sub"><strong>2,910 / 4,000</strong> (up from {t11_e['pts_out_of_10']:.2f} T11+, {t12_e['pts_out_of_10']:.2f} T12+) &bull; <strong>{t13_e['wrong_n']} wrong</strong>{f" &bull; Seed 69: <strong>{s69_t13_test['pts_out_of_10']:.2f}/10 (0W)</strong>" if s69_t13_test else ""}</div>
    </div>
    <div class="kpi">
      <div class="lbl">+ Dahisar &lt; 200 m Lift (test400)</div>
      <div class="val" style="color:var(--blue);">{t12_e_lt2['pts_out_of_10']:.2f} &rarr; {t13_e_lt2['pts_out_of_10']:.2f}</div>
      <div class="sub">Avail {t12_e_lt2['avail_pct']:.1f}% &rarr; <strong>{t13_e_lt2['avail_pct']:.1f}%</strong> ({t13_e_lt2['correct_n']}/{t13_e_lt2['n']}) &bull; <strong>0 W</strong> (was 2 W) &bull; <strong>2.3&times; faster</strong></div>
    </div>
    <div class="kpi">
      <div class="lbl">+ Pokhran FULL test400 (400/400 FINAL)</div>
      <div class="val" style="color:var(--green);">{pok_f13['pts_out_of_10']:.2f} / 10</div>
      <div class="sub"><strong>3,652.6 / 4,000</strong> (up from {pok_f11['pts_out_of_10']:.2f} T11+, exact = {pok_f12['pts_out_of_10']:.2f} T12+) &bull; <strong>100% (248/248, 0W) &lt; 1 km</strong></div>
    </div>
    <div class="kpi">
      <div class="lbl">+ Pokhran &lt; 200 m (tune+test FINAL)</div>
      <div class="val" style="color:var(--green);">{pok_f13_lt2['pts_out_of_10']:.2f} / 10</div>
      <div class="sub"><strong>61 / 61 (100.0%, 0 W)</strong> across tune (12/12) + test (49/49) &bull; <strong>100% DSMAC &amp; RR recall</strong></div>
    </div>
    <div class="kpi">
      <div class="lbl">+ Live Jetson Orin NX 15W (FINAL)</div>
      <div class="val" style="color:var(--teal);">{jet_dah['bands']['ALL']['pts_out_of_10']:.2f} / {jet_pok_sw['bands']['ALL']['pts_out_of_10']:.2f}</div>
      <div class="sub">Dahisar: <strong>11.16 s mean, 15.99 s p95, 0 W</strong> &bull; Pokhran: <strong>8.95 s mean, 18.13 s p95, 0 W</strong></div>
    </div>
  </div>
</div>

<!-- SECTION 1 -->
<section id="journey">
  <h2>1. The Engineering Journey: What Changed from T11+ to T12+ to T13+</h2>
  <p>Every upgrade from <strong>T11+</strong> to <strong>T13+</strong> solved measured physical bottlenecks without extra neural models or camera-specific calibration, while staying strictly inside the <strong>30-second Jetson Orin NX 15W</strong> frame budget.</p>
  <div class="flow">Thermal Drone Frame + Rough Prior (&le; 5 km) + Elevation Map (DEM)
        │
        ▼
  [B4: Flyable-DEM Altitude Correction] ── fixes stale takeoff-elevation bias on hilly/urban maps
        │
        ├──► Altitude &ge; 200 m (Untouched T12+ Path)
        │      • Neural Retrieval (CAEVL top-128) + Edge Search (DSMAC 3.2 m/px, 9 sweeps, 5x5 erode, 16 peaks)
        │      • Handcrafted Rerank (cos + CFOG + RIFT equal weights, 128 tiles &rarr; Top-28)
        │      • Fine Cascade: Stage-1 (DISK+LG 1.0x) &rarr; 3D Sat-on-DEM PnP Veto &rarr; Fallbacks (S2a, S2b, S2c/d, B6)
        │
        └──► Altitude &lt; 200 m (New T13+ Low-Altitude Path, commit 6065abc)
               • High-Res Edge Search: DSMAC 1.6 m/px, disc side capped &le; 7,200 px (avoids Orin cuFFT cliff!)
               • Gentle 3&times;3 Border Erosion (preserves small 50–100 px templates) + 9 scale/yaw sweeps
               • 32 DSMAC Peaks &rarr; Reranked with CFOG + RIFT only (weak neural cosine weight set to 0.0)
               • Fine Cascade: Stage-1 + 3D PnP Veto ONLY (low-yield fallbacks s2a/s2b/B6 OFF &rarr; 2.3&times; faster)</div>

  <table>
    <thead><tr><th>Pipeline Component</th><th>T11+ (Hardened Baseline)</th><th>T12+ (Modular Coarse &amp; Orientation Blocks)</th><th>T13+ (Default, Altitude-Gated &lt; 200 m)</th></tr></thead>
    <tbody>
      <tr><td><strong>Altitude / DEM Datum</strong></td><td>Raw reported altitude (AGL)</td><td><strong>+B4 Flyable-DEM correction</strong> (40 m deadband)</td><td>Same as T12+ (gates &lt; 200 m after B4)</td></tr>
      <tr><td><strong>Coarse Flat-Field</strong></td><td>Raw thermal into edge search &amp; rerank</td><td><strong>+B3 Shared flat-field glow removal</strong></td><td>Same as T12+</td></tr>
      <tr><td><strong>Map-Wide Edge Search (DSMAC)</strong></td><td>3.2 m/px, 1 sweep, no border erosion, 16 peaks</td><td><strong>+B1 5&times;5 border erosion + B2 9 scale/yaw sweeps</strong> (3.2 m/px)</td><td>&ge; 200 m: T12+ exact.<br><strong>&lt; 200 m: 1.6 m/px, capped &le; 7,200 px, 3&times;3 erosion, 32 peaks</strong></td></tr>
      <tr><td><strong>Candidate Pool &amp; Rerank</strong></td><td>128 tiles (CAEVL + 16 DSMAC), weights (1, 1, 1)</td><td>Same as T11+ (with B3 flat-field inputs)</td><td>&ge; 200 m: T12+ exact.<br><strong>&lt; 200 m: 32 DSMAC peaks, weights (0, 1, 1) [CFOG+RIFT only]</strong></td></tr>
      <tr><td><strong>Fine Matching &amp; Fallbacks</strong></td><td>Stage-1 (24) + S2a + S2b + footprint-gated S2c/d</td><td><strong>+B6 Stage-2e orientation-to-Double-Lock</strong> + B11 view carryover</td><td>&ge; 200 m: T12+ exact.<br><strong>&lt; 200 m: Stage-1 + 3D PnP Veto only (s2a/s2b/B6 OFF)</strong></td></tr>
    </tbody>
  </table>
  <div class="table-exp"><strong>Table explanation:</strong> Exact algorithmic progression from <code>T11+</code> to <code>T13+</code>. Frames at <code>&ge; 200 m</code> remain 100% bit-identical to <code>T12+</code>.</div>
</section>

<!-- SECTION 2 -->
<section id="oracle">
  <h2>2. Multi-Stage Oracle Diagnosis (dahisar_dev250, n = 250)</h2>
  <p>Passing ground-truth tiles directly to fine matching proved <strong>fine matching was already 87.0%–96.3% accurate below 200 m (0 wrong)</strong>; failure lived in DSMAC 3.2 m/px resolution collapse and the reranker's <code>-35.2%</code> neural-cosine penalty on DSMAC peaks.</p>
  <div class="fig">
    <img src="data:image/png;base64,{fig1_b64}" alt="Multi-stage oracle diagnosis">
    <div class="cap"><strong>Figure 1:</strong> Live end-to-end tiers vs. pre-fine oracles (Left) and bottom-slot rerank attribution (Right) on <code>dahisar_dev250</code>.</div>
  </div>
</section>

<!-- SECTION 3 -->
<section id="dsmac">
  <h2>3. DSMAC Resolution Sweep &amp; Jetson Orin NX 15W cuFFT Cliff</h2>
  <div class="callout">
    <strong>Jetson Orin NX 15W cuFFT 5-Smooth Cliff:</strong> Keeping <code>S_px &le; 7,200 px</code> runs <code>1.6 m/px</code> 9-sweep DSMAC in <strong>4.26 s</strong> (0 OOM). Crossing 7,200 px spikes cuFFT latency <strong>4.4&times; to 18.91 s</strong>. Capping <code>b13_dsmac_max_spx = 7200</code> locks live Jetson DSMAC tightly at <strong>4.07–4.29 s</strong> across every low-altitude frame!
  </div>
  <div class="fig">
    <img src="data:image/png;base64,{fig2_b64}" alt="DSMAC GSD sweep and Jetson cuFFT cliff">
    <div class="cap"><strong>Figure 2:</strong> 36-config GPU DSMAC sweep + live Jetson Orin NX 15W latency &amp; VRAM benchmark.</div>
  </div>
</section>

<!-- SECTION 4 -->
<section id="stack">
  <h2>4. Stacked Low-Altitude Ablation Ladder (S0 &rarr; S5d, dahisar_dev250)</h2>
  <div class="fig">
    <img src="data:image/png;base64,{fig3_b64}" alt="Stacked low-altitude ablations">
    <div class="cap"><strong>Figure 3:</strong> Incremental score gain from <code>S0</code> (5.59/10) &rarr; <code>S5c</code> (7.51/10, 0 W) and latency Pareto showing fallbacks OFF (<code>S5a</code>) cutting Orin fine time 2.5&times; (15.0 s &rarr; 6.1 s).</div>
  </div>
</section>

<!-- SECTION 5 -->
<section id="ttest">
  <h2>5. Cross-Site Generalization: Pokhran vs. Dahisar Welch t-Test (B = 50, &alpha; = 0.05)</h2>
  <div class="fig">
    <img src="data:image/png;base64,{fig4_b64}" alt="Welch t-test generalization">
    <div class="cap"><strong>Figure 4:</strong> 16-parameter Welch t-test comparing ALL 100 frames (Left) vs. altitude-matched &ge; 200 m (Right). Three parameters (<code>centring_alpha</code>, <code>fine_s1_thr</code>, <code>fine_verify_min_occ</code>) generalize identically once matched at &ge; 200 m.</div>
  </div>
  <table>
    <thead><tr><th>Parameter</th><th>Plain-English Role</th><th>ALL 100 (Pok vs Dah)</th><th>&ge; 200 m (Pok vs Dah)</th><th>p (ALL / &ge;200m)</th><th>Verdict</th><th>Satellite-Only Strategy (Zero Drone Images)</th></tr></thead>
    <tbody>{"".join(ttest_rows)}</tbody>
  </table>
  <div class="table-exp"><strong>Table explanation:</strong> Full 16-parameter generalization audit across Pokhran (desert) and Dahisar (dense urban), with concrete zero-drone-image estimation or safe-freezing strategies.</div>
</section>

<!-- SECTION 6 (UPDATED — RED GIT BORDER + FINAL FULL RESULTS + SEED 69) -->
<section id="bench" class="section-updated">
  <div class="diff-ribbon">
    <span style="color:#991b1b;">@@ SECTION 6 FINALIZED @@</span>
    <span class="diff-old">- Replaced partial Pokhran FULL test400 (50/400 live)</span>
    <span class="diff-new">+ Added FINAL Pokhran FULL test400 (400/400) + High-Alt Breakdown + Section 6E Dahisar Seed-69 Audit</span>
  </div>
  <h2>6. Head-to-Head Stratified Benchmark: T11+ vs. T12+ vs. T13+ (All Final)</h2>

  <h3>6A. Dahisar Held-Out Stratified test400 (400 / 400 Frames — FINAL)</h3>
  <div class="git-add">
    <div class="gantt-hdr"><span class="pill pill-green">+ FINAL CHART: Dahisar test400 (400/400)</span><span class="mono">T11: 4.62 &rarr; T12: 5.80 (2W) &rarr; T13: 7.28 / 10 (0W)</span></div>
    <div class="fig" style="margin:8px 0 4px;"><img src="data:image/png;base64,{fig5_test_b64}" alt="Dahisar test400 FINAL"></div>
    <div class="cap"><strong>Figure 5A (FINAL 400/400):</strong> Held-out Dahisar <code>test400</code>: <code>T13+</code> gains <strong>+590.8 pts (+1.48/10) over T12+</strong> and <strong>+1,060 pts over T11+</strong> with <strong>0 wrong answers across all 400 frames</strong>, while keeping <code>&ge; 200 m</code> at <strong>99.3% (142/143)</strong> and cutting Orin fine latency <strong>2.3&times;</strong> (11.53 s &rarr; 5.03 s).</div>
  </div>
  {render_altitude_table(dah_test, 400, bands_dah)}
  <div class="table-exp"><strong>Table explanation:</strong> Finalized held-out stratified Dahisar <code>test400</code> (400/400). Note exact generalization from <code>tune100</code> (7.30/10) to <code>test400</code> (7.28/10) with zero wrong answers on both splits (0/500).</div>

  <h3>6B. Dahisar Stratified tune100 (100 / 100 Frames — FINAL)</h3>
  <div class="fig">
    <img src="data:image/png;base64,{fig5_tune_b64}" alt="Dahisar tune100 FINAL">
    <div class="cap"><strong>Figure 5B (FINAL 100/100):</strong> Stratified Dahisar <code>tune100</code> across <code>T11+</code> (4.30), <code>T12+</code> (5.40), and <code>T13+</code> (7.30, 0 W).</div>
  </div>
  {render_altitude_table(dah_tune, 100, bands_dah)}
  <div class="table-exp"><strong>Table explanation:</strong> Finalized stratified Dahisar <code>tune100</code> (100/100).</div>

  <h3>6C. Pokhran &lt; 400 m Stratified Benchmark (tune 29/29 + test 115/115 = 144/144 — FINAL)</h3>
  <div class="git-add">
    <div class="gantt-hdr"><span class="pill pill-green">+ FINAL CHART: Pokhran &lt; 400 m test (115/115)</span><span class="mono">T11: 8.96 &rarr; T12: 10.00 &rarr; T13: 10.00 / 10 (115/115, 0W, 100% DSMAC &amp; RR)</span></div>
    <div class="fig" style="margin:8px 0 4px;"><img src="data:image/png;base64,{fig5_pok_b64}" alt="Pokhran <400m test FINAL"></div>
    <div class="cap"><strong>Figure 5C (FINAL 115/115):</strong> Held-out Pokhran <code>&lt; 400 m</code> test slice. <code>T13+</code> achieves a perfect <strong>115/115 (100.0%, 0 W)</strong>, raising <code>&lt; 200 m</code> DSMAC &amp; rerank recall from 98.0% (T12+) to <strong>100.0%</strong> while running faster than T12+.</div>
  </div>
  {render_altitude_table(pok_tune, 29, bands_dah)}
  {render_altitude_table(pok_test, 115, bands_dah)}
  <div class="table-exp"><strong>Table explanation:</strong> Finalized Pokhran <code>&lt; 400 m</code> tune (29/29) and test (115/115) confirming 100% zero regression (144/144, 0 W).</div>

  <h3>6D. Pokhran FULL Stratified (100–2,016 m AGL: tune100 100/100 + test400 400/400 = 500/500 — FINAL)</h3>
  <div class="git-add">
    <div class="gantt-hdr"><span class="pill pill-green">+ NEW FINAL CHART: Pokhran FULL test400 (400/400 COMPLETE)</span><span class="mono">T11: 8.62 &rarr; T12: 9.13 &rarr; T13: 9.13 / 10 (382/400 = 95.5%, 248/248 = 100% &lt; 1 km)</span></div>
    <div class="fig" style="margin:8px 0 4px;"><img src="data:image/png;base64,{fig5_pok_full_b64}" alt="Pokhran FULL test400 FINAL"></div>
    <div class="cap"><strong>Figure 5D (FINAL 400/400):</strong> Full-altitude held-out Pokhran <code>test400</code> (100–2,016 m AGL). <code>T13+</code> scores a perfect <strong>248/248 (100.0%, 0 W)</strong> across every single altitude band below 1,000 m, matches <code>T12+</code> bit-for-bit above 200 m (<code>3,652.6/4,000</code>, <code>9.13/10</code>), and beats <code>T11+</code> by <strong>+205.5 pts</strong> (<code>8.62 &rarr; 9.13</code>) while running faster than <code>T12+</code> (Orin fine <code>4.48 s</code> vs. <code>4.54 s</code>). The single <code>T12+/T13+</code> wrong frame (<code>4235774c71</code>) is a borderline <code>134.1 m</code> error at <code>1,858 m</code> altitude (inherited unchanged from T12+).</div>
  </div>
  {render_altitude_table(pok_tune_full, 100, bands_pok_full)}
  {render_altitude_table(pok_test_full, 400, bands_pok_full)}
  <div class="table-exp"><strong>Table explanation:</strong> Complete full-altitude Pokhran stratified splits (<code>tune100</code> 100/100 and <code>test400</code> 400/400, including explicit <code>400-500 m</code>, <code>500-1000 m</code>, and <code>&ge; 1000 m</code> rows). Every single altitude band below 1,000 m is <strong>100.0% solved with 0 wrong</strong> on <code>T13+</code>; all remaining abstentions occur strictly at ultra-high altitude (<code>&ge; 1,000 m</code>).</div>

  {seed69_section_html}
</section>

<!-- SECTION 7 (UPDATED — RED GIT BORDER + FINAL 100/100 STAGEWISE TABLES + 0023e3b1c5 AUDIT) -->
<section id="jetson" class="section-updated">
  <div class="diff-ribbon">
    <span style="color:#991b1b;">@@ SECTION 7 FINALIZED @@</span>
    <span class="diff-old">- Old: Pokhran Stagewise Pass 2 incomplete</span>
    <span class="diff-new">+ Now FINAL 100/100 on BOTH Dahisar &amp; Pokhran Stagewise + 0023e3b1c5 NVMe Stall Root-Cause Audit</span>
  </div>
  <h2>7. Live Jetson Orin NX 15W Verification &amp; Exact Stagewise Latency Breakdown</h2>
  <p>Measured live at <code>NV Power Mode: 15W</code> with all 5 <code>_sdk_sm87.so</code> CUDA kernels active and <code>DEADLINE_S = 29.0 s</code> / <code>HARD_DEADLINE_S = 29.5 s</code>.</p>
  {"".join(jetson_blocks)}
  <div class="callout-warn">
    <strong>Root-Cause Audit of the Single Pokhran Pass-2 &gt; 29.5 s Frame (<code>0023e3b1c5</code>, alt 1,634.7 m):</strong>
    Only <strong>1 / 100</strong> Pokhran frames exceeded <code>29.5 s</code> on Pass 2 (<code>31.93 s</code>, <code>dsmac = 31.31 s</code>), whereas Pass 1 ran the exact same frame in <strong>28.35 s</strong> (<code>dsmac = 0.39 s</code>) and fresh live cold/warm repros on Jetson ran DSMAC in <strong>0.384 s cold / 0.224 s warm</strong> (total <strong>28.85 s / 28.32 s</strong>, <code>diag_slow_reads = []</code>). All 439 Pokhran &ge; 200 m frames have <code>FFT &le; 4,320</code> (<code>dsmac &le; 1.79 s</code>, zero cuFFT cliff). The Pass-2 spike was a transient DRAM-less NVMe page-cache stall because <code>PYRAMID_IN_RAM = False</code>; bounded coarse-first pyramid preloading + passing <code>deadline</code> inside DSMAC eliminates it permanently.
  </div>
  <h3>Exact Stagewise Wall-Clock Latencies (Live Jetson Orin NX 15W — Both 100/100 FINAL)</h3>
  {render_stagewise_latency_table(jet_dah, "Jetson Orin NX 15W — Dahisar Stratified tune100 (T13+, FINAL 100/100)")}
  {render_stagewise_latency_table(jet_pok_sw, "Jetson Orin NX 15W — Pokhran Stratified tune100 (T13+, Stagewise Pass 2 FINAL 100/100)")}
</section>

<!-- SECTION 8 (REFRESHED — RED GIT BORDER + 8 GREEN/RED GANTT CARDS FROM FINAL 100/100 RUNS) -->
<section id="gantt8" class="section-updated">
  <div class="diff-ribbon">
    <span style="color:#991b1b;">@@ SECTION 8 REFRESHED FROM FINAL 100/100 JETSON RUNS @@</span>
    <span class="diff-new">+ Green Cards = Correct Tiles (&ge;200m &amp; &lt;200m)</span>
    <span class="diff-old" style="text-decoration:none;">- Red Cards = Wrong / Missed Tiles (&ge;200m &amp; &lt;200m)</span>
  </div>
  <h2>8. Exact Candidate-Level Stage Gantt Charts: Pokhran &amp; Dahisar (Correct vs. Wrong/Missed &times; &ge; 200 m / &lt; 200 m)</h2>
  <p>Each chart below uses the exact measured per-stage timeline style of <code>T13/result/plots/jetson_dahisar_worst_gantt</code> on live <strong>Jetson Orin NX 15W</strong>, displaying every individual candidate try (<code>C00–C27</code>), ground-truth tile markers (<code>&#9733;</code>), inline 3D PnP verify/veto events, and remaining budget margin up to <code>DEADLINE_S = 29 s</code> / <code>spec 30 s</code>. Refreshed from the completed <strong>100/100</strong> Pokhran &amp; Dahisar stagewise runs (showing full fine-cascade miss <code>2d6804f69a</code> instead of the transient Pass-2 NVMe stall).</p>
  {gantt_8_html}
</section>

</div>
</body>
</html>
"""
    out_html.write_text(doc, encoding="utf-8")
    print(f"Wrote {out_html} ({out_html.stat().st_size / 1024:.1f} KB), all_final={all_final}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--dsmac-png", required=True)
    ap.add_argument("--out-html", required=True)
    ap.add_argument("--jetson-dir", default=None)
    ap.add_argument("--gantt-dir", default=None)
    ap.add_argument("--seed69-dir", default=None)
    args = ap.parse_args()
    build_html(
        Path(args.data_dir),
        Path(args.dsmac_png),
        Path(args.out_html),
        Path(args.jetson_dir) if args.jetson_dir else None,
        Path(args.gantt_dir) if args.gantt_dir else None,
        Path(args.seed69_dir) if args.seed69_dir else None,
    )


if __name__ == "__main__":
    main()
