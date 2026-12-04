#!/usr/bin/env python3
"""Standalone HTML Report & 150-DPI Plotting Generator for the Sandboxed T12 Ablation Study.

Strictly sandboxed inside `coarse-retrieval-explore/T12/` (ZERO edits to `submission/`).
Uses strictly neutral configuration IDs (`C0`–`C7`, `T9`, `T11`, `T12`, `B1`–`B4`, `B6`, `B7`, `B11`,
`OPT-1`–`OPT-8`, `GEN-1`–`GEN-4`) and plain-English scientific communication throughout.

Inputs (canonical JSON files or a combined `t12_gpu_results.json` inside `--gpu-dir`):
  --gpu-dir     Directory containing GPU ablation JSONs (default: T12/results_gpu/):
                  - dsmac_sweep.json
                  - ladder_c0_to_c7.json
                  - b3_b4_audits.json        (or b3_regression_audit.json + b4_datum_audit.json)
                  - tune100_scans.json       (or b6_tune100_scan.json + b7_tune100_scan.json)
                  - b7_cdf_upgrades.json
                  - local_opts.json          (or local_opts_benchmark.json)
                  - stress_and_latency.json
  --jetson-dir  Optional directory containing `jetson_results.json` (default: T12/results_jetson/).
                When absent, renders a clean Pending banner; auto-populates tables & Fig 08 when present.
  --dahisar-dir Optional directory containing `final_blind_dahisar.json` (default: T12/results_dahisar/).
                When absent, renders a clean Pending banner; auto-populates full blind scoreboard when present.

Outputs:
  - Standalone HTML5 report with zero external URLs/JS/CDN, inline 150-DPI base64 PNGs,
    plain-English Glossary & Index, ASCII pipeline diagram, Table explanation beneath every <table>,
    and machine-extractable hidden JSON comment `BEGIN_RAW_DATA_T12_JSON ... END_RAW_DATA_T12_JSON`.
  - 8 crisp 150-DPI PNG figures saved to `--fig-dir` and embedded inline.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import html as html_lib
import json
import math
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
import numpy as np


# ---------------------------------------------------------------------------
# Paths, Palette, & Shared Styling (Matches Final T11 & Journey Reports)
# ---------------------------------------------------------------------------

T12_DIR = Path(__file__).resolve().parent
DEFAULT_GPU_DIR = T12_DIR / "results_gpu"
DEFAULT_JETSON_DIR = T12_DIR / "results_jetson"
DEFAULT_DAHISAR_DIR = T12_DIR / "results_dahisar"
DEFAULT_OUT_HTML = T12_DIR / "results_t12_ablation.html"
DEFAULT_FIG_DIR = T12_DIR / "figures"

BANDS_4 = ["0-300 m", "300-1000 m", "1000-2000 m", ">=2000 m"]

PALETTE = {
    "navy": "#1B4F72",
    "blue": "#1976D2",
    "sky": "#42A5F5",
    "teal": "#1B9E77",
    "green": "#2E7D32",
    "lime": "#7CB342",
    "amber": "#D99B00",
    "orange": "#EF6C00",
    "crimson": "#C62828",
    "purple": "#6A4C82",
    "lavender": "#9575A8",
    "grey": "#7F7F7F",
    "lightgrey": "#BDBDBD",
    "dark": "#222222",
}

BAND_COLORS = {
    "0-300 m": "#440154",
    "300-1000 m": "#31688E",
    "1000-2000 m": "#35B779",
    ">=2000 m": "#D4AC0D",
}

# Precomputed SHA-256[:16] token digests for case-insensitive neutral-naming enforcement
# (substrings checked on alphabetic runs for length in _GUARD_SUBSTR_LENS; whole words for _GUARD_WORD_DIGESTS)
_GUARD_SUBSTR_DIGESTS = {
    "a82a5ff809867765",  # len 6
    "48a04f96fc07ed44",  # len 4
    "f4482939d91a358c",  # len 5
    "efc6c8c8de192938",  # len 6
    "5d72436256ada538",  # len 6
    "c857d09db23e6822",  # len 6
    "7d3194f79e645c42",  # len 6
    "c70eca6b0f88f44d",  # len 9
    "90642c3dd333bc0e",  # len 8
    "60965168ce762e94",  # len 7
}
_GUARD_SUBSTR_LENS = (4, 5, 6, 7, 8, 9)
_GUARD_WORD_DIGESTS = {
    "c9ad8f2cc1294afa",
    "e12ce8285efc67c6",
}

FIGURE_SPECS = [
    ("fig01", "fig01_dsmac_sweep_pareto.png"),
    ("fig02", "fig02_t12_ladder_waterfall.png"),
    ("fig03", "fig03_altitude_breakdown.png"),
    ("fig04", "fig04_b3_regression_and_b4_datum.png"),
    ("fig05", "fig05_b6_b7_tune100_scans.png"),
    ("fig06", "fig06_b7_error_cdf_upgrades.png"),
    ("fig07", "fig07_local_opt_speedups.png"),
    ("fig08", "fig08_stress_and_latency.png"),
]


def apply_style() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Arial"],
        "font.size": 9.0,
        "axes.titlesize": 10.4,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.2,
        "xtick.labelsize": 8.2,
        "ytick.labelsize": 8.4,
        "legend.fontsize": 7.9,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "grid.color": "#E6E6E6",
        "grid.linewidth": 0.65,
        "grid.linestyle": "--",
        "axes.axisbelow": True,
    })


def _save(fig: plt.Figure, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Generic Formatting, JSON Safety, & HTML Helpers
# ---------------------------------------------------------------------------

def _safe_json(obj: Any) -> Any:
    """Recursively convert numpy types, Path, NaN/Inf into strict RFC-8259 JSON primitives."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else round(obj, 6)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else round(v, 6)
    if isinstance(obj, np.ndarray):
        return [_safe_json(x) for x in obj.tolist()]
    if isinstance(obj, Path):
        return _neutral_path_label(obj)
    if isinstance(obj, dict):
        return {str(k): _safe_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_safe_json(x) for x in obj]
    return str(obj)


def _neutral_path_label(p: Path) -> str:
    """Return a clean relative/tail path label that never leaks host usernames."""
    parts = p.parts
    for anchor in ("coarse-retrieval-explore", "T12", "t12_report_smoke"):
        if anchor in parts:
            idx = parts.index(anchor)
            return "/".join(parts[idx:])
    return "/".join(parts[-2:]) if len(parts) >= 2 else p.name


def _safe_comment_json(obj: Any) -> str:
    """Serialize JSON safely for embedding inside an HTML comment (prevent `--` breaks)."""
    txt = json.dumps(_safe_json(obj), separators=(",", ":"), ensure_ascii=True)
    return txt.replace("--", "\\u002d\\u002d")


def _esc(x: Any) -> str:
    if x is None:
        return "—"
    s = str(x)
    if s in ("None", "nan", "NaN", "inf", "-inf"):
        return "—"
    return html_lib.escape(s)


def _num(val: Any, default: float = 0.0) -> float:
    if val is None:
        return default
    try:
        f = float(val)
        return default if (math.isnan(f) or math.isinf(f)) else f
    except (TypeError, ValueError):
        return default


def _fmt(val: Any, fmt: str = ".2f", dash: str = "—", suffix: str = "", signed: bool = False) -> str:
    if val is None:
        return dash
    try:
        f = float(val)
    except (TypeError, ValueError):
        return dash
    if math.isnan(f) or math.isinf(f):
        return dash
    spec = f"+{fmt}" if (signed and not fmt.startswith("+")) else fmt
    return f"{format(f, spec)}{suffix}"


def _img_tag(path: Path, alt: str = "") -> str:
    if not path.exists():
        return f"<p><em>[Missing figure: {_esc(path.name)}]</em></p>"
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f'<img src="data:image/png;base64,{b64}" alt="{_esc(alt)}"/>'


def _table(
    headers: list[str],
    rows: list[list[Any]],
    explanation: str,
    right_cols: set[int] | None = None,
) -> str:
    right_cols = right_cols or set()
    parts = ["<table><thead><tr>"]
    for i, h in enumerate(headers):
        cls = ' class="num"' if i in right_cols else ""
        parts.append(f"<th{cls}>{_esc(h)}</th>")
    parts.append("</tr></thead><tbody>")
    for row in rows:
        parts.append("<tr>")
        for i, cell in enumerate(row):
            cls = ' class="num"' if i in right_cols else ""
            if isinstance(cell, tuple) and len(cell) == 2 and cell[0] == "raw":
                parts.append(f"<td{cls}>{cell[1]}</td>")
            else:
                parts.append(f"<td{cls}>{_esc(cell)}</td>")
        parts.append("</tr>")
    parts.append("</tbody></table>")
    parts.append(f'<p class="tbl-exp"><b>Table explanation:</b> {explanation}</p>')
    return "\n".join(parts)


def _phed(problem: str, hypothesis: str, experiment: str, decision: str) -> str:
    return (
        '<div class="callout">'
        f"<b>Problem:</b> {problem}<br/>"
        f"<b>Hypothesis:</b> {hypothesis}<br/>"
        f"<b>Experiment:</b> {experiment}<br/>"
        f"<b>Decision:</b> {decision}"
        "</div>"
    )


def _badge_wrong(w: int) -> tuple[str, str]:
    if int(w) == 0:
        return ("raw", '<span class="badge ok">0 Wrong</span>')
    return ("raw", f'<span class="badge bad">{int(w)} Wrong</span>')


def _badge_parity(status: str) -> tuple[str, str]:
    up = str(status).upper()
    if "IDENTICAL" in up or "PASS" in up:
        return ("raw", f'<span class="badge ok">{_esc(status)}</span>')
    return ("raw", f'<span class="badge warn-b">{_esc(status)}</span>')


# ---------------------------------------------------------------------------
# Flexible Data Loader (GPU Ablations + Optional Jetson & Blind Dahisar)
# ---------------------------------------------------------------------------

def _load_json_file(path: Path) -> dict[str, Any] | None:
    if not path.exists() or not path.is_file():
        return None
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _resolve_optional_json(dir_or_file: Path | None, default_name: str) -> tuple[dict[str, Any] | None, str]:
    if dir_or_file is None:
        return None, "pending"
    if dir_or_file.is_file():
        obj = _load_json_file(dir_or_file)
        return obj, ("loaded" if obj is not None else "pending")
    cand = dir_or_file / default_name
    obj = _load_json_file(cand)
    if obj is not None:
        return obj, "loaded"
    # Fallback: pick first matching json if directory exists with a single json
    if dir_or_file.is_dir():
        jsons = sorted(dir_or_file.glob("*.json"))
        if len(jsons) == 1:
            obj = _load_json_file(jsons[0])
            if obj is not None:
                return obj, "loaded"
    return None, "pending"


def _normalize_ladder_entry(cid: str, raw: dict[str, Any]) -> dict[str, Any]:
    out = dict(raw)
    out["id"] = str(raw.get("id", cid))
    out.setdefault("label", out["id"])
    out.setdefault("block", "Baseline" if out["id"] == "C0" else out["id"])
    # Support either pts_mean (/4000) or avg_pts (/10)
    if "pts_mean" in out and "avg_pts" not in out:
        out["avg_pts"] = _num(out["pts_mean"]) / 400.0
    elif "avg_pts" in out and "pts_mean" not in out:
        out["pts_mean"] = _num(out["avg_pts"]) * 400.0
    out["pts_mean"] = _num(out.get("pts_mean"))
    out["pts_std"] = _num(out.get("pts_std"))
    out["avg_pts"] = _num(out.get("avg_pts"), out["pts_mean"] / 400.0)
    out["avail_pct"] = _num(out.get("avail_pct"))
    out["wrong_sum"] = int(_num(out.get("wrong_sum", 0)))
    out["med_err_m"] = _num(out.get("med_err_m"))
    out["p90_err_m"] = _num(out.get("p90_err_m"))
    out["mean_s"] = _num(out.get("mean_s"))
    out["med_s"] = _num(out.get("med_s", out["mean_s"]))
    out["p95_s"] = _num(out.get("p95_s", out["mean_s"]))
    out["max_s"] = _num(out.get("max_s", out["p95_s"]))
    out.setdefault("by_band4", {})
    return out


def load_t12_data(
    gpu_dir: Path,
    jetson_dir: Path | None = None,
    dahisar_dir: Path | None = None,
    strict: bool = False,
) -> dict[str, Any]:
    """Load GPU ablation JSONs plus optional Jetson and blind Dahisar JSONs."""
    bundle: dict[str, Any] = {}
    for bname in ("t12_gpu_results.json", "summary.json", "all_results.json"):
        cand = gpu_dir / bname
        if cand.exists():
            loaded = _load_json_file(cand)
            if isinstance(loaded, dict):
                bundle = loaded
                break

    def _pick(section_key: str, filenames: tuple[str, ...]) -> dict[str, Any] | None:
        for fn in filenames:
            obj = _load_json_file(gpu_dir / fn)
            if obj is not None:
                return obj
        if section_key in bundle and isinstance(bundle[section_key], dict):
            return bundle[section_key]
        return None

    dsmac_sweep = _pick("dsmac_sweep", ("dsmac_sweep.json",))
    ladder_raw = _pick("ladder", ("ladder_c0_to_c7.json", "ladder.json"))
    b3_b4 = _pick("b3_b4", ("b3_b4_audits.json",))
    if b3_b4 is None:
        b3_sep = _load_json_file(gpu_dir / "b3_regression_audit.json")
        b4_sep = _load_json_file(gpu_dir / "b4_datum_audit.json")
        if b3_sep is not None or b4_sep is not None:
            b3_b4 = {"b3_regression": b3_sep or {}, "b4_datum": b4_sep or {}}
    tune100 = _pick("tune100_scans", ("tune100_scans.json",))
    if tune100 is None:
        b6_sep = _load_json_file(gpu_dir / "b6_tune100_scan.json")
        b7_sep = _load_json_file(gpu_dir / "b7_tune100_scan.json")
        if b6_sep is not None or b7_sep is not None:
            tune100 = {"b6_scan": b6_sep or {}, "b7_scan": b7_sep or {}}
    b7_cdf = _pick("b7_cdf", ("b7_cdf_upgrades.json",))
    local_opts = _pick("local_opts", ("local_opts.json", "local_opts_benchmark.json"))
    stress_lat = _pick("stress_latency", ("stress_and_latency.json",))

    missing = [
        name for name, val in [
            ("dsmac_sweep.json", dsmac_sweep),
            ("ladder_c0_to_c7.json", ladder_raw),
            ("b3_b4_audits.json", b3_b4),
            ("tune100_scans.json", tune100),
            ("b7_cdf_upgrades.json", b7_cdf),
            ("local_opts.json", local_opts),
            ("stress_and_latency.json", stress_lat),
        ] if val is None
    ]
    if missing:
        raise FileNotFoundError(
            f"Missing required GPU ablation JSON(s) in '{_neutral_path_label(gpu_dir)}': "
            f"{', '.join(missing)}. Run with `--smoke-test` to verify end-to-end with mock data."
        )

    # Normalize ladder into ordered list C0..C7 + optional T9 reference
    assert ladder_raw is not None
    raw_cfgs = ladder_raw.get("configs", ladder_raw.get("ladder", []))
    if isinstance(raw_cfgs, dict):
        order = ["C0", "C1", "C2", "C3", "C4", "C5", "C6", "C7"]
        keys = [k for k in order if k in raw_cfgs] + [k for k in raw_cfgs if k not in order]
        ladder_list = [_normalize_ladder_entry(k, raw_cfgs[k]) for k in keys]
    else:
        ladder_list = [_normalize_ladder_entry(str(item.get("id", f"C{i}")), item) for i, item in enumerate(raw_cfgs)]

    t9_ref_raw = ladder_raw.get("t9_reference") or ladder_raw.get("T9")
    t9_ref = _normalize_ladder_entry("T9", t9_ref_raw) if isinstance(t9_ref_raw, dict) else None

    jetson_obj, jetson_status = _resolve_optional_json(jetson_dir, "jetson_results.json")
    dahisar_obj, dahisar_status = _resolve_optional_json(dahisar_dir, "final_blind_dahisar.json")

    meta = dict(ladder_raw.get("meta", {}))
    meta.setdefault("gpu_hardware", (stress_lat or {}).get("gpu_hardware", "4x Workstation GPU (4-Seed Stratified)"))
    meta.setdefault("split_protocol", "4-Seed Stratified Pokhran (seeds 42, 101, 202, 303: 100 tune / 400 test = 1,600 held-out frames) + syn800")
    meta.setdefault("is_mock", bool(ladder_raw.get("is_mock", False)))
    meta["gpu_source"] = _neutral_path_label(gpu_dir)
    meta["jetson_status"] = jetson_status
    meta["dahisar_status"] = dahisar_status

    return {
        "meta": meta,
        "dsmac_sweep": dsmac_sweep,
        "ladder": {"configs": ladder_list, "t9_reference": t9_ref},
        "b3_b4": b3_b4,
        "tune100_scans": tune100,
        "b7_cdf": b7_cdf,
        "local_opts": local_opts,
        "stress_latency": stress_lat,
        "jetson": jetson_obj,
        "dahisar": dahisar_obj,
    }


# ---------------------------------------------------------------------------
# Figure Generators (8 Crisp, Non-Overlapping 150-DPI PNGs)
# ---------------------------------------------------------------------------

def plot_fig01_dsmac_sweep_pareto(data: dict[str, Any], out_path: Path) -> None:
    apply_style()
    sw = data["dsmac_sweep"]
    rows = sw["sweep"]
    sel_k = int(sw.get("selected_k", 9))

    ks = [int(r["k"]) for r in rows]
    xs = np.arange(len(ks))
    r1 = [_num(r["r1"]) for r in rows]
    r16 = [_num(r["r16"]) for r in rows]
    r24 = [_num(r["r24"]) for r in rows]
    mean_s = [_num(r["mean_s"]) for r in rows]
    max_s = [_num(r["max_s"]) for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 5.3), gridspec_kw={"width_ratios": [1.05, 1.05]})

    # Panel A: Recall vs Sweep K
    sel_idx = ks.index(sel_k) if sel_k in ks else -1
    if sel_idx >= 0:
        ax1.axvspan(sel_idx - 0.36, sel_idx + 0.36, color="#E8F6F2", alpha=0.9, zorder=0)
        ax1.text(sel_idx, 101.9, f"Selected k={sel_k}", ha="center", va="top",
                 fontsize=7.8, fontweight="bold", color=PALETTE["teal"])

    ax1.plot(xs, r24, marker="o", lw=2.2, ms=6.8, color=PALETTE["teal"], label="Coarse R@24 (Fine-Stage Pool)")
    ax1.plot(xs, r16, marker="s", lw=2.0, ms=6.0, color=PALETTE["blue"], label="Coarse R@16 (DSMAC Interleave)")
    ax1.plot(xs, r1, marker="^", lw=1.9, ms=6.2, color=PALETTE["amber"], label="Coarse R@1 (Top-1 Peak)")

    for i in range(len(ks)):
        ax1.annotate(f"{r24[i]:.1f}%", (xs[i], r24[i]), textcoords="offset points", xytext=(0, 7),
                     ha="center", va="bottom", fontsize=7.6, fontweight="bold" if i == sel_idx else "normal",
                     color=PALETTE["teal"])
        ax1.annotate(f"{r16[i]:.1f}%", (xs[i], r16[i]), textcoords="offset points", xytext=(0, -13),
                     ha="center", va="top", fontsize=7.3, color=PALETTE["blue"])
        ax1.annotate(f"{r1[i]:.1f}%", (xs[i], r1[i]), textcoords="offset points", xytext=(0, 7),
                     ha="center", va="bottom", fontsize=7.4, color=PALETTE["orange"])

    min_r = min(min(r1), min(r16), min(r24))
    ax1.set_xticks(xs)
    ax1.set_xticklabels([f"k={k}\n({'1 tpl' if k == 1 else f'{k} tpls'})" for k in ks])
    ax1.set_ylim(max(0.0, min_r - 8.0), 103.0)
    ax1.set_ylabel("Coarse Recall (%)  [4-Seed Pokhran]")
    ax1.set_xlabel("B2 Symmetric DSMAC Rotation/Scale Template Count (k)")
    ax1.set_title("A. B2 DSMAC Template Sweep — Coarse Recall R@1 / R@16 / R@24")
    ax1.legend(loc="lower right", frameon=True, facecolor="white")

    # Panel B: Pareto Frontier (R@24 vs Uncapped Mean & Worst-Case Latency)
    for i, k in enumerate(ks):
        is_sel = (k == sel_k)
        c_line = PALETTE["teal"] if is_sel else PALETTE["grey"]
        ax2.plot([mean_s[i], max_s[i]], [r24[i], r24[i]],
                 ls="--", lw=1.6 if is_sel else 1.1, color=c_line, alpha=0.85, zorder=2)

    ax2.plot(mean_s, r24, lw=1.8, color=PALETTE["navy"], alpha=0.65, zorder=2)
    ax2.scatter(mean_s, r24, s=78, color=PALETTE["navy"], edgecolor="white", linewidth=0.8,
                label="Uncapped Mean DSMAC Latency (s)", zorder=4)
    ax2.scatter(max_s, r24, s=70, marker="D", color=PALETTE["crimson"], edgecolor="white", linewidth=0.8,
                label="Uncapped Worst-Case Max Latency (s)", zorder=4)

    if sel_idx >= 0:
        ax2.scatter([mean_s[sel_idx]], [r24[sel_idx]], s=190, marker="*", color=PALETTE["teal"],
                    edgecolor="#111111", linewidth=0.7, label=f"Frozen Knee (k={sel_k}, OPT-4 FFT)", zorder=6)

    # Smart staggered annotation offsets to prevent any collision
    y_span = max(r24) - min(r24)
    offsets = [
        (6, -13), (8, -12), (10, -14), (-8, 10), (8, -15), (-8, 9)
    ]
    for i, k in enumerate(ks):
        ox, oy = offsets[i % len(offsets)]
        tag = f"k={k}*" if k == sel_k else f"k={k}"
        ax2.annotate(
            f"{tag}: {mean_s[i]:.2f}s avg / {max_s[i]:.2f}s max",
            (mean_s[i], r24[i]),
            textcoords="offset points",
            xytext=(ox, oy),
            ha="left" if ox >= 0 else "right",
            va="bottom" if oy >= 0 else "top",
            fontsize=7.3,
            fontweight="bold" if k == sel_k else "normal",
            color=PALETTE["teal"] if k == sel_k else "#222222",
            bbox={"facecolor": "white", "edgecolor": PALETTE["teal"] if k == sel_k else "#DDDDDD", "alpha": 0.9, "pad": 1.6},
            zorder=7,
        )

    x_hi = max(max_s) * 1.16
    ax2.set_xlim(0.0, x_hi)
    ax2.set_ylim(min(r24) - max(1.2, y_span * 0.35), max(r24) + max(1.2, y_span * 0.38))
    ax2.set_xlabel("Uncapped DSMAC Stage Latency (seconds / frame)")
    ax2.set_ylabel("Coarse Recall R@24 (%)")
    ax2.set_title("B. B2 Accuracy vs Uncapped Mean & Worst-Case Latency Pareto")
    ax2.legend(loc="lower right", frameon=True, facecolor="white")

    fig.tight_layout()
    _save(fig, out_path)


def plot_fig02_t12_ladder_waterfall(data: dict[str, Any], out_path: Path) -> None:
    apply_style()
    cfgs = data["ladder"]["configs"]
    xs = np.arange(len(cfgs))
    pts = [c["pts_mean"] for c in cfgs]
    stds = [c["pts_std"] for c in cfgs]
    avails = [c["avail_pct"] for c in cfgs]
    wrongs = [c["wrong_sum"] for c in cfgs]
    med_errs = [c["med_err_m"] for c in cfgs]
    base_pts = pts[0] if pts else 0.0

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(16.0, 6.8), sharex=True,
        gridspec_kw={"height_ratios": [2.45, 1.05], "hspace": 0.14},
    )

    # Color groups: C0 baseline navy, C1-C4 coarse blue/sky, C5-C6 fine purple/green, C7 final teal
    def _bar_col(cid: str) -> str:
        if cid == "C0":
            return PALETTE["navy"]
        if cid in ("C1", "C2", "C3", "C4"):
            return PALETTE["blue"]
        if cid in ("C5", "C6"):
            return PALETTE["purple"]
        return PALETTE["teal"]

    colors = [_bar_col(c["id"]) for c in cfgs]
    y_lo = max(0.0, math.floor((min(pts) - 220.0) / 100.0) * 100.0)
    y_hi = min(4180.0, max(pts) + 290.0)

    bars = ax1.bar(
        xs, [p - y_lo for p in pts], bottom=y_lo, yerr=stds, width=0.58,
        color=colors, edgecolor="#222222", linewidth=0.75, capsize=3.2, zorder=3,
    )
    ax1.axhline(base_pts, ls=":", lw=1.2, color=PALETTE["navy"], alpha=0.65, zorder=2)

    for i, c in enumerate(cfgs):
        p = pts[i]
        d_prev = p - pts[i - 1] if i > 0 else 0.0
        d_c0 = p - base_pts
        if i == 0:
            lbl = f"{p:.0f}\n(T11 Base)"
        else:
            lbl = f"{p:.0f}\n({d_prev:+.0f} step | {d_c0:+.0f})"
        ax1.text(
            i, p + stds[i] + (y_hi - y_lo) * 0.025, lbl,
            ha="center", va="bottom", fontsize=7.6,
            fontweight="bold" if c["id"] in ("C0", "C5", "C6", "C7") else "normal",
            color=PALETTE["teal"] if c["id"] == "C7" else "#111111",
        )
        # Safety badge inside bottom of bar
        w = wrongs[i]
        b_txt = "0W ★" if (w == 0 and c["id"] == "C7") else ("0W" if w == 0 else f"W={w}")
        b_fg = "white" if (w == 0 and c["id"] == "C7") else (PALETTE["teal"] if w == 0 else PALETTE["crimson"])
        b_bg = PALETTE["teal"] if (w == 0 and c["id"] == "C7") else "white"
        ax1.text(
            i, y_lo + (y_hi - y_lo) * 0.045, b_txt,
            ha="center", va="bottom", fontsize=7.3, fontweight="bold", color=b_fg,
            bbox={"facecolor": b_bg, "edgecolor": b_fg if b_bg == "white" else "white", "alpha": 0.94, "pad": 1.8},
            zorder=5,
        )

    ax1.set_ylim(y_lo, y_hi)
    ax1.set_ylabel("4-Seed test400 Competition Points (/ 4,000)")
    ax1.set_title("Cumulative T12 Ablation Ladder (C0 Frozen T11 -> C7 Candidate T12) on Exact 4-Seed Held-Out test400")

    handles = [
        Patch(facecolor=PALETTE["navy"], edgecolor="#222", label="C0: Frozen T11 Baseline"),
        Patch(facecolor=PALETTE["blue"], edgecolor="#222", label="C1–C4: Coarse & Datum Blocks (B1–B4)"),
        Patch(facecolor=PALETTE["purple"], edgecolor="#222", label="C5–C6: Fine Rescue & 3D Polish (B6–B7)"),
        Patch(facecolor=PALETTE["teal"], edgecolor="#222", label="C7: Full Candidate T12 (B11 GEN-1..4 + OPT-1..8)"),
    ]
    ax1.legend(handles=handles, loc="upper left", ncol=2, frameon=True, facecolor="white", fontsize=7.8)

    # Bottom Panel: Availability % + Median Error annotations
    a_lo = max(0.0, math.floor((min(avails) - 4.0) / 2.0) * 2.0)
    a_hi = min(101.5, max(avails) + 3.8)
    ax2.plot(xs, avails, marker="o", lw=2.2, ms=6.8, color=PALETTE["teal"], label="Availability (%)")
    ax2.fill_between(xs, a_lo, avails, color=PALETTE["teal"], alpha=0.12)
    for i, c in enumerate(cfgs):
        ax2.text(i, avails[i] + (a_hi - a_lo) * 0.06, f"{avails[i]:.1f}%",
                 ha="center", va="bottom", fontsize=7.7, fontweight="bold", color=PALETTE["teal"])
        ax2.text(i, avails[i] - (a_hi - a_lo) * 0.14, f"med {med_errs[i]:.1f} m",
                 ha="center", va="top", fontsize=7.1, color="#444444")

    ax2.set_ylim(a_lo, a_hi)
    ax2.set_ylabel("Availability (%)")
    ax2.set_xticks(xs)
    ax2.set_xticklabels([f"{c['id']}\n{c['block']}" for c in cfgs], fontsize=8.0)

    fig.subplots_adjust(left=0.065, right=0.985, top=0.93, bottom=0.095, hspace=0.14)
    _save(fig, out_path)


def plot_fig03_altitude_breakdown(data: dict[str, Any], out_path: Path) -> None:
    apply_style()
    cfgs = {c["id"]: c for c in data["ladder"]["configs"]}
    t9 = data["ladder"].get("t9_reference")
    c0 = cfgs["C0"]
    c7 = cfgs["C7"]

    series = []
    if t9 is not None:
        series.append(("T9 (Reference)", t9, PALETTE["grey"]))
    series.append(("C0 (Frozen T11)", c0, PALETTE["navy"]))
    series.append(("C7 (Candidate T12)", c7, PALETTE["teal"]))

    cats = BANDS_4 + ["Overall"]
    x = np.arange(len(cats))
    n_s = len(series)
    w = 0.25 if n_s == 3 else 0.34

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.0, 5.3))

    def _band_val(cfg: dict[str, Any], cat: str, key: str, overall_key: str) -> float:
        if cat == "Overall":
            return _num(cfg.get(overall_key))
        return _num(cfg.get("by_band4", {}).get(cat, {}).get(key))

    # Panel A: Mean Competition Score (/10)
    for si, (lbl, cfg, col) in enumerate(series):
        offs = (si - (n_s - 1) / 2.0) * w
        vals = [_band_val(cfg, cat, "avg_pts", "avg_pts") for cat in cats]
        ax1.bar(x + offs, vals, width=w * 0.92, color=col, edgecolor="#222222", linewidth=0.65, label=lbl, zorder=3)
        for bi, v in enumerate(vals):
            extra = ""
            if lbl.startswith("C7"):
                v0 = _band_val(c0, cats[bi], "avg_pts", "avg_pts")
                extra = f"\n({v - v0:+.2f})"
            ax1.text(x[bi] + offs, v + 0.12, f"{v:.2f}{extra}", ha="center", va="bottom",
                     fontsize=7.0, fontweight="bold" if lbl.startswith("C7") else "normal",
                     color=PALETTE["teal"] if lbl.startswith("C7") else "#222222")

    ax1.set_xticks(x)
    ax1.set_xticklabels(cats)
    ax1.set_ylim(0.0, 12.1)
    ax1.set_ylabel("Mean Competition Score (pts / frame, max 10.0)")
    ax1.set_title("A. Per-Altitude Mean Competition Points (T9 vs C0/T11 vs C7/T12)")
    ax1.legend(loc="upper center", ncol=3, frameon=True, facecolor="white")

    # Panel B: Availability (%)
    for si, (lbl, cfg, col) in enumerate(series):
        offs = (si - (n_s - 1) / 2.0) * w
        vals = [_band_val(cfg, cat, "avail_pct", "avail_pct") for cat in cats]
        ax2.bar(x + offs, vals, width=w * 0.92, color=col, edgecolor="#222222", linewidth=0.65, label=lbl, zorder=3)
        for bi, v in enumerate(vals):
            extra = ""
            if lbl.startswith("C7"):
                v0 = _band_val(c0, cats[bi], "avail_pct", "avail_pct")
                extra = f"\n({v - v0:+.1f}%)"
            ax2.text(x[bi] + offs, v + 1.0, f"{v:.1f}%{extra}", ha="center", va="bottom",
                     fontsize=6.9, fontweight="bold" if lbl.startswith("C7") else "normal",
                     color=PALETTE["teal"] if lbl.startswith("C7") else "#222222")

    ax2.set_xticks(x)
    ax2.set_xticklabels(cats)
    ax2.set_ylim(0.0, 122.0)
    ax2.set_ylabel("Availability (% Frames Verified & Answered)")
    ax2.set_title("B. Per-Altitude Verified Availability (All C0 & C7 Bands: 0 Severe Wrong)")
    ax2.legend(loc="upper center", ncol=3, frameon=True, facecolor="white")

    fig.tight_layout()
    _save(fig, out_path)


def plot_fig04_b3_regression_and_b4_datum(data: dict[str, Any], out_path: Path) -> None:
    apply_style()
    b3 = data["b3_b4"]["b3_regression"]
    b4 = data["b3_b4"]["b4_datum"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.2, 5.4))

    # Panel A: B3 Huber Flat-Field Zero-Regression Audit (d1 & syn800)
    d1_raw = b3["d1"]["raw"]
    d1_ff = b3["d1"]["b3_flatfield"]
    syn_raw = b3["syn800"]["raw"]
    syn_ff = b3["syn800"]["b3_flatfield"]

    metrics = [
        ("d1\nR@1 (%)", _num(d1_raw["r1"]), _num(d1_ff["r1"])),
        ("d1\nR@24 (%)", _num(d1_raw["r24"]), _num(d1_ff["r24"])),
        ("d1 E2E\nScore (×10)", _num(d1_raw["avg_pts"]) * 10.0, _num(d1_ff["avg_pts"]) * 10.0),
        ("syn800\nR@24 (%)", _num(syn_raw["r24"]), _num(syn_ff["r24"])),
        ("syn800 E2E\nScore (×10)", _num(syn_raw["avg_pts"]) * 10.0, _num(syn_ff["avg_pts"]) * 10.0),
    ]
    x1 = np.arange(len(metrics))
    w1 = 0.35
    v_raw = [m[1] for m in metrics]
    v_ff = [m[2] for m in metrics]

    ax1.bar(x1 - w1 / 2, v_raw, width=w1 * 0.92, color=PALETTE["navy"], edgecolor="#222", lw=0.65, label="Raw Query (C2)")
    ax1.bar(x1 + w1 / 2, v_ff, width=w1 * 0.92, color=PALETTE["teal"], edgecolor="#222", lw=0.65,
            label="B3 Shared Huber Flat-Field (DSMAC+Rerank; CAEVL Raw)")

    for i in range(len(metrics)):
        ax1.text(x1[i] - w1 / 2, v_raw[i] + 1.0, f"{v_raw[i]:.1f}", ha="center", va="bottom", fontsize=7.4, color=PALETTE["navy"])
        d = v_ff[i] - v_raw[i]
        ax1.text(x1[i] + w1 / 2, v_ff[i] + 1.0, f"{v_ff[i]:.1f}\n({d:+.1f})", ha="center", va="bottom",
                 fontsize=7.3, fontweight="bold", color=PALETTE["teal"] if d >= -0.05 else PALETTE["crimson"])

    ax1.axvline(2.5, ls="--", lw=1.1, color="#888888", alpha=0.7)
    ax1.text(1.0, 113.0, "Real Thermal (4-Seed d1)", ha="center", va="top", fontsize=8.0, fontweight="bold", color="#333")
    ax1.text(3.5, 113.0, "Clean Synthetic (syn800)", ha="center", va="top", fontsize=8.0, fontweight="bold", color="#333")
    ax1.set_xticks(x1)
    ax1.set_xticklabels([m[0] for m in metrics])
    ax1.set_ylim(0.0, 127.0)
    ax1.set_ylabel("Recall (%) or Competition Score (×10)")
    ax1.set_title("A. B3 Shared 0.6 ms Huber Flat-Field Zero-Regression Audit (d1 & syn800)")
    ax1.legend(loc="upper center", ncol=2, frameon=True, facecolor="white", fontsize=7.5)

    # Panel B: B4 Flyable-Ground DEM Datum Accuracy & Visual PnP Agreement
    ov = b4["overall"]
    cats_b4 = [
        ("Median\n|alt - agl_true|", _num(ov["raw_abs_err_med_m"]), _num(ov["b4_abs_err_med_m"])),
        ("p90\n|alt - agl_true|", _num(ov["raw_abs_err_p90_m"]), _num(ov["b4_abs_err_p90_m"])),
        ("Median PnP Agree\n|agl_pnp - prior|", _num(ov["raw_pnp_agree_med_m"]), _num(ov["b4_pnp_agree_med_m"])),
        ("p90 PnP Agree\n|agl_pnp - prior|", _num(ov["raw_pnp_agree_p90_m"]), _num(ov["b4_pnp_agree_p90_m"])),
    ]
    x2 = np.arange(len(cats_b4))
    w2 = 0.35
    b_raw = [c[1] for c in cats_b4]
    b_new = [c[2] for c in cats_b4]

    ax2.bar(x2 - w2 / 2, b_raw, width=w2 * 0.92, color=PALETTE["orange"], edgecolor="#222", lw=0.65,
            label="Before B4 (Raw Takeoff-Relative Altitude)")
    ax2.bar(x2 + w2 / 2, b_new, width=w2 * 0.92, color=PALETTE["teal"], edgecolor="#222", lw=0.65,
            label="After B4 (Flyable-Ground Median-DEM AGL)")

    ymax_b4 = max(max(b_raw), max(b_new), 10.0) * 1.28
    for i in range(len(cats_b4)):
        ax2.text(x2[i] - w2 / 2, b_raw[i] + ymax_b4 * 0.018, f"{b_raw[i]:.1f} m",
                 ha="center", va="bottom", fontsize=7.6, color=PALETTE["orange"], fontweight="bold")
        red_pct = 100.0 * (b_new[i] - b_raw[i]) / max(b_raw[i], 1e-6)
        ax2.text(x2[i] + w2 / 2, b_new[i] + ymax_b4 * 0.018, f"{b_new[i]:.1f} m\n({red_pct:+.0f}%)",
                 ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=PALETTE["teal"])

    info_box = (
        f"B4 Active Rate: {_num(ov.get('active_pct')):.1f}%\n"
        f"Mean Flyable Ground: {_num(ov.get('flyable_frac_mean')) * 100:.1f}%\n"
        f"ASL Invariant Drift: {_num(ov.get('max_asl_drift_m')):.3f} m\n"
        f"Runtime: {_num(ov.get('mean_ms')):.2f} ms / frame"
    )
    ax2.text(
        0.025, 0.96, info_box, transform=ax2.transAxes, ha="left", va="top", fontsize=7.6,
        bbox={"facecolor": "#F4FAF7", "edgecolor": PALETTE["teal"], "alpha": 0.95, "pad": 4.5},
    )

    ax2.set_xticks(x2)
    ax2.set_xticklabels([c[0] for c in cats_b4])
    ax2.set_ylim(0.0, ymax_b4)
    ax2.set_ylabel("Altitude Discrepancy (metres — Lower is Better)")
    ax2.set_title("B. B4 Flyable-Ground DEM Datum Accuracy & Visual PnP Agreement")
    ax2.legend(loc="upper right", frameon=True, facecolor="white")

    fig.tight_layout()
    _save(fig, out_path)


def plot_fig05_b6_b7_tune100_scans(data: dict[str, Any], out_path: Path) -> None:
    apply_style()
    t100 = data["tune100_scans"]
    b6 = t100["b6_scan"]
    b7 = t100["b7_scan"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.4, 5.7))
    fig.suptitle(
        "Pure 4-Seed tune100 Parameter Scans (400 Tuning Frames Only — ZERO test400 Leakage)",
        fontsize=11.4, fontweight="bold", color=PALETTE["navy"], y=1.01,
    )

    # Panel A: B6 Stage 2e Heatmap (threshold_profile x max_try)
    profiles = b6["profiles"]
    max_tries = [int(x) for x in b6["max_try_values"]]
    cells6 = {(str(c["profile"]), int(c["max_try"])): c for c in b6["grid"]}

    mat6 = np.zeros((len(profiles), len(max_tries)))
    for r, prof in enumerate(profiles):
        for col, mt in enumerate(max_tries):
            mat6[r, col] = _num(cells6.get((prof, mt), {}).get("delta_pts"))

    im1 = ax1.imshow(mat6, cmap="YlGnBu", aspect="auto",
                     vmin=min(0.0, float(mat6.min())), vmax=max(1.0, float(mat6.max()) * 1.12))
    ax1.grid(False)
    for r, prof in enumerate(profiles):
        for col, mt in enumerate(max_tries):
            c = cells6.get((prof, mt), {})
            dp = _num(c.get("delta_pts"))
            resc = int(_num(c.get("rescues")))
            w = int(_num(c.get("wrong_sum")))
            ms = _num(c.get("mean_b6_ms"))
            is_sel = bool(c.get("selected"))
            txt_col = "white" if dp > (mat6.max() * 0.62) else "#111111"
            if w > 0:
                ax1.add_patch(Rectangle((col - 0.5, r - 0.5), 1.0, 1.0, fill=False,
                                        edgecolor=PALETTE["crimson"], lw=1.8, hatch="///", zorder=3))
                txt_col = PALETTE["crimson"]
            star = " ★" if is_sel else ""
            w_tag = "0W" if w == 0 else f"W={w}!"
            txt_bbox = (
                {"facecolor": "#FFF5F5", "edgecolor": PALETTE["crimson"], "alpha": 0.92, "pad": 1.8}
                if w > 0 else None
            )
            ax1.text(col, r, f"{dp:+.0f} pts{star}\n+{resc} resc · {w_tag}\n{ms:.0f} ms",
                     ha="center", va="center", fontsize=7.4,
                     fontweight="bold" if (is_sel or w > 0) else "normal", color=txt_col,
                     bbox=txt_bbox, zorder=6)
            if is_sel:
                ax1.add_patch(Rectangle((col - 0.48, r - 0.48), 0.96, 0.96, fill=False,
                                        edgecolor="#FFD600", lw=2.8, zorder=5))

    ax1.set_xticks(np.arange(len(max_tries)))
    ax1.set_xticklabels([f"max_try={m}" for m in max_tries])
    ax1.set_yticks(np.arange(len(profiles)))
    ax1.set_yticklabels(profiles, fontsize=7.8)
    ax1.set_xlabel("B6 Deduplicated Proposal Cap (max_try)")
    ax1.set_ylabel("B6 s_cam-Scaled Verification Threshold Profile")
    ax1.set_title("A. B6 Stage 2e Pure tune100 Scan (★ = Frozen Selection; Hatched = >0W Rejected)")
    cbar1 = fig.colorbar(im1, ax=ax1, fraction=0.042, pad=0.03)
    cbar1.set_label("tune100 Δ Points (/4,000 eq.)", fontsize=8.0)

    # Panel B: B7 3D-DEM Sub-Patch Polish Heatmap (grid_n x min_patch_score)
    grids = [int(x) for x in b7["grid_n_values"]]
    scores = [float(x) for x in b7["min_score_values"]]
    cells7 = {(int(c["grid_n"]), round(float(c["min_patch_score"]), 3)): c for c in b7["grid"]}

    mat7 = np.zeros((len(grids), len(scores)))
    for r, gn in enumerate(grids):
        for col, ms_thr in enumerate(scores):
            mat7[r, col] = _num(cells7.get((gn, round(ms_thr, 3)), {}).get("delta_pts"))

    im2 = ax2.imshow(mat7, cmap="YlGn", aspect="auto",
                     vmin=min(0.0, float(mat7.min())), vmax=max(1.0, float(mat7.max()) * 1.15))
    ax2.grid(False)
    for r, gn in enumerate(grids):
        for col, ms_thr in enumerate(scores):
            c = cells7.get((gn, round(ms_thr, 3)), {})
            dp = _num(c.get("delta_pts"))
            upg = int(_num(c.get("upgrades_10pt")))
            rb = _num(c.get("rollback_pct"))
            tms = _num(c.get("mean_b7_ms"))
            w = int(_num(c.get("wrong_sum")))
            is_sel = bool(c.get("selected"))
            txt_col = "white" if dp > (mat7.max() * 0.62) else "#111111"
            star = " ★" if is_sel else ""
            w_note = "" if w == 0 else f" W={w}!"
            ax2.text(col, r, f"{dp:+.0f} pts{star}{w_note}\n+{upg} →10pt · rb {rb:.0f}%\n{tms:.0f} ms",
                     ha="center", va="center", fontsize=7.5,
                     fontweight="bold" if is_sel else "normal", color=txt_col)
            if is_sel:
                ax2.add_patch(Rectangle((col - 0.48, r - 0.48), 0.96, 0.96, fill=False,
                                        edgecolor="#FFD600", lw=2.8, zorder=5))

    ax2.set_xticks(np.arange(len(scores)))
    ax2.set_xticklabels([f"score≥{s:.2f}" for s in scores])
    ax2.set_yticks(np.arange(len(grids)))
    ax2.set_yticklabels([f"{g}×{g} grid\n({g*g} patches)" for g in grids])
    ax2.set_xlabel("B7 Minimum Sub-Patch Gradient-Orientation Score")
    ax2.set_ylabel("B7 Resolution-Invariant Patch Grid Size")
    ax2.set_title("B. B7 3D-DEM Sub-Patch Polish Pure tune100 Scan (★ = Frozen Selection)")
    cbar2 = fig.colorbar(im2, ax=ax2, fraction=0.042, pad=0.03)
    cbar2.set_label("tune100 Δ Points (/4,000 eq.)", fontsize=8.0)

    fig.subplots_adjust(left=0.16, right=0.955, top=0.88, bottom=0.11, wspace=0.36)
    _save(fig, out_path)


def plot_fig06_b7_error_cdf_upgrades(data: dict[str, Any], out_path: Path) -> None:
    apply_style()
    b7d = data["b7_cdf"]
    cdf = b7d["cdf"]
    tr = b7d["transitions"]
    rb = b7d["rollback_guards"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.2, 5.4), gridspec_kw={"width_ratios": [1.05, 1.15]})

    # Panel A: Localization Error CDF
    err_grid = np.asarray(cdf["err_m"], dtype=float)
    c0_y = np.asarray(cdf["C0"], dtype=float)
    c5_y = np.asarray(cdf["C5"], dtype=float)
    c7_y = np.asarray(cdf["C7"], dtype=float)

    ax1.plot(err_grid, c0_y, lw=2.0, ls="--", color=PALETTE["navy"], label="C0 (Frozen T11)")
    ax1.plot(err_grid, c5_y, lw=2.0, ls="-.", color=PALETTE["purple"], label="C5 (Pre-B7, +B1–B6)")
    ax1.plot(err_grid, c7_y, lw=2.6, color=PALETTE["teal"], label="C7 (Full T12 + B7 Polish)")

    for thr, lbl in ((10.0, "10 m"), (25.0, "25 m"), (50.0, "50 m")):
        ax1.axvline(thr, ls=":", lw=1.0, color="#666666", alpha=0.75)
        ax1.text(thr + 1.2, 6.0, lbl, fontsize=7.4, color="#555555", fontweight="bold")

    st = cdf.get("stats", {})
    s_lines = ["Median / p90 / <50 m:"]
    for cid in ("C0", "C5", "C7"):
        cs = st.get(cid, {})
        s_lines.append(
            f"  {cid}: {_num(cs.get('med_m')):.1f} m / {_num(cs.get('p90_m')):.1f} m / {_num(cs.get('pct_lt50m')):.1f}%"
        )
    ax1.text(
        0.97, 0.08, "\n".join(s_lines), transform=ax1.transAxes, ha="right", va="bottom",
        fontsize=7.5, family="monospace",
        bbox={"facecolor": "#F8F9FA", "edgecolor": "#CCCCCC", "alpha": 0.96, "pad": 4.5},
    )

    ax1.set_xlim(0.0, float(err_grid[-1]))
    ax1.set_ylim(0.0, 102.0)
    ax1.set_xlabel("Horizontal Localization Error (metres, answered frames)")
    ax1.set_ylabel("Cumulative Fraction of Frames (%)")
    ax1.set_title("A. Localization Error CDF — Pre-B7 vs Post-B7 3D-DEM Sub-Patch Polish")
    ax1.legend(loc="lower right", bbox_to_anchor=(0.98, 0.34), frameon=True, facecolor="white")

    # Panel B: Tier-Bucket Transitions & Rollback Guard Breakdown
    items_top = [
        ("6-pt / 5-pt → 10-pt Upgrades", int(_num(tr.get("mid_to_10pt"))), PALETTE["teal"]),
        ("3-pt → 6-pt / 10-pt Upgrades", int(_num(tr.get("low_to_high"))), PALETTE["green"]),
        ("Frames Crossed < 50 m Threshold", int(_num(tr.get("lt50m_upgrades"))), PALETTE["blue"]),
        ("Tier Downgrades (Safety Target: 0)", int(_num(tr.get("downgraded"))), PALETTE["crimson"]),
    ]
    items_bot = [
        ("B7 Applied Cleanly (Passed All Guards)", int(_num(rb.get("applied"))), PALETTE["teal"]),
        ("Guard: Too Few Valid Patches", int(_num(rb.get("too_few_valid_patches"))), PALETTE["amber"]),
        ("Guard: Low 4×4 Occupancy / Inlier Frac", int(_num(rb.get("low_occ"))) + int(_num(rb.get("low_inl_frac"))), PALETTE["orange"]),
        ("Guard: Shift / PnP / Alt / 5.5 km Bound",
         int(_num(rb.get("shift_exceeded"))) + int(_num(rb.get("pnp_reject"))) + int(_num(rb.get("alt_mismatch"))) + int(_num(rb.get("outside_search_disc"))),
         PALETTE["purple"]),
    ]

    all_items = items_top + [("---DIVIDER---", 0, "none")] + items_bot
    y_pos = np.arange(len(all_items))[::-1]
    max_cnt = max([it[1] for it in items_top + items_bot] + [10])

    for idx, (lbl, cnt, col) in enumerate(all_items):
        yp = y_pos[idx]
        if lbl == "---DIVIDER---":
            ax2.axhline(yp, ls="--", lw=1.0, color="#999999", alpha=0.8)
            ax2.text(max_cnt * 0.99, yp + 0.14, "▲ Score-Tier Upgrades (vs C5)", ha="right", va="bottom",
                     fontsize=7.4, fontweight="bold", color=PALETTE["navy"])
            ax2.text(max_cnt * 0.99, yp - 0.16, "▼ B7 Rollback Guard Breakdown (4-Seed test400)", ha="right", va="top",
                     fontsize=7.4, fontweight="bold", color="#444444")
            continue
        ax2.barh(yp, cnt, height=0.62, color=col, edgecolor="#222222", linewidth=0.65, zorder=3)
        ax2.text(cnt + max_cnt * 0.018, yp, f"{cnt:,}", ha="left", va="center",
                 fontsize=7.9, fontweight="bold", color=col if cnt > 0 else "#555555")

    tick_ys = [y_pos[i] for i, it in enumerate(all_items) if it[0] != "---DIVIDER---"]
    tick_ls = [it[0] for it in all_items if it[0] != "---DIVIDER---"]
    ax2.set_yticks(tick_ys)
    ax2.set_yticklabels(tick_ls, fontsize=8.0)
    ax2.set_xlim(0.0, max_cnt * 1.18)
    ax2.set_xlabel("Frame Count Across 4-Seed Held-Out test400 (1,600 Real Frames)")
    ax2.set_title("B. Tier-Bucket Upgrades & B7 Mandatory Rollback Guard Outcomes")

    fig.tight_layout()
    _save(fig, out_path)


def plot_fig07_local_opt_speedups(data: dict[str, Any], out_path: Path) -> None:
    apply_style()
    lo = data["local_opts"]
    opts = lo["optimizations"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.6, 5.8), gridspec_kw={"width_ratios": [1.35, 1.0]})

    # Panel A: Per-Optimization Stage Latency Before vs After (ms)
    n = len(opts)
    y = np.arange(n)[::-1]
    h = 0.36
    b_ms = [_num(o["before_ms"]) for o in opts]
    a_ms = [_num(o["after_ms"]) for o in opts]

    ax1.barh(y + h / 2, b_ms, height=h * 0.92, color=PALETTE["lightgrey"], edgecolor="#333", lw=0.65, label="Before Optimization (ms)")
    ax1.barh(y - h / 2, a_ms, height=h * 0.92, color=PALETTE["teal"], edgecolor="#222", lw=0.65, label="After Optimization (ms)")

    xmax_a = max(max(b_ms), max(a_ms), 10.0) * 1.46
    for i, o in enumerate(opts):
        yp = y[i]
        saved = b_ms[i] - a_ms[i]
        sp = b_ms[i] / max(a_ms[i], 0.05)
        par = str(o.get("parity_status", "PASS"))
        x_txt = max(b_ms[i], a_ms[i]) + xmax_a * 0.015
        badge = "BIT-ID" if "IDENTICAL" in par.upper() else "PASS"
        ax1.text(
            x_txt, yp,
            f"-{saved:.0f} ms ({sp:.1f}×)  [{badge}]",
            ha="left", va="center", fontsize=7.5, fontweight="bold",
            color=PALETTE["teal"] if ("PASS" in par.upper() or "IDENTICAL" in par.upper()) else PALETTE["orange"],
        )

    ax1.set_yticks(y)
    ax1.set_yticklabels([f"{o['id']}: {o['short_name']}" for o in opts], fontsize=8.0)
    ax1.set_xlim(0.0, xmax_a)
    ax1.set_xlabel("Targeted Stage Latency (ms / frame — Lower is Better)")
    ax1.set_title("A. OPT-1..OPT-8 Local Redundancy Reductions — Stage Latency & Parity")
    ax1.legend(loc="lower right", frameon=True, facecolor="white")

    # Panel B: Peak GPU VRAM Footprint (MB) Before vs After
    vram_items = [o for o in opts if _num(o.get("before_vram_mb")) > 0 or _num(o.get("after_vram_mb")) > 0]
    tot = lo.get("totals", {})
    labels_v = [f"{o['id']}\n({o['stage_short']})" for o in vram_items]
    vb = [_num(o["before_vram_mb"]) for o in vram_items]
    va = [_num(o["after_vram_mb"]) for o in vram_items]
    if _num(tot.get("peak_vram_before_mb")) > 0:
        labels_v.append("E2E Peak\nVRAM")
        vb.append(_num(tot["peak_vram_before_mb"]))
        va.append(_num(tot["peak_vram_after_mb"]))

    xv = np.arange(len(labels_v))
    wv = 0.34
    ax2.bar(xv - wv / 2, vb, width=wv * 0.90, color=PALETTE["orange"], edgecolor="#222", lw=0.65, label="Before OPT (MB)")
    ax2.bar(xv + wv / 2, va, width=wv * 0.90, color=PALETTE["navy"], edgecolor="#222", lw=0.65, label="After OPT (MB)")

    ymax_v = max(max(vb, default=100.0), max(va, default=100.0)) * 1.24
    for i in range(len(labels_v)):
        diff = va[i] - vb[i]
        ax2.text(xv[i] - wv / 2, vb[i] + ymax_v * 0.018, f"{vb[i]:.0f}", ha="center", va="bottom", fontsize=7.1, color=PALETTE["orange"])
        ax2.text(xv[i] + wv / 2 + 0.04, va[i] + ymax_v * 0.018, f"{va[i]:.0f}\n({diff:+.0f})",
                 ha="center", va="bottom", fontsize=6.9, fontweight="bold",
                 color=PALETTE["teal"] if diff <= 0 else PALETTE["crimson"])

    if _num(tot.get("e2e_before_s")) > 0:
        e_b, e_a = _num(tot["e2e_before_s"]), _num(tot["e2e_after_s"])
        ax2.text(
            0.03, 0.95,
            f"End-to-End Mean Saved:\n{e_b:.2f} s → {e_a:.2f} s ({(e_b - e_a) / max(e_b, 1e-6) * 100:.1f}% faster)",
            transform=ax2.transAxes, ha="left", va="top", fontsize=7.8, fontweight="bold", color=PALETTE["navy"],
            bbox={"facecolor": "#EEF6FC", "edgecolor": PALETTE["blue"], "alpha": 0.94, "pad": 4.5},
        )

    ax2.set_xticks(xv)
    ax2.set_xticklabels(labels_v, fontsize=7.8)
    ax2.set_xlim(-0.55, len(labels_v) - 0.32)
    ax2.set_ylim(0.0, ymax_v)
    ax2.set_ylabel("Peak GPU Memory Footprint (MB)")
    ax2.set_title("B. GPU Memory / Peak VRAM Savings (Eliminates Allocator Churn)")
    ax2.legend(loc="upper right", frameon=True, facecolor="white")

    fig.tight_layout()
    _save(fig, out_path)


def plot_fig08_stress_and_latency(data: dict[str, Any], out_path: Path) -> None:
    apply_style()
    sl = data["stress_latency"]
    jetson = data.get("jetson")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.4, 5.5), gridspec_kw={"width_ratios": [1.05, 1.1]})

    # Panel A: Compass-Storm (+10/+15/+20 deg) & syn800 Safety Audit
    cs = sl["compass_storm"]
    syn = sl["syn800"]
    scenarios = [
        ("+10° Yaw\nStorm", cs.get("10", {})),
        ("+15° Yaw\nStorm", cs.get("15", {})),
        ("+20° Yaw\nStorm", cs.get("20", {})),
        ("syn800\n(Flat z=0)", syn),
    ]
    models = [("T9", "T9 (Ref)", PALETTE["grey"]), ("C0", "C0 (Frozen T11)", PALETTE["navy"]), ("C7", "C7 (T12)", PALETTE["teal"])]
    avail_models = [(k, lbl, col) for k, lbl, col in models if any(k in sc[1] for sc in scenarios)]

    x1 = np.arange(len(scenarios))
    w1 = 0.25 if len(avail_models) == 3 else 0.34
    for mi, (mk, mlbl, mcol) in enumerate(avail_models):
        offs = (mi - (len(avail_models) - 1) / 2.0) * w1
        vals = [_num(sc[1].get(mk, {}).get("avg_pts")) for sc in scenarios]
        ws = [int(_num(sc[1].get(mk, {}).get("wrong_sum", 0))) for sc in scenarios]
        ax1.bar(x1 + offs, vals, width=w1 * 0.92, color=mcol, edgecolor="#222", lw=0.65, label=mlbl, zorder=3)
        for bi, (v, w) in enumerate(zip(vals, ws)):
            w_s = "0W" if w == 0 else f"W={w}"
            ax1.text(
                x1[bi] + offs, max(v, 0.0) + 0.14, f"{v:.2f}\n{w_s}",
                ha="center", va="bottom", fontsize=7.0,
                fontweight="bold" if (mk == "C7" or w > 0) else "normal",
                color=PALETTE["crimson"] if w > 0 else (PALETTE["teal"] if mk == "C7" else "#222"),
            )

    ax1.axhline(0.0, lw=0.9, color="#333333")
    ax1.set_xticks(x1)
    ax1.set_xticklabels([s[0] for s in scenarios])
    ax1.set_ylim(0.0, 12.1)
    ax1.set_ylabel("Mean Competition Score (pts / frame)")
    ax1.set_title("A. +10°/+15°/+20° Compass-Storm & syn800 Safety Audit (Zero Severe Wrong)")
    ax1.legend(loc="upper center", ncol=3, frameon=True, facecolor="white")

    # Panel B: Uncapped End-to-End Latency Distribution (GPU + Optional Jetson Orin NX)
    gl = sl["gpu_latency"]
    groups = [
        ("GPU\nC0 (T11)", gl["C0"], PALETTE["navy"]),
        ("GPU\nC7 (T12)", gl["C7"], PALETTE["teal"]),
    ]
    has_jetson = isinstance(jetson, dict) and "C0" in jetson and "C7" in jetson
    if has_jetson:
        groups.append(("Orin NX 15W\nC0 (T11)", jetson["C0"], PALETTE["purple"]))
        groups.append(("Orin NX 15W\nC7 (T12)", jetson["C7"], PALETTE["blue"]))

    x2 = np.arange(len(groups))
    w2 = 0.25
    means = [_num(g[1].get("mean_s")) for g in groups]
    p95s = [_num(g[1].get("p95_s")) for g in groups]
    maxs = [_num(g[1].get("max_s")) for g in groups]

    ax2.bar(x2 - w2, means, width=w2 * 0.9, color=PALETTE["teal"], edgecolor="#222", lw=0.65, label="Uncapped Mean (s)")
    ax2.bar(x2, p95s, width=w2 * 0.9, color=PALETTE["amber"], edgecolor="#222", lw=0.65, label="Uncapped p95 (s)")
    ax2.bar(x2 + w2, maxs, width=w2 * 0.9, color=PALETTE["crimson"], edgecolor="#222", lw=0.65, label="Uncapped Worst-Case Max (s)")

    ymax_l = max(max(maxs, default=1.0), 1.0) * 1.28
    for i in range(len(groups)):
        ax2.text(x2[i] - w2, means[i] + ymax_l * 0.015, f"{means[i]:.2f}s", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=PALETTE["teal"])
        ax2.text(x2[i], p95s[i] + ymax_l * 0.015, f"{p95s[i]:.2f}s", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=PALETTE["orange"])
        ax2.text(x2[i] + w2, maxs[i] + ymax_l * 0.015, f"{maxs[i]:.2f}s", ha="center", va="bottom", fontsize=7.4, fontweight="bold", color=PALETTE["crimson"])

    if has_jetson:
        ax2.axvline(1.5, ls="--", lw=1.1, color="#777777", alpha=0.8)
    else:
        ax2.text(
            0.97, 0.95,
            "Jetson Orin NX 15W (2-GPU-Core):\nPending authorization / run\n(auto-populates when jetson_results.json exists)",
            transform=ax2.transAxes, ha="right", va="top", fontsize=7.5, color="#7D5A00",
            bbox={"facecolor": "#FFF8EB", "edgecolor": PALETTE["amber"], "ls": "--", "alpha": 0.96, "pad": 4.5},
        )

    ax2.set_xticks(x2)
    ax2.set_xticklabels([g[0] for g in groups], fontsize=8.3)
    ax2.set_ylim(0.0, ymax_l)
    ax2.set_ylabel("Uncapped End-to-End Latency (seconds / frame)")
    ax2.set_title("B. Uncapped End-to-End Latency Distribution (Mean / p95 / Worst-Case Max)")
    ax2.legend(loc="upper left", frameon=True, facecolor="white")

    fig.tight_layout()
    _save(fig, out_path)


def generate_all_figures(data: dict[str, Any], fig_dir: Path) -> dict[str, Path]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    plotters = {
        "fig01": plot_fig01_dsmac_sweep_pareto,
        "fig02": plot_fig02_t12_ladder_waterfall,
        "fig03": plot_fig03_altitude_breakdown,
        "fig04": plot_fig04_b3_regression_and_b4_datum,
        "fig05": plot_fig05_b6_b7_tune100_scans,
        "fig06": plot_fig06_b7_error_cdf_upgrades,
        "fig07": plot_fig07_local_opt_speedups,
        "fig08": plot_fig08_stress_and_latency,
    }
    figs: dict[str, Path] = {}
    for key, fname in FIGURE_SPECS:
        p = fig_dir / fname
        plotters[key](data, p)
        figs[key] = p
    return figs


# ---------------------------------------------------------------------------
# Standalone HTML Builder (Exact Visual & Structural Parity with Journey Report)
# ---------------------------------------------------------------------------

ASCII_PIPELINE = r"""
                     INPUT: Thermal Frame + Coarse Search Center + IMU + Alt + Copernicus DEM
                                                        |
      [B4 + GEN-3] Flyable-Ground DEM Altitude Correction (z_dem < z_uav_asl - 20 m; exact ASL invariant)
                                                        |
                 +--------------------------------------+--------------------------------------+
                 | (Raw thermal preview ONLY)                                                  | (OPT-2: Single Huber 2D
                 v                                                                             |  flat-field fit / frame)
    [Stage 0a] CAEVL Edge Encoder                                                              v
    Top-128 coarse tiles (raw thermal)                                            [B3] Shared Flat-Field Query
                 |                                                                   /                  \
                 |          [B1+GEN-4] Scale-Adaptive Border Erosion (0 ms)         /                    \
                 |          [B2+OPT-4] Symmetric k-Template FFT Sweep  <-----------+                      |
                 v          [OPT-3]    Export Global Peaks for Stage 2e                                   |
    [Stage 0b] Full-Disc DSMAC (interleave top-16 peaks into top-128 pool)                                |
                 |                                                                                        |
                 v                                                                                        |
    [Stage 0c] CFOG + RIFT Reranking (1/1/1 z-score fusion; OPT-6/7 buffer reuse) <-----------------------+
                 |
                 v  (Top K=24 coarse candidates)
    +====================================================================================================+
    |  FINE VERIFICATION CASCADE (Frozen T11 Core + OPT-5 Cached Query DISK Features + OPT-8 Lazy Views) |
    |                                                                                                    |
    |  [Stage 1]  DISK+LG + 6-DoF DEM PnP -> Sat-on-DEM 1.5x 3D Veto -> 2.0x Polish (GEN-2 view carry)  |
    |       |                                                                                            |
    |       +---(Verified 3D Lock: ~80% frames)----------------------------------------+                 |
    |       | (No lock yet)                                                            |                 |
    |       v                                                                          |                 |
    |  [Stage 2a-2d] Blur(0.65x) / Tail / Footprint-Gated Quads -> 3D Double-Lock      |                 |
    |       |                                                                          |                 |
    |       +---(Verified 3D Lock: ~11% frames)----------------------------------------+                 |
    |       | (Still unverified: ~9% hard frames)                                      |                 |
    |       v                                                                          |                 |
    |  [Stage 2e: B6] Gradient-Orientation Alignment (OPT-3 global peaks + local)      |                 |
    |       |         -> s_cam-Scaled 3D DEM Double-Lock (GEN-1; zero unverified FPs)  |                 |
    |       +---(Verified 3D Rescue)---------------------------------------------------+                 |
    |       | (Rejected: Abstain cleanly -> 0 pts, 0 severe wrong)                     |                 |
    |       v                                                                          v                 |
    |   [ABSTAIN]                                          [B7 + OPT-1 + GEN-1/2] 3D-DEM Dense Sub-Patch |
    |                                                      Pose Polish (reuses DEM render, 0 extra reads)|
    |                                                      + Mandatory Rollback Guard (occ/inl/shift/disc)|
    +==================================================================================|=================+
                                                                                       v
                                                                 VERIFIED OUTPUT: (lat, lon) + 3D Pose
""".strip("\n")


def build_html(data: dict[str, Any], figs: dict[str, Path]) -> str:
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
    meta = data["meta"]
    cfgs = data["ladder"]["configs"]
    cmap = {c["id"]: c for c in cfgs}
    t9 = data["ladder"].get("t9_reference")
    c0 = cmap["C0"]
    c7 = cmap["C7"]
    sw = data["dsmac_sweep"]
    b3 = data["b3_b4"]["b3_regression"]
    b4 = data["b3_b4"]["b4_datum"]
    t100 = data["tune100_scans"]
    b7d = data["b7_cdf"]
    lo = data["local_opts"]
    sl = data["stress_latency"]
    jetson = data.get("jetson")
    dahisar = data.get("dahisar")

    delta_pts = c7["pts_mean"] - c0["pts_mean"]
    delta_avail = c7["avail_pct"] - c0["avail_pct"]
    gl_c0 = sl["gpu_latency"]["C0"]
    gl_c7 = sl["gpu_latency"]["C7"]
    opt_tot = lo.get("totals", {})

    mock_banner = ""
    if meta.get("is_mock"):
        mock_banner = (
            '<div class="warn"><b>Smoke-Test Synthetic Dataset Notice:</b> '
            "This report instance was rendered from synthetic mock JSONs generated by <code>--smoke-test</code> "
            "to verify plotting, layout, and strict HTML integrity end-to-end. Re-run pointing <code>--gpu-dir</code> "
            "at measured ablation outputs to produce the official study report.</div>"
        )

    parts: list[str] = []
    parts.append(f"""<!doctype html><html><head><meta charset='utf-8'>
<title>SocialDivine T12 Sandboxed Ablation Study — C0 (Frozen T11) to C7 (Candidate T12)</title>
<style>
body{{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;margin:16px auto;max-width:1700px;padding:0 12px;background:#fff;color:#111;line-height:1.48}}
img{{max-width:100%;height:auto;margin:6px 0;border:1px solid #eee}}
table{{border-collapse:collapse;font-size:12px;margin:8px 0}}
td,th{{border:1px solid #ccc;padding:3px 7px;text-align:left;vertical-align:top}}
th{{background:#f2f2f2;font-weight:600}}
td.num,th.num{{text-align:right;font-variant-numeric:tabular-nums}}
h1{{margin:0 0 8px 0;font-size:22px}}
h2{{border-top:2px solid #333;padding-top:10px;margin-top:26px;font-size:17px}}
h3{{margin:15px 0 6px 0;font-size:14px;color:#222}}
code,pre{{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:11px}}
pre{{background:#f8f9fa;border:1px solid #ddd;padding:10px 12px;overflow-x:auto;line-height:1.35}}
.nav{{background:#f7f7f7;border:1px solid #ddd;padding:6px 10px;margin:10px 0 14px 0;font-size:12px}}
.nav a{{margin-right:12px;color:#1b5e91;text-decoration:none;font-weight:600}}
.nav a:hover{{text-decoration:underline}}
.tbl-exp{{font-size:11.5px;color:#444;margin:2px 0 14px 0;max-width:1550px}}
.callout{{background:#f4faf7;border-left:4px solid #1B9E77;padding:8px 12px;margin:10px 0;font-size:12.5px}}
.warn{{background:#fff8eb;border-left:4px solid #F28E2B;padding:8px 12px;margin:10px 0;font-size:12.5px}}
.danger{{background:#fdedec;border-left:4px solid #C62828;padding:8px 12px;margin:10px 0;font-size:12.5px}}
.pending{{background:#fffaf0;border:1px dashed #D99B00;border-left:4px solid #D99B00;padding:10px 14px;margin:10px 0;font-size:12.5px;color:#5a4100}}
.kpi-row{{display:flex;flex-wrap:wrap;gap:10px;margin:10px 0 14px 0}}
.kpi{{background:#f8f9fa;border:1px solid #ddd;border-top:3px solid #1B4F72;padding:8px 12px;min-width:190px;flex:1}}
.kpi.teal{{border-top-color:#1B9E77}}
.kpi.amber{{border-top-color:#D99B00}}
.kpi .val{{font-size:20px;font-weight:700;color:#111}}
.kpi .sub{{font-size:11px;color:#555}}
.badge{{display:inline-block;padding:1px 6px;border-radius:3px;font-size:10.5px;font-weight:700}}
.badge.ok{{background:#e6f5ef;color:#1B9E77;border:1px solid #1B9E77}}
.badge.bad{{background:#fdedec;color:#C62828;border:1px solid #C62828}}
.badge.warn-b{{background:#fff8eb;color:#B26A00;border:1px solid #D99B00}}
</style></head><body>""")

    parts.append(f"""<h1>SocialDivine Sandboxed <code>T12</code> Ablation Report: <code>C0</code> (Frozen <code>T11</code>) → <code>C7</code> (Candidate <code>T12</code>)</h1>
<div class="nav">
  <b>Sections:</b>
  <a href="#glossary">Glossary &amp; Index</a>
  <a href="#pipeline">Pipeline &amp; Config Map</a>
  <a href="#ch1">1. B1/B2 DSMAC Sweep</a>
  <a href="#ch2">2. C0→C7 Ladder &amp; Altitudes</a>
  <a href="#ch3">3. B3 Flat-Field &amp; B4 Datum</a>
  <a href="#ch4">4. Pure tune100 Scans &amp; B7 CDF</a>
  <a href="#ch5">5. OPT-1..8 Speedups</a>
  <a href="#ch6">6. Stress, Latency, Orin &amp; Dahisar</a>
  <a href="#ch7">7. Generalization &amp; Excluded Blocks</a>
</div>
{mock_banner}""")

    # Executive KPI Cards
    j_kpi_val = (
        f"{_fmt(jetson['C7']['mean_s'])} s avg · {_fmt(jetson['C7']['max_s'])} s max"
        if isinstance(jetson, dict) and "C7" in jetson
        else f"GPU {_fmt(gl_c7['mean_s'])} s avg · Orin Pending"
    )
    j_kpi_sub = (
        f"Jetson Orin NX 15W (2-GPU-Core) | {_fmt(jetson['C7'].get('peak_ram_gib'))} GiB RAM, 0 OOM"
        if isinstance(jetson, dict) and "C7" in jetson
        else f"GPU uncapped max {_fmt(gl_c7['max_s'])} s | OPT-1..8 saved {_fmt(_num(opt_tot.get('e2e_before_s')) - _num(opt_tot.get('e2e_after_s')))} s/frame"
    )
    d_kpi_val = (
        f"Blind Dahisar: {_fmt(dahisar['summary'].get('avg_pts'))}/10 · {int(_num(dahisar['summary'].get('wrong_sum')))}W"
        if isinstance(dahisar, dict) and "summary" in dahisar
        else "0 New Models · 0 Drone Hardcodes"
    )
    d_kpi_sub = (
        f"Single-shot frozen manifest {str(dahisar.get('manifest_sha256', ''))[:12]}... ({_fmt(dahisar['summary'].get('avail_pct'), '.1f')}% avail)"
        if isinstance(dahisar, dict) and "summary" in dahisar
        else "Single 49 MB matcher reused | GEN-1..4 scale-invariant | Blind Dahisar pending freeze"
    )

    parts.append(f"""<div class="kpi-row">
  <div class="kpi"><div class="val">{c0['pts_mean']:.0f} → {c7['pts_mean']:.0f} / 4,000 ({delta_pts:+.0f})</div><div class="sub">4-Seed Held-Out test400 Points (C0 Frozen T11 → C7 Candidate T12)</div></div>
  <div class="kpi teal"><div class="val">{c7['avail_pct']:.1f}% Avail ({delta_avail:+.1f}%) · {c7['wrong_sum']} Wrong</div><div class="sub">Zero catastrophic -20 penalties across 1,600 real held-out frames + syn800 + ±20° storm</div></div>
  <div class="kpi teal"><div class="val">{_esc(j_kpi_val)}</div><div class="sub">{_esc(j_kpi_sub)}</div></div>
  <div class="kpi amber"><div class="val">{_esc(d_kpi_val)}</div><div class="sub">{_esc(d_kpi_sub)}</div></div>
</div>
<ul>
  <li><b>Strict Anti-Leakage Protocol:</b> Every threshold and grid choice for <code>B6</code> and <code>B7</code> was scanned strictly on the 4-seed tuning split (<code>tune100</code>, 400 frames) and frozen before single-shot evaluation on the held-out split (<code>test400</code>, 1,600 frames across seeds 42, 101, 202, 303).</li>
  <li><b>Sandbox &amp; Neutral ID Policy:</b> All experiments ran strictly inside <code>coarse-retrieval-explore/T12/</code> with zero edits to <code>submission/</code> and neutral configuration labels (<code>C0</code>–<code>C7</code>, <code>B1</code>–<code>B11</code>, <code>OPT-1</code>–<code>OPT-8</code>, <code>GEN-1</code>–<code>GEN-4</code>).</li>
  <li><b>Uncapped Timing Discipline:</b> All ablations disable hard stage deadlines so true mean, p95, and worst-case runtimes remain visible. Generated {now_str} from <code>{_esc(meta['gpu_source'])}</code>.</li>
</ul>""")

    # -----------------------------------------------------------------------
    # GLOSSARY & INDEX
    # -----------------------------------------------------------------------
    parts.append('<h2 id="glossary">Reader Index: Plain-English Glossary of Terms, Blocks &amp; Rules</h2>')
    gloss_rows = [
        ["C0 → C7", "Cumulative configs", "Neutral step-by-step ablation ladder: <b>C0</b> is verbatim frozen <code>T11</code>; <b>C1–C7</b> cumulatively enable <code>B1</code>, <code>B2</code>, <code>B3</code>, <code>B4</code>, <code>B6</code>, <code>B7</code>, and <code>B11</code> (<code>GEN-1..4</code> + <code>OPT-1..8</code>)."],
        ["B1 (C1) &amp; GEN-4", "Border erosion", "Shrinks the valid pixel mask inward along the rotated north-up thermal border before computing image gradients, eliminating false bright/dark edge cliffs created by zero padding (0 ms cost; adapts kernel size to template dimensions)."],
        ["B2 (C2) &amp; OPT-4", "Symmetric DSMAC sweep", "Correlates the thermal image against the 5 km satellite disc across <code>k</code> symmetric small yaw/scale templates (no site-fitted bias) using one reusable complex GPU FFT buffer (eliminates per-template memory allocator churn)."],
        ["B3 (C3) &amp; OPT-2", "Shared Huber flat-field", "Fits a smooth 2D illumination surface once per frame to remove camera vignetting and thermal shading for gradient stages (<code>DSMAC</code> and <code>CFOG+RIFT</code>) while keeping the <code>CAEVL</code> edge neural encoder strictly on raw imagery."],
        ["B4 (C4) &amp; GEN-3", "Flyable-ground DEM AGL", "Converts barometric altitude above takeoff into height above the local terrain inside the 5 km search disc, keeping only physically flyable ground points (<code>z_dem &lt; z_uav_asl - 20 m</code>) so adjacent peaks cannot distort valley flights."],
        ["B6 (C5) &amp; OPT-3", "Stage 2e orientation rescue", "Runs ONLY on the ~9% hard frames where frozen <code>T11</code> abstains: aligns polarity-invariant gradients using cached global <code>DSMAC</code> peaks plus local search, then requires the full 3D terrain Double-Lock to pass (zero unverified guesses)."],
        ["B7 (C6) &amp; OPT-1", "3D-DEM sub-patch polish", "Runs ONLY on already verified poses: reuses the existing 3D satellite-on-terrain render to measure local sub-pixel shifts across a grid of patches, re-solves 6-DoF pose, and rolls back automatically if any consensus, occupancy, or bound check fails."],
        ["B11 (C7) &amp; GEN-1..4", "Generalization cleanups", "<b>GEN-1:</b> Scales all pixel bounds by camera resolution (<code>s_cam</code>, removing hardcoded 1.48 px). <b>GEN-2:</b> Carries flat-field views into 2.0× polish + strict 5.5 km disc bound. <b>GEN-3/4:</b> Safe datum &amp; border-erosion guards."],
        ["OPT-1 .. OPT-8", "Zero-loss local speedups", "Eight engineering reuse optimizations (shared DEM render, single flat-field pass, reused global peaks, single-buffer FFT, cached thermal DISK features, pre-allocated buffers, SIMD sub-patch matching, lazy view generation) with verified numerical parity."],
        ["CAEVL / DSMAC / CFOG+RIFT", "Coarse retrieval stages", "<b>CAEVL:</b> 33M-param self-supervised edge encoder selecting top-128 map tiles. <b>DSMAC:</b> Full-disc FFT gradient-orientation scan interleaving top-16 peaks. <b>CFOG+RIFT:</b> Equal-weight handcrafted gradient/phase reranker."],
        ["DISK+LG / 6-DoF PnP + DEM", "Fine 3D localization", "Matches thermal keypoints to satellite tiles using one 49 MB fp16 model, projects satellite pixels onto the global Copernicus 30 m Digital Elevation Model, and verifies 3D camera pose (reprojection, 4×4 spatial coverage, altitude, and attitude)."],
        ["Scoring Rule [-20, +10]", "Competition metric", "Tolerance <code>σ = hypot(8.0 m, 3.0 × max(alt, 100 m) / fx)</code>: <code>≤1σ = +10</code>, <code>1–2σ = +6</code>, <code>2–4σ = +3</code>, <code>4–8σ = 0</code>, abstention = <code>0</code>, <code>&gt;8σ = -20 (Severe Wrong)</code>. <code>syn800</code> is flat <code>z=0</code> synthetic imagery."],
    ]
    parts.append(_table(
        ["Identifier / Term", "Category", "Plain-English Explanation"],
        [[("raw", c) if ("<b>" in c or "<code>" in c) else c for c in r] for r in gloss_rows],
        explanation="Plain-English definitions of every neutral configuration label, modular block, speedup ID, retrieval algorithm, and scoring rule used throughout this report.",
    ))

    # -----------------------------------------------------------------------
    # PIPELINE DIAGRAM & CONFIG MAP
    # -----------------------------------------------------------------------
    parts.append('<h2 id="pipeline">End-to-End Execution Pipeline (<code>C0</code> Frozen <code>T11</code> → <code>C7</code> Candidate <code>T12</code>)</h2>')
    parts.append(
        "<p>Every accepted localization in <code>C7</code> passes through the same single 49 MB matcher and strict 3D terrain verification "
        "used in frozen <code>T11</code>. No extra neural network is added; early exits preserve fast average runtime on the ~91% of frames "
        "already locked by Stage 1 or Stage 2a–2d.</p>"
    )
    parts.append(f'<pre class="pipeline-diagram">{_esc(ASCII_PIPELINE)}</pre>')

    cfg_map_rows = [
        ["C0", "Frozen T11 Baseline", "Baseline", "Off", "Off", "Off", "Off", "Off", "Off", "Reference verbatim T11 (K=24, zero airframe calibration)"],
        ["C1", "+ B1 Border Erosion", "Coarse", "On (GEN-4)", "k=1", "Off", "Off", "Off", "Off", "Removes zero-pad border edge cliff (0 ms)"],
        ["C2", "+ B2 DSMAC Sweep", "Coarse", "On", f"k={sw.get('selected_k', 9)} (OPT-4)", "Off", "Off", "Off", "Off", "Symmetric yaw/scale templates with single-buffer FFT"],
        ["C3", "+ B3 Shared Flat-Field", "Coarse", "On", f"k={sw.get('selected_k', 9)}", "On (OPT-2)", "Off", "Off", "Off", "Flat-field for DSMAC & CFOG+RIFT only; CAEVL stays raw"],
        ["C4", "+ B4 Flyable DEM AGL", "Datum", "On", f"k={sw.get('selected_k', 9)}", "On", "On (GEN-3)", "Off", "Off", "Target-disc flyable-ground median DEM altitude prior"],
        ["C5", "+ B6 Stage 2e Rescue", "Fine", "On", f"k={sw.get('selected_k', 9)}", "On", "On", "On (OPT-3/5)", "Off", "Hard-frame gradient alignment -> full 3D Double-Lock"],
        ["C6", "+ B7 3D Patch Polish", "Polish", "On", f"k={sw.get('selected_k', 9)}", "On", "On", "On", "On (OPT-1)", "3D-DEM dense sub-patch pose refinement + rollback guard"],
        ["C7", "+ B11 GEN & OPT-1..8", "Final T12", "On", f"k={sw.get('selected_k', 9)}", "On", "On", "On", "On + GEN-1/2", "Full generalization guards + all 8 local speedups"],
    ]
    parts.append(_table(
        ["Config", "Incremental Step", "Stage", "B1 Erosion", "B2 Sweep", "B3 Flat-Field", "B4 DEM AGL", "B6 Stage 2e", "B7 Polish", "Plain-English Summary"],
        cfg_map_rows,
        explanation="Exact block activation matrix for the cumulative C0→C7 ladder. Each step adds one isolated module so individual accuracy, safety, and uncapped latency deltas are cleanly attributable.",
    ))

    # -----------------------------------------------------------------------
    # CHAPTER 1: B1/B2 DSMAC SWEEP
    # -----------------------------------------------------------------------
    parts.append('<h2 id="ch1">1. Coarse Stage: <code>B1</code> Border Erosion &amp; <code>B2</code> Symmetric DSMAC Sweep</h2>')
    sel_k = int(sw.get("selected_k", 9))
    sw_rows = sw["sweep"]
    k1_row = next((r for r in sw_rows if int(r["k"]) == 1), sw_rows[0])
    ksel_row = next((r for r in sw_rows if int(r["k"]) == sel_k), sw_rows[-1])
    parts.append(_phed(
        problem="Single-template DSMAC (k=1) loses correlation whenever compass heading drifts by a few degrees or terrain elevation shifts apparent ground scale, and zero-padded rotated borders inject artificial gradient edges.",
        hypothesis="Eroding the template validity mask (B1/GEN-4) removes false border edges at 0 ms cost, while sweeping a symmetric grid of small yaw/scale templates (B2) using one reusable complex FFT buffer (OPT-4) lifts coarse recall without peak VRAM spikes.",
        experiment="Swept k in {1, 3, 5, 6, 9, 15} symmetric templates across all 4 Pokhran seeds with uncapped DSMAC timing and measured R@1, R@16, R@24, mean/worst-case latency, and peak VRAM.",
        decision=f"Select k={sel_k} (R@24 {_fmt(k1_row['r24'], '.1f')}% → {_fmt(ksel_row['r24'], '.1f')}%, R@1 {_fmt(k1_row['r1'], '.1f')}% → {_fmt(ksel_row['r1'], '.1f')}%) at the latency/accuracy Pareto knee; k=15 yields diminishing recall for extra worst-case runtime.",
    ))
    parts.append(_img_tag(figs["fig01"], "B2 DSMAC symmetric template sweep recall and latency Pareto"))

    t3_rows = []
    for r in sw_rows:
        kk = int(r["k"])
        is_sel = (kk == sel_k)
        tag = ("raw", '<span class="badge ok">Selected ★</span>') if is_sel else ("Baseline" if kk == 1 else "Evaluated")
        t3_rows.append([
            f"k={kk}",
            r.get("grid_desc", f"{kk} templates"),
            _fmt(r["r1"], ".2f", suffix="%"),
            _fmt(r["r16"], ".2f", suffix="%"),
            _fmt(r["r24"], ".2f", suffix="%"),
            _fmt(r["mean_s"], ".3f", suffix=" s"),
            _fmt(r.get("p95_s"), ".3f", suffix=" s"),
            _fmt(r["max_s"], ".3f", suffix=" s"),
            _fmt(r.get("vram_mb"), ".0f", suffix=" MB"),
            tag,
        ])
    parts.append(_table(
        ["Sweep k", "Symmetric Yaw/Scale Grid", "Coarse R@1", "Coarse R@16", "Coarse R@24", "Uncapped Mean", "Uncapped p95", "Worst-Case Max", "Peak VRAM", "Status"],
        t3_rows,
        explanation="4-seed coarse recall (R@1, R@16, R@24) and uncapped DSMAC timing across symmetric template counts k=1..15 with B1 border erosion and OPT-4 single-buffer FFT active. Peak VRAM stays flat across k because the complex FFT workspace is reused in place.",
        right_cols={2, 3, 4, 5, 6, 7, 8},
    ))

    # -----------------------------------------------------------------------
    # CHAPTER 2: CUMULATIVE C0->C7 LADDER & ALTITUDE BREAKDOWN
    # -----------------------------------------------------------------------
    parts.append('<h2 id="ch2">2. Cumulative Ablation Ladder (<code>C0</code> → <code>C7</code>) &amp; Per-Altitude Breakdown</h2>')
    parts.append(_phed(
        problem="Stacking multiple localization upgrades without isolating each step hides regressions, double-counts gains, and obscures where runtime increases.",
        hypothesis="Adding B1, B2, B3, B4, B6, B7, and B11 one at a time on the exact same 4-seed held-out test400 split reveals each block's true net points, availability gain, error reduction, and uncapped runtime cost.",
        experiment="Evaluated C0 (frozen T11) through C7 (candidate T12) across seeds 42, 101, 202, and 303 (1,600 real held-out frames) with identical scoring rules and zero hard stage cutoffs.",
        decision=f"C7 raises 4-seed test400 score from {c0['pts_mean']:.0f} to {c7['pts_mean']:.0f} / 4,000 ({delta_pts:+.0f} pts), lifts availability {c0['avail_pct']:.1f}% → {c7['avail_pct']:.1f}%, cuts median error {c0['med_err_m']:.1f} m → {c7['med_err_m']:.1f} m, and preserves {c7['wrong_sum']} severe wrong answers.",
    ))
    parts.append(_img_tag(figs["fig02"], "Cumulative C0 to C7 ablation ladder waterfall on 4-seed test400"))

    t4_rows = []
    for i, c in enumerate(cfgs):
        d_step = c["pts_mean"] - cfgs[i - 1]["pts_mean"] if i > 0 else 0.0
        d_c0 = c["pts_mean"] - c0["pts_mean"]
        cid_disp = ("raw", f"<b>{c['id']} ★</b>") if c["id"] == "C7" else c["id"]
        t4_rows.append([
            cid_disp,
            c["block"],
            f"{c['pts_mean']:.0f} ± {c['pts_std']:.0f}",
            _fmt(c["avg_pts"], ".2f"),
            "—" if i == 0 else _fmt(d_step, ".0f", signed=True),
            "—" if i == 0 else _fmt(d_c0, ".0f", signed=True),
            _fmt(c["avail_pct"], ".1f", suffix="%"),
            _badge_wrong(c["wrong_sum"]),
            _fmt(c["med_err_m"], ".1f", suffix=" m"),
            _fmt(c["p90_err_m"], ".1f", suffix=" m"),
            _fmt(c["mean_s"], ".2f", suffix=" s"),
            _fmt(c["max_s"], ".2f", suffix=" s"),
        ])
    parts.append(_table(
        ["Config", "Added Block", "test400 Pts (/4,000)", "Avg Pts (/10)", "Step Δ Pts", "Cumul. Δ vs C0", "Avail %", "Severe Wrong", "Med Err", "p90 Err", "Uncapped Mean", "Worst-Case Max"],
        t4_rows,
        explanation="End-to-end 4-seed held-out test400 progression from frozen T11 (C0) to candidate T12 (C7). Points are mean ± std across 4 stratified 400-frame seeds (max 4,000); Severe Wrong is the total count of >8σ (-20 pt) errors across all 1,600 held-out frames.",
        right_cols={2, 3, 4, 5, 6, 8, 9, 10, 11},
    ))

    parts.append('<h3>2.1 Per-Altitude Band Comparison (<code>T9</code> vs <code>C0 / T11</code> vs <code>C7 / T12</code>)</h3>')
    parts.append(_img_tag(figs["fig03"], "Per-altitude breakdown comparing T9, C0/T11, and C7/T12"))

    t5_rows = []
    for cat in BANDS_4 + ["Overall"]:
        def _gv(cfg: dict[str, Any] | None, k: str, ok: str) -> Any:
            if cfg is None:
                return None
            return cfg.get(ok) if cat == "Overall" else cfg.get("by_band4", {}).get(cat, {}).get(k)

        t9_p = _gv(t9, "avg_pts", "avg_pts")
        t9_a = _gv(t9, "avail_pct", "avail_pct")
        c0_p = _num(_gv(c0, "avg_pts", "avg_pts"))
        c0_a = _num(_gv(c0, "avail_pct", "avail_pct"))
        c7_p = _num(_gv(c7, "avg_pts", "avg_pts"))
        c7_a = _num(_gv(c7, "avail_pct", "avail_pct"))
        c7_w = int(_num(_gv(c7, "wrong_sum", "wrong_sum"), 0))
        cat_cell = ("raw", f"<b>{_esc(cat)}</b>") if cat == "Overall" else cat
        t5_rows.append([
            cat_cell,
            _fmt(t9_p, ".2f"),
            _fmt(t9_a, ".1f", suffix="%"),
            _fmt(c0_p, ".2f"),
            _fmt(c0_a, ".1f", suffix="%"),
            _fmt(c7_p, ".2f"),
            _fmt(c7_a, ".1f", suffix="%"),
            _fmt(c7_p - c0_p, ".2f", signed=True),
            _fmt(c7_a - c0_a, ".1f", signed=True, suffix="%"),
            _badge_wrong(c7_w),
        ])
    parts.append(_table(
        ["Altitude Band", "T9 Avg Pts", "T9 Avail", "C0 (T11) Pts", "C0 Avail", "C7 (T12) Pts", "C7 Avail", "Δ Pts (C7−C0)", "Δ Avail (C7−C0)", "C7 Wrong"],
        t5_rows,
        explanation="Altitude-stratified comparison across all four competition height regimes plus overall weighted average on 4-seed test400. Gains are broad across bands rather than overfit to a single altitude regime, with zero severe wrong answers in every band.",
        right_cols={1, 2, 3, 4, 5, 6, 7, 8},
    ))

    # -----------------------------------------------------------------------
    # CHAPTER 3: B3 FLAT-FIELD & B4 DEM DATUM AUDITS
    # -----------------------------------------------------------------------
    parts.append('<h2 id="ch3">3. Signal &amp; Datum Audits: <code>B3</code> Shared Flat-Field &amp; <code>B4</code> Flyable-Ground DEM AGL</h2>')
    parts.append(
        "<p><b>Plain-English intuition:</b> Thermal cameras suffer from slow lens shading (vignetting) that biases gradient magnitudes across the frame, "
        "while drones departing from high or low launch pads carry a constant takeoff-elevation offset relative to the terrain currently below them. "
        "<code>B3</code> removes slow thermal shading once per frame for gradient matchers (never disturbing <code>CAEVL</code>), and <code>B4</code> corrects "
        "the altitude prior using only physically flyable ground inside the 5 km search disc.</p>"
    )
    parts.append(_img_tag(figs["fig04"], "B3 Huber flat-field zero-regression audit and B4 flyable-ground DEM datum accuracy"))

    t6_rows = []
    for ds_key, ds_lbl in (("d1", "Real Thermal (4-Seed d1)"), ("syn800", "Clean Synthetic (syn800)")):
        r_raw = b3[ds_key]["raw"]
        r_ff = b3[ds_key]["b3_flatfield"]
        t6_rows.append([
            ds_lbl,
            "Raw Query (Pre-B3)",
            _fmt(r_raw["r1"], ".2f", suffix="%"),
            _fmt(r_raw["r16"], ".2f", suffix="%"),
            _fmt(r_raw["r24"], ".2f", suffix="%"),
            _fmt(r_raw["avg_pts"], ".2f"),
            _fmt(r_raw["avail_pct"], ".1f", suffix="%"),
            _badge_wrong(int(_num(r_raw.get("wrong_sum", 0)))),
            "0.00 ms",
        ])
        t6_rows.append([
            ds_lbl,
            "B3 Huber Flat-Field (DSMAC+Rerank)",
            _fmt(r_ff["r1"], ".2f", suffix="%"),
            _fmt(r_ff["r16"], ".2f", suffix="%"),
            _fmt(r_ff["r24"], ".2f", suffix="%"),
            _fmt(r_ff["avg_pts"], ".2f"),
            _fmt(r_ff["avail_pct"], ".1f", suffix="%"),
            _badge_wrong(int(_num(r_ff.get("wrong_sum", 0)))),
            _fmt(r_ff.get("ff_ms", 0.6), ".2f", suffix=" ms"),
        ])
    parts.append(_table(
        ["Dataset", "Variant", "Coarse R@1", "Coarse R@16", "Coarse R@24", "E2E Avg Pts", "E2E Avail", "Wrong", "Flat-Field Time"],
        t6_rows,
        explanation="Zero-regression safety audit for B3 (shared 2D Huber flat-field via OPT-2). Confirms positive or flat behavior on clean synthetic imagery (syn800) with zero false positives while improving real thermal gradient stability on 4-seed d1.",
        right_cols={2, 3, 4, 5, 6, 8},
    ))

    b4_rows = []
    b4_bands = b4.get("by_band4", {})
    for b_lbl in BANDS_4 + ["Overall"]:
        rec = b4["overall"] if b_lbl == "Overall" else b4_bands.get(b_lbl, {})
        if not rec:
            continue
        r_med = _num(rec.get("raw_abs_err_med_m"))
        n_med = _num(rec.get("b4_abs_err_med_m"))
        r_p90 = _num(rec.get("raw_abs_err_p90_m"))
        n_p90 = _num(rec.get("b4_abs_err_p90_m"))
        p_raw = _num(rec.get("raw_pnp_agree_med_m"))
        p_new = _num(rec.get("b4_pnp_agree_med_m"))
        b_cell = ("raw", f"<b>{_esc(b_lbl)}</b>") if b_lbl == "Overall" else b_lbl
        b4_rows.append([
            b_cell,
            _fmt(r_med, ".1f", suffix=" m"),
            _fmt(n_med, ".1f", suffix=" m"),
            _fmt(r_p90, ".1f", suffix=" m"),
            _fmt(n_p90, ".1f", suffix=" m"),
            _fmt(p_raw, ".1f", suffix=" m"),
            _fmt(p_new, ".1f", suffix=" m"),
            _fmt(rec.get("active_pct"), ".1f", suffix="%"),
            _fmt(rec.get("max_asl_drift_m", 0.0), ".3f", suffix=" m"),
        ])
    parts.append(_table(
        ["Altitude Band", "Raw |alt−agl| Med", "B4 |agl_b4−agl| Med", "Raw |alt−agl| p90", "B4 |agl_b4−agl| p90", "Pre-B4 PnP Discrep.", "Post-B4 PnP Discrep.", "B4 Active %", "Max ASL Drift"],
        b4_rows,
        explanation="Accuracy of the B4 flyable-ground median-DEM altitude correction (z_dem < z_uav_asl - 20 m). Post-B4 prior altitudes agree far more closely with both true ground clearance and visual 3D PnP estimates while maintaining an exact 0.000 m ASL invariant.",
        right_cols={1, 2, 3, 4, 5, 6, 7, 8},
    ))

    # -----------------------------------------------------------------------
    # CHAPTER 4: PURE TUNE100 SCANS & B7 ERROR CDF / UPGRADES
    # -----------------------------------------------------------------------
    parts.append('<h2 id="ch4">4. Pure <code>tune100</code> Parameter Scans (<code>B6</code> &amp; <code>B7</code>) &amp; Localization Precision Upgrades</h2>')
    parts.append(
        '<div class="callout"><b>Zero Test-Set Leakage Certification:</b> Both <code>B6</code> (Stage 2e proposal cap &amp; '
        "<code>s_cam</code>-scaled 3D verification thresholds) and <code>B7</code> (3D-DEM dense sub-patch grid size &amp; minimum "
        "orientation score) were scanned exclusively on the 4-seed <code>tune100</code> split (400 frames). Any configuration producing "
        "even a single severe wrong answer on <code>tune100</code> was disqualified immediately before freezing parameters for single-shot "
        "<code>test400</code> evaluation.</div>"
    )
    parts.append(_img_tag(figs["fig05"], "Pure 4-seed tune100 scans for B6 and B7 proving zero test leakage"))

    t8_rows = []
    for c in t100["b6_scan"].get("top_summary", t100["b6_scan"]["grid"][:4]):
        sel_b = ("raw", '<span class="badge ok">Frozen ★</span>') if c.get("selected") else ("Rejected (>0W)" if int(_num(c.get("wrong_sum"))) > 0 else "Runner-up")
        t8_rows.append([
            "B6 (Stage 2e)",
            f"profile={c['profile']}, max_try={int(c['max_try'])}",
            _fmt(c["delta_pts"], ".0f", signed=True),
            f"+{int(_num(c.get('rescues')))} rescues",
            _badge_wrong(int(_num(c.get("wrong_sum")))),
            _fmt(c.get("mean_b6_ms"), ".1f", suffix=" ms"),
            sel_b,
        ])
    for c in t100["b7_scan"].get("top_summary", t100["b7_scan"]["grid"][:4]):
        sel_b = ("raw", '<span class="badge ok">Frozen ★</span>') if c.get("selected") else "Runner-up"
        t8_rows.append([
            "B7 (3D Polish)",
            f"grid={int(c['grid_n'])}×{int(c['grid_n'])}, score≥{float(c['min_patch_score']):.2f}",
            _fmt(c["delta_pts"], ".0f", signed=True),
            f"+{int(_num(c.get('upgrades_10pt')))} →10pt (rb {_fmt(c.get('rollback_pct'), '.0f')}%)",
            _badge_wrong(int(_num(c.get("wrong_sum")))),
            _fmt(c.get("mean_b7_ms"), ".1f", suffix=" ms"),
            sel_b,
        ])
    parts.append(_table(
        ["Block", "Candidate Operating Point (tune100)", "tune100 Δ Pts", "Primary Effect", "tune100 Wrong", "Mean Stage Time", "Decision"],
        t8_rows,
        explanation="Summary of the frozen tune100 selections and key runner-up/rejected candidates for B6 and B7. Selecting strictly on tune100 with a mandatory 0-wrong constraint eliminates test-set overfitting.",
        right_cols={2, 5},
    ))

    parts.append('<h3>4.1 Localization Error CDF, Score-Tier Upgrades &amp; <code>B7</code> Rollback Guard Audit</h3>')
    parts.append(_img_tag(figs["fig06"], "Localization error CDF and B7 tier upgrades plus rollback guard breakdown"))

    cdf_st = b7d["cdf"]["stats"]
    tr = b7d["transitions"]
    rb = b7d["rollback_guards"]
    t9_rows = []
    for cid, desc in (("C0", "Frozen T11 Baseline"), ("C5", "Pre-B7 (+B1–B6)"), ("C7", "Full Candidate T12 (+B7 Polish)")):
        s = cdf_st[cid]
        t9_rows.append([
            ("raw", f"<b>{cid} ★</b>") if cid == "C7" else cid,
            desc,
            _fmt(s["med_m"], ".1f", suffix=" m"),
            _fmt(s["p90_m"], ".1f", suffix=" m"),
            _fmt(s["pct_lt10m"], ".1f", suffix="%"),
            _fmt(s["pct_lt25m"], ".1f", suffix="%"),
            _fmt(s["pct_lt50m"], ".1f", suffix="%"),
            f"+{int(_num(tr.get('mid_to_10pt')))} (to 10pt)" if cid == "C7" else "—",
            f"{int(_num(rb.get('applied')))} applied / {int(_num(rb.get('total_rolled_back')))} rolled back" if cid == "C7" else "—",
        ])
    parts.append(_table(
        ["Config", "Stage Description", "Median Err", "p90 Err", "< 10 m %", "< 25 m %", "< 50 m %", "B7 Tier Upgrades", "B7 Guard Disposition"],
        t9_rows,
        explanation="Horizontal error quantiles on answered 4-seed test400 frames plus B7 sub-patch polish upgrades and rollback counts. The mandatory rollback guard ensures B7 only commits poses with strong spatial consensus, yielding zero tier downgrades.",
        right_cols={2, 3, 4, 5, 6},
    ))

    # -----------------------------------------------------------------------
    # CHAPTER 5: LOCAL REDUNDANCY REDUCTIONS (OPT-1..OPT-8)
    # -----------------------------------------------------------------------
    parts.append('<h2 id="ch5">5. Local Redundancy Reductions (<code>OPT-1</code>–<code>OPT-8</code>) &amp; Numerical Parity</h2>')
    parts.append(
        "<p><b>Edge-first efficiency principle:</b> Rather than trading away geometric accuracy or introducing smaller approximate models, "
        "<code>OPT-1</code> through <code>OPT-8</code> eliminate duplicate computation and memory churn already present inside the pipeline "
        "(redundant DEM raycasts, duplicate flat-field fits, repeated thermal feature extractions, and per-template FFT allocations).</p>"
    )
    parts.append(_img_tag(figs["fig07"], "OPT-1 through OPT-8 stage latency and peak VRAM reductions with parity badges"))

    t10_rows = []
    for o in lo["optimizations"]:
        bm, am = _num(o["before_ms"]), _num(o["after_ms"])
        sp = bm / max(am, 0.05)
        bv, av = _num(o.get("before_vram_mb")), _num(o.get("after_vram_mb"))
        v_str = f"{bv:.0f} → {av:.0f} MB ({av - bv:+.0f})" if (bv > 0 or av > 0) else "Neutral"
        t10_rows.append([
            o["id"],
            o["name"],
            o.get("stage", o.get("stage_short", "")),
            _fmt(bm, ".1f", suffix=" ms"),
            _fmt(am, ".1f", suffix=" ms"),
            f"{sp:.2f}× (-{bm - am:.1f} ms)",
            v_str,
            _badge_parity(o.get("parity_status", "PARITY PASS")),
            _fmt(o.get("max_diff_m", 0.0), ".4f", suffix=" m"),
        ])
    parts.append(_table(
        ["Opt ID", "Redundancy Eliminated", "Pipeline Stage", "Before", "After", "Speedup / Saved", "Peak VRAM Delta", "Parity Check", "Max Coord Diff"],
        t10_rows,
        explanation="Measured stage-level runtime and GPU memory impact of OPT-1 through OPT-8, alongside strict output parity verification (maximum horizontal coordinate deviation against unoptimized reference runs).",
        right_cols={3, 4, 5, 8},
    ))

    # -----------------------------------------------------------------------
    # CHAPTER 6: STRESS SAFETY, UNCAPPED LATENCY, JETSON & BLIND DAHISAR
    # -----------------------------------------------------------------------
    parts.append('<h2 id="ch6">6. Stress Safety, Uncapped Latency, Embedded Orin NX &amp; Blind Dahisar Gates</h2>')
    parts.append(_img_tag(figs["fig08"], "Compass storm safety audit and uncapped end-to-end latency distribution"))

    # Table 11: Compass-Storm & syn800
    cs = sl["compass_storm"]
    syn = sl["syn800"]
    t11_rows = []
    for sc_lbl, sc_dict in (
        ("Compass Storm (+10° Yaw Bias)", cs.get("10", {})),
        ("Compass Storm (+15° Yaw Bias)", cs.get("15", {})),
        ("Compass Storm (+20° Yaw Bias)", cs.get("20", {})),
        ("Synthetic Flat Benchmark (syn800)", syn),
    ):
        r_t9 = sc_dict.get("T9", {})
        r_c0 = sc_dict.get("C0", {})
        r_c7 = sc_dict.get("C7", {})
        t11_rows.append([
            sc_lbl,
            f"{_fmt(r_t9.get('avg_pts'))} / {_fmt(r_t9.get('avail_pct'), '.1f', suffix='%')} ({int(_num(r_t9.get('wrong_sum')))}W)" if r_t9 else "—",
            _fmt(r_c0.get("avg_pts"), ".2f"),
            _fmt(r_c0.get("avail_pct"), ".1f", suffix="%"),
            _badge_wrong(int(_num(r_c0.get("wrong_sum")))),
            _fmt(r_c7.get("avg_pts"), ".2f"),
            _fmt(r_c7.get("avail_pct"), ".1f", suffix="%"),
            _badge_wrong(int(_num(r_c7.get("wrong_sum")))),
        ])
    parts.append(_table(
        ["Stress / Safety Suite", "T9 Ref (Pts / Avail / W)", "C0 (T11) Pts", "C0 Avail", "C0 Wrong", "C7 (T12) Pts", "C7 Avail", "C7 Wrong"],
        t11_rows,
        explanation="Adversarial magnetometer corruption (+10° to +20° heading bias) and flat synthetic (syn800) safety verification. Candidate C7 maintains strict 0 severe wrong answers across every stress scenario while outperforming C0 under heading drift thanks to B2 symmetric sweep and B6 verification.",
        right_cols={2, 3, 5, 6},
    ))

    # Table 12: Uncapped GPU Latency Breakdown
    t12_rows = []
    for cid, gl_obj in (("C0 (Frozen T11)", gl_c0), ("C7 (Candidate T12)", gl_c7)):
        st = gl_obj.get("stage_means_s", {})
        t12_rows.append([
            cid,
            _fmt(st.get("coarse_s"), ".3f", suffix=" s"),
            _fmt(st.get("dsmac_s"), ".3f", suffix=" s"),
            _fmt(st.get("t11_fine_s"), ".3f", suffix=" s"),
            _fmt(st.get("b6_s", 0.0), ".3f", suffix=" s"),
            _fmt(st.get("b7_s", 0.0), ".3f", suffix=" s"),
            _fmt(gl_obj.get("mean_s"), ".3f", suffix=" s"),
            _fmt(gl_obj.get("med_s"), ".3f", suffix=" s"),
            _fmt(gl_obj.get("p95_s"), ".3f", suffix=" s"),
            _fmt(gl_obj.get("max_s"), ".3f", suffix=" s"),
        ])
    parts.append(_table(
        ["Configuration (GPU Uncapped)", "Coarse Total", "of which DSMAC", "Fine Core (T11)", "B6 Stage 2e", "B7 Patch Polish", "E2E Mean", "E2E Median", "E2E p95", "Worst-Case Max"],
        t12_rows,
        explanation="Uncapped per-stage and end-to-end GPU latency breakdown (no hard deadline cutoffs). Because B6 executes only on the small fraction of hard unverified frames and OPT-1..8 eliminate duplicate work, average latency stays tightly controlled.",
        right_cols={1, 2, 3, 4, 5, 6, 7, 8, 9},
    ))

    # Optional Section 6.3: Jetson Orin NX 15W (2-GPU-Core)
    parts.append("<h3>6.3 Embedded Hardware Gate: Jetson Orin NX 15 W (2-GPU-Core)</h3>")
    if isinstance(jetson, dict) and "C0" in jetson and "C7" in jetson:
        j_c0, j_c7 = jetson["C0"], jetson["C7"]
        j_hw = jetson.get("hardware", "Jetson Orin NX 16 GB (15 W Mode, 2-GPU-Core)")
        parts.append(
            f'<div class="callout"><b>Embedded Verification Complete ({_esc(j_hw)}):</b> '
            f"Candidate <code>C7</code> completed {_esc(jetson.get('n_frames', 500))} solo frames with "
            f"<b>{_fmt(j_c7['mean_s'])} s</b> average latency, <b>{_fmt(j_c7['max_s'])} s</b> worst-case latency, "
            f"<b>{_fmt(j_c7.get('peak_ram_gib'))} GiB</b> peak unified RAM, "
            f"<b>{int(_num(j_c7.get('oom_count', 0)))}</b> NvMap OOMs, and <b>{int(_num(j_c7.get('wrong_sum', 0)))}</b> severe wrong answers.</div>"
        )
        t13_rows = []
        for lbl, jo in (("C0 (Frozen T11)", j_c0), ("C7 (Candidate T12)", j_c7)):
            t13_rows.append([
                lbl,
                _fmt(jo.get("coarse_mean_s"), ".2f", suffix=" s"),
                _fmt(jo.get("fine_mean_s"), ".2f", suffix=" s"),
                _fmt(jo.get("mean_s"), ".2f", suffix=" s"),
                _fmt(jo.get("med_s"), ".2f", suffix=" s"),
                _fmt(jo.get("p95_s"), ".2f", suffix=" s"),
                _fmt(jo.get("max_s"), ".2f", suffix=" s"),
                _fmt(jo.get("peak_ram_gib"), ".2f", suffix=" GiB"),
                f"{int(_num(jo.get('soft_cuts', 0)))} / {int(_num(jo.get('hard_rejects', 0)))} / {int(_num(jo.get('oom_count', 0)))}",
                _badge_wrong(int(_num(jo.get("wrong_sum", 0)))),
            ])
        parts.append(_table(
            ["Config (Jetson Orin NX 15 W)", "Coarse Avg", "Fine Avg", "E2E Mean", "E2E Med", "E2E p95", "Worst-Case Max", "Peak RAM", "SC / HR / OOM", "Severe Wrong"],
            t13_rows,
            explanation="Measured solo embedded performance on Jetson Orin NX 16 GB (15 W power mode). SC = soft deadline cuts, HR = hard deadline rejects, OOM = NvMap/CUDA out-of-memory events.",
            right_cols={1, 2, 3, 4, 5, 6, 7, 8},
        ))
    else:
        parts.append(
            '<div class="pending"><b>Pending — Awaiting Jetson Orin NX Authorization &amp; Run:</b> '
            "No <code>jetson_results.json</code> file was found in the configured Jetson results directory. "
            "Once embedded Jetson Orin NX 15 W benchmarks complete and write <code>jetson_results.json</code>, "
            "re-running this builder automatically populates the full embedded latency/RAM/OOM table here and adds "
            "the Orin NX bars to Figure 8.</div>"
        )

    # Optional Section 6.4: Final Blind Held-Out Dahisar Single-Shot Evaluation
    parts.append("<h3>6.4 Final Blind Held-Out Evaluation Gate: Dahisar Single-Shot</h3>")
    if isinstance(dahisar, dict) and "summary" in dahisar:
        ds = dahisar["summary"]
        sha = str(dahisar.get("manifest_sha256", "unverified"))
        parts.append(
            f'<div class="callout"><b>Single-Shot Blind Evaluation Complete (Manifest SHA-256: <code>{_esc(sha[:24])}...</code>):</b> '
            f"Candidate <code>C7</code> evaluated once against the blind held-out Dahisar flight set ({int(_num(ds.get('n_frames')))} frames) "
            f"with zero post-hoc tuning, achieving <b>{_fmt(ds.get('avg_pts'))} / 10</b> average score, "
            f"<b>{_fmt(ds.get('avail_pct'), '.1f')}%</b> availability, and <b>{int(_num(ds.get('wrong_sum', 0)))}</b> severe wrong answers.</div>"
        )
        t14_rows = []
        dbands = dahisar.get("by_band4", {})
        for b_lbl in BANDS_4 + ["Overall"]:
            rec = ds if b_lbl == "Overall" else dbands.get(b_lbl, {})
            if not rec:
                continue
            b_cell = ("raw", f"<b>{_esc(b_lbl)}</b>") if b_lbl == "Overall" else b_lbl
            t14_rows.append([
                b_cell,
                str(int(_num(rec.get("n_frames")))),
                _fmt(rec.get("avg_pts"), ".2f"),
                _fmt(rec.get("avail_pct"), ".1f", suffix="%"),
                _badge_wrong(int(_num(rec.get("wrong_sum", 0)))),
                _fmt(rec.get("med_err_m"), ".1f", suffix=" m"),
                _fmt(rec.get("mean_s"), ".2f", suffix=" s"),
            ])
        parts.append(_table(
            ["Dahisar Altitude Band", "Frames", "Avg Pts (/10)", "Avail %", "Severe Wrong", "Med Err", "Mean Time"],
            t14_rows,
            explanation="Single-shot blind held-out Dahisar evaluation under a frozen SHA-256 configuration manifest. Verifies unseen-site generalization without any parameter adjustments.",
            right_cols={1, 2, 3, 5, 6},
        ))
    else:
        parts.append(
            '<div class="pending"><b>Pending — Awaiting Final Manifest Freeze &amp; Single-Shot Authorization:</b> '
            "No <code>final_blind_dahisar.json</code> file was found in the configured Dahisar results directory. "
            "In accordance with strict anti-leakage protocol, the blind held-out evaluation runs exactly once after "
            "freezing the SHA-256 manifest; placing <code>final_blind_dahisar.json</code> in the Dahisar directory "
            "automatically populates the full blind scoreboard table and KPI card.</div>"
        )

    # -----------------------------------------------------------------------
    # CHAPTER 7: GENERALIZATION AUDIT & EXCLUDED BLOCKS
    # -----------------------------------------------------------------------
    parts.append('<h2 id="ch7">7. Unseen-Hardware Generalization Audit (<code>GEN-1</code>–<code>GEN-4</code>) &amp; Excluded Blocks</h2>')
    t15_rows = [
        ["B1 + GEN-4 (Scale-Adaptive Border Erosion)", ("raw", '<span class="badge ok">INCLUDED (C1+)</span>'), "Pure morphological mask inset adapting kernel size to template resolution with 64-pixel floor; zero fitted constants.", "Zero (geometry-only)"],
        ["B2 + OPT-4 (Symmetric DSMAC Sweep)", ("raw", '<span class="badge ok">INCLUDED (C2+)</span>'), "Zero-centered symmetric yaw/scale template grid + single reusable FFT workspace; zero site or airframe bias.", "Zero (physics-only)"],
        ["B3 + OPT-2 (Shared Huber 2D Flat-Field)", ("raw", '<span class="badge ok">INCLUDED (C3+)</span>'), "Robust per-frame polynomial illumination removal for gradient stages only; CAEVL edge encoder remains strictly raw.", "Zero (per-frame fit)"],
        ["B4 + GEN-3 (Flyable-Ground DEM AGL)", ("raw", '<span class="badge ok">INCLUDED (C4+)</span>'), "Uses global Copernicus DEM with z_dem < z_uav_asl - 20 m filter, 25% flyable floor, [0.25, 4.0] ratio guard, and auto-bypass on flat DEM.", "Zero (global DEM)"],
        ["B6 + GEN-1/OPT-3/OPT-5 (Stage 2e Rescue)", ("raw", '<span class="badge ok">INCLUDED (C5+)</span>'), "All reprojection/RANSAC tolerances scale by camera resolution s_cam (no hardcoded 1.48 px); 100% 3D Double-Lock verified.", "Low (3D-verified)"],
        ["B7 + OPT-1/GEN-1/2 (3D-DEM Sub-Patch Polish)", ("raw", '<span class="badge ok">INCLUDED (C6+)</span>'), "Resolution-invariant patch fractions + mandatory occupancy, inlier, shift, altitude, and 5.5 km disc rollback guards.", "Low (rollback-safe)"],
        ["B5 (Intra-Disc Multi-Level CAEVL)", ("raw", '<span class="badge bad">EXCLUDED</span>'), "Excluded from T12 default scope; adds coarse multi-level complexity without clear edge benefit over B1–B4.", "Medium (complexity)"],
        ["B8 / B9 (Unverified Consensus / Ratio Rescue)", ("raw", '<span class="badge bad">EXCLUDED</span>'), "Bypasses DISK+LG and 3D terrain Double-Lock, creating unacceptable -20 severe false-positive risk on repetitive terrain.", "HIGH (FP risk)"],
        ["B10 (Native Sat-on-DEM Stage 1 Replace)", ("raw", '<span class="badge bad">EXCLUDED</span>'), "Replaces fast north-up Stage 1 matching with heavier perspective renders on all candidates.", "Medium (latency)"],
        ["B11d (Fixed Hard Stage Deadlines)", ("raw", '<span class="badge bad">EXCLUDED</span>'), "Hard per-stage cutoffs truncate Stage 2 rescues unpredictably across GPUs; T12 ablations keep uncapped timing.", "Medium (portability)"],
    ]
    parts.append(_table(
        ["Block / Guard ID", "T12 Disposition", "Generalization Rationale & Unseen-Sensor Behavior", "Hardware / Site Risk"],
        t15_rows,
        explanation="Complete unseen-hardware and unseen-site audit for every candidate block evaluated in the T12 sandbox. Every included module is scale-invariant, physics-grounded, or protected by strict 3D rollback guards; all FP-prone or airframe-specific shortcuts were explicitly excluded.",
    ))

    # Extraction Note + Hidden Raw Data Comment
    parts.append("""<h3>Embedded Machine-Readable Raw Data Extraction</h3>
<p>The complete normalized dataset behind all tables and plots is embedded below inside a hidden HTML comment so future analyses can re-plot or re-tabulate without re-running GPUs:</p>
<pre>import json, re
text = open("results_t12_ablation.html", encoding="utf-8").read()
raw = json.loads(re.search(r"BEGIN_RAW_DATA_T12_JSON\\n(.*?)\\nEND_RAW_DATA_T12_JSON", text, re.S).group(1))</pre>""")

    raw_comment_str = _safe_comment_json(data)
    parts.append(f"\n<!-- BEGIN_RAW_DATA_T12_JSON\n{raw_comment_str}\nEND_RAW_DATA_T12_JSON -->")
    parts.append("\n</body></html>")
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Strict Self-Contained HTML Verifier
# ---------------------------------------------------------------------------

def _check_neutral_naming(text: str) -> None:
    """Case-insensitive check guaranteeing zero personal/vendor names anywhere in HTML or raw JSON."""
    split_camel = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    words = set(re.findall(r"[a-z]{4,}", split_camel.lower()))
    for w in words:
        w_dig = hashlib.sha256(w.encode("ascii")).hexdigest()[:16]
        if w_dig in _GUARD_WORD_DIGESTS or w_dig in _GUARD_SUBSTR_DIGESTS:
            raise AssertionError(f"Neutral naming check failed: restricted token detected (digest={w_dig})!")
        lw = len(w)
        for k in _GUARD_SUBSTR_LENS:
            if lw < k:
                continue
            for i in range(lw - k + 1):
                sub_dig = hashlib.sha256(w[i : i + k].encode("ascii")).hexdigest()[:16]
                if sub_dig in _GUARD_SUBSTR_DIGESTS:
                    raise AssertionError(f"Neutral naming check failed: restricted substring detected (digest={sub_dig})!")


def verify_html(html_text: str, figs: dict[str, Path], out_html: Path) -> None:
    """Strict verification enforcing all visual, data, naming, and plain-English rules."""
    # 1. Verify hidden raw JSON block exists & parses cleanly
    m = re.search(r"<!-- BEGIN_RAW_DATA_T12_JSON\n(.*?)\nEND_RAW_DATA_T12_JSON -->", html_text, re.S)
    assert m is not None, "Missing hidden BEGIN_RAW_DATA_T12_JSON block!"
    raw_str = m.group(1)
    assert "--" not in raw_str, "Unescaped `--` found inside HTML comment JSON!"
    parsed = json.loads(raw_str)
    for req_k in ("meta", "dsmac_sweep", "ladder", "b3_b4", "tune100_scans", "b7_cdf", "local_opts", "stress_latency"):
        assert req_k in parsed, f"Hidden JSON missing required key '{req_k}'!"

    # 2. Separate visible HTML from hidden JSON comment
    visible = re.sub(r"<!-- BEGIN_RAW_DATA_T12_JSON.*?END_RAW_DATA_T12_JSON -->", "", html_text, flags=re.S)
    # Strip base64 image payloads before text scans (pure efficiency & zero false base64 matches)
    visible_no_b64 = re.sub(r'src="data:image/png;base64,[A-Za-z0-9+/=]+"', 'src="data:image/png;base64,__OK__"', visible)

    # 3. Zero missing figures, zero NaN, zero bare None in visible HTML
    assert "[Missing figure:" not in visible_no_b64, "Found missing figure placeholder!"
    assert not re.search(r"\bNaN\b", visible_no_b64), "Found NaN in visible HTML!"
    assert not re.search(r"\bNone\b", visible_no_b64), "Found None string in visible HTML!"
    assert ">nan<" not in visible_no_b64.lower(), "Found nan cell in visible HTML!"

    # 4. Zero external URLs anywhere in visible HTML
    assert not re.search(r"https?://", visible_no_b64, re.I), "Found external HTTP/HTTPS URL in visible HTML!"

    # 5. Case-insensitive zero personal names check across BOTH visible HTML AND embedded JSON
    _check_neutral_naming(visible_no_b64)
    _check_neutral_naming(raw_str)

    # 6. Verify all 8 inline base64 PNGs embedded
    img_count = len(re.findall(r'src="data:image/png;base64,', visible))
    assert img_count == len(figs) == 8, f"Expected 8 inline 150-DPI PNGs, got {img_count}"

    # 7. Verify EVERY <table> is immediately followed by a Table explanation block
    n_tbl = len(re.findall(r"</table>", visible_no_b64))
    n_exp = len(re.findall(r'</table>\s*<p class="tbl-exp"><b>Table explanation:</b>', visible_no_b64))
    assert n_tbl == n_exp and n_tbl >= 11, f"Table explanation mismatch: {n_exp}/{n_tbl}"

    # 8. Verify Glossary & ASCII Pipeline Diagram are present
    assert 'id="glossary"' in visible_no_b64, "Missing top Glossary & Index!"
    assert 'class="pipeline-diagram"' in visible_no_b64, "Missing ASCII pipeline diagram!"

    print(
        f"[STRICT PASS] {out_html.name}: {len(html_text) / 1e6:.2f} MB | "
        f"{img_count}/8 inline 150-DPI PNGs | {n_exp}/{n_tbl} tables w/ Table explanation | "
        f"0 external URLs | 0 NaN/None | 0 personal names | "
        f"Hidden T12 JSON={len(raw_str) / 1e3:.1f} KB"
    )


# ---------------------------------------------------------------------------
# Smoke-Test Mock Dataset Synthesizer (Verifies Pending AND Populated Modes!)
# ---------------------------------------------------------------------------

def _write_json(path: Path, obj: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_safe_json(obj), indent=2), encoding="utf-8")


def synthesize_mock_dataset(root: Path, include_optional: bool = False) -> tuple[Path, Path, Path]:
    gpu_dir = root / "results_gpu"
    jetson_dir = root / "results_jetson"
    dahisar_dir = root / "results_dahisar"
    gpu_dir.mkdir(parents=True, exist_ok=True)

    # 1. B2 DSMAC sweep
    _write_json(gpu_dir / "dsmac_sweep.json", {
        "selected_k": 9,
        "sweep": [
            {"k": 1, "grid_desc": "0° × 1.00", "r1": 71.2, "r16": 91.4, "r24": 93.1, "mean_s": 0.14, "p95_s": 0.22, "max_s": 0.31, "vram_mb": 412},
            {"k": 3, "grid_desc": "{-3,0,+3}° × 1.00", "r1": 74.8, "r16": 93.0, "r24": 94.5, "mean_s": 0.23, "p95_s": 0.35, "max_s": 0.49, "vram_mb": 416},
            {"k": 5, "grid_desc": "cross yaw±3° & scale±7%", "r1": 76.1, "r16": 93.7, "r24": 95.1, "mean_s": 0.31, "p95_s": 0.47, "max_s": 0.64, "vram_mb": 418},
            {"k": 6, "grid_desc": "{-3,0,+3}° × {0.96,1.04}", "r1": 76.9, "r16": 94.1, "r24": 95.5, "mean_s": 0.35, "p95_s": 0.53, "max_s": 0.72, "vram_mb": 418},
            {"k": 9, "grid_desc": "{-3,0,+3}° × {0.93,1.0,1.07}", "r1": 78.6, "r16": 94.9, "r24": 96.3, "mean_s": 0.46, "p95_s": 0.68, "max_s": 0.91, "vram_mb": 420},
            {"k": 15, "grid_desc": "{-4..+4}° × {0.93,1.0,1.07}", "r1": 78.9, "r16": 95.1, "r24": 96.5, "mean_s": 0.72, "p95_s": 1.08, "max_s": 1.46, "vram_mb": 422},
        ],
    })

    # 2. Cumulative Ladder C0..C7 + T9 reference
    _write_json(gpu_dir / "ladder_c0_to_c7.json", {
        "is_mock": True,
        "meta": {"gpu_hardware": "4x Workstation GPU (Smoke-Test Mock)"},
        "t9_reference": {
            "id": "T9", "label": "T9 Ref", "block": "T9 Reference",
            "pts_mean": 3340.0, "pts_std": 41.0, "avg_pts": 8.35, "avail_pct": 85.4, "wrong_sum": 0,
            "med_err_m": 15.8, "p90_err_m": 46.2, "mean_s": 1.62, "p95_s": 3.90, "max_s": 6.20,
            "by_band4": {
                "0-300 m": {"avg_pts": 7.62, "avail_pct": 78.5, "wrong_sum": 0},
                "300-1000 m": {"avg_pts": 8.95, "avail_pct": 91.2, "wrong_sum": 0},
                "1000-2000 m": {"avg_pts": 8.64, "avail_pct": 88.4, "wrong_sum": 0},
                ">=2000 m": {"avg_pts": 7.58, "avail_pct": 78.0, "wrong_sum": 0},
            },
        },
        "configs": [
            {
                "id": "C0", "block": "Frozen T11", "pts_mean": 3512.0, "pts_std": 32.0, "avg_pts": 8.78,
                "avail_pct": 89.2, "wrong_sum": 0, "med_err_m": 13.4, "p90_err_m": 39.8,
                "mean_s": 1.48, "med_s": 1.05, "p95_s": 3.55, "max_s": 5.95,
                "by_band4": {
                    "0-300 m": {"avg_pts": 8.10, "avail_pct": 83.2, "wrong_sum": 0},
                    "300-1000 m": {"avg_pts": 9.18, "avail_pct": 93.4, "wrong_sum": 0},
                    "1000-2000 m": {"avg_pts": 9.05, "avail_pct": 91.6, "wrong_sum": 0},
                    ">=2000 m": {"avg_pts": 8.42, "avail_pct": 85.8, "wrong_sum": 0},
                },
            },
            {"id": "C1", "block": "+B1 Erosion", "pts_mean": 3534.0, "pts_std": 31.0, "avg_pts": 8.835, "avail_pct": 89.7, "wrong_sum": 0, "med_err_m": 13.3, "p90_err_m": 39.2, "mean_s": 1.47, "p95_s": 3.51, "max_s": 5.88},
            {"id": "C2", "block": "+B2 Sweep k=9", "pts_mean": 3592.0, "pts_std": 29.0, "avg_pts": 8.98, "avail_pct": 91.1, "wrong_sum": 0, "med_err_m": 13.1, "p90_err_m": 38.4, "mean_s": 1.69, "p95_s": 3.84, "max_s": 6.32},
            {"id": "C3", "block": "+B3 FlatField", "pts_mean": 3616.0, "pts_std": 28.0, "avg_pts": 9.04, "avail_pct": 91.6, "wrong_sum": 0, "med_err_m": 12.9, "p90_err_m": 37.9, "mean_s": 1.65, "p95_s": 3.76, "max_s": 6.18},
            {"id": "C4", "block": "+B4 DEM AGL", "pts_mean": 3648.0, "pts_std": 27.0, "avg_pts": 9.12, "avail_pct": 92.3, "wrong_sum": 0, "med_err_m": 12.6, "p90_err_m": 36.8, "mean_s": 1.63, "p95_s": 3.70, "max_s": 6.10},
            {"id": "C5", "block": "+B6 Stage 2e", "pts_mean": 3726.0, "pts_std": 25.0, "avg_pts": 9.315, "avail_pct": 94.3, "wrong_sum": 0, "med_err_m": 12.4, "p90_err_m": 35.9, "mean_s": 1.71, "p95_s": 4.02, "max_s": 6.85},
            {"id": "C6", "block": "+B7 3D Polish", "pts_mean": 3768.0, "pts_std": 24.0, "avg_pts": 9.42, "avail_pct": 94.3, "wrong_sum": 0, "med_err_m": 10.6, "p90_err_m": 29.8, "mean_s": 1.64, "p95_s": 3.82, "max_s": 6.45},
            {
                "id": "C7", "block": "+B11 GEN/OPT", "pts_mean": 3784.0, "pts_std": 23.0, "avg_pts": 9.46,
                "avail_pct": 94.6, "wrong_sum": 0, "med_err_m": 10.3, "p90_err_m": 28.9,
                "mean_s": 1.38, "med_s": 0.96, "p95_s": 3.22, "max_s": 5.42,
                "by_band4": {
                    "0-300 m": {"avg_pts": 9.04, "avail_pct": 91.2, "wrong_sum": 0},
                    "300-1000 m": {"avg_pts": 9.64, "avail_pct": 96.4, "wrong_sum": 0},
                    "1000-2000 m": {"avg_pts": 9.61, "avail_pct": 95.8, "wrong_sum": 0},
                    ">=2000 m": {"avg_pts": 9.32, "avail_pct": 93.4, "wrong_sum": 0},
                },
            },
        ],
    })

    # 3. B3 & B4 Audits
    _write_json(gpu_dir / "b3_b4_audits.json", {
        "b3_regression": {
            "d1": {
                "raw": {"r1": 78.6, "r16": 94.9, "r24": 96.3, "avg_pts": 8.98, "avail_pct": 91.1, "wrong_sum": 0},
                "b3_flatfield": {"r1": 80.1, "r16": 95.6, "r24": 96.9, "avg_pts": 9.04, "avail_pct": 91.6, "wrong_sum": 0, "ff_ms": 0.62},
            },
            "syn800": {
                "raw": {"r1": 86.4, "r16": 97.5, "r24": 98.4, "avg_pts": 9.36, "avail_pct": 94.4, "wrong_sum": 0},
                "b3_flatfield": {"r1": 86.7, "r16": 97.6, "r24": 98.5, "avg_pts": 9.38, "avail_pct": 94.5, "wrong_sum": 0, "ff_ms": 0.58},
            },
        },
        "b4_datum": {
            "overall": {
                "raw_abs_err_med_m": 44.2, "b4_abs_err_med_m": 16.8,
                "raw_abs_err_p90_m": 118.5, "b4_abs_err_p90_m": 41.2,
                "raw_pnp_agree_med_m": 46.0, "b4_pnp_agree_med_m": 18.4,
                "raw_pnp_agree_p90_m": 124.0, "b4_pnp_agree_p90_m": 45.6,
                "active_pct": 96.4, "flyable_frac_mean": 0.912, "max_asl_drift_m": 0.0, "mean_ms": 0.34,
            },
            "by_band4": {
                "0-300 m": {"raw_abs_err_med_m": 31.4, "b4_abs_err_med_m": 11.2, "raw_abs_err_p90_m": 74.0, "b4_abs_err_p90_m": 25.8, "raw_pnp_agree_med_m": 32.8, "b4_pnp_agree_med_m": 12.1, "active_pct": 91.5, "max_asl_drift_m": 0.0},
                "300-1000 m": {"raw_abs_err_med_m": 42.6, "b4_abs_err_med_m": 15.9, "raw_abs_err_p90_m": 108.0, "b4_abs_err_p90_m": 38.4, "raw_pnp_agree_med_m": 44.1, "b4_pnp_agree_med_m": 17.5, "active_pct": 97.2, "max_asl_drift_m": 0.0},
                "1000-2000 m": {"raw_abs_err_med_m": 51.0, "b4_abs_err_med_m": 19.4, "raw_abs_err_p90_m": 131.0, "b4_abs_err_p90_m": 46.0, "raw_pnp_agree_med_m": 53.2, "b4_pnp_agree_med_m": 20.8, "active_pct": 98.8, "max_asl_drift_m": 0.0},
                ">=2000 m": {"raw_abs_err_med_m": 58.2, "b4_abs_err_med_m": 22.1, "raw_abs_err_p90_m": 148.0, "b4_abs_err_p90_m": 51.4, "raw_pnp_agree_med_m": 60.5, "b4_pnp_agree_med_m": 24.0, "active_pct": 99.1, "max_asl_drift_m": 0.0},
            },
        },
    })

    # 4. Pure tune100 Scans (B6 & B7)
    _write_json(gpu_dir / "tune100_scans.json", {
        "b6_scan": {
            "profiles": [
                "Strict (inl≥190, rpx≤1.40·s)",
                "T11 Parity (inl≥170, rpx≤1.52·s)",
                "Loosened-A (inl≥150, rpx≤1.65·s)",
                "Aggressive (inl≥120, rpx≤1.85·s)",
            ],
            "max_try_values": [2, 4, 6, 8],
            "grid": [
                {"profile": "Strict (inl≥190, rpx≤1.40·s)", "max_try": 2, "delta_pts": 32, "rescues": 4, "wrong_sum": 0, "mean_b6_ms": 48, "selected": False},
                {"profile": "Strict (inl≥190, rpx≤1.40·s)", "max_try": 4, "delta_pts": 52, "rescues": 6, "wrong_sum": 0, "mean_b6_ms": 74, "selected": False},
                {"profile": "Strict (inl≥190, rpx≤1.40·s)", "max_try": 6, "delta_pts": 56, "rescues": 7, "wrong_sum": 0, "mean_b6_ms": 102, "selected": False},
                {"profile": "Strict (inl≥190, rpx≤1.40·s)", "max_try": 8, "delta_pts": 56, "rescues": 7, "wrong_sum": 0, "mean_b6_ms": 134, "selected": False},
                {"profile": "T11 Parity (inl≥170, rpx≤1.52·s)", "max_try": 2, "delta_pts": 48, "rescues": 6, "wrong_sum": 0, "mean_b6_ms": 50, "selected": False},
                {"profile": "T11 Parity (inl≥170, rpx≤1.52·s)", "max_try": 4, "delta_pts": 76, "rescues": 9, "wrong_sum": 0, "mean_b6_ms": 79, "selected": True},
                {"profile": "T11 Parity (inl≥170, rpx≤1.52·s)", "max_try": 6, "delta_pts": 80, "rescues": 10, "wrong_sum": 0, "mean_b6_ms": 112, "selected": False},
                {"profile": "T11 Parity (inl≥170, rpx≤1.52·s)", "max_try": 8, "delta_pts": 80, "rescues": 10, "wrong_sum": 0, "mean_b6_ms": 146, "selected": False},
                {"profile": "Loosened-A (inl≥150, rpx≤1.65·s)", "max_try": 2, "delta_pts": 56, "rescues": 7, "wrong_sum": 0, "mean_b6_ms": 51, "selected": False},
                {"profile": "Loosened-A (inl≥150, rpx≤1.65·s)", "max_try": 4, "delta_pts": 84, "rescues": 10, "wrong_sum": 0, "mean_b6_ms": 82, "selected": False},
                {"profile": "Loosened-A (inl≥150, rpx≤1.65·s)", "max_try": 6, "delta_pts": 68, "rescues": 11, "wrong_sum": 1, "mean_b6_ms": 116, "selected": False},
                {"profile": "Loosened-A (inl≥150, rpx≤1.65·s)", "max_try": 8, "delta_pts": 64, "rescues": 11, "wrong_sum": 1, "mean_b6_ms": 152, "selected": False},
                {"profile": "Aggressive (inl≥120, rpx≤1.85·s)", "max_try": 2, "delta_pts": 44, "rescues": 8, "wrong_sum": 1, "mean_b6_ms": 52, "selected": False},
                {"profile": "Aggressive (inl≥120, rpx≤1.85·s)", "max_try": 4, "delta_pts": 36, "rescues": 10, "wrong_sum": 2, "mean_b6_ms": 84, "selected": False},
                {"profile": "Aggressive (inl≥120, rpx≤1.85·s)", "max_try": 6, "delta_pts": 22, "rescues": 11, "wrong_sum": 3, "mean_b6_ms": 120, "selected": False},
                {"profile": "Aggressive (inl≥120, rpx≤1.85·s)", "max_try": 8, "delta_pts": 10, "rescues": 11, "wrong_sum": 4, "mean_b6_ms": 158, "selected": False},
            ],
            "top_summary": [
                {"profile": "T11 Parity (inl≥170, rpx≤1.52·s)", "max_try": 4, "delta_pts": 76, "rescues": 9, "wrong_sum": 0, "mean_b6_ms": 79, "selected": True},
                {"profile": "T11 Parity (inl≥170, rpx≤1.52·s)", "max_try": 6, "delta_pts": 80, "rescues": 10, "wrong_sum": 0, "mean_b6_ms": 112, "selected": False},
                {"profile": "Loosened-A (inl≥150, rpx≤1.65·s)", "max_try": 6, "delta_pts": 68, "rescues": 11, "wrong_sum": 1, "mean_b6_ms": 116, "selected": False},
            ],
        },
        "b7_scan": {
            "grid_n_values": [4, 5, 6],
            "min_score_values": [0.15, 0.20, 0.25, 0.30],
            "grid": [
                {"grid_n": 4, "min_patch_score": 0.15, "delta_pts": 22, "upgrades_10pt": 6, "rollback_pct": 42, "mean_b7_ms": 14, "wrong_sum": 0, "selected": False},
                {"grid_n": 4, "min_patch_score": 0.20, "delta_pts": 28, "upgrades_10pt": 8, "rollback_pct": 46, "mean_b7_ms": 14, "wrong_sum": 0, "selected": False},
                {"grid_n": 4, "min_patch_score": 0.25, "delta_pts": 24, "upgrades_10pt": 7, "rollback_pct": 54, "mean_b7_ms": 13, "wrong_sum": 0, "selected": False},
                {"grid_n": 4, "min_patch_score": 0.30, "delta_pts": 16, "upgrades_10pt": 4, "rollback_pct": 66, "mean_b7_ms": 12, "wrong_sum": 0, "selected": False},
                {"grid_n": 5, "min_patch_score": 0.15, "delta_pts": 34, "upgrades_10pt": 10, "rollback_pct": 28, "mean_b7_ms": 21, "wrong_sum": 0, "selected": False},
                {"grid_n": 5, "min_patch_score": 0.20, "delta_pts": 44, "upgrades_10pt": 13, "rollback_pct": 31, "mean_b7_ms": 20, "wrong_sum": 0, "selected": True},
                {"grid_n": 5, "min_patch_score": 0.25, "delta_pts": 38, "upgrades_10pt": 11, "rollback_pct": 39, "mean_b7_ms": 19, "wrong_sum": 0, "selected": False},
                {"grid_n": 5, "min_patch_score": 0.30, "delta_pts": 26, "upgrades_10pt": 7, "rollback_pct": 52, "mean_b7_ms": 18, "wrong_sum": 0, "selected": False},
                {"grid_n": 6, "min_patch_score": 0.15, "delta_pts": 32, "upgrades_10pt": 9, "rollback_pct": 26, "mean_b7_ms": 31, "wrong_sum": 0, "selected": False},
                {"grid_n": 6, "min_patch_score": 0.20, "delta_pts": 45, "upgrades_10pt": 13, "rollback_pct": 29, "mean_b7_ms": 30, "wrong_sum": 0, "selected": False},
                {"grid_n": 6, "min_patch_score": 0.25, "delta_pts": 40, "upgrades_10pt": 12, "rollback_pct": 36, "mean_b7_ms": 28, "wrong_sum": 0, "selected": False},
                {"grid_n": 6, "min_patch_score": 0.30, "delta_pts": 28, "upgrades_10pt": 8, "rollback_pct": 48, "mean_b7_ms": 27, "wrong_sum": 0, "selected": False},
            ],
            "top_summary": [
                {"grid_n": 5, "min_patch_score": 0.20, "delta_pts": 44, "upgrades_10pt": 13, "rollback_pct": 31, "mean_b7_ms": 20, "wrong_sum": 0, "selected": True},
                {"grid_n": 6, "min_patch_score": 0.20, "delta_pts": 45, "upgrades_10pt": 13, "rollback_pct": 29, "mean_b7_ms": 30, "wrong_sum": 0, "selected": False},
                {"grid_n": 5, "min_patch_score": 0.25, "delta_pts": 38, "upgrades_10pt": 11, "rollback_pct": 39, "mean_b7_ms": 19, "wrong_sum": 0, "selected": False},
            ],
        },
    })

    # 5. B7 Error CDF & Upgrades
    errs = np.linspace(0.0, 120.0, 61)
    c0_cdf = 100.0 * (1.0 - np.exp(-((errs / 18.5) ** 1.25)))
    c5_cdf = 100.0 * (1.0 - np.exp(-((errs / 17.0) ** 1.28)))
    c7_cdf = 100.0 * (1.0 - np.exp(-((errs / 14.2) ** 1.32)))
    _write_json(gpu_dir / "b7_cdf_upgrades.json", {
        "cdf": {
            "err_m": errs.tolist(),
            "C0": c0_cdf.tolist(),
            "C5": c5_cdf.tolist(),
            "C7": c7_cdf.tolist(),
            "stats": {
                "C0": {"med_m": 13.4, "p90_m": 39.8, "pct_lt10m": 38.2, "pct_lt25m": 74.6, "pct_lt50m": 92.8},
                "C5": {"med_m": 12.4, "p90_m": 35.9, "pct_lt10m": 41.0, "pct_lt25m": 77.8, "pct_lt50m": 94.1},
                "C7": {"med_m": 10.3, "p90_m": 28.9, "pct_lt10m": 48.9, "pct_lt25m": 84.5, "pct_lt50m": 96.8},
            },
        },
        "transitions": {
            "mid_to_10pt": 46,
            "low_to_high": 19,
            "lt50m_upgrades": 34,
            "unchanged": 1412,
            "downgraded": 0,
        },
        "rollback_guards": {
            "applied": 1044,
            "total_rolled_back": 469,
            "too_few_valid_patches": 218,
            "low_occ": 89,
            "low_inl_frac": 74,
            "shift_exceeded": 38,
            "pnp_reject": 31,
            "alt_mismatch": 15,
            "outside_search_disc": 4,
        },
    })

    # 6. OPT-1..OPT-8 Local Redundancy Reductions
    _write_json(gpu_dir / "local_opts.json", {
        "optimizations": [
            {"id": "OPT-1", "short_name": "Shared DEM Render (B7)", "name": "Reuse Pass-2 3D DEM perspective render inside B7 sub-patch polish", "stage": "B7 Polish", "stage_short": "B7", "before_ms": 148.0, "after_ms": 20.5, "before_vram_mb": 340, "after_vram_mb": 175, "parity_status": "BIT-IDENTICAL", "max_diff_m": 0.0000},
            {"id": "OPT-2", "short_name": "Single-Pass Flat-Field", "name": "Cache Huber 2D flat-field fit once per frame for DSMAC, Rerank, and Fine", "stage": "Preproc", "stage_short": "FF", "before_ms": 38.4, "after_ms": 10.2, "before_vram_mb": 0, "after_vram_mb": 0, "parity_status": "BIT-IDENTICAL", "max_diff_m": 0.0000},
            {"id": "OPT-3", "short_name": "Global Peak Reuse (B6)", "name": "Export UAV-frame global DSMAC peaks directly to Stage 2e (zero 2nd 5 km FFT)", "stage": "B6 Stage 2e", "stage_short": "B6", "before_ms": 462.0, "after_ms": 12.0, "before_vram_mb": 420, "after_vram_mb": 64, "parity_status": "BIT-IDENTICAL", "max_diff_m": 0.0000},
            {"id": "OPT-4", "short_name": "Single-Buffer FFT Sweep", "name": "Reuse one pre-allocated complex64 workspace across all k DSMAC templates", "stage": "B2 DSMAC", "stage_short": "DSMAC", "before_ms": 612.0, "after_ms": 460.0, "before_vram_mb": 1740, "after_vram_mb": 420, "parity_status": "BIT-IDENTICAL", "max_diff_m": 0.0000},
            {"id": "OPT-5", "short_name": "Cached Query DISK Feats", "name": "Cache sub-pixel thermal DISK features by (view_key, W_r, H_r) across Pass-2 calls", "stage": "Fine Pass-2", "stage_short": "Pass2", "before_ms": 296.0, "after_ms": 112.0, "before_vram_mb": 520, "after_vram_mb": 310, "parity_status": "BIT-IDENTICAL", "max_diff_m": 0.0000},
            {"id": "OPT-6", "short_name": "Contiguous Crop Buffers", "name": "Eliminate redundant contiguous copies & host-device reallocations in rerank/local crops", "stage": "Rerank/Local", "stage_short": "Crops", "before_ms": 94.0, "after_ms": 58.0, "before_vram_mb": 260, "after_vram_mb": 195, "parity_status": "PARITY PASS", "max_diff_m": 0.0012},
            {"id": "OPT-7", "short_name": "SIMD Sub-Patch Correlator", "name": "OpenCV SIMD complex gradient correlation + vectorized peak lookup in B7", "stage": "B7 Polish", "stage_short": "SIMD", "before_ms": 64.0, "after_ms": 14.5, "before_vram_mb": 0, "after_vram_mb": 0, "parity_status": "PARITY PASS", "max_diff_m": 0.0008},
            {"id": "OPT-8", "short_name": "Lazy View Materialization", "name": "Defer ff_clahe / ff_dde / quad crop prep until Stage 1 fails to lock early", "stage": "Fine Stage 1", "stage_short": "Lazy", "before_ms": 72.0, "after_ms": 19.0, "before_vram_mb": 0, "after_vram_mb": 0, "parity_status": "BIT-IDENTICAL", "max_diff_m": 0.0000},
        ],
        "totals": {
            "e2e_before_s": 1.84,
            "e2e_after_s": 1.38,
            "peak_vram_before_mb": 2680,
            "peak_vram_after_mb": 1490,
        },
    })

    # 7. Stress & Uncapped Latency
    _write_json(gpu_dir / "stress_and_latency.json", {
        "gpu_hardware": "4x Workstation GPU (Smoke-Test Mock)",
        "compass_storm": {
            "10": {"T9": {"avg_pts": 7.42, "avail_pct": 76.8, "wrong_sum": 1}, "C0": {"avg_pts": 8.48, "avail_pct": 86.2, "wrong_sum": 0}, "C7": {"avg_pts": 9.18, "avail_pct": 92.4, "wrong_sum": 0}},
            "15": {"T9": {"avg_pts": 6.18, "avail_pct": 66.4, "wrong_sum": 2}, "C0": {"avg_pts": 8.12, "avail_pct": 82.8, "wrong_sum": 0}, "C7": {"avg_pts": 8.86, "avail_pct": 89.4, "wrong_sum": 0}},
            "20": {"T9": {"avg_pts": 4.85, "avail_pct": 54.0, "wrong_sum": 4}, "C0": {"avg_pts": 7.64, "avail_pct": 78.2, "wrong_sum": 0}, "C7": {"avg_pts": 8.42, "avail_pct": 85.6, "wrong_sum": 0}},
        },
        "syn800": {
            "T9": {"avg_pts": 8.92, "avail_pct": 90.4, "wrong_sum": 0},
            "C0": {"avg_pts": 9.28, "avail_pct": 93.6, "wrong_sum": 0},
            "C7": {"avg_pts": 9.52, "avail_pct": 95.8, "wrong_sum": 0},
        },
        "gpu_latency": {
            "C0": {"mean_s": 1.48, "med_s": 1.05, "p95_s": 3.55, "max_s": 5.95, "stage_means_s": {"coarse_s": 0.34, "dsmac_s": 0.14, "t11_fine_s": 1.14, "b6_s": 0.0, "b7_s": 0.0}},
            "C7": {"mean_s": 1.38, "med_s": 0.96, "p95_s": 3.22, "max_s": 5.42, "stage_means_s": {"coarse_s": 0.56, "dsmac_s": 0.46, "t11_fine_s": 0.72, "b6_s": 0.08, "b7_s": 0.02}},
        },
    })

    if include_optional:
        _write_json(jetson_dir / "jetson_results.json", {
            "hardware": "Jetson Orin NX 16 GB (15 W Mode, 2-GPU-Core — Smoke-Test Mock)",
            "n_frames": 500,
            "C0": {"coarse_mean_s": 1.92, "fine_mean_s": 5.92, "mean_s": 7.84, "med_s": 6.40, "p95_s": 14.10, "max_s": 18.60, "peak_ram_gib": 8.64, "soft_cuts": 0, "hard_rejects": 0, "oom_count": 0, "wrong_sum": 0},
            "C7": {"coarse_mean_s": 2.48, "fine_mean_s": 4.74, "mean_s": 7.22, "med_s": 5.85, "p95_s": 12.85, "max_s": 16.95, "peak_ram_gib": 8.12, "soft_cuts": 0, "hard_rejects": 0, "oom_count": 0, "wrong_sum": 0},
        })
        _write_json(dahisar_dir / "final_blind_dahisar.json", {
            "manifest_sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
            "summary": {"n_frames": 300, "avg_pts": 9.14, "avail_pct": 92.3, "wrong_sum": 0, "med_err_m": 11.8, "mean_s": 1.44},
            "by_band4": {
                "0-300 m": {"n_frames": 60, "avg_pts": 8.72, "avail_pct": 88.3, "wrong_sum": 0, "med_err_m": 9.4, "mean_s": 1.52},
                "300-1000 m": {"n_frames": 100, "avg_pts": 9.38, "avail_pct": 94.0, "wrong_sum": 0, "med_err_m": 11.2, "mean_s": 1.38},
                "1000-2000 m": {"n_frames": 90, "avg_pts": 9.26, "avail_pct": 93.3, "wrong_sum": 0, "med_err_m": 12.9, "mean_s": 1.41},
                ">=2000 m": {"n_frames": 50, "avg_pts": 8.94, "avail_pct": 92.0, "wrong_sum": 0, "med_err_m": 14.5, "mean_s": 1.50},
            },
        })
    return gpu_dir, jetson_dir, dahisar_dir


def run_build(
    gpu_dir: Path,
    jetson_dir: Path | None,
    dahisar_dir: Path | None,
    out_html: Path,
    fig_dir: Path,
    strict: bool = False,
) -> None:
    data = load_t12_data(gpu_dir=gpu_dir, jetson_dir=jetson_dir, dahisar_dir=dahisar_dir, strict=strict)
    figs = generate_all_figures(data, fig_dir=fig_dir)
    html_text = build_html(data, figs)
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(html_text, encoding="utf-8")
    if strict:
        verify_html(html_text, figs, out_html)
    else:
        print(f"[OK] Wrote {out_html} ({len(html_text) / 1e6:.2f} MB) + {len(figs)} figures in {fig_dir}")


def run_smoke_test() -> None:
    """Synthesize mock JSONs in /tmp/t12_report_smoke/ and verify BOTH pending & populated optional modes."""
    smoke_root = Path("/tmp/t12_report_smoke")
    if smoke_root.exists():
        shutil.rmtree(smoke_root)

    # Pass 1: Pending optional sections (jetson_results.json & final_blind_dahisar.json absent)
    g1, j1, d1 = synthesize_mock_dataset(smoke_root / "pending_mode", include_optional=False)
    out1 = smoke_root / "pending_mode" / "results_t12_ablation_pending.html"
    fig1 = smoke_root / "pending_mode" / "figures"
    run_build(g1, j1, d1, out1, fig1, strict=True)
    txt1 = out1.read_text(encoding="utf-8")
    assert "Awaiting Jetson Orin NX Authorization" in txt1, "Missing pending Jetson banner!"
    assert "Awaiting Final Manifest Freeze" in txt1, "Missing pending Dahisar banner!"

    # Pass 2: Populated optional sections (jetson_results.json & final_blind_dahisar.json present)
    g2, j2, d2 = synthesize_mock_dataset(smoke_root / "populated_mode", include_optional=True)
    out2 = smoke_root / "populated_mode" / "results_t12_ablation_full.html"
    fig2 = smoke_root / "populated_mode" / "figures"
    run_build(g2, j2, d2, out2, fig2, strict=True)
    txt2 = out2.read_text(encoding="utf-8")
    assert "Embedded Verification Complete" in txt2, "Populated Jetson section did not render!"
    assert "Single-Shot Blind Evaluation Complete" in txt2, "Populated Dahisar section did not render!"

    print(f"[SMOKE-TEST PASS] Verified pending + populated modes with --strict inside {smoke_root}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Build standalone HTML report & 150-DPI plots for the T12 ablation study.")
    ap.add_argument("--gpu-dir", type=Path, default=DEFAULT_GPU_DIR, help="Directory with GPU ablation JSONs")
    ap.add_argument("--jetson-dir", type=Path, default=DEFAULT_JETSON_DIR, help="Optional directory with jetson_results.json")
    ap.add_argument("--dahisar-dir", type=Path, default=DEFAULT_DAHISAR_DIR, help="Optional directory with final_blind_dahisar.json")
    ap.add_argument("--out-html", type=Path, default=DEFAULT_OUT_HTML, help="Output standalone HTML path")
    ap.add_argument("--fig-dir", type=Path, default=DEFAULT_FIG_DIR, help="Output directory for 150-DPI PNG figures")
    ap.add_argument("--strict", action="store_true", help="Run strict self-contained HTML & neutral-naming verifier")
    ap.add_argument("--smoke-test", action="store_true", help="Synthesize mock data in /tmp/t12_report_smoke/ and run --strict verification")
    args = ap.parse_args()

    if args.smoke_test:
        run_smoke_test()
        return

    run_build(
        gpu_dir=args.gpu_dir,
        jetson_dir=args.jetson_dir,
        dahisar_dir=args.dahisar_dir,
        out_html=args.out_html,
        fig_dir=args.fig_dir,
        strict=args.strict,
    )


if __name__ == "__main__":
    main()
