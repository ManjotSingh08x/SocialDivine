"""Analysis and visualisation of coarse-retrieval reports (CONTRACTS.md section 9).

Every function returns a matplotlib Figure (``table_hit`` returns a DataFrame), never calls ``plt.show()`` and
builds its figure on ``matplotlib.figure.Figure`` directly, so importing this module does not touch pyplot state.
Missing files or optional columns never raise: the figure says what is missing in its title.

Colours: loss causes have one fixed colour each (``LOSS_COLOURS``). Pipelines get colours by their position in the
sorted ids of the ``reports`` dict passed in, so pass the full dict to keep colours consistent across figures.
"""
from __future__ import annotations

import json
import math
import os
import warnings
from typing import Dict, Iterable, List, Optional, Sequence

import matplotlib
import matplotlib.colors
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse, Patch, Rectangle
from matplotlib.ticker import NullFormatter, ScalarFormatter

from cre import config

DPI = 120
EARTH_M_PER_DEG = 111320.0
HIT_K = 16                                   # "hit" in loss causes and gain/loss is first_hit_rank <= 16
BAND_KS = (1, 2, 4, 8, 16, 32, 64, 100, 200)
SHORTLIST_NS = (16, 32, 50, 100, 200, 400, 1000)
MISS_PLOT_RANK = 2 * config.EVAL_MAX_K       # where "no hit within EVAL_MAX_K" is drawn on rank scatters

LOSS_CAUSES = ("hit", "outside_index", "nms_drop", "shortlist_miss", "rerank_drop", "global_miss")
LOSS_COLOURS = {
    "hit": "#1b9e77",
    "outside_index": "#8c8c8c",
    "nms_drop": "#e6ab02",
    "shortlist_miss": "#7570b3",
    "rerank_drop": "#d95f02",
    "global_miss": "#e7298a",
}
PIPE_PALETTE = ("#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9",
                "#D55E00", "#999933", "#332288", "#882255", "#44AA99")
GREEN = "#1b9e77"
RED = "#d7301f"
MISS_GREY = "#999999"


def _band_labels() -> List[str]:
    return [b[2] for b in config.ALT_BANDS]


def _band_colours() -> Dict[str, str]:
    cmap = matplotlib.colormaps["viridis"]
    pos = np.linspace(0.08, 0.92, len(config.ALT_BANDS))
    return {lab: matplotlib.colors.to_hex(cmap(p)) for (_, _, lab), p in zip(config.ALT_BANDS, pos)}


BAND_COLOURS = _band_colours()


def _pipe_colours(reports: dict) -> Dict[str, str]:
    return {pid: PIPE_PALETTE[i % len(PIPE_PALETTE)] for i, pid in enumerate(sorted(reports))}


# ---------------------------------------------------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------------------------------------------------
def _new_fig(figsize=(10, 6)) -> Figure:
    return Figure(figsize=figsize, dpi=DPI, layout="constrained")


def _title(base: str, notes: Iterable[str] = ()) -> str:
    notes = [n for n in notes if n]
    return base if not notes else f"{base}\n[{'; '.join(notes)}]"


def _placeholder(title: str, message: str) -> Figure:
    fig = _new_fig((8, 4))
    ax = fig.add_subplot(1, 1, 1)
    ax.set_axis_off()
    ax.text(0.5, 0.5, message, ha="center", va="center", wrap=True, fontsize=10)
    ax.set_title(title)
    return fig


def _style(ax) -> None:
    ax.grid(True, which="major", color="#d9d9d9", linewidth=0.6, alpha=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def _read_csv(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception as exc:  # unreadable file: treat as missing, say so
        warnings.warn(f"could not read {path}: {exc}")
        return pd.DataFrame()


def _read_json(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    try:
        with open(path) as fh:
            return json.load(fh)
    except Exception as exc:
        warnings.warn(f"could not read {path}: {exc}")
        return {}


def _load_npz(path: str) -> Optional[dict]:
    if not path or not os.path.exists(path):
        return None
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _num(df: Optional[pd.DataFrame], col: str) -> Optional[pd.Series]:
    if df is None or col not in df.columns:
        return None
    return pd.to_numeric(df[col], errors="coerce")


def _missing_notes(reports: dict) -> List[str]:
    notes = []
    for pid in sorted(reports):
        rep = reports[pid]
        if not rep.get("summary"):
            notes.append(f"{pid}: no summary.json")
        if rep.get("frames") is None or rep["frames"].empty:
            notes.append(f"{pid}: no frames.csv")
    return notes[:3]


def _to_m(lat, lon, lat0: float, lon0: float):
    """Local east/north metres relative to (lat0, lon0)."""
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    x = (lon - lon0) * EARTH_M_PER_DEG * math.cos(math.radians(lat0))
    y = (lat - lat0) * EARTH_M_PER_DEG
    return x, y


def _dist_m(lat1, lon1, lat2, lon2) -> float:
    x, y = _to_m(lat1, lon1, lat2, lon2)
    return float(np.hypot(x, y))


def _log_k_axis(ax, kmax: int) -> None:
    ax.set_xscale("log")
    ax.set_xlim(1, kmax)
    ax.set_xticks([t for t in (1, 2, 4, 8, 16, 32, 64, 128, 200) if t <= kmax])
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(0, 1.02)
    ax.axvline(HIT_K, color="#666666", linestyle=":", linewidth=0.8)
    _style(ax)


# ---------------------------------------------------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------------------------------------------------
def load_reports(reports_dir: str, split: str, pipelines: Optional[Sequence[str]] = None) -> dict:
    """Read ``reports_dir/<split>/<pipeline_id>/`` for each pipeline.

    Returns ``{id: {"frames": DataFrame, "cands": DataFrame, "summary": dict, "dir": str}}``. ``id`` is the folder
    name. A missing file gives an empty DataFrame or ``{}``. ``dir`` is the pipeline folder; its parent holds the
    compare json files.
    """
    base = os.path.join(reports_dir, split)
    out: Dict[str, dict] = {}
    if not os.path.isdir(base):
        warnings.warn(f"no reports directory {base}")
        return out
    if pipelines is None:
        ids = sorted(d for d in os.listdir(base)
                     if os.path.isdir(os.path.join(base, d))
                     and (os.path.exists(os.path.join(base, d, "summary.json"))
                          or os.path.exists(os.path.join(base, d, "frames.csv"))))
    else:
        ids = list(pipelines)
    for pid in ids:
        d = os.path.join(base, pid)
        if not os.path.isdir(d):
            warnings.warn(f"pipeline folder missing: {d}")
            continue
        out[pid] = {
            "frames": _read_csv(os.path.join(d, "frames.csv")),
            "cands": _read_csv(os.path.join(d, "candidates.csv")),
            "summary": _read_json(os.path.join(d, "summary.json")),
            "dir": d,
        }
    return out


def _compare_entry(rep_dir: str, a: str, b: str, k: int):
    """Delta (b - a) for hit@k from compare_<a>__<b>.json, as (delta, lo, hi), or None.

    Accepts the file in either order (compare_b__a is negated). Expected shape, see CONTRACTS.md section 8:
    {"delta": {"<k>": {"delta": x, "ci95": [lo, hi]}}}. Also tolerates "ci_lo"/"ci_hi" or "lo"/"hi" keys.
    """
    split_dir = os.path.dirname(rep_dir)
    for fname, sign in ((f"compare_{a}__{b}.json", 1.0), (f"compare_{b}__{a}.json", -1.0)):
        obj = _read_json(os.path.join(split_dir, fname))
        if not obj:
            continue
        block = obj.get("delta", obj)
        entry = None
        for key in (str(k), f"hit@{k}", f"hit_at_{k}"):
            if isinstance(block, dict) and key in block:
                entry = block[key]
                break
        if entry is None:
            continue
        if isinstance(entry, (list, tuple)) and len(entry) == 3:
            d, lo, hi = entry
        elif isinstance(entry, dict):
            d = entry.get("delta", entry.get("mean"))
            ci = entry.get("ci95", entry.get("ci"))
            if ci is not None and len(ci) == 2:
                lo, hi = ci
            else:
                lo = entry.get("ci_lo", entry.get("lo", entry.get("ci_low")))
                hi = entry.get("ci_hi", entry.get("hi", entry.get("ci_high")))
        else:
            continue
        if d is None:
            continue
        if sign > 0:
            return float(d), _f(lo), _f(hi)
        return -float(d), (-_f(hi) if hi is not None else np.nan), (-_f(lo) if lo is not None else np.nan)
    return None


def _f(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return np.nan


# ---------------------------------------------------------------------------------------------------------------------
# recall statistics
# ---------------------------------------------------------------------------------------------------------------------
def _hit_rate(frames: pd.DataFrame, k: int) -> float:
    fh = _num(frames, "first_hit_rank")
    if fh is None or len(frames) == 0:
        return np.nan
    return float((fh <= k).sum()) / len(frames)


def _hit_by_k(rep: dict, ks: Sequence[int], band: Optional[str] = None) -> np.ndarray:
    summary = rep.get("summary") or {}
    if band is None:
        block = summary.get("hit_at")
    else:
        block = (summary.get("hit_at_by_band") or {}).get(band)
    if block:
        return np.array([_f(block[str(k)]) if str(k) in block else np.nan for k in ks])
    frames = rep["frames"]
    if band is not None:
        frames = frames[frames["band"] == band] if "band" in frames.columns else frames.iloc[0:0]
    return np.array([_hit_rate(frames, k) for k in ks])


def fig_hit_at_k(reports: dict, by_band: bool = False, kmax: int = 200) -> Figure:
    """hit@K against K (log axis, 1..kmax). Optionally one panel per altitude band."""
    kmax = int(kmax)
    if not reports:
        return _placeholder("hit@K", "no reports loaded")
    colours = _pipe_colours(reports)
    notes = _missing_notes(reports)
    if not by_band:
        ks = list(range(1, kmax + 1))
        fig = _new_fig((8.5, 5))
        ax = fig.add_subplot(1, 1, 1)
        for pid in sorted(reports):
            ax.plot(ks, _hit_by_k(reports[pid], ks), color=colours[pid], linewidth=1.8, label=pid)
        ax.set_title(_title("hit@K: fraction of frames whose first correct candidate (after NMS) has rank <= K",
                            notes), fontsize=10)
        ax.set_xlabel("K (rank among NMS-ed candidates, log scale)")
        ax.set_ylabel("hit@K (fraction of frames)")
        _log_k_axis(ax, kmax)
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, fontsize=9)
        return fig

    bands = _band_labels()
    ks = [k for k in BAND_KS if k <= kmax]
    fig = _new_fig((13, 7.5))
    axes = fig.subplots(2, 3, sharey=True)
    handles, labels = [], []
    for ax, band in zip(axes.flat, bands):
        n_band = 0
        for pid in sorted(reports):
            rep = reports[pid]
            if "band" in rep["frames"].columns:
                n_band = max(n_band, int((rep["frames"]["band"] == band).sum()))
            ax.plot(ks, _hit_by_k(rep, ks, band), color=_pipe_colours(reports)[pid], marker="o", markersize=3,
                    linewidth=1.5, label=pid)
        ax.set_title(f"{band}  (n={n_band})", fontsize=10)
        _log_k_axis(ax, kmax)
        ax.set_xlabel("K")
        if not handles:
            handles, labels = ax.get_legend_handles_labels()
    for ax in axes[:, 0]:
        ax.set_ylabel("hit@K")
    if handles:
        fig.legend(handles, labels, loc="outside right upper", frameon=False, fontsize=9)
    fig.suptitle(_title("hit@K by altitude band", notes), fontsize=11)
    return fig


def _recall_by_n(rep: dict, ns: Sequence[int]) -> np.ndarray:
    block = (rep.get("summary") or {}).get("shortlist_recall")
    if block:
        return np.array([_f(block[str(n)]) if str(n) in block else np.nan for n in ns])
    fr = rep["frames"]
    best = _num(fr, "best_hit_global_rank")
    if best is None or len(fr) == 0:
        return np.full(len(ns), np.nan)
    return np.array([float((best <= n).sum()) / len(fr) for n in ns])


def fig_shortlist_recall(reports: dict) -> Figure:
    """Shortlist recall@N: fraction of frames whose best correct tile has raw global rank <= N (the reranker's
    upper bound)."""
    if not reports:
        return _placeholder("shortlist recall", "no reports loaded")
    colours = _pipe_colours(reports)
    ns = list(SHORTLIST_NS)
    fig = _new_fig((8.5, 5))
    ax = fig.add_subplot(1, 1, 1)
    for pid in sorted(reports):
        block = (reports[pid].get("summary") or {}).get("shortlist_recall") or {}
        pts = sorted((int(k), _f(v)) for k, v in block.items() if str(k).isdigit())
        ks = [p[0] for p in pts] or ns
        ys = [p[1] for p in pts] if pts else _recall_by_n(reports[pid], ns)
        ax.plot(ks, ys, marker="o", markersize=4, color=colours[pid], linewidth=1.8, label=pid)
    ax.set_xscale("log")
    ax.set_xticks(ns)
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("N (raw global rank, log scale)")
    ax.set_ylabel("shortlist recall@N (fraction of frames)")
    ax.set_title(_title("Shortlist recall: best correct tile within global top-N (reranker upper bound)",
                        _missing_notes(reports)), fontsize=10)
    _style(ax)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, fontsize=9)
    return fig


def table_hit(reports: dict, ks: Sequence[int] = (1, 4, 8, 16), baseline: Optional[str] = None) -> pd.DataFrame:
    """One row per pipeline: n_frames, hit@k for each k. With ``baseline``, adds d@k = hit(pipeline) - hit(baseline)
    and, when a compare json exists, its 95 % CI as "[lo, hi]"."""
    rows = []
    base_ok = baseline is not None and baseline in reports
    if baseline is not None and not base_ok:
        warnings.warn(f"baseline {baseline!r} not among the loaded pipelines")
    for pid in sorted(reports):
        rep = reports[pid]
        row = {"pipeline": pid, "n_frames": int(len(rep["frames"]))}
        for k in ks:
            row[f"hit@{k}"] = _hit_by_k(rep, [k])[0]
        if base_ok:
            for k in ks:
                row[f"d@{k}"] = np.nan
                row[f"CI95@{k}"] = ""
                if pid == baseline:
                    row[f"d@{k}"] = 0.0
                    continue
                row[f"d@{k}"] = row[f"hit@{k}"] - _hit_by_k(reports[baseline], [k])[0]
                cmp = _compare_entry(rep["dir"], baseline, pid, int(k)) if rep.get("dir") else None
                if cmp is not None:
                    _, lo, hi = cmp
                    row[f"CI95@{k}"] = f"[{lo:+.3f}, {hi:+.3f}]"
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------------
# losses
# ---------------------------------------------------------------------------------------------------------------------
def _loss_counts(rep: dict, band: Optional[str] = None) -> Optional[Dict[str, int]]:
    summary = rep.get("summary") or {}
    if band is None:
        block = summary.get("loss_causes")
    else:
        block = (summary.get("loss_causes_by_band") or {}).get(band)
    if block is None:
        fr = rep["frames"]
        if "loss_cause" not in fr.columns:
            return None
        sub = fr
        if band is not None:
            sub = fr[fr["band"] == band] if "band" in fr.columns else fr.iloc[0:0]
        block = sub["loss_cause"].astype(str).value_counts().to_dict()
    return {str(k): int(v) for k, v in block.items()}


def _stacked_causes(ax, labels: List[str], counts: List[Optional[Dict[str, int]]]) -> List[str]:
    """Stacked fraction bars, one bar per label. Returns the cause order used, for a shared legend."""
    seen = set()
    for cnt in counts:
        seen.update((cnt or {}).keys())
    causes = list(LOSS_CAUSES) + sorted(seen - set(LOSS_CAUSES))
    x = np.arange(len(labels))
    bottom = np.zeros(len(labels))
    for cause in causes:
        vals = []
        for cnt in counts:
            tot = sum(cnt.values()) if cnt else 0
            vals.append((cnt or {}).get(cause, 0) / tot if tot else 0.0)
        vals = np.asarray(vals)
        if not vals.any():
            continue
        ax.bar(x, vals, bottom=bottom, color=LOSS_COLOURS.get(cause, MISS_GREY), width=0.7, label=cause,
               edgecolor="white", linewidth=0.5)
        bottom += vals
    ax.set_xticks(x)
    ax.set_ylim(0, 1.0)
    return causes


def _cause_handles(causes: List[str]):
    return [Patch(facecolor=LOSS_COLOURS.get(c, MISS_GREY), label=c) for c in causes]


def fig_loss_causes(reports: dict, by_band: bool = True) -> Figure:
    """Loss cause fractions per pipeline (and per altitude band when ``by_band``)."""
    if not reports:
        return _placeholder("loss causes", "no reports loaded")
    ids = sorted(reports)
    bands = _band_labels()
    notes = _missing_notes(reports)
    if by_band:
        ncols = min(3, len(ids))
        nrows = int(math.ceil(len(ids) / ncols))
        fig = _new_fig((4.6 * ncols + 1.8, 3.8 * nrows))
        axes = fig.subplots(nrows, ncols, squeeze=False)
        for ax in axes.flat[len(ids):]:
            ax.set_visible(False)
        drawn: List[str] = []
        for ax, pid in zip(axes.flat, ids):
            labels = bands + ["all"]
            keys = bands + [None]
            counts = [_loss_counts(reports[pid], k) for k in keys]
            totals = [sum(c.values()) if c else 0 for c in counts]
            xl = [f"{lab}\nn={t}" for lab, t in zip(labels, totals)]
            drawn = _stacked_causes(ax, xl, counts) or drawn
            ax.set_xticklabels(xl, fontsize=7)
            ax.set_title(pid, fontsize=10)
            ax.set_ylabel("fraction of frames")
            _style(ax)
            ax.grid(False, axis="x")
        if drawn:
            fig.legend(handles=_cause_handles(drawn), loc="outside right upper", frameon=False, fontsize=9)
        fig.suptitle(_title("Loss causes by altitude band (fraction of frames)", notes), fontsize=11)
        return fig

    fig = _new_fig((8, 5))
    ax = fig.add_subplot(1, 1, 1)
    counts = [_loss_counts(reports[pid]) for pid in ids]
    totals = [sum(c.values()) if c else 0 for c in counts]
    xl = [f"{pid}\nn={t}" for pid, t in zip(ids, totals)]
    drawn = _stacked_causes(ax, xl, counts)
    ax.set_xticklabels(xl, fontsize=8)
    ax.set_ylabel("fraction of frames")
    ax.set_title(_title("Loss causes per pipeline", notes), fontsize=10)
    _style(ax)
    ax.grid(False, axis="x")
    if drawn:
        ax.legend(handles=_cause_handles(drawn), loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False,
                  fontsize=9)
    return fig


def fig_gain_loss(reports: dict, a: str, b: str) -> Figure:
    """Frames gained and lost by pipeline ``b`` relative to ``a`` (hit@16), per band, plus a rank-vs-rank scatter."""
    if a not in reports or b not in reports:
        return _placeholder(f"gain/loss {b} vs {a}", "one or both pipelines are not loaded")
    need = ["frame_id", "band", "first_hit_rank"]
    fa, fb = reports[a]["frames"], reports[b]["frames"]
    if not all(c in fa.columns for c in need) or "first_hit_rank" not in fb.columns or "frame_id" not in fb.columns:
        return _placeholder(f"gain/loss {b} vs {a}", "frames.csv lacks frame_id, band or first_hit_rank")
    m = fa[need].merge(fb[["frame_id", "first_hit_rank"]], on="frame_id", suffixes=("_a", "_b"))
    notes = []
    if len(m) < max(len(fa), len(fb)):
        notes.append(f"{max(len(fa), len(fb)) - len(m)} frames not shared")
    ra = pd.to_numeric(m["first_hit_rank_a"], errors="coerce")
    rb = pd.to_numeric(m["first_hit_rank_b"], errors="coerce")
    ha, hb = ra <= HIT_K, rb <= HIT_K
    m["gained"] = (~ha & hb).astype(int)
    m["lost"] = (ha & ~hb).astype(int)

    bands = _band_labels()
    labels = bands + ["all"]
    gained = [int(m.loc[m["band"] == bd, "gained"].sum()) for bd in bands] + [int(m["gained"].sum())]
    lost = [int(m.loc[m["band"] == bd, "lost"].sum()) for bd in bands] + [int(m["lost"].sum())]

    fig = _new_fig((12, 5))
    ax1 = fig.add_subplot(1, 2, 1)
    x = np.arange(len(labels))
    ax1.bar(x, gained, color=LOSS_COLOURS["hit"], width=0.6, label=f"gained by {b}")
    ax1.bar(x, [-v for v in lost], color=LOSS_COLOURS["rerank_drop"], width=0.6, label=f"lost by {b}")
    for xi, g, l in zip(x, gained, lost):
        ax1.text(xi, g + 0.2, str(g), ha="center", va="bottom", fontsize=8)
        ax1.text(xi, -l - 0.2, str(l), ha="center", va="top", fontsize=8)
    ax1.axhline(0, color="black", linewidth=0.8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8)
    ax1.set_ylabel("frames")
    ax1.set_title(f"hit@{HIT_K} gained / lost: {b} vs {a}", fontsize=10)
    lim = max(max(gained + lost, default=1), 1) * 1.25
    ax1.set_ylim(-lim, lim)
    _style(ax1)
    ax1.grid(False, axis="x")
    ax1.legend(loc="upper left", bbox_to_anchor=(0.0, -0.1), ncol=2, frameon=False, fontsize=8)

    ax2 = fig.add_subplot(1, 2, 2)
    colours = dict(zip(bands, [BAND_COLOURS[bd] for bd in bands]))
    band_col = m["band"].map(lambda v: colours.get(v, MISS_GREY))
    xa = ra.fillna(MISS_PLOT_RANK).clip(lower=1)
    xb = rb.fillna(MISS_PLOT_RANK).clip(lower=1)
    ax2.scatter(xa, xb, c=band_col.values, s=18, edgecolors="white", linewidths=0.4)
    ax2.plot([1, MISS_PLOT_RANK], [1, MISS_PLOT_RANK], color="#666666", linewidth=0.8, linestyle="--")
    ax2.axvline(HIT_K, color="#666666", linewidth=0.6, linestyle=":")
    ax2.axhline(HIT_K, color="#666666", linewidth=0.6, linestyle=":")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ticks = [1, 4, 16, 64, 200, MISS_PLOT_RANK]
    ax2.set_xticks(ticks)
    ax2.set_yticks(ticks)
    ax2.set_xticklabels([str(t) if t != MISS_PLOT_RANK else "none" for t in ticks], fontsize=8)
    ax2.set_yticklabels([str(t) if t != MISS_PLOT_RANK else "none" for t in ticks], fontsize=8)
    ax2.xaxis.set_minor_formatter(NullFormatter())
    ax2.yaxis.set_minor_formatter(NullFormatter())
    ax2.set_xlabel(f"first hit rank, {a}")
    ax2.set_ylabel(f"first hit rank, {b}")
    ax2.set_title("per-frame first hit rank (points coloured by band)", fontsize=10)
    _style(ax2)
    handles = [Line2D([0], [0], marker="o", linestyle="", color=colours[bd], label=bd) for bd in bands]
    ax2.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, fontsize=8)
    fig.suptitle(_title(f"Gain / loss: {b} vs {a}  (n={len(m)} frames)", notes), fontsize=11)
    return fig


def fig_loss_vs_disc(reports: dict) -> Figure:
    """Loss causes against search-disc size: frames binned into quartiles of n_disc, one panel per pipeline."""
    if not reports:
        return _placeholder("loss vs disc", "no reports loaded")
    ids = sorted(reports)
    ncols = min(3, len(ids))
    nrows = int(math.ceil(len(ids) / ncols))
    fig = _new_fig((4.6 * ncols + 1.8, 3.8 * nrows))
    axes = fig.subplots(nrows, ncols, squeeze=False)
    for ax in axes.flat[len(ids):]:
        ax.set_visible(False)
    drawn: List[str] = []
    notes = _missing_notes(reports)
    for ax, pid in zip(axes.flat, ids):
        fr = reports[pid]["frames"]
        nd = _num(fr, "n_disc")
        if nd is None or "loss_cause" not in fr.columns or nd.dropna().nunique() < 2:
            ax.set_axis_off()
            ax.set_title(f"{pid}: n_disc or loss_cause missing", fontsize=9)
            continue
        valid = nd.notna()
        bins = pd.qcut(nd[valid], q=min(4, int(nd[valid].nunique())), duplicates="drop")
        labels, counts = [], []
        for interval, grp in fr[valid].groupby(bins, observed=True):
            labels.append(f"{int(interval.left)}-{int(interval.right)}\nn={len(grp)}")
            counts.append(grp["loss_cause"].astype(str).value_counts().to_dict())
        drawn = _stacked_causes(ax, labels, counts) or drawn
        ax.set_xticklabels(labels, fontsize=7)
        ax.set_xlabel("n_disc (tiles in search disc, quartile bins)", fontsize=8)
        ax.set_ylabel("fraction of frames")
        ax.set_title(pid, fontsize=10)
        _style(ax)
        ax.grid(False, axis="x")
    if drawn:
        fig.legend(handles=_cause_handles(drawn), loc="outside right upper", frameon=False, fontsize=9)
    fig.suptitle(_title("Loss causes vs search-disc size", notes), fontsize=11)
    return fig


# ---------------------------------------------------------------------------------------------------------------------
# score behaviour
# ---------------------------------------------------------------------------------------------------------------------
def fig_score_margins(reports: dict) -> Figure:
    """Per pipeline: top-1 global score and top1 - top2 margin, split by whether the top-1 candidate is a hit."""
    if not reports:
        return _placeholder("score margins", "no reports loaded")
    ids = sorted(reports)
    fig = _new_fig((11, 3.2 * len(ids) + 0.8))
    axes = fig.subplots(len(ids), 2, squeeze=False)
    notes = []
    for row, pid in enumerate(ids):
        ax_s, ax_m = axes[row]
        c = reports[pid]["cands"]
        need = {"frame_id", "rank", "global_score", "hit"}
        if c.empty or not need.issubset(c.columns):
            for ax in (ax_s, ax_m):
                ax.set_axis_off()
            ax_s.set_title(f"{pid}: candidates.csv missing or incomplete", fontsize=9)
            notes.append(f"{pid}: no candidates")
            continue
        r1 = c[c["rank"] == 1].set_index("frame_id")
        r2 = c[c["rank"] == 2].set_index("frame_id")
        top = pd.to_numeric(r1["global_score"], errors="coerce")
        hit1 = r1["hit"].astype(float) > 0.5
        margin = top - pd.to_numeric(r2["global_score"], errors="coerce").reindex(top.index)
        for ax, vals, name in ((ax_s, top, "top-1 global score"), (ax_m, margin, "margin top1 - top2")):
            vals = vals.dropna()
            hv = vals[hit1.reindex(vals.index).fillna(False).astype(bool)]
            mv = vals[~hit1.reindex(vals.index).fillna(False).astype(bool)]
            if vals.size:
                bins = np.histogram_bin_edges(vals.values, bins=20)
                if hv.size:
                    ax.hist(hv, bins=bins, density=True, alpha=0.6, color=LOSS_COLOURS["hit"],
                            label=f"top-1 hit (n={hv.size})")
                if mv.size:
                    ax.hist(mv, bins=bins, density=True, alpha=0.6, color=LOSS_COLOURS["rerank_drop"],
                            label=f"top-1 miss (n={mv.size})")
            ax.set_xlabel(name + " (score units)")
            ax.set_ylabel("density")
            ax.set_title(f"{pid}: {name}", fontsize=9)
            _style(ax)
            ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, fontsize=8)
    fig.suptitle(_title("Score behaviour: top-1 score and margin, hit vs miss", notes), fontsize=11)
    return fig


# ---------------------------------------------------------------------------------------------------------------------
# example frames (debug npz)
# ---------------------------------------------------------------------------------------------------------------------
def _disc_score(d: dict, row) -> float:
    rows = d.get("disc_rows")
    scores = d.get("disc_scores")
    if rows is None or scores is None:
        return np.nan
    idx = np.nonzero(np.asarray(rows) == int(row))[0]
    return float(np.asarray(scores)[idx[0]]) if idx.size else np.nan


def _true_hit(d: dict) -> Optional[bool]:
    rows = np.asarray(d.get("disc_rows", []))
    idx = np.nonzero(rows == int(d.get("true_row", -1)))[0]
    if idx.size == 0 or "fp_lat" not in d:
        return None
    dist = _dist_m(d["disc_lat"][idx[0]], d["disc_lon"][idx[0]], d["fp_lat"], d["fp_lon"])
    return bool(dist <= float(d.get("tile_m", 0.0)) / 2.0)


def _draw_preview(ax, d: dict, title: str) -> None:
    if "preview" not in d:
        ax.set_axis_off()
        ax.set_title(title + "\nno preview", fontsize=9)
        return
    p = np.asarray(d["preview"]).astype(float) / 255.0
    rgb = np.dstack([p, p, p]) if p.ndim == 2 else p
    valid = np.asarray(d.get("preview_valid", np.ones(p.shape[:2], bool))).astype(bool)
    rgb = rgb.copy()
    rgb[~valid] = 0.55
    ax.imshow(rgb, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=9)


def _draw_tile(ax, img, title: str, hit: Optional[bool]) -> None:
    if img is None:
        ax.set_axis_off()
        ax.set_title(title, fontsize=8)
        return
    ax.imshow(np.asarray(img), cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    colour = GREEN if hit else (RED if hit is not None else MISS_GREY)
    for spine in ax.spines.values():
        spine.set_edgecolor(colour)
        spine.set_linewidth(2.5)
    ax.set_title(title, fontsize=8, color="black")


def _draw_disc(ax, d: dict, title: str = "(c) search disc", colourbar: bool = True) -> None:
    need = ("disc_lat", "disc_lon", "fp_lat", "fp_lon")
    if not all(k in d for k in need):
        ax.set_axis_off()
        ax.set_title(title + "\nno disc data", fontsize=9)
        return
    fp_lat, fp_lon = float(d["fp_lat"]), float(d["fp_lon"])
    x, y = _to_m(d["disc_lat"], d["disc_lon"], fp_lat, fp_lon)
    scores = np.asarray(d.get("disc_scores", np.full(x.shape, np.nan)), dtype=float)
    sc = ax.scatter(x, y, c=scores, cmap="viridis", s=8, linewidths=0)
    if "lat_sc" in d and "lon_sc" in d:
        px, py = _to_m(d["lat_sc"], d["lon_sc"], fp_lat, fp_lon)
        ax.scatter([float(px)], [float(py)], marker="*", s=160, color="#e41a1c", edgecolors="white",
                   linewidths=0.6, label="prior (lat_sc, lon_sc)", zorder=5)
    ax.scatter([0.0], [0.0], marker="+", s=120, color="black", linewidths=1.6,
               label="footprint centre", zorder=6)
    if "cand_lat" in d and "cand_lon" in d:
        cx, cy = _to_m(d["cand_lat"], d["cand_lon"], fp_lat, fp_lon)
        hits = np.asarray(d.get("cand_hit", np.zeros(len(cx)))).astype(bool)
        ax.scatter(cx[hits], cy[hits], s=60, facecolors="none", edgecolors=GREEN, linewidths=1.4,
                   label="top-16, hit", zorder=4)
        ax.scatter(cx[~hits], cy[~hits], s=60, facecolors="none", edgecolors=RED, linewidths=1.0,
                   label="top-16, miss", zorder=4)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel("east of footprint centre (m)", fontsize=8)
    ax.set_ylabel("north (m)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.set_title(title, fontsize=9)
    _style(ax)
    if colourbar:
        cb = ax.figure.colorbar(sc, ax=ax, fraction=0.046, pad=0.02)
        cb.set_label("global score", fontsize=8)
        cb.ax.tick_params(labelsize=7)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False, fontsize=7)


def _pca_panel(ax, img, title: str) -> None:
    if img is None:
        ax.set_axis_off()
        ax.set_title(title + "\nPCA not available", fontsize=9)
        return
    ax.imshow(np.clip(np.asarray(img, dtype=float), 0, 1), interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=9)


def _nan_cmap(name: str):
    cmap = matplotlib.colormaps[name].copy()
    cmap.set_bad("#dddddd")
    return cmap


def _stack3(arr) -> Optional[np.ndarray]:
    if arr is None:
        return None
    a = np.asarray(arr)
    return a[None] if a.ndim == 2 else a


def fig_example(debug_npz_path: str) -> Figure:
    """Example frame from a debug npz: (a) preview, (b) top-5 candidates and true tile, (c) disc scatter, (d) PCA-3
    of the query and of the true tile, (e) reranker panels when present."""
    name = os.path.splitext(os.path.basename(str(debug_npz_path)))[0]
    d = _load_npz(str(debug_npz_path))
    if d is None:
        return _placeholder(f"Example {name}", f"debug file not found: {debug_npz_path}")

    tiles = d.get("tile_u8")
    n_tiles = int(tiles.shape[0]) if tiles is not None else 6
    tile_m = float(d.get("tile_m", np.nan))
    level = float(d.get("level", np.nan))
    n_disc = len(d.get("disc_rows", []))
    notes = []
    if tiles is None:
        notes.append("tile_u8 missing")
    if "q_pca3" not in d:
        notes.append("no PCA model")

    rows: List[List[tuple]] = [
        [("preview", None, 2), ("disc", None, 2), ("qpca", None, 1), ("tpca", None, 1)],
        [("tile", i, 1) for i in range(min(6, n_tiles))],
    ]
    maxsim = _stack3(d.get("rr_maxsim"))
    corr = _stack3(d.get("rr_corr"))
    pair_ids = sorted(int(k.split("_")[-1]) for k in d if k.startswith("rr_pairs_") and k.split("_")[-1].isdigit())
    if maxsim is not None:
        rows.append([("maxsim", i, 1) for i in range(min(6, maxsim.shape[0]))])
    if corr is not None:
        rows.append([("corr", i, 1) for i in range(min(6, corr.shape[0]))])
    if pair_ids:
        pids = pair_ids[:2]
        span = 6 // len(pids)
        rows.append([("pairs", i, span) for i in pids])

    fig = _new_fig((15, 2.3 * len(rows) + 1.0))
    gs = GridSpec(len(rows), 6, figure=fig)
    fig.suptitle(_title(f"Example frame {name}: level {level:.2f} m/px, tile {tile_m:.0f} m, "
                        f"disc {n_disc} tiles", notes), fontsize=11)

    for r, row in enumerate(rows):
        col = 0
        for kind, idx, span in row:
            ax = fig.add_subplot(gs[r, col:col + span])
            col += span
            if kind == "preview":
                _draw_preview(ax, d, "(a) preview, invalid greyed")
            elif kind == "disc":
                _draw_disc(ax, d)
            elif kind == "qpca":
                _pca_panel(ax, d.get("q_pca3"), "(d) query PCA-3")
            elif kind == "tpca":
                t3 = d.get("t_pca3")
                img = None
                if t3 is not None and t3.shape[0] > n_tiles - 1:
                    img = t3[n_tiles - 1]
                _pca_panel(ax, img, "(d) true tile PCA-3")
            elif kind == "tile":
                cand_rows = d.get("cand_rows")
                if idx == n_tiles - 1 and tiles is not None:
                    hit = _true_hit(d)
                    s = _disc_score(d, d.get("true_row", -1))
                    title = f"true tile\nglobal {s:.3f}\n{'HIT' if hit else 'miss'}"
                    _draw_tile(ax, tiles[idx], title, hit)
                else:
                    hit = None
                    s = np.nan
                    if cand_rows is not None and idx < len(cand_rows):
                        hit = bool(np.asarray(d["cand_hit"])[idx]) if "cand_hit" in d else None
                        s = _disc_score(d, cand_rows[idx])
                    img = tiles[idx] if tiles is not None and idx < tiles.shape[0] else None
                    title = f"(b) rank {idx + 1}\nglobal {s:.3f}\n{'HIT' if hit else 'miss'}"
                    _draw_tile(ax, img, title, hit)
            elif kind == "maxsim":
                m = maxsim[idx].astype(float)
                ax.imshow(np.ma.masked_invalid(m), cmap=_nan_cmap("magma"), interpolation="nearest")
                mean = np.nanmean(m) if np.isfinite(m).any() else np.nan
                ax.set_title(f"(e) rr_maxsim tile {idx + 1}\nmean {mean:.3f}", fontsize=8)
                ax.set_xticks([])
                ax.set_yticks([])
            elif kind == "corr":
                c = corr[idx].astype(float)
                ax.imshow(c, cmap="viridis", interpolation="nearest")
                S = (c.shape[0] - 1) // 2
                peak = np.asarray(d["rr_peak"])[idx] if "rr_peak" in d else None
                if peak is not None:
                    dy, dx = int(peak[0]), int(peak[1])
                    ax.scatter([dx + S], [dy + S], marker="x", s=60, color="red", linewidths=1.8)
                ax.set_title(f"(e) rr_corr tile {idx + 1}\npeak (dy,dx)={tuple(int(v) for v in peak[:2]) if peak is not None else '?'}",
                             fontsize=8)
                ax.set_xticks([])
                ax.set_yticks([])
            elif kind == "pairs":
                _draw_pairs(ax, d, idx)
    return fig


def _draw_pairs(ax, d: dict, i: int) -> None:
    pairs = np.asarray(d.get(f"rr_pairs_{i}"))
    q3 = d.get("q_pca3")
    t3 = d.get("t_pca3")
    qh, qw = (q3.shape[0], q3.shape[1]) if q3 is not None else (16, 16)
    if t3 is not None and t3.shape[0] > i:
        gh, gw = t3[i].shape[0], t3[i].shape[1]
    else:
        gh, gw = qh, qw
    x0 = qw + 1.5
    if q3 is not None:
        ax.imshow(np.clip(q3.astype(float), 0, 1), extent=(-0.5, qw - 0.5, qh - 0.5, -0.5), interpolation="nearest")
    else:
        ax.add_patch(Rectangle((-0.5, -0.5), qw, qh, facecolor="#eeeeee", edgecolor="#888888"))
    if t3 is not None and t3.shape[0] > i:
        ax.imshow(np.clip(t3[i].astype(float), 0, 1), extent=(x0 - 0.5, x0 + gw - 0.5, gh - 0.5, -0.5),
                  interpolation="nearest")
    else:
        ax.add_patch(Rectangle((x0 - 0.5, -0.5), gw, gh, facecolor="#eeeeee", edgecolor="#888888"))
    if pairs.ndim == 2 and pairs.shape[1] == 4 and len(pairs):
        for qy, qx, ty, tx in pairs[:400]:
            ax.plot([qx, x0 + tx], [qy, ty], color="#e6ab02", linewidth=0.5, alpha=0.6)
    ax.set_xlim(-1, x0 + gw + 0.5)
    ax.set_ylim(max(qh, gh) - 0.5, -0.5)
    ax.set_xticks([])
    ax.set_yticks([])
    n = 0 if pairs.ndim != 2 else len(pairs)
    ax.set_title(f"(e) rr_pairs tile {i + 1}: query | tile, {n} mutual NN pairs", fontsize=8)


def fig_failure_gallery(reports: dict, pipeline: str, split_reports_dir: str, n: int = 6) -> Figure:
    """The ``n`` worst debug frames of ``pipeline`` with loss_cause != hit (largest best_hit_global_rank first; frames
    with no correct tile in the index count as worst). Each row: preview, top-3 candidates, true tile, disc."""
    rep = reports.get(pipeline)
    if rep is None:
        return _placeholder(f"Failure gallery: {pipeline}", "pipeline not loaded")
    fr = rep["frames"]
    if fr.empty or "loss_cause" not in fr.columns:
        return _placeholder(f"Failure gallery: {pipeline}", "frames.csv missing or has no loss_cause")
    bad = fr[fr["loss_cause"].astype(str) != "hit"].copy()
    rank = _num(bad, "best_hit_global_rank")
    bad["_rank"] = rank.fillna(np.inf) if rank is not None else np.inf
    bad["_npz"] = [os.path.join(split_reports_dir, pipeline, "debug", f"{f}.npz") for f in bad["frame_id"]]
    bad = bad[[os.path.exists(p) for p in bad["_npz"]]]
    bad = bad.sort_values("_rank", ascending=False, kind="mergesort").head(int(n))
    if bad.empty:
        return _placeholder(f"Failure gallery: {pipeline}",
                            f"no debug npz with a loss under {os.path.join(split_reports_dir, pipeline, 'debug')}")

    rows = len(bad)
    fig = _new_fig((15, 2.5 * rows + 0.9))
    gs = GridSpec(rows, 6, figure=fig)
    fig.suptitle(f"Failure gallery: {pipeline} (worst {rows} debug frames with a loss, by best global rank)",
                 fontsize=11)
    for r, (_, row) in enumerate(bad.iterrows()):
        d = _load_npz(row["_npz"])
        cause = str(row["loss_cause"])
        best = "none" if not np.isfinite(row["_rank"]) else str(int(row["_rank"]))
        label = f"{row['frame_id']}\n{cause}\nbest global rank {best}"
        tiles = d.get("tile_u8") if d else None
        n_tiles = int(tiles.shape[0]) if tiles is not None else 6
        ax = fig.add_subplot(gs[r, 0])
        if d is not None:
            _draw_preview(ax, d, "(a) preview")
        else:
            ax.set_axis_off()
        ax.set_ylabel(label, fontsize=8)
        cand_rows = d.get("cand_rows") if d else None
        for j in range(3):
            ax = fig.add_subplot(gs[r, 1 + j])
            if d is None or cand_rows is None or j >= len(cand_rows) or tiles is None:
                ax.set_axis_off()
                continue
            hit = bool(np.asarray(d["cand_hit"])[j]) if "cand_hit" in d else None
            s = _disc_score(d, cand_rows[j])
            _draw_tile(ax, tiles[j], f"(b) rank {j + 1}  {s:.3f}\n{'HIT' if hit else 'miss'}", hit)
        ax = fig.add_subplot(gs[r, 4])
        if d is not None and tiles is not None and n_tiles >= 6:
            hit = _true_hit(d)
            _draw_tile(ax, tiles[n_tiles - 1], f"true tile\n{'HIT' if hit else 'miss'}", hit)
        else:
            ax.set_axis_off()
        ax = fig.add_subplot(gs[r, 5])
        if d is not None:
            _draw_disc(ax, d, title="(c) search disc", colourbar=False)
        else:
            ax.set_axis_off()
    return fig


# ---------------------------------------------------------------------------------------------------------------------
# tuning sweeps and cost
# ---------------------------------------------------------------------------------------------------------------------
_MISSING = object()


def _cfg_param(cfg: dict, path: str):
    cur = cfg
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return _MISSING
        cur = cur[part]
    return cur


def _metric_value(rep: dict, name: str) -> float:
    s = rep.get("summary") or {}
    if name.startswith("hit_at_") and name[len("hit_at_"):].isdigit():
        return _f((s.get("hit_at") or {}).get(name[len("hit_at_"):]))
    if name.startswith("shortlist_recall_") and name[len("shortlist_recall_"):].isdigit():
        return _f((s.get("shortlist_recall") or {}).get(name[len("shortlist_recall_"):]))
    if name in s and isinstance(s[name], (int, float)):
        return _f(s[name])
    return np.nan


def _sort_key(v):
    try:
        return (0, float(v), "")
    except (TypeError, ValueError):
        return (1, 0.0, str(v))


def fig_sweep(reports: dict, param_x: str, param_y: Optional[str] = None, metric: str = "hit_at_16") -> Figure:
    """Metric against pipeline parameters read from summary["pipeline"] (dotted paths allowed, e.g.
    "scorer.layer"). Two parameters give a heatmap of the mean metric per cell; one gives a line."""
    cells = []
    missing = []
    for pid in sorted(reports):
        cfg = (reports[pid].get("summary") or {}).get("pipeline") or {}
        x = _cfg_param(cfg, param_x)
        y = _cfg_param(cfg, param_y) if param_y is not None else None
        if x is _MISSING or (param_y is not None and y is _MISSING):
            missing.append(pid)
            continue
        cells.append({"pid": pid, "x": json.dumps(x) if isinstance(x, (list, dict)) else x,
                      "y": json.dumps(y) if isinstance(y, (list, dict)) else y,
                      "m": _metric_value(reports[pid], metric)})
    title = f"Sweep: {metric} vs {param_x}" + (f" and {param_y}" if param_y else "")
    notes = [f"no {param_x}/{param_y} in: {', '.join(missing)}"] if missing else []
    if not cells:
        return _placeholder(title, "no pipeline has the requested parameters")
    df = pd.DataFrame(cells)
    xs = sorted(df["x"].unique(), key=_sort_key)
    if param_y is None:
        fig = _new_fig((7.5, 4.8))
        ax = fig.add_subplot(1, 1, 1)
        sub = df.sort_values("x", key=lambda s: s.map(_sort_key))
        xpos = np.arange(len(sub))
        ax.plot(xpos, sub["m"].values, marker="o", color=PIPE_PALETTE[0], linewidth=1.6)
        for xp, lab, m in zip(xpos, sub["x"], sub["m"]):
            ax.annotate(f"{m:.3f}", (xp, m), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7)
        ax.set_xticks(xpos)
        ax.set_xticklabels([str(v) for v in sub["x"]], fontsize=8)
        ax.set_xlabel(param_x)
        ax.set_ylabel(metric)
        ax.set_title(_title(title, notes), fontsize=10)
        _style(ax)
        return fig

    ys = sorted(df["y"].unique(), key=_sort_key)
    grid = df.groupby(["y", "x"])["m"].mean().unstack("x").reindex(index=ys, columns=xs)
    mat = grid.values.astype(float)
    fig = _new_fig((2.0 + 1.1 * len(xs), 1.6 + 0.6 * len(ys)))
    ax = fig.add_subplot(1, 1, 1)
    im = ax.imshow(np.ma.masked_invalid(mat), cmap="viridis", aspect="auto", origin="lower")
    for i in range(len(ys)):
        for j in range(len(xs)):
            if np.isfinite(mat[i, j]):
                v = mat[i, j]
                colour = "black" if v > np.nanmean(mat) else "white"
                ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=8, color=colour)
    ax.set_xticks(range(len(xs)))
    ax.set_xticklabels([str(v) for v in xs], fontsize=8)
    ax.set_yticks(range(len(ys)))
    ax.set_yticklabels([str(v) for v in ys], fontsize=8)
    ax.set_xlabel(param_x)
    ax.set_ylabel(param_y)
    ax.set_title(_title(title, notes), fontsize=10)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label(metric, fontsize=8)
    return fig


def fig_cost(reports: dict, store_sizes: dict) -> Figure:
    """Left: median timings per pipeline (global, rerank, NMS stacked). Right: store size per pipeline in MB, summed
    over the stores listed in its summary (store_sizes maps store name to bytes)."""
    if not reports:
        return _placeholder("cost", "no reports loaded")
    ids = sorted(reports)
    notes = []
    comp = ["t_global_ms", "t_rerank_ms", "t_nms_ms"]
    colours = ["#7570b3", "#d95f02", "#1b9e77"]
    timings = []
    for pid in ids:
        rep = reports[pid]
        med = (rep.get("summary") or {}).get("timings_ms_median")
        if not med and "t_total_ms" in rep["frames"].columns:
            med = {c: float(pd.to_numeric(rep["frames"][c], errors="coerce").median())
                   for c in comp + ["t_total_ms"] if c in rep["frames"].columns}
        if not med:
            notes.append(f"{pid}: no timings")
            med = {}
        row = {c: _f(med.get(c, 0.0)) for c in comp + ["t_total_ms"]}
        row["_has"] = bool(med)
        timings.append(row)

    fig = _new_fig((12, 4.8))
    ax1 = fig.add_subplot(1, 2, 1)
    x = np.arange(len(ids))
    bottom = np.zeros(len(ids))
    for c, colour in zip(comp, colours):
        vals = np.array([t[c] for t in timings])
        ax1.bar(x, vals, bottom=bottom, color=colour, width=0.6, label=c)
        bottom += np.nan_to_num(vals)
    for xi, t, has in zip(x, timings, [t["_has"] for t in timings]):
        if has:
            ax1.text(xi, bottom[xi] * 1.01, f"total {t['t_total_ms']:.1f} ms", ha="center", va="bottom", fontsize=7)
    ax1.set_xticks(x)
    ax1.set_xticklabels(ids, fontsize=8, rotation=20, ha="right")
    ax1.set_ylabel("median time per frame (ms)")
    ax1.set_title("Timings (median per frame)", fontsize=10)
    _style(ax1)
    ax1.grid(False, axis="x")
    ax1.legend(loc="upper left", bbox_to_anchor=(0.0, -0.22), ncol=3, frameon=False, fontsize=8)

    ax2 = fig.add_subplot(1, 2, 2)
    mb = []
    for pid in ids:
        stores = ((reports[pid].get("summary") or {}).get("stores") or {}).keys()
        present = [s for s in stores if s in (store_sizes or {})]
        if len(present) < len(list(stores)):
            notes.append(f"{pid}: some store sizes missing")
        mb.append(sum(float(store_sizes[s]) for s in present) / 2 ** 20 if present else 0.0)
    ax2.barh(np.arange(len(ids)), mb, color="#56B4E9", height=0.6)
    for yi, v in enumerate(mb):
        ax2.text(v, yi, f" {v:.1f} MB", va="center", fontsize=8)
    ax2.set_yticks(np.arange(len(ids)))
    ax2.set_yticklabels(ids, fontsize=8)
    ax2.set_xlabel("feature store size (MB, float16 data.npy)")
    ax2.set_title("Store footprint per pipeline", fontsize=10)
    _style(ax2)
    ax2.grid(False, axis="y")
    fig.suptitle(_title("Cost: time per frame and feature storage", _missing_notes(reports) + notes[:3]),
                 fontsize=11)
    return fig


# ---------------------------------------------------------------------------------------------------------------------
# data overview
# ---------------------------------------------------------------------------------------------------------------------
def fig_data_overview(processed_dir: str) -> Figure:
    """Map view: the tiles of the level with most tiles (light), drone truth coloured by band, priors, and 5.5 km prior
    circles for the first 20 frames. Right: altitude histograms per split, stacked by band."""
    notes = []
    frames = _read_csv(os.path.join(processed_dir, config.DEVSET_SUBDIR, "frames.csv"))
    if frames.empty:
        notes.append("devset/frames.csv missing")
    tiles = None
    tpath = os.path.join(processed_dir, "tiles.npy")
    if os.path.exists(tpath):
        try:
            tiles = np.load(tpath, allow_pickle=False)
        except Exception as exc:
            warnings.warn(f"could not read {tpath}: {exc}")
    if tiles is None or tiles.ndim != 2 or tiles.shape[1] < 5:
        tiles = None
        notes.append("tiles.npy missing")
    maps = _read_json(os.path.join(processed_dir, "map_index.json"))
    if not maps:
        notes.append("map_index.json missing")

    fig = _new_fig((13.5, 8.2))
    gs = GridSpec(2, 2, figure=fig, width_ratios=[1.75, 1.0])
    ax_map = fig.add_subplot(gs[:, 0])
    ax_hist = {"tune": fig.add_subplot(gs[0, 1]), "test": fig.add_subplot(gs[1, 1])}

    lat0 = 0.0
    if tiles is not None and len(tiles):
        levels, counts = np.unique(tiles[:, 0], return_counts=True)
        level = float(levels[int(np.argmax(counts))])
        sel = tiles[np.isclose(tiles[:, 0], level)]
        ax_map.scatter(sel[:, 2], sel[:, 1], s=0.6, c="#cfcfcf", linewidths=0, rasterized=True,
                       label=f"tiles @ {level:.2f} m/px (n={len(sel)})")
        lat0 = float(np.mean(sel[:, 1]))
    n_maps = len(maps.get("maps", [])) if maps else 0
    if not frames.empty and {"lat_gt", "lon_gt"}.issubset(frames.columns):
        bands = frames["band"].astype(str) if "band" in frames.columns else None
        for _, _, lab in config.ALT_BANDS:
            if bands is None:
                break
            sub = frames[bands == lab]
            if len(sub):
                ax_map.scatter(sub["lon_gt"], sub["lat_gt"], s=12, color=BAND_COLOURS[lab], edgecolors="white",
                               linewidths=0.3, label=f"drone truth {lab} (n={len(sub)})", zorder=4)
        if bands is None:
            ax_map.scatter(frames["lon_gt"], frames["lat_gt"], s=12, color="#1f78b4", label="drone truth",
                           zorder=4)
        lat0 = lat0 or float(frames["lat_gt"].mean())
    if not frames.empty and {"lat_sc", "lon_sc"}.issubset(frames.columns):
        ax_map.scatter(frames["lon_sc"], frames["lat_sc"], marker="x", s=10, color="black", linewidths=0.6,
                       label=f"prior (lat_sc, lon_sc) (n={len(frames)})", zorder=5)
        radius = config.SEARCH_RADIUS_M + config.SEARCH_MARGIN_M
        circles = frames.sort_values("frame_id").head(20)
        for _, row in circles.iterrows():
            lat = float(row["lat_sc"])
            dlat = radius / EARTH_M_PER_DEG
            dlon = radius / (EARTH_M_PER_DEG * math.cos(math.radians(lat)))
            ax_map.add_patch(Ellipse((float(row["lon_sc"]), lat), 2 * dlon, 2 * dlat, fill=False,
                                     edgecolor="#555555", linewidth=0.5, linestyle="--", alpha=0.6, zorder=3))
        ax_map.autoscale_view()
        notes.append(f"5.5 km circles for {len(circles)} of {len(frames)} priors")
    if lat0:
        ax_map.set_aspect(1.0 / math.cos(math.radians(lat0)), adjustable="datalim")
    ax_map.set_xlabel("longitude (deg)")
    ax_map.set_ylabel("latitude (deg)")
    ax_map.tick_params(labelsize=8)
    if n_maps:
        notes.append(f"{n_maps} source maps")
    ax_map.set_title("Map: tiles, drone truth by band, priors and 5.5 km search discs", fontsize=10)
    _style(ax_map)
    if ax_map.get_legend_handles_labels()[0]:
        ax_map.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, fontsize=7)

    edges = sorted({lo for lo, _, _ in config.ALT_BANDS if np.isfinite(lo)} |
                   {hi for _, hi, _ in config.ALT_BANDS if np.isfinite(hi)})
    colours = [BAND_COLOURS[b] for b in _band_labels()]
    for split, ax in ax_hist.items():
        ax.set_title(f"{split}: altitude (m)", fontsize=10)
        _style(ax)
        if frames.empty or "alt" not in frames.columns or "split" not in frames.columns:
            ax.text(0.5, 0.5, "no frames.csv", ha="center", va="center", transform=ax.transAxes)
            continue
        sub = frames[frames["split"].astype(str) == split]
        alts = pd.to_numeric(sub["alt"], errors="coerce").dropna()
        if alts.empty:
            ax.text(0.5, 0.5, f"no {split} frames", ha="center", va="center", transform=ax.transAxes)
            continue
        has_band = "band" in sub.columns
        if has_band:
            per_band = [pd.to_numeric(sub.loc[sub["band"] == b, "alt"], errors="coerce").dropna().values
                        for b in _band_labels()]
        else:
            per_band = [alts.values]
        bins = np.arange(0.0, float(alts.max()) + 50.0, 50.0)
        ax.hist(per_band, bins=bins, stacked=True, color=colours if has_band else ["#7570b3"],
                label=_band_labels() if has_band else None, edgecolor="white", linewidth=0.3)
        for e in edges:
            ax.axvline(e, color="#444444", linestyle=":", linewidth=0.7)
        ax.set_xlabel("altitude (m)", fontsize=8)
        ax.set_ylabel("frames", fontsize=8)
        ax.set_title(f"{split}: altitude (n={len(alts)})", fontsize=10)
        if split == "tune" and "band" in sub.columns:
            ax.legend(loc="upper right", fontsize=7, frameon=False)
    fig.suptitle(_title("Data overview", notes), fontsize=11)
    return fig
