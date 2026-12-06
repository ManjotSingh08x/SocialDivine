#!/usr/bin/env python3
"""Candidate-level Gantt charts of the slowest ("worst") T13 frames from a Jetson Orin NX 15 W run.

x axis: elapsed time inside localise() (s).  y axis: T13 pipeline stages, in execution order.
Every Stage 1 / 2a / 2b candidate is its own segment, labelled with its fine-list index (C07 = fine_idx 7).

What is measured and what is reconstructed
------------------------------------------
* Measured on the Jetson (frames_*.jsonl): each stage's total time per frame (stage_latencies_s, summed by
  localise._mark / ttiers mark). The bar lengths of every stage are these measured totals; they add up to
  total_s (the gap is < 0.05 s and is reported in the title of each page).
* Measured on the Jetson (candidates_*.jsonl): which candidates each stage tried, in what order, and each
  try's outcome (inliers, fail reasons, verify / veto result).
* NOT logged: per-candidate time. Inside a stage, every candidate gets an equal share of that stage's
  measured total (Stage 1 share = (t_s1 + t_render) / n_tried). Candidate boundaries are therefore an
  estimate; the page footer says so.
* Execution order comes from the code (submission/code/sd/localise.py, ttiers.py): prepare, encode,
  search, flatfield, DSMAC, rerank | modes, qprep, Stage 1 (each accept -> PnP + verify/veto -> polish),
  Stage 2a (ff_clahe pass, then raw pass), Stage 2b tail, Stage 2e B6 (align, RC, polish).
  t_qprep is drawn once before Stage 1, although it also holds Stage 2a's 0.65x query prep.

Usage (laptop, repo .venv):
  .venv/bin/python T13/result/plot_jetson_worst_gantt.py              # Dahisar tune100, top 12 slowest
  .venv/bin/python T13/result/plot_jetson_worst_gantt.py --top 20 --site pokhran \
      --frames T13/result/jetson/pokhran_stagewise/frames_pokhran_tune100_t13.jsonl \
      --cands  T13/result/jetson/pokhran_stagewise/candidates_pokhran_tune100_t13.jsonl
Writes <out>/jetson_<site>_worst_gantt.pdf (overview page + one page per frame) and, with --split,
one PDF per frame in <out>/jetson_<site>_worst_gantt/.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch, Rectangle

HERE = Path(__file__).resolve().parent

# Deadlines from submission/code/sd/settings.py
DEADLINE_S, HARD_DEADLINE_S, SPEC_S = 29.0, 29.5, 30.0

# ---- palette (validated categorical order, light mode) + neutrals ----
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
MAGENTA, GREEN, VIOLET, RED = "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"
GRAY = "#8a8a8a"
INK, INK2, GRID, SURF = "#191919", "#666666", "#e6e6e6", "#ffffff"

# Rows, top to bottom = execution order. key -> (label, colour)
ROWS = [
    ("cprep",  "Coarse prep\nprepare / encode / search / flatfield", GRAY),
    ("dsmac",  "Coarse: DSMAC", BLUE),
    ("rerank", "Coarse: rerank\n(CFOG + RIFT)", AQUA),
    ("fprep",  "Fine prep\nmodes + query prep", GRAY),
    ("s1",     "Stage 1\nDISK+LG raw 1.0x, C00–C23", ORANGE),
    ("verify", "PnP + 3D verify / veto", "#5a5a5a"),
    ("polish", "RC polish 2.0x", GREEN),
    ("s2a",    "Stage 2a  blur 0.65x\nff_clahe C00–C09, raw C00–C03", MAGENTA),
    ("s2b",    "Stage 2b  tail\nC24–C27", YELLOW),
    ("b6",     "Stage 2e  B6 orient-RC\nalign / RC / polish", VIOLET),
]
ROW_IDX = {k: i for i, (k, _, _) in enumerate(ROWS)}
ROW_COL = {k: c for k, _, c in ROWS}
LOW_OFF = {"s2a", "s2b", "b6"}          # b13_low_off_stages for frames < 200 m AGL (settings.py, T13)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#bdbdbd",
    "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK, "pdf.fonttype": 42,
})


def tint(hex_c, f):
    """Mix colour toward white by f (0 = colour, 1 = white)."""
    r, g, b = to_rgb(hex_c)
    return (r + (1 - r) * f, g + (1 - g) * f, b + (1 - b) * f)


def load(frames_p, cands_p):
    frames = [json.loads(l) for l in open(frames_p) if l.strip()]
    cands = defaultdict(list)
    for l in open(cands_p):
        if l.strip():
            c = json.loads(l)
            cands[c["frame_id"]].append(c)
    return frames, cands


def tries_of(cands, prefix):
    """[(cand, stage_entry)] for stage entries starting with prefix, in fine_idx order."""
    out = []
    for c in cands:
        for s in c["stages"]:
            if s["stage"].startswith(prefix):
                out.append((c, s))
    out.sort(key=lambda x: (x[0]["fine_idx"] if x[0]["fine_idx"] is not None else 10**6))
    return out


def outcome(s):
    """'nofit' | 'reject' | 'verify' for one match try."""
    if s["status"] == "PASS_TO_VERIFY":
        return "verify"
    if (s.get("inliers") or 0) == 0 or "nofit" in (s.get("fail_reasons") or []):
        return "nofit"
    return "reject"


def verify_block(c):
    """Block names ('stage1', 'stage2a_ff065', ...) this candidate went to verify from, and veto/verify result."""
    out = []
    st = c["stages"]
    for i, s in enumerate(st):
        if s["stage"].startswith("verify:"):
            blk = s["stage"].split(":", 1)[1]
            res = "rejected"
            for s2 in st[i + 1:]:
                if s2["stage"] == f"veto:{blk}":
                    res = "veto pass" if s2["status"] == "PASS" else "veto reject"
                if s2["stage"].startswith("polish"):
                    res = "accepted"
            if c["final_status"].startswith("WIN") and res != "veto reject":
                res = "accepted"
            out.append((blk, res))
    return out


def build_timeline(f, cands):
    """Return (segments, notes). segment = dict(row, t0, t1, label, kind, gt, cand, text)."""
    sl = dict(f["stage_latencies_s"])
    used = set()
    segs, t = [], 0.0

    def take(key):
        used.add(key)
        return float(sl.get(key, 0.0) or 0.0)

    def add(row, dur, **kw):
        nonlocal t
        if dur <= 0:
            return
        segs.append(dict(row=row, t0=t, t1=t + dur, **kw))
        t += dur

    # ---- coarse (localise.py order) ----
    for k, lab in (("prepare", "prep"), ("encode", "enc"), ("search", "srch"), ("flatfield", "ff")):
        add("cprep", take(k), label=lab, kind="block")
    add("dsmac", take("dsmac"), label="DSMAC", kind="block")
    add("rerank", take("rerank"), label="rerank", kind="block")
    t_coarse = t
    # ---- fine prep ----
    add("fprep", take("t_modes"), label="modes", kind="block")
    add("fprep", take("t_qprep"), label="qprep", kind="block")

    # verify events (one per candidate x block) share pnp1 + rc_verify + rc_veto equally
    ver_events = [(c, blk, res) for c in cands for blk, res in verify_block(c)]
    ver_tot = take("t_pnp1") + take("t_rc_verify") + take("t_rc_veto")
    ver_each = ver_tot / len(ver_events) if ver_events else 0.0
    pol_tot = take("t_rc_polish15") + take("t_rc_polish20")
    if not ver_events and ver_tot > 0:      # time logged but no candidate trace: draw as one block
        add("verify", ver_tot, label="verify", kind="block")

    def after(c, blk_prefix):
        for cc, blk, res in ver_events:
            if cc is c and blk.startswith(blk_prefix):
                add("verify", ver_each, label=f"C{c['fine_idx']:02d}", kind="ver_" + res.split()[-1],
                    gt=c["is_gt_tile"], cand=c, text=res)
                if res == "accepted" and pol_tot > 0:
                    add("polish", pol_tot, label="polish", kind="block")

    def cand_seg(row, c, s, dur, tag=""):
        inl = s.get("inliers") or 0
        why = ",".join(s.get("fail_reasons") or []) if s["status"] != "PASS_TO_VERIFY" else "pass"
        add(row, dur, label=f"{c['fine_idx']:02d}", kind=outcome(s), gt=c["is_gt_tile"], cand=c,
            text=f"{tag}C{c['fine_idx']:02d}: {inl} inl ({why})")

    # ---- Stage 1 ----
    s1 = tries_of(cands, "s1:")
    s1_tot = take("t_s1") + take("t_render")
    for c, s in s1:
        cand_seg("s1", c, s, s1_tot / len(s1))
        after(c, "stage1")
        if s1 and c is s1[-1][0]:
            pass
    if not s1 and s1_tot > 0:
        add("s1", s1_tot, label="S1", kind="block")
    for c, blk, res in ver_events:          # B_INSIDE post-check verifies after all of Stage 1
        if blk == "stage1_b_inside":
            add("verify", ver_each, label=f"C{c['fine_idx']:02d}", kind="ver_" + res.split()[-1],
                gt=c["is_gt_tile"], cand=c, text="B_INSIDE " + res)
            if res == "accepted" and pol_tot > 0:
                add("polish", pol_tot, label="polish", kind="block")
    t_s1_end = t
    # ---- Stage 2a: ff_clahe pass then raw pass ----
    s2a_ff = tries_of(cands, "s2a_blur:ff_clahe")
    s2a_raw = tries_of(cands, "s2a_blur:raw")
    n2a = len(s2a_ff) + len(s2a_raw)
    s2a_tot = take("t_s2a_blur")
    for c, s in s2a_ff:
        cand_seg("s2a", c, s, s2a_tot / n2a, "ff ")
        after(c, "stage2a_ff")
    for c, s in s2a_raw:
        cand_seg("s2a", c, s, s2a_tot / n2a, "raw ")
        after(c, "stage2a_raw")
    if not n2a and s2a_tot > 0:
        add("s2a", s2a_tot, label="S2a", kind="block")
    # ---- Stage 2b ----
    s2b = tries_of(cands, "s2b_tail")
    s2b_tot = take("t_s2b_tail")
    for c, s in s2b:
        cand_seg("s2b", c, s, s2b_tot / len(s2b))
        after(c, "stage2b")
    if not s2b and s2b_tot > 0:
        add("s2b", s2b_tot, label="S2b", kind="block")
    # ---- Stage 2e B6 ----
    for k, lab in (("t_b6_align", "align"), ("t_b6_rc", "B6 RC"), ("t_b6_polish20", "polish")):
        add("b6", take(k), label=lab, kind="block")
    # leftovers (e.g. t_b7_polish, quad stages): one block each at the end, so no time is dropped
    for k in sorted(set(sl) - used):
        if sl[k]:
            add("b6" if "b6" in k or "b7" in k else "s2b", float(sl[k]), label=k, kind="block")
    meta = dict(t_coarse=t_coarse, t_s1_end=t_s1_end, t_sum=t,
                n_s1=len(s1), n_s2a=n2a, n_s2b=len(s2b), leftovers=sorted(k for k in set(sl) - used if sl[k]))
    return segs, meta


# ---------------------------------------------------------------- drawing
KIND_SHADE = {"nofit": 0.62, "reject": 0.25, "verify": 0.0}
VER_COL = {"accepted": GREEN, "pass": GREEN, "reject": RED, "rejected": RED}


def gt_summary(f, cands):
    gts = [c for c in cands if c["is_gt_tile"]]
    tried = sorted((c for c in gts if c["fine_idx"] is not None and c["stages"]), key=lambda c: c["fine_idx"])
    parts = []
    for c in tried:
        s = c["stages"][0]
        why = "pass" if s["status"] == "PASS_TO_VERIFY" else ",".join(s.get("fail_reasons") or [])
        parts.append(f"C{c['fine_idx']:02d} ({s.get('inliers', 0)} inl, {why})")
    rest = defaultdict(int)
    for c in gts:
        if c not in tried:
            rest[c["final_status"].split(":")[0]] += 1
    txt = "GT tiles tried: " + (", ".join(parts) if parts else "none")
    if rest:
        txt += "   |   GT tiles not tried: " + ", ".join(f"{n}× {k}" for k, n in sorted(rest.items()))
    return txt


def draw_frame(ax, f, cands, xmax, in_per_s):
    segs, meta = build_timeline(f, cands)
    n = len(ROWS)
    h = 0.62
    ax.set_facecolor(SURF)
    low = bool(f.get("b13_low"))
    for i, (key, _, col) in enumerate(ROWS):
        y = n - 1 - i
        if i % 2 == 0:
            ax.axhspan(y - 0.5, y + 0.5, color="#f7f7f7", zorder=0, lw=0)
        if low and key in LOW_OFF:
            ax.text(meta["t_sum"] + 0.25, y, "off for frames < 200 m AGL (T13)", va="center",
                    fontsize=7.5, color=INK2, style="italic")
    for s in segs:
        y = n - 1 - ROW_IDX[s["row"]]
        col = ROW_COL[s["row"]]
        kind = s["kind"]
        if kind in KIND_SHADE:
            fc = tint(col, KIND_SHADE[kind])
        elif kind.startswith("ver_"):
            fc = VER_COL.get(kind[4:], VIOLET)
        else:
            fc = col
        w = s["t1"] - s["t0"]
        ax.add_patch(Rectangle((s["t0"], y - h / 2), w, h, facecolor=fc, edgecolor="white", lw=0.8, zorder=2))
        if s.get("gt"):
            ax.add_patch(Rectangle((s["t0"] + 0.015, y - h / 2 + 0.03), max(w - 0.03, 0.01), h - 0.06,
                                   facecolor="none", edgecolor=INK, lw=1.6, zorder=3))
            ax.plot(s["t0"] + w / 2, y + h / 2 + 0.13, marker="*", ms=7, color=INK, zorder=4, clip_on=False)
        # labels: the longest variant that fits; narrow candidate slots get a rotated, smaller label
        dark = kind in ("verify", "block", "reject") or kind.startswith("ver_")
        tkw = dict(ha="center", va="center", color="white" if dark else INK, zorder=5,
                   fontweight="bold" if kind != "nofit" else "normal")
        opts = [f"{s['label']} {w:.2f}s", s["label"]] if kind == "block" else [s["label"]]
        lab = next((o for o in opts if w * in_per_s >= len(o) * 6.6 * 0.62 / 72 + 0.02), None)
        if lab:
            ax.text(s["t0"] + w / 2, y, lab, fontsize=6.6, **tkw)
        elif kind != "block" and w * in_per_s >= 4.4 / 72:
            ax.text(s["t0"] + w / 2, y, s["label"], fontsize=4.8, rotation=90, **tkw)
    # verify annotations (inliers + result)
    for s in segs:
        if s["kind"].startswith("ver_"):
            y = n - 1 - ROW_IDX["verify"]
            c = s["cand"]
            src = next((st for st in c["stages"] if st["status"] == "PASS_TO_VERIFY"), {})
            ax.annotate(f"C{c['fine_idx']:02d}: {src.get('inliers', '?')} inl, {c['dist_to_gt_fp_m']:.0f} m from GT -> {s['text']}",
                        xy=(s["t1"], y), xytext=(s["t1"] + 0.3, y - 0.42), fontsize=7, color=INK,
                        arrowprops=dict(arrowstyle="-", color=INK2, lw=0.7), zorder=6)
    # stage totals at row end (measured)
    tot = defaultdict(float)
    end = defaultdict(float)
    for s in segs:
        tot[s["row"]] += s["t1"] - s["t0"]
        end[s["row"]] = max(end[s["row"]], s["t1"])
    for key in tot:
        y = n - 1 - ROW_IDX[key]
        nn = {"s1": meta["n_s1"], "s2a": meta["n_s2a"], "s2b": meta["n_s2b"]}.get(key)
        txt = f"{tot[key]:.2f} s" + (f"  ({nn} cand, ~{tot[key] / nn:.2f} s each)" if nn else "")
        ax.text(end[key] + 0.12, y + 0.36, txt, fontsize=6.8, color=INK2, va="bottom")
    # deadlines + coarse/fine boundary
    for x, lab, ls, ha in ((DEADLINE_S, "DEADLINE_S 29 s ", "--", "right"), (SPEC_S, " spec 30 s", "-", "left")):
        ax.axvline(x, color=INK, ls=ls, lw=0.9, zorder=1)
        ax.text(x, n - 0.4, lab, fontsize=7, ha=ha, va="bottom", color=INK)
    ax.axvline(f["total_s"], color=INK, lw=1.2, ls=":", zorder=1)
    ax.text(f["total_s"] + 0.1, -0.78, f"answer @ {f['total_s']:.2f} s", fontsize=7.5, ha="left", va="center",
            color=INK, fontweight="bold")
    ax.set_ylim(-1.0, n - 0.3)
    ax.set_xlim(0, xmax)
    ax.set_yticks([n - 1 - i for i in range(n)])
    ax.set_yticklabels([lab for _, lab, _ in ROWS], fontsize=7.8)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    return meta


def legend_handles():
    return [
        Patch(facecolor=tint(ORANGE, 0.62), edgecolor="white", label="candidate try: no fit (0 inliers), lightest shade of its stage"),
        Patch(facecolor=tint(ORANGE, 0.25), edgecolor="white", label="fit, rejected by gates"),
        Patch(facecolor=ORANGE, edgecolor="white", label="passed to verify"),
        Patch(facecolor=GREEN, label="verify / veto: accepted"),
        Patch(facecolor=RED, label="verify / veto: rejected"),
        Patch(facecolor="white", edgecolor=INK, lw=1.6, label="★ ground-truth tile (≤ footprint from GT)"),
    ]


def frame_title(rank, f):
    st = "MATCH" if f["status"] == "match" else "NO MATCH"
    err = f" err {f['err_m']:.1f} m," if f.get("err_m") is not None and f["status"] == "match" else ""
    path = "T13 low-alt path (< 200 m)" if f.get("b13_low") else "T12 path (≥ 200 m)"
    return (f"#{rank}  {f['frame_id'][:10]}   alt {f['alt']:.0f} m   {path}   total {f['total_s']:.2f} s   "
            f"{st},{err} fate {f['gt_fate']}")


def page_frame(pdf, rank, f, cands, xmax, site, split_dir):
    fig = plt.figure(figsize=(16.5, 8.6))
    ax = fig.add_axes([0.14, 0.17, 0.84, 0.70])
    meta = draw_frame(ax, f, cands, xmax, 16.5 * 0.84 / xmax)
    fig.text(0.14, 0.955, frame_title(rank, f), fontsize=12.5, fontweight="bold", color=INK)
    fig.text(0.14, 0.925, gt_summary(f, cands), fontsize=8.5, color=INK2)
    fig.text(0.14, 0.902,
             f"coarse {meta['t_coarse']:.2f} s  |  fine {f['total_s'] - meta['t_coarse']:.2f} s  |  "
             f"stage sum {meta['t_sum']:.3f} s vs measured total {f['total_s']:.3f} s "
             f"(untracked {f['total_s'] - meta['t_sum']:+.3f} s)  |  RSS {f.get('rss_mb', 0):.0f} MB, "
             f"GPU peak {f.get('gpu_peak_mb', 0):.0f} MB",
             fontsize=8.5, color=INK2)
    ax.set_xlabel("elapsed time in localise() on Jetson Orin NX 15 W (s)", fontsize=9.5)
    ax.legend(handles=legend_handles(), loc="upper center", bbox_to_anchor=(0.45, -0.1), ncol=6,
              fontsize=7.6, frameon=False, handlelength=1.6)
    fig.text(0.14, 0.018,
             f"{site} tune100, T13, Jetson Orin NX 15 W. Stage bar lengths = measured per-stage totals "
             "(stage_latencies_s). Per-candidate times are not logged: candidate boundaries split each stage's "
             "measured total equally among its tries (estimate). Order from localise.py / ttiers.py. "
             "qprep is drawn once before Stage 1 (it also holds Stage 2a's 0.65x prep).",
             fontsize=7, color=INK2, wrap=True)
    pdf.savefig(fig, dpi=300)
    if split_dir is not None:
        fig.savefig(split_dir / f"{rank:02d}_{f['frame_id'][:10]}.pdf", dpi=300)
        fig.savefig(split_dir / f"{rank:02d}_{f['frame_id'][:10]}.png", dpi=200)
    plt.close(fig)


STACK = [("coarse prep", ("prepare", "encode", "search", "flatfield"), GRAY),
         ("DSMAC", ("dsmac",), BLUE), ("rerank", ("rerank",), AQUA),
         ("fine prep", ("t_modes", "t_qprep"), "#b5b5b5"),
         ("Stage 1", ("t_s1", "t_render"), ORANGE),
         ("verify / veto", ("t_pnp1", "t_rc_verify", "t_rc_veto"), "#5a5a5a"),
         ("RC polish", ("t_rc_polish15", "t_rc_polish20"), GREEN),
         ("Stage 2a", ("t_s2a_blur",), MAGENTA), ("Stage 2b", ("t_s2b_tail",), YELLOW),
         ("Stage 2e B6", ("t_b6_align", "t_b6_rc", "t_b6_polish20"), "#3d2a9e")]


def page_overview(pdf, worst, frames, site, xmax):
    """Same stage colours, one bar per selected frame, stages laid end-to-end in execution order."""
    fig = plt.figure(figsize=(16.5, 8.6))
    ax = fig.add_axes([0.21, 0.13, 0.76, 0.74])
    for j, f in enumerate(worst):
        y = len(worst) - 1 - j
        sl, t = f["stage_latencies_s"], 0.0
        for name, keys, col in STACK:
            d = sum(float(sl.get(k, 0) or 0) for k in keys)
            if d <= 0:
                continue
            ax.add_patch(Rectangle((t, y - 0.32), d, 0.64, facecolor=col, edgecolor="white", lw=0.8))
            if d > 0.9:
                ax.text(t + d / 2, y, f"{d:.1f}", ha="center", va="center", fontsize=7,
                        color="white" if col not in ("#b5b5b5", YELLOW, MAGENTA) else INK)
            t += d
        ax.text(f["total_s"] + 0.2, y, f"{f['total_s']:.2f} s  {f['status']}  ({f['gt_fate']})",
                va="center", fontsize=7.6, color=INK)
    ax.set_yticks([len(worst) - 1 - j for j in range(len(worst))])
    ax.set_yticklabels([f"#{j + 1} {f['frame_id'][:10]}  {f['alt']:.0f} m" for j, f in enumerate(worst)],
                       fontsize=8)
    ax.axvline(DEADLINE_S, color=INK, ls="--", lw=0.9)
    ax.axvline(SPEC_S, color=INK, lw=0.9)
    ax.set_xlim(0, xmax + 6)
    ax.set_ylim(-0.7, len(worst) - 0.3)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("elapsed time in localise() on Jetson Orin NX 15 W (s)", fontsize=9.5)
    ax.legend(handles=[Patch(facecolor=c, label=n) for n, _, c in STACK], loc="upper center",
              bbox_to_anchor=(0.45, -0.08), ncol=10, fontsize=7.8, frameon=False)
    tots = sorted(fr["total_s"] for fr in frames)
    med = tots[len(tots) // 2]
    fig.text(0.21, 0.95, f"T13 on Jetson Orin NX 15 W, {site} tune100: the {len(worst)} slowest frames of "
             f"{len(frames)} (one page per frame follows)", fontsize=13, fontweight="bold", color=INK)
    fig.text(0.21, 0.92, f"All {len(frames)} frames: median {med:.2f} s, max {tots[-1]:.2f} s, "
             f"mean {sum(tots) / len(tots):.2f} s. Measured stage totals, laid end-to-end in execution order. "
             "Dashed line = DEADLINE_S 29 s, solid = 30 s spec.", fontsize=9, color=INK2)
    pdf.savefig(fig, dpi=300)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", default=str(HERE / "jetson/dahisar/frames_dahisar_tune100_t13.jsonl"))
    ap.add_argument("--cands", default=str(HERE / "jetson/dahisar/candidates_dahisar_tune100_t13.jsonl"))
    ap.add_argument("--site", default="dahisar")
    ap.add_argument("--top", type=int, default=12, help="number of slowest frames to chart")
    ap.add_argument("--no-match-only", action="store_true", help="pick the slowest no_match frames only")
    ap.add_argument("--out", default=str(HERE / "plots"))
    ap.add_argument("--split", action="store_true", help="also write one PDF + PNG per frame")
    a = ap.parse_args()

    frames, cands = load(a.frames, a.cands)
    frames = [f for f in frames if f.get("stage_latencies_s")]
    if not frames:
        raise SystemExit("no frames with stage_latencies_s in " + a.frames)
    pool = [f for f in frames if f["status"] != "match"] if a.no_match_only else frames
    worst = sorted(pool, key=lambda f: -f["total_s"])[: a.top]
    xmax = max(SPEC_S + 1.0, max(f["total_s"] for f in worst) + 8.0)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = f"jetson_{a.site}_worst{'_nomatch' if a.no_match_only else ''}_gantt"
    split_dir = None
    if a.split:
        split_dir = out / tag
        split_dir.mkdir(exist_ok=True)
    pdf_path = out / f"{tag}.pdf"
    with PdfPages(pdf_path) as pdf:
        page_overview(pdf, worst, frames, a.site, xmax)
        for r, f in enumerate(worst, 1):
            page_frame(pdf, r, f, cands[f["frame_id"]], xmax, a.site, split_dir)
        d = pdf.infodict()
        d["Title"] = f"T13 Jetson worst-frame Gantt ({a.site})"
    print(f"wrote {pdf_path} ({len(worst) + 1} pages)")
    for r, f in enumerate(worst, 1):
        _, meta = build_timeline(f, cands[f["frame_id"]])
        if meta["leftovers"]:
            print(f"  #{r} {f['frame_id'][:10]}: unplaced stage keys drawn at end: {meta['leftovers']}")


if __name__ == "__main__":
    main()
