#!/usr/bin/env python3
"""Tables and plots from diagnose_stages.py output: where each frame is lost, and why.

    python3 4-4_table_8_stage_report.py DIAG_DIR [--out DIAG_DIR/report] [--k 8,12]

DIAG_DIR/frames.csv comes from diagnose_stages.py (workstation or Jetson; accuracy only, no deadline in the
per-candidate part). Every frame gets ONE cause, checked in pipeline order:

  answered right       serve answered within 4 sigma (+3..+10)
  answered, 0 pts      serve answered 4-8 sigma away
  answered wrong       serve answered > 8 sigma away (-20)
  retrieval miss       the right tile is not in the top-K passed to fine matching
                       (split: the matcher works at the true place / fails even there)
  matching failed      the right tile is in the top-K, but no candidate's fit is within 4 sigma
  rejected by checks   a candidate within 4 sigma exists, but it fails the accept checks (which check: counted)
  lost in selection    a passing candidate within 4 sigma exists, but serve did not answer with it
                       (deadline / early stop on another candidate / a wrong one had more inliers)

Outputs (OUT): summary.md (all tables), frames_causes.csv, and
  diag_causes.png           one bar of causes, overall and per altitude band
  diag_retrieval_recall.png recall of the right tile vs K (rank among ALL tiles in the 5 km disc)
  diag_oracle.png           matcher alone at the true place: inliers and error, by altitude band
  diag_check_rejections.png which checks reject the correct candidates
  diag_rank_vs_alt.png      coarse rank of the right tile vs altitude, coloured by outcome
  diag_altitude.png         every stage vs altitude bin (retrieval, distractors, matcher, inliers, checks, answers)
"""
import argparse
import csv
import math
import os
import re
import statistics

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e6e5e1", "#fcfcfb"
plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True})
ALT_BANDS = [300, 1000, 2000]  # the official score.py report bands
CAUSES = ["answered right", "answered, 0 pts", "answered wrong", "retrieval miss (matcher OK at truth)",
          "retrieval miss (matcher fails at truth too)", "matching failed (right tile in top-K)",
          "rejected by checks", "lost in selection"]
CAUSE_COL = {CAUSES[0]: C[2], CAUSES[1]: C[4], CAUSES[2]: C[7], CAUSES[3]: C[0], CAUSES[4]: "#9fc3ee",
             CAUSES[5]: C[3], CAUSES[6]: C[1], CAUSES[7]: C[6]}
DETAIL = re.compile(r"#(\d+):(-|\d+)inl/(-|[\d.]+)sig(?:\(x:([^)]*)\))?")


def band(alt):
    lo = 0
    for hi in ALT_BANDS:
        if alt < hi:
            return f"{lo}-{hi} m"
        lo = hi
    return f">={lo} m"


def num(x):
    return None if x in ("", "None", None) else float(x)


def parse_detail(s):
    """'#1:52inl/0.4sig #2:7inl/31.0sig(x:inliers,scale)' -> [(rank, inliers, err_sigma, [fails])]"""
    out = []
    for k, inl, es, fail in DETAIL.findall(s or ""):
        out.append((int(k), None if inl == "-" else int(inl), None if es == "-" else float(es),
                    [] if not fail else fail.split(",")))
    return out


def cause(r):
    pts = int(float(r["points"]))
    if r["status"] == "match":
        return CAUSES[0] if pts > 0 else CAUSES[1] if pts == 0 else CAUSES[2]
    if num(r["coarse_rank_topk"]) is None:
        o = num(r["oracle_err_sigma"])
        return CAUSES[3] if (o is not None and o <= 4) else CAUSES[4]
    if num(r["fine_first_within_4sig"]) is None:
        return CAUSES[5]
    if int(float(r["fine_good_passing"])) == 0:
        return CAUSES[6]
    return CAUSES[7]


def rejecting_checks(r):
    """Checks failed by the best-inlier candidate within 4 sigma (frames 'rejected by checks')."""
    good = [d for d in parse_detail(r["fine_detail"]) if d[2] is not None and d[2] <= 4]
    if not good:
        return []
    best = max(good, key=lambda d: d[1] or 0)
    return best[3]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("diag_dir")
    ap.add_argument("--out")
    ap.add_argument("--k", default="8,12", help="K values to mark on the retrieval curve")
    a = ap.parse_args()
    out = a.out or os.path.join(a.diag_dir, "report")
    os.makedirs(out, exist_ok=True)
    rows = list(csv.DictReader(open(os.path.join(a.diag_dir, "frames.csv"))))
    n = len(rows)
    ks = [int(k) for k in a.k.split(",")]
    for r in rows:
        r["cause"] = cause(r)
        r["band"] = band(float(r["alt"]))
        r["reject_checks"] = "+".join(rejecting_checks(r)) if r["cause"] == CAUSES[6] else ""
    bands = sorted({r["band"] for r in rows}, key=lambda b: int(re.match(r"[>=]*(\d+)", b).group(1)))

    # ---------------- tables
    L = [f"# Stage diagnosis: where frames are lost ({n} held-out frames)", "",
         f"Source: `{os.path.abspath(a.diag_dir)}/frames.csv` (diagnose_stages.py, frozen settings). "
         "Per-candidate fine matching ignores the time budget; 'answered' is serve's own answer.", "",
         "## Causes (one per frame, pipeline order)", "", "| cause | frames | share |" + "".join(f" {b} |" for b in bands),
         "|---|---|---|" + "---|" * len(bands)]
    counts = {c: sum(r["cause"] == c for r in rows) for c in CAUSES}
    by_band = {b: {c: sum(r["cause"] == c and r["band"] == b for r in rows) for c in CAUSES} for b in bands}
    nb = {b: sum(r["band"] == b for r in rows) for b in bands}
    for c in CAUSES:
        L.append(f"| {c} | {counts[c]} | {100 * counts[c] / n:.1f} % |" +
                 "".join(f" {by_band[b][c]} |" for b in bands))
    L.append(f"| **total** | {n} | 100 % |" + "".join(f" {nb[b]} |" for b in bands))
    pts = sum(int(float(r["points"])) for r in rows)
    L += ["", f"Points {pts}, accuracy {pts / (10 * n):.3f} (= points / (10 x frames), the official definition).", ""]

    # retrieval recall
    ranks = [num(r["coarse_rank_all"]) for r in rows]
    disc = [num(r["tiles_in_disc"]) for r in rows]
    L += ["## Retrieval: rank of the right tile among all tiles in the search disc", "",
          "| recall@K | " + " | ".join(str(k) for k in (1, 3, 4, 8, 12, 16, 24, 32, 64, 100)) + " |",
          "|---|" + "---|" * 10,
          "| frames | " + " | ".join(f"{100 * sum(1 for x in ranks if x is not None and x <= k) / n:.1f} %"
                                    for k in (1, 3, 4, 8, 12, 16, 24, 32, 64, 100)) + " |", "",
          f"Median rank {statistics.median(x for x in ranks if x is not None):g}; median tiles in the disc "
          f"{statistics.median(x for x in disc if x is not None):g}. "
          f"Right tile in the top-K passed on: {sum(num(r['coarse_rank_topk']) is not None for r in rows)}/{n}.", ""]

    # oracle
    L += ["## Matcher alone (oracle crop at the true place), by altitude band", "",
          "| band | frames | oracle within 4 sigma | oracle passes the checks | median oracle inliers |", "|---|---|---|---|---|"]
    for b in bands + ["all"]:
        rs = [r for r in rows if b == "all" or r["band"] == b]
        w4 = sum((num(r["oracle_err_sigma"]) or 99) <= 4 for r in rs)
        ok = sum(r["oracle_ok"] == "True" for r in rs)
        med = statistics.median(num(r["oracle_inliers"]) or 0 for r in rs) if rs else 0
        L.append(f"| {b} | {len(rs)} | {w4} ({100 * w4 / max(1, len(rs)):.0f} %) | {ok} ({100 * ok / max(1, len(rs)):.0f} %) | {med:g} |")
    L.append("")

    # checks rejecting correct candidates
    rej = {}
    for r in rows:
        for chk in (r["reject_checks"].split("+") if r["reject_checks"] else []):
            rej[chk] = rej.get(chk, 0) + 1
    L += ["## Checks that reject a correct (<= 4 sigma) candidate", "",
          "(frames 'rejected by checks'; a candidate can fail several checks)", "",
          "| check | frames |", "|---|---|"] + [f"| {k} | {v} |" for k, v in sorted(rej.items(), key=lambda kv: -kv[1])]
    wrong_pass = sum(int(float(r["fine_wrong_passing"])) > 0 for r in rows)
    L += ["", f"Wrong candidates (> 4 sigma) that PASS the checks: in {wrong_pass}/{n} frames "
          "(the risk a looser rule would add).", ""]

    # what-if levers (upper bounds from this data)
    L += ["## Upper bounds per lever (from this data)", "",
          f"- Perfect accept rule on the top-K: at most {counts[CAUSES[6]] + counts[CAUSES[7]]} more frames answered right "
          f"(the 'rejected by checks' + 'lost in selection' frames).",
          f"- Perfect retrieval (right tile always in top-K): at most {counts[CAUSES[3]]} more frames reach a matcher that "
          f"works at the true place.",
          f"- Larger K: right tile ranked 9-12: {sum(1 for x in ranks if x is not None and 8 < x <= 12)} frames, 13-16: "
          f"{sum(1 for x in ranks if x is not None and 12 < x <= 16)} frames (each still needs matching + checks to succeed).",
          f"- Matcher: {counts[CAUSES[4]] + counts[CAUSES[5]]} frames where matching fails (at the truth or on the right tile).", ""]
    # altitude: every stage per finer bin (GSD from sigma: sigma^2 = 8^2 + (3 GSD)^2)
    abins = [(0, 105), (105, 150), (150, 250), (250, 300), (300, 10 ** 6)]
    alab = lambda lo, hi: f"{lo}-{hi} m" if hi < 10 ** 6 else f">={lo} m"  # noqa: E731
    arows = []
    for lo, hi in abins:
        rs = [r for r in rows if lo <= float(r["alt"]) < hi]
        if not rs:
            continue
        nn = len(rs)
        alt = statistics.median(float(r["alt"]) for r in rs)
        gsd = statistics.median(math.sqrt(max(0.0, float(r["sigma_m"]) ** 2 - 64)) / 3 for r in rs)
        rk = [num(r["coarse_rank_all"]) or 1e9 for r in rs]
        arows.append({
            "band": alab(lo, hi), "frames": nn, "alt_med": alt, "gsd": gsd,
            "tiles": statistics.median(num(r["tiles_in_disc"]) or 0 for r in rs),
            "rank_med": statistics.median(rk),
            "rank_pct": 100 * statistics.median((num(r["coarse_rank_all"]) or 0) / max(1, num(r["tiles_in_disc"]) or 1) for r in rs),
            "r8": 100 * sum(x <= 8 for x in rk) / nn, "r32": 100 * sum(x <= 32 for x in rk) / nn,
            "o4": 100 * sum((num(r["oracle_err_sigma"]) or 99) <= 4 for r in rs) / nn,
            "opass": 100 * sum(r["oracle_ok"] == "True" for r in rs) / nn,
            "oinl": statistics.median(num(r["oracle_inliers"]) or 0 for r in rs),
            "four_sig": 4 * statistics.median(float(r["sigma_m"]) for r in rs),
            "right": 100 * sum(r["cause"] == CAUSES[0] for r in rs) / nn,
            "retr": 100 * sum(r["cause"] in (CAUSES[3], CAUSES[4]) for r in rs) / nn,
            "mfail": 100 * sum(r["cause"] == CAUSES[5] for r in rs) / nn,
            "rej": 100 * sum(r["cause"] == CAUSES[6] for r in rs) / nn})
    L += ["## By altitude (finer bins)", "",
          "| band | frames | median alt | GSD m/px | footprint width m | tiles in disc | median rank | rank as % of tiles | "
          "recall@8 | recall@32 | oracle within 4 sigma | oracle passes checks | oracle inliers | 4 sigma m | "
          "answered right | retrieval miss | matching failed | rejected by checks |", "|" + "---|" * 18]
    for a_ in arows:
        L.append(f"| {a_['band']} | {a_['frames']} | {a_['alt_med']:.0f} | {a_['gsd']:.2f} | {320 * a_['gsd']:.0f} | "
                 f"{a_['tiles']:.0f} | {a_['rank_med']:.0f} | {a_['rank_pct']:.1f} % | {a_['r8']:.0f} % | {a_['r32']:.0f} % | "
                 f"{a_['o4']:.0f} % | {a_['opass']:.0f} % | {a_['oinl']:.0f} | {a_['four_sig']:.0f} | {a_['right']:.0f} % | "
                 f"{a_['retr']:.0f} % | {a_['mfail']:.0f} % | {a_['rej']:.0f} % |")
    L += ["", "Footprint width assumes the dev-set camera (320 px wide); GSD = sqrt(sigma^2 - 64) / 3.", ""]
    open(os.path.join(out, "summary.md"), "w").write("\n".join(L) + "\n")
    keys = ["filename", "alt", "band", "sigma_m", "prior_offset_m", "coarse_rank_all", "tiles_in_disc", "coarse_rank_topk",
            "fine_first_within_4sig", "fine_good_passing", "fine_wrong_passing", "oracle_inliers", "oracle_err_sigma",
            "oracle_ok", "status", "final_err_sigma", "points", "cause", "reject_checks"]
    with open(os.path.join(out, "frames_causes.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader(); w.writerows(rows)

    # ---------------- charts
    def save(fig, name):
        fig.tight_layout(); fig.savefig(os.path.join(out, name), dpi=150); plt.close(fig)

    # 1 causes: overall + per band, as % of frames (one stacked bar each)
    groups = ["all"] + bands
    fig, ax = plt.subplots(figsize=(10, 0.55 * len(groups) + 2.4))
    for i, g in enumerate(groups):
        rs = rows if g == "all" else [r for r in rows if r["band"] == g]
        left = 0
        for c in CAUSES:
            v = 100 * sum(r["cause"] == c for r in rs) / max(1, len(rs))
            ax.barh(i, v, left=left, color=CAUSE_COL[c], height=0.62, edgecolor=SURF, linewidth=2,
                    label=c if i == 0 else None)
            if v >= 6:
                ax.text(left + v / 2, i, f"{v:.0f}", ha="center", va="center", fontsize=8)
            left += v
    ax.set_yticks(range(len(groups)), [f"{g} ({len(rows) if g == 'all' else nb[g]})" for g in groups])
    ax.invert_yaxis(); ax.set_xlim(0, 100); ax.set_xlabel("% of frames"); ax.grid(axis="y", visible=False)
    ax.set_title("Where frames are lost (one cause per frame, pipeline order), by altitude band", loc="left", fontsize=11)
    ax.legend(ncol=3, fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18))
    save(fig, "diag_causes.png")

    # 2 retrieval recall vs K (log x)
    kk = list(range(1, 201))
    rec = [100 * sum(1 for x in ranks if x is not None and x <= k) / n for k in kk]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.plot(kk, rec, color=C[0], lw=2)
    for k in ks:
        y = rec[k - 1]
        ax.plot(k, y, marker="o", ms=8, color=C[0], mec=SURF, mew=2)
        ax.annotate(f"K={k}: {y:.1f} %", (k, y), textcoords="offset points", xytext=(6, -14), fontsize=9)
    ax.set_xscale("log"); ax.set_xlim(1, 200); ax.set_ylim(0, 100)
    ax.set_xticks([1, 2, 4, 8, 12, 16, 32, 64, 100, 200], ["1", "2", "4", "8", "12", "16", "32", "64", "100", "200"])
    ax.set_xlabel("K (candidates passed to fine matching, log scale)"); ax.set_ylabel("% frames with the right tile")
    ax.set_title("Retrieval recall: right tile among the top K (DINOv3 CLS, all tiles in the disc)", loc="left", fontsize=11)
    save(fig, "diag_retrieval_recall.png")

    # 3 oracle: share within 4 sigma and passing checks per band (grouped bars) + inliers distribution
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8))
    w = 0.38
    for j, (lab, fn, col) in enumerate((("within 4 sigma", lambda r: (num(r["oracle_err_sigma"]) or 99) <= 4, C[0]),
                                        ("passes the checks", lambda r: r["oracle_ok"] == "True", C[1]))):
        xs = [i + (j - 0.5) * w for i in range(len(groups))]
        ys = [100 * sum(fn(r) for r in (rows if g == "all" else [r for r in rows if r["band"] == g]))
              / max(1, len(rows) if g == "all" else nb[g]) for g in groups]
        a1.bar(xs, ys, w * 0.92, color=col, label=lab)
        for x, y in zip(xs, ys):
            a1.text(x, y + 1, f"{y:.0f}", ha="center", fontsize=8)
    a1.set_xticks(range(len(groups)), groups, fontsize=8); a1.set_ylim(0, 100); a1.set_ylabel("% of frames")
    a1.grid(axis="x", visible=False); a1.legend(frameon=False, fontsize=8)
    a1.set_title("Matcher at the true place", loc="left", fontsize=11)
    inl_ok = [min(num(r["oracle_inliers"]) or 0, 400) for r in rows if (num(r["oracle_err_sigma"]) or 99) <= 4]
    inl_bad = [min(num(r["oracle_inliers"]) or 0, 400) for r in rows if (num(r["oracle_err_sigma"]) or 99) > 4]
    bins = list(range(0, 410, 20))
    a2.hist(inl_bad, bins=bins, color=C[7], alpha=0.85, label=f"oracle wrong / no fit ({len(inl_bad)})")
    a2.hist(inl_ok, bins=bins, color=C[2], alpha=0.85, label=f"oracle within 4 sigma ({len(inl_ok)})")
    a2.axvline(40, color=INK2, ls=":", lw=1); a2.text(42, a2.get_ylim()[1] * 0.9, "MIN_INLIERS 40", fontsize=8)
    a2.set_xlabel("oracle inliers (capped at 400)"); a2.set_ylabel("frames"); a2.legend(frameon=False, fontsize=8)
    a2.set_title("Oracle inliers: right vs wrong fits", loc="left", fontsize=11)
    save(fig, "diag_oracle.png")

    # 4 which checks reject correct candidates
    if rej:
        items = sorted(rej.items(), key=lambda kv: -kv[1])
        fig, ax = plt.subplots(figsize=(7, 0.45 * len(items) + 1.4))
        ax.barh(range(len(items)), [v for _, v in items], color=C[1], height=0.6)
        for i, (_, v) in enumerate(items):
            ax.text(v + 0.2, i, str(v), va="center", fontsize=9)
        ax.set_yticks(range(len(items)), [k for k, _ in items]); ax.invert_yaxis(); ax.grid(axis="y", visible=False)
        ax.set_xlabel("frames (correct candidate failing this check)")
        ax.set_title("Checks rejecting a correct (<= 4 sigma) candidate", loc="left", fontsize=11)
        save(fig, "diag_check_rejections.png")

    # 5 coarse rank vs altitude, coloured by cause (3 outcome groups to keep it readable)
    grp = {"answered right": (C[2], "o"), "answered wrong / 0 pts": (C[7], "X"), "not answered": (INK2, ".")}
    fig, ax = plt.subplots(figsize=(8, 4))
    for lab, (col, mk) in grp.items():
        sel = [r for r in rows if (r["cause"] == CAUSES[0]) == (lab == "answered right") and
               ((r["cause"] in (CAUSES[1], CAUSES[2])) == (lab == "answered wrong / 0 pts"))]
        ax.scatter([float(r["alt"]) for r in sel], [num(r["coarse_rank_all"]) or 1 for r in sel], s=26 if mk != "." else 40,
                   color=col, marker=mk, alpha=0.8, label=f"{lab} ({len(sel)})")
    for k in ks:
        ax.axhline(k, color=INK2, ls=":", lw=1); ax.text(ax.get_xlim()[1], k, f" K={k}", fontsize=8, va="center")
    ax.set_yscale("log"); ax.set_xlabel("altitude (m)"); ax.set_ylabel("rank of the right tile (log)")
    ax.set_yticks([1, 3, 10, 30, 100, 300, 1000, 3000], ["1", "3", "10", "30", "100", "300", "1000", "3000"])
    ax.minorticks_off()
    ax.invert_yaxis()
    ax.set_title("Retrieval rank vs altitude (top of the chart = best rank)", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    save(fig, "diag_rank_vs_alt.png")
    # 6 altitude small multiples (one measure per panel, shared x = altitude bin)
    if arows:
        xs = range(len(arows)); labs = [f"{a_['band']}\n(n={a_['frames']})" for a_ in arows]
        panels = [("Retrieval recall@8 (%)", [a_["r8"] for a_ in arows], C[0], "%"),
                  ("Tiles in the search disc (distractors)", [a_["tiles"] for a_ in arows], INK2, ""),
                  ("Matcher at the true place: passes checks (%)", [a_["opass"] for a_ in arows], C[1], "%"),
                  ("Median oracle inliers (threshold 40)", [a_["oinl"] for a_ in arows], C[3], ""),
                  ("Correct match rejected by checks (%)", [a_["rej"] for a_ in arows], C[4], "%"),
                  ("Answered right (%)", [a_["right"] for a_ in arows], C[2], "%")]
        fig, axs = plt.subplots(2, 3, figsize=(13, 6.4))
        for ax, (t, ys, col, unit) in zip(axs.flat, panels):
            ax.bar(xs, ys, 0.62, color=col)
            for x, y in zip(xs, ys):
                ax.text(x, y, f"{y:.0f}{unit}", ha="center", va="bottom", fontsize=8)
            if "inliers" in t:
                ax.axhline(40, color=INK2, ls=":", lw=1)
            ax.set_xticks(list(xs), labs, fontsize=7); ax.grid(axis="x", visible=False)
            ax.set_ylim(0, max(ys) * 1.2 if max(ys) > 0 else 1)
            ax.set_title(t, loc="left", fontsize=10)
        fig.suptitle("Every stage vs altitude (held-out frames)", x=0.01, ha="left", fontsize=12)
        save(fig, "diag_altitude.png")
    print("\n".join(L))
    print("->", out)


if __name__ == "__main__":
    main()
