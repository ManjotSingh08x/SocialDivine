#!/usr/bin/env python
"""Analyze DISK descriptor / LightGlue milestone runs.

Usage: python analyze_milestones.py [--root DIR] [--watch N]

Reads  <root>/runs/<run>/log.jsonl and <root>/results/milestones/*.json
Writes <root>/results/milestones/{REPORT.md, milestones.csv, curves_<run>.png}
"""
import argparse
import csv
import glob
import json
import os
import statistics
import sys
import time
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

GATE_1A_MARGIN = 0.05
REF_MINIMA_TEST = 2.62
REF_DISK_LG_TEST = 5.45


# ----------------------------------------------------------------- helpers
def load_jsonl(path):
    rows, bad = [], 0
    try:
        with open(path, "r", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    o = json.loads(line)
                    if isinstance(o, dict):
                        rows.append(o)
                    else:
                        bad += 1
                except Exception:
                    bad += 1
    except Exception as e:
        print(f"[warn] cannot read {path}: {e}")
    if bad:
        print(f"[warn] {path}: skipped {bad} malformed line(s)")
    return rows


def load_json(path):
    try:
        with open(path) as f:
            o = json.load(f)
        return o if isinstance(o, dict) else None
    except Exception as e:
        print(f"[warn] cannot read {path}: {e}")
        return None


def num(v):
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v) if v == v else None
    return None


def med(v):
    """Scalar from a number, {'median':..}, or list of numbers; else None."""
    x = num(v)
    if x is not None:
        return x
    if isinstance(v, dict):
        for k in ("median", "med", "p50"):
            if k in v:
                return num(v[k])
        return None
    if isinstance(v, (list, tuple)):
        xs = [num(a) for a in v]
        xs = [a for a in xs if a is not None]
        return statistics.median(xs) if xs else None
    return None


def get(d, *keys):
    for k in keys:
        if not isinstance(d, dict):
            return None
        d = d.get(k)
    return d


def fmt(x, nd=3, signed=False):
    if x is None:
        return "-"
    if isinstance(x, float) and abs(x) >= 1000:
        return f"{x:,.0f}"
    s = f"{x:+.{nd}f}" if signed else f"{x:.{nd}f}"
    return s


def fmt_pct(x):
    """fraction in [0,1] -> percentage with 1 decimal"""
    return "-" if x is None else f"{100 * x:.1f}%"


def fmt_int(x):
    return "-" if x is None else f"{int(round(x)):,}"


def delta(a, b):
    return None if a is None or b is None else a - b


def series(rows, event, key):
    xs, ys = [], []
    for r in rows:
        if r.get("event") != event:
            continue
        s, v = num(r.get("seen")), num(r.get(key))
        if s is None or v is None:
            continue
        xs.append(s)
        ys.append(v)
    return xs, ys


# ----------------------------------------------------------------- gates
def gates(m):
    """Return dict with 1a/1b values and verdict."""
    kind = m.get("kind")
    f = m.get("funnel") or {}
    r = m.get("funnel_ref_F_disk") or {}
    nn, nn_ref = med(f.get("nnprec6")), med(r.get("nnprec6"))
    inl, inl_ref = med(f.get("inl_gt12")), med(r.get("inl_gt12"))
    g1a = g1b = None
    if nn is not None and nn_ref is not None:
        g1a = nn >= nn_ref + GATE_1A_MARGIN
    if inl is not None and inl_ref is not None:
        g1b = inl > inl_ref
    if kind == "desc":
        # stage-1 arms are evaluated with the UNRETRAINED official LightGlue: gate 1b does not apply
        needed = [g1a]
        g1b = None
    else:
        needed = [g1b]  # gate 1a is a stage-1 descriptor gate only
    if any(g is False for g in needed):
        verdict = "FAIL"
    elif any(g is None for g in needed):
        verdict = "pending"
    else:
        verdict = "PASS"
    return dict(nn=nn, nn_ref=nn_ref, inl=inl, inl_ref=inl_ref,
                g1a=g1a, g1b=g1b, verdict=verdict)


def proto_info(m):
    p = m.get("protocol") or {}
    pr = m.get("protocol_ref_F_disk") or {}
    bt = p.get("best_thr")
    t30 = p.get("t30") or {}
    key_best = f"t{int(bt)}" if num(bt) is not None else None
    tb = p.get(key_best) if key_best else None
    tb = tb if isinstance(tb, dict) else {}
    return dict(
        frames=p.get("frames"),
        pts30=num(p.get("points_thr30")),
        pts30_ref=num(pr.get("points_thr30")),
        best_thr=bt,
        ptsb=num(p.get("points_best_thr")),
        ptsb_ref=num(pr.get("points_best_thr")),
        ans30=num(t30.get("answered")), wrong30=num(t30.get("wrong")),
        ansb=num(tb.get("answered")), wrongb=num(tb.get("wrong")),
    )


def pct_key(m):
    return num(m.get("pct")) or 0


def tick(g):
    return "-" if g is None else ("PASS" if g else "FAIL")


# ----------------------------------------------------------------- csv
def flat_row(m):
    g = gates(m)
    p = proto_info(m)
    f = m.get("funnel") or {}
    r = m.get("funnel_ref_F_disk") or {}
    row = {"arm": m.get("arm"), "run": m.get("run"), "kind": m.get("kind"),
           "pct": m.get("pct")}
    for k in ("rep6", "rep6_chance", "nnprec6", "n_match", "match_gt12",
              "n_inl", "inl_gt12", "accept_like"):
        row[k] = med(f.get(k))
        row[k + "_ref"] = med(r.get(k))
    row["delta_nnprec6"] = delta(g["nn"], g["nn_ref"])
    row["delta_inl_gt12"] = delta(g["inl"], g["inl_ref"])
    row["gate_1a"] = tick(g["g1a"]) if m.get("kind") == "desc" else "n/a"
    row["gate_1b"] = "n/a" if m.get("kind") == "desc" else tick(g["g1b"])
    row["verdict"] = g["verdict"]
    if m.get("kind") == "lg":
        row.update({"frames": p["frames"], "points_thr30": p["pts30"],
                    "points_thr30_ref": p["pts30_ref"],
                    "best_thr": p["best_thr"], "points_best_thr": p["ptsb"],
                    "points_best_thr_ref": p["ptsb_ref"],
                    "answered_t30": p["ans30"], "wrong_t30": p["wrong30"],
                    "answered_best": p["ansb"], "wrong_best": p["wrongb"]})
    return row


def write_csv(path, ms):
    rows = [flat_row(m) for m in ms]
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow(r)


# ----------------------------------------------------------------- plots
def plot_run(run, rows, milestones, out_png):
    stage = None
    for r in rows:
        if r.get("event") == "start":
            stage = r.get("stage")
            break
    if stage is None:
        stage = "lg" if any("nll" in r for r in rows) else "desc"

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
    # panel 1: training loss
    ax = axes[0]
    keys = [("desc", "descriptor loss")] if stage == "desc" else [("nll", "nll")]
    n = 0
    for k, lab in keys:
        xs, ys = series(rows, "train", k)
        if xs:
            ax.plot(xs, ys, label=lab, lw=1.4)
            n += 1
    if stage == "lg":
        xs, ys = series(rows, "train", "nll_last")
        if xs:
            ax.plot(xs, ys, label="nll (last layer)", lw=1.2)
            n += 1
    ax.set_title(f"{run}: training loss")
    ax.set_xlabel("pairs seen")
    ax.set_ylabel("loss")
    if n > 1:
        ax.legend()
    if n == 0:
        ax.text(0.5, 0.5, "no data", ha="center", transform=ax.transAxes)

    # panel 2: validation
    ax = axes[1]
    vkeys = ["val_top1"] if stage == "desc" else ["val_answer_ok", "val_prec"]
    n = 0
    for k in vkeys:
        xs, ys = series(rows, "val", k)
        if xs:
            ax.plot(xs, ys, marker="o", ms=3, lw=1.3, label=k)
            n += 1
        mx, my = series(rows, "milestone", k)
        if mx:
            ax.scatter(mx, my, marker="*", s=140, zorder=5, edgecolor="k",
                       linewidth=0.6, label=f"{k} @ milestone")
            n += 1
    ax.set_title("validation metric (milestones starred)")
    ax.set_xlabel("pairs seen")
    ax.set_ylabel("fraction")
    if n > 1:
        ax.legend()
    if n == 0:
        ax.text(0.5, 0.5, "no data", ha="center", transform=ax.transAxes)

    # panel 3: throughput
    ax = axes[2]
    xs, ys = [], []
    gx, gy = [], []
    for r in rows:
        if r.get("event") not in ("train", "probe"):
            continue
        s = num(r.get("seen"))
        if s is None:
            continue
        v = num(r.get("samples_per_s"))
        if v is not None:
            xs.append(s); ys.append(v)
        u = num(r.get("gpu_util"))
        if u is not None:
            gx.append(s); gy.append(u)
    if xs:
        ax.plot(xs, ys, color="tab:blue", label="samples/s")
    ax.set_xlabel("pairs seen")
    ax.set_ylabel("samples per second")
    ax.set_title("throughput and GPU utilisation")
    if gx:
        ax2 = ax.twinx()
        ax2.plot(gx, gy, color="tab:orange", lw=1.0, label="gpu util")
        ax2.set_ylabel("GPU utilisation (%)")
        if xs:
            h1, l1 = ax.get_legend_handles_labels()
            h2, l2 = ax2.get_legend_handles_labels()
            ax.legend(h1 + h2, l1 + l2, loc="lower right")
    if not xs and not gx:
        ax.text(0.5, 0.5, "no data", ha="center", transform=ax.transAxes)

    for a in axes:
        a.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_png, dpi=110)
    plt.close(fig)


# ----------------------------------------------------------------- report
def run_section(run, rows, ms):
    L = []
    start = next((r for r in rows if r.get("event") == "start"), {})
    stage = start.get("stage") or ("lg" if run.startswith("lg") else "desc")
    sch = start.get("schedule") or {}
    hw = start.get("hw") or {}
    L.append(f"## {run}  (stage: {stage})\n")
    if not rows:
        L.append("_No log.jsonl data found._\n")
    else:
        L.append("**Hardware:** " + (", ".join(f"{k}={v}" for k, v in hw.items()) or "-"))
        L.append("")
        L.append("**Schedule:** " + (", ".join(f"{k}={v}" for k, v in sch.items()) or "-"))
        L.append("")
        prog = [r for r in rows if r.get("event") in ("probe", "train", "val", "milestone")
                and num(r.get("seen")) is not None]
        seen = max((num(r["seen"]) for r in prog), default=None)
        total = num(sch.get("samples"))
        pct = 100 * seen / total if seen is not None and total else None
        last_t = next((r for r in reversed(rows) if r.get("event") in ("train", "probe")), {})
        done = any(r.get("event") == "done" for r in rows)
        L.append(f"**Progress:** seen {fmt_int(seen)} / {fmt_int(total)} "
                 f"({fmt(pct, 1)}%), latest eta_h {fmt(num(last_t.get('eta_h')), 2)}, "
                 f"latest samples/s {fmt(num(last_t.get('samples_per_s')), 1)}"
                 f"{', **done**' if done else ''}")
        L.append("")

    # milestone rows: logged milestones merged with evaluator jsons
    logged = {}
    for r in rows:
        if r.get("event") == "milestone":
            f = num(r.get("fraction"))
            if f is not None:
                logged[int(round(f * 100))] = r
    evals = {int(pct_key(m)): m for m in ms}
    pcts = sorted(set(logged) | set(evals))
    if not pcts:
        L.append("_No milestones yet._\n")
    elif stage == "desc":
        L.append("| pct | seen | val_top1 | val_loss | nnprec6 | F_disk | delta | inl_gt12 | F_disk | delta | 1a | 1b | verdict |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for p in pcts:
            lg_, m = logged.get(p, {}), evals.get(p, {})
            g = gates(m) if m else gates({"kind": "desc"})
            L.append(f"| {p} | {fmt_int(num(lg_.get('seen')))} | {fmt(num(lg_.get('val_top1')))} "
                     f"| {fmt(num(lg_.get('val_loss')))} | {fmt(g['nn'])} | {fmt(g['nn_ref'])} "
                     f"| {fmt(delta(g['nn'], g['nn_ref']), 3, True)} | {fmt(g['inl'], 1)} "
                     f"| {fmt(g['inl_ref'], 1)} | {fmt(delta(g['inl'], g['inl_ref']), 1, True)} "
                     f"| {tick(g['g1a'])} | n/a | **{g['verdict']}** |")
        L.append("")
    else:
        L.append("| pct | seen | val_answer_ok | val_prec | val_recall | val_nll | inl_gt12 | F_disk | delta | 1b "
                 "| pts thr30 | F_disk | delta | best thr | pts best | F_disk | delta | answered/wrong (thr30) | verdict |")
        L.append("|" + "---|" * 19)
        for p in pcts:
            lg_, m = logged.get(p, {}), evals.get(p, {})
            g = gates(m) if m else gates({"kind": "lg"})
            q = proto_info(m) if m else proto_info({})
            aw = "-" if q["ans30"] is None else f"{fmt_pct(q['ans30'])}/{fmt_pct(q['wrong30'])}"
            L.append(f"| {p} | {fmt_int(num(lg_.get('seen')))} | {fmt(num(lg_.get('val_answer_ok')))} "
                     f"| {fmt(num(lg_.get('val_prec')))} | {fmt(num(lg_.get('val_recall')))} "
                     f"| {fmt(num(lg_.get('val_nll')))} | {fmt(g['inl'], 1)} | {fmt(g['inl_ref'], 1)} "
                     f"| {fmt(delta(g['inl'], g['inl_ref']), 1, True)} | {tick(g['g1b'])} "
                     f"| {fmt(q['pts30'], 2)} | {fmt(q['pts30_ref'], 2)} | {fmt(delta(q['pts30'], q['pts30_ref']), 2, True)} "
                     f"| {q['best_thr'] if q['best_thr'] is not None else '-'} "
                     f"| {fmt(q['ptsb'], 2)} | {fmt(q['ptsb_ref'], 2)} | {fmt(delta(q['ptsb'], q['ptsb_ref']), 2, True)} "
                     f"| {aw} | **{g['verdict']}** |")
        L.append("")
    L.append(f"![curves {run}](curves_{run}.png)  \n[curves_{run}.png](curves_{run}.png)\n")
    return "\n".join(L)


def build_report(root, runs, run_ms, orphan_ms):
    L = ["# Milestone report\n",
         f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  ",
         f"Root: `{root}`\n",
         "## Pre-declared gates\n",
         f"- **Gate 1a** (stage-1 descriptor): median `nnprec6` >= F_disk `nnprec6` + {GATE_1A_MARGIN:.2f}.",
         "- **Gate 1b** (trained arm): median `inl_gt12` > F_disk `inl_gt12`.",
         "- Verdict: desc arms (evaluated with the unretrained official LightGlue) are judged on 1a only; "
         "lg arms are judged on 1b only. FAIL if any applicable gate fails, "
         "pending if data is missing, else PASS.\n",
         "Points scale: +10/+6/+3/0/-20 for error <= 1/2/4/8 sigma and > 8 sigma, mean over 180 tune frames, max 10.  ",
         f"Earlier reference values (TEST split): production MINIMA-LG {REF_MINIMA_TEST} points, "
         f"official DISK-LG x1.5 {REF_DISK_LG_TEST} points. The numbers here are on the TUNE split, "
         "so they are **not directly comparable** to those test numbers; compare only against the F_disk "
         "reference columns, which are measured on the same tune frames.\n"]
    if not runs and not orphan_ms:
        L.append("_No runs or milestone results found yet._\n")
    for run in runs:
        L.append(run_section(run, run_ms.get(run, ([], []))[0], run_ms.get(run, ([], []))[1]))
    if orphan_ms:
        L.append("## Milestones without a run directory\n")
        L.append("| arm | kind | pct | verdict |")
        L.append("|---|---|---|---|")
        for m in orphan_ms:
            L.append(f"| {m.get('arm')} | {m.get('kind')} | {m.get('pct')} | {gates(m)['verdict']} |")
        L.append("")
    L += ["## How to read\n",
          "- **Curves**: left = training loss vs pairs seen; middle = validation metric (stars mark milestone "
          "checkpoints at 33/67/100% of the schedule); right = throughput (samples/s) and GPU utilisation.",
          "- **nnprec6**: nearest-neighbour precision at 6 px; **inl_gt12**: matches with more than 12 inliers "
          "(median over pairs). F_disk = untrained official DISK (+ LightGlue) baseline; delta = arm minus baseline.",
          "- **pts thr30 / best thr**: mean tune points at the fixed confidence threshold 30 and at the best "
          "threshold found; `answered`/`wrong` are the fractions of frames answered and answered incorrectly.",
          "- `-` means the value is not available yet (evaluation still running); verdict `pending` follows.",
          ""]
    return "\n".join(L)


# ----------------------------------------------------------------- main
def run_once(root):
    runs_dir = os.path.join(root, "runs")
    out_dir = os.path.join(root, "results", "milestones")
    if not os.path.isdir(runs_dir):
        print(f"[missing] {runs_dir}")
    if not os.path.isdir(os.path.join(root, "results", "milestones")):
        print(f"[missing] {out_dir}")
    try:
        os.makedirs(out_dir, exist_ok=True)
    except Exception as e:
        print(f"[error] cannot create {out_dir}: {e}")
        return

    ms = []
    for p in sorted(glob.glob(os.path.join(out_dir, "MS_*.json"))):
        m = load_json(p)
        if m is None:
            continue
        m.setdefault("arm", os.path.splitext(os.path.basename(p))[0])
        ms.append(m)
    ms.sort(key=lambda m: (str(m.get("run")), pct_key(m)))

    run_names = []
    if os.path.isdir(runs_dir):
        for d in sorted(os.listdir(runs_dir)):
            if (d.startswith(("desc_", "lg_"))
                    and os.path.isfile(os.path.join(runs_dir, d, "log.jsonl"))):
                run_names.append(d)
    for m in ms:
        r = m.get("run")
        if r and r not in run_names:
            run_names.append(r)
    run_names.sort()

    run_ms, orphans = {}, []
    for r in run_names:
        lp = os.path.join(runs_dir, r, "log.jsonl")
        if os.path.isfile(lp):
            rows = load_jsonl(lp)
        else:
            rows = []
            print(f"[missing] {lp}")
        run_ms[r] = (rows, [m for m in ms if m.get("run") == r])
    orphans = [m for m in ms if not m.get("run")]

    for r, (rows, rms) in run_ms.items():
        if not rows:
            continue
        try:
            plot_run(r, rows, rms, os.path.join(out_dir, f"curves_{r}.png"))
        except Exception as e:
            print(f"[warn] plot failed for {r}: {e}")

    try:
        write_csv(os.path.join(out_dir, "milestones.csv"), ms)
    except Exception as e:
        print(f"[warn] csv failed: {e}")
    try:
        with open(os.path.join(out_dir, "REPORT.md"), "w") as f:
            f.write(build_report(root, run_names, run_ms, orphans))
    except Exception as e:
        print(f"[error] report failed: {e}")
    print(f"[ok] wrote report for {len(run_names)} run(s), {len(ms)} milestone json(s) -> {out_dir}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument("--watch", type=float, default=0, help="regenerate every N seconds")
    a = ap.parse_args()
    root = os.path.abspath(a.root)
    while True:
        try:
            run_once(root)
        except Exception as e:  # never die in watch mode
            print(f"[error] {type(e).__name__}: {e}")
        if a.watch <= 0:
            break
        try:
            time.sleep(a.watch)
        except KeyboardInterrupt:
            break


if __name__ == "__main__":
    sys.exit(main())
