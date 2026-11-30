"""Render the analysis figures of a split headless, to PNG files.

    python scripts/render_report.py --split tune [--pipelines p0_cls,p1_cls_chamfer] [--baseline p0_cls]

Writes into results/figures/<split>/ (or --out). The table of hit@K is printed to stdout.
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import matplotlib

matplotlib.use("Agg")

CRE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if CRE_ROOT not in sys.path:
    sys.path.insert(0, CRE_ROOT)

from cre import config, viz  # noqa: E402


def _store_sizes(processed_dir: str) -> dict:
    sizes = {}
    for d in glob.glob(os.path.join(processed_dir, config.STORES_SUBDIR, "*")):
        data = os.path.join(d, "data.npy")
        if os.path.isfile(data):
            sizes[os.path.basename(d)] = os.path.getsize(data)
    return sizes


def _save(fig, out_dir: str, name: str, written: list) -> None:
    path = os.path.join(out_dir, name)
    fig.savefig(path, dpi=viz.DPI)
    written.append(path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="tune", help="tune or test")
    ap.add_argument("--pipelines", default=None, help="comma-separated pipeline ids (default: all found)")
    ap.add_argument("--baseline", default="p0_cls", help="baseline pipeline for table_hit and gain/loss")
    ap.add_argument("--reports-dir", default=config.REPORTS_DIR)
    ap.add_argument("--processed-dir", default=config.PROCESSED_DIR)
    ap.add_argument("--out", default=None, help="output folder (default: <reports-dir>/figures/<split>)")
    ap.add_argument("--kmax", type=int, default=config.EVAL_MAX_K)
    ap.add_argument("--n-gallery", type=int, default=6, help="rows in each failure gallery")
    ap.add_argument("--n-examples", type=int, default=2, help="example frames per pipeline")
    ap.add_argument("--sweep", nargs=2, metavar=("PARAM_X", "PARAM_Y"), default=None,
                    help="also render a sweep of --sweep-metric against two summary['pipeline'] parameters")
    ap.add_argument("--sweep-metric", default="hit_at_16")
    args = ap.parse_args(argv)

    pipelines = [p.strip() for p in args.pipelines.split(",") if p.strip()] if args.pipelines else None
    reports = viz.load_reports(args.reports_dir, args.split, pipelines)
    out_dir = args.out or os.path.join(args.reports_dir, "figures", args.split)
    os.makedirs(out_dir, exist_ok=True)
    split_dir = os.path.join(args.reports_dir, args.split)
    written: list = []

    if not reports:
        print(f"no pipelines found under {split_dir}", file=sys.stderr)
    else:
        _save(viz.fig_hit_at_k(reports, kmax=args.kmax), out_dir, "hit_at_k.png", written)
        _save(viz.fig_hit_at_k(reports, by_band=True, kmax=args.kmax), out_dir, "hit_at_k_by_band.png", written)
        _save(viz.fig_shortlist_recall(reports), out_dir, "shortlist_recall.png", written)
        _save(viz.fig_loss_causes(reports, by_band=True), out_dir, "loss_causes.png", written)
        _save(viz.fig_loss_vs_disc(reports), out_dir, "loss_vs_disc.png", written)
        _save(viz.fig_score_margins(reports), out_dir, "score_margins.png", written)
        if args.baseline in reports:
            for pid in sorted(reports):
                if pid != args.baseline:
                    _save(viz.fig_gain_loss(reports, args.baseline, pid), out_dir,
                          f"gain_loss_{pid}_vs_{args.baseline}.png", written)
        if args.sweep:
            px, py = args.sweep
            _save(viz.fig_sweep(reports, px, py, args.sweep_metric), out_dir,
                  f"sweep_{args.sweep_metric}_{px}_{py}.png", written)

        ref = args.baseline if args.baseline in reports else sorted(reports)[0]
        ref_dbg = sorted(glob.glob(os.path.join(split_dir, ref, "debug", "*.npz")))
        for path in ref_dbg[:args.n_examples]:
            fid = os.path.splitext(os.path.basename(path))[0]
            for pid in sorted(reports):
                ex = os.path.join(split_dir, pid, "debug", f"{fid}.npz")
                if os.path.exists(ex):
                    _save(viz.fig_example(ex), out_dir, f"example_{pid}_{fid}.png", written)
        for pid in sorted(reports):
            _save(viz.fig_failure_gallery(reports, pid, split_dir, n=args.n_gallery), out_dir,
                  f"failure_gallery_{pid}.png", written)

        _save(viz.fig_cost(reports, _store_sizes(args.processed_dir)), out_dir, "cost.png", written)
        print(viz.table_hit(reports, baseline=args.baseline if args.baseline in reports else None)
              .to_string(index=False))

    _save(viz.fig_data_overview(args.processed_dir), out_dir, "data_overview.png", written)
    for path in written:
        print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
