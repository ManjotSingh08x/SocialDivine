"""Run ir_eo_similarity.py for several encoders and collect one comparison table.

Each model runs in its own subprocess (GPU memory is released between models; one failure does not stop
the rest). A model whose output already has summary.json is skipped unless --overwrite, so an interrupted
sweep can be resumed. Arguments after `--` are passed unchanged to ir_eo_similarity.py, e.g.
    python tools/dinov3/run_ir_eo_models.py --n 400 -- --tif data-reference/PNEO3_acq20260114_dela3b31007.tif

Input sizes keep the 200x160 crop's 5:4 aspect: 224x280 for patch-14 DINOv2, 256x320 otherwise.
The Hugging Face checkpoints are gated: accept each model's licence on its page and `hf auth login` first,
or point --weights-root at a folder holding one local copy per key.
"""

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
import time

MODELS = {  # key: (Hugging Face id, encoder input H W)
    "dinov2_s14_reg": ("facebook/dinov2-with-registers-small", (224, 280)),
    "dinov2_b14_reg": ("facebook/dinov2-with-registers-base", (224, 280)),
    "dinov2_l14_reg": ("facebook/dinov2-with-registers-large", (224, 280)),
    "dinov3_s16": ("facebook/dinov3-vits16-pretrain-lvd1689m", (256, 320)),
    "dinov3_splus16": ("facebook/dinov3-vits16plus-pretrain-lvd1689m", (256, 320)),
    "dinov3_b16": ("facebook/dinov3-vitb16-pretrain-lvd1689m", (256, 320)),
    "dinov3_l16": ("facebook/dinov3-vitl16-pretrain-lvd1689m", (256, 320)),
    "dinov3_l16_sat": ("facebook/dinov3-vitl16-pretrain-sat493m", (256, 320)),
    "convnext_t": ("facebook/dinov3-convnext-tiny-pretrain-lvd1689m", (256, 320)),
    "convnext_s": ("facebook/dinov3-convnext-small-pretrain-lvd1689m", (256, 320)),
    "convnext_b": ("facebook/dinov3-convnext-base-pretrain-lvd1689m", (256, 320)),
    "convnext_l": ("facebook/dinov3-convnext-large-pretrain-lvd1689m", (256, 320)),
}

TOL = 50  # metres, for the success columns of the comparison table


def table_rows(key, summary):
    rows = []
    for kind, variants in summary["embeddings"].items():
        for variant, s in variants.items():
            if s is None:
                continue
            rows.append({
                "model": key, "embedding": kind, "variant": variant, "n_candidates": s["n_candidates"],
                "matched_cos": s["matched_mean"], "unmatched_cos": s["unmatched_mean"],
                "mean_rank": s["mean_rank"], "chance_mean_rank": s["chance_mean_rank"],
                "rank_ratio": s["mean_rank"] / s["chance_mean_rank"],  # 1 = chance, lower is better
                "median_rank": s.get("median_rank"),  # absent in summaries written before it was added
                "median_rank_ratio": (s["median_rank"] / s["chance_median_rank"]
                                      if s.get("median_rank") is not None else None),
                "top1": s["top1"], "top5": s["top5"], "top10pct": s["top10pct"],
                f"success@1_{TOL}m": s.get(f"success@1_within_{TOL}m"),
                f"success@5_{TOL}m": s.get(f"success@5_within_{TOL}m"),
                "max_queries_one_nearest": s["max_queries_sharing_one_nearest_eo"],
            })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="*", default=list(MODELS), choices=list(MODELS),
                        help="Pretrained encoders. Pass --models with no value to run only --finetuned.")
    parser.add_argument("--finetuned", type=Path, nargs="*", default=[],
                        help="Fine-tuned checkpoints (two-tower or shared-LoRA), run through ir_eo_similarity.py "
                             "--finetuned. artifacts/best.pt -> dinov3_l16_ft-best; "
                             "artifacts/<run>/best.pt -> dinov3_l16_ft-<run>-best.")
    parser.add_argument("--ft-size", type=int, nargs=2, default=[256, 320], metavar=("H", "W"),
                        help="Encoder input for --finetuned; default 256 320, the same as dinov3_l16 here.")
    parser.add_argument("--n", type=int, default=400)
    parser.add_argument("--output", type=Path, default=Path("artifacts/dinov3/ir-eo-models"))
    parser.add_argument("--weights-root", type=Path,
                        help="Use <root>/<key> as a local model folder when it exists (offline).")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Print the commands only.")
    args, extra = parser.parse_known_args()
    extra = [a for a in extra if a != "--"]
    if "--tolerances" not in extra:
        extra += ["--tolerances", "25", str(TOL), "100"]

    script = Path(__file__).with_name("ir_eo_similarity.py")
    args.output.mkdir(parents=True, exist_ok=True)
    status = []
    from ft_two_tower import label as ft_key  # same naming as ir_eo_tile_retrieval.py
    ft = {ft_key(p): p for p in args.finetuned}
    if len(ft) != len(args.finetuned):
        raise SystemExit(f"--finetuned checkpoints map to duplicate keys: {[ft_key(p) for p in args.finetuned]}")
    run_keys = list(args.models) + list(ft)
    for key in run_keys:
        if key in ft:  # base model: <weights-root>/dinov3_l16 if present, else the checkpoint's model_id
            out = output / key
            local = args.weights_root / "dinov3_l16" if args.weights_root else None
            cmd = [sys.executable, str(script), "--n", str(args.n), "--output", str(out),
                   "--size", str(args.ft_size[0]), str(args.ft_size[1]), "--finetuned", str(ft[key])]
            if local and local.exists():
                cmd += ["--model", str(local), "--local-files-only"]
        else:
            model_id, size = MODELS[key]
            out = output / key
            local = args.weights_root / key if args.weights_root else None
            cmd = [sys.executable, str(script), "--n", str(args.n), "--output", str(out),
                   "--size", str(size[0]), str(size[1]),
                   "--model", str(local) if local and local.exists() else model_id]
            if local and local.exists():
                cmd.append("--local-files-only")
        cmd += extra
        print(f"\n=== {key} ===\n{' '.join(cmd)}", flush=True)
        if args.dry_run:
            continue
        if (out / "summary.json").exists() and not args.overwrite:
            print("summary.json exists; skipping (use --overwrite to rerun).")
            status.append({"model": key, "status": "skipped (exists)", "seconds": 0})
            continue
        start = time.perf_counter()
        code = subprocess.run(cmd).returncode
        status.append({"model": key, "status": "ok" if code == 0 else f"failed (exit {code})",
                       "seconds": round(time.perf_counter() - start, 1)})

    rows = []
    for key in run_keys:
        path = output / key / "summary.json"
        if path.exists():
            rows += table_rows(key, json.loads(path.read_text(encoding="utf-8")))
    if rows:
        with (args.output / "comparison.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\n== held-out centred, mean of spatial tokens (rank_ratio: 1 = chance, lower is better) ==")
        print(f"{'model':16s} {'rank_ratio':>10s} {'mean_rank':>9s} {'med_rank':>8s} {'top5':>6s} "
              f"{f'succ@1<{TOL}m':>12s} {f'succ@5<{TOL}m':>12s}")
        for r in sorted((r for r in rows if r["embedding"] == "mean" and r["variant"] == "centred_heldout_2fold"),
                        key=lambda r: r["rank_ratio"]):
            med = f"{r['median_rank']:8.1f}" if r["median_rank"] is not None else f"{'-':>8s}"
            print(f"{r['model']:16s} {r['rank_ratio']:10.3f} {r['mean_rank']:9.1f} {med} {r['top5']:6.3f} "
                  f"{r[f'success@1_{TOL}m']:12.3f} {r[f'success@5_{TOL}m']:12.3f}")
        print(f"Wrote {args.output / 'comparison.csv'}")
    for s in status:
        print(f"{s['model']:16s} {s['status']:20s} {s['seconds']:8.1f} s")


if __name__ == "__main__":
    main()
