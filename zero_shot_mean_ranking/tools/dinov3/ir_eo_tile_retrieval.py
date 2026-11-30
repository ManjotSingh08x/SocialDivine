"""IR-to-EO retrieval set up the way pipeline/ runs it: real grid tiles at several GSD levels, real query previews.

Unlike ir_eo_similarity.py (one EO patch per frame, cut centred on the truth and rotated to the frame heading),
this script reuses the pipeline's own stages:
  tiles    pipeline/offline_grid_setup/prepare_reference.py   north-up 256 px tiles at each --gsd, optional overlap
  queries  pipeline/preprocessor/query_image_preprocessor.py   whole frame warped north-up, squashed to 256 x 256
For each frame, the candidates are the tiles within --radius-km of (lat_sc, lon_sc), as in
pipeline/coarse_retrievel/benchmark_retrieval.py. The target is the first tile, in rank order, whose bounds
contain the ground-truth UAV position.

Every frame is ranked at every level ("gsd_<g>"). A level whose tile footprint (256 * g m) differs a lot from
the query's footprint is a scale mismatch, so the row "auto" (the pipeline's rule: the level nearest the
preview's m/px in log ratio) is the pipeline as deployed; "auto_cover" uses the sqrt(2) ladder's rule (finest
level with GSD >= the preview's m/px; pipeline/offline_grid_setup/gsd_ladder.py). Levels come from --gsd (fixed
list), --levels levels.json, or --ladder [STEP]: the sqrt(2) ladder spanning this run's query previews, written to
<output>/levels.json. Use a fresh --output (or --tiles-dir) when the levels change. Embeddings: CLS (what the pipeline uses) and mean
of spatial tokens; variants: raw cosine (the pipeline) and centred. For the centred variant, each level's mean
comes from all its tiles (unlabelled reference data, available offline). The query mean is fitted two-fold:
even-indexed frames centre odd ones and vice versa.

Metrics per (model, level, embedding, variant), over frames whose truth lies inside some candidate tile:
  hit@K           true tile in the top K
  mean_rank       mean rank of the true tile (not comparable across levels: candidate counts differ; use rank_ratio)
  rank_ratio      rank / chance rank, chance = (C + 1) / (m + 1) for C candidates of which m contain the truth
  median_error_m  benchmark_retrieval's prediction: top-1 tile centre shifted by the nadir offset
  score           competition points / 10 (same rule as benchmark_retrieval.py), averaged over all frames

  python tools/dinov3/ir_eo_tile_retrieval.py --n 400 --gsd 0.3 0.6 1.2 1.5 --models dinov3_l16
  python tools/dinov3/ir_eo_tile_retrieval.py --n 400 --ladder --models dinov3_l16 --output artifacts/ir-eo-tile-retrieval-sqrt2
"""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
from PIL import Image
from pyproj import Transformer
import torch

ROOT = Path(__file__).resolve().parents[2]
TILER = ROOT / "pipeline/offline_grid_setup/prepare_reference.py"
for _need in (TILER, ROOT / "pipeline/preprocessor/query_image_preprocessor.py"):
    if not _need.exists():
        sys.exit(f"Missing {_need}. This script runs the pipeline's own tiler and preprocessor, so it needs the "
                 f"pipeline/ folder (branch pipe) next to tools/.")
sys.path.insert(0, str(ROOT / "pipeline/preprocessor"))
import query_image_preprocessor as qip  # noqa: E402
# gsd_ladder is loaded by path: putting pipeline/offline_grid_setup on sys.path would shadow
# tools/dinov3/prepare_reference.py (imported by ir_eo_similarity) with the pipeline's tiler of the same name.
import importlib.util  # noqa: E402
_spec = importlib.util.spec_from_file_location("gsd_ladder", ROOT / "pipeline/offline_grid_setup/gsd_ladder.py")
_gl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_gl)
SQRT2, choose_level, level_ladder, read_levels = _gl.SQRT2, _gl.choose_level, _gl.level_ladder, _gl.read_levels

MODELS = {  # key: (Hugging Face id, square encoder input; the pipeline feeds DINOv3 256 x 256)
    "dinov2_s14_reg": ("facebook/dinov2-with-registers-small", 224),
    "dinov2_b14_reg": ("facebook/dinov2-with-registers-base", 224),
    "dinov2_l14_reg": ("facebook/dinov2-with-registers-large", 224),
    "dinov3_s16": ("facebook/dinov3-vits16-pretrain-lvd1689m", 256),
    "dinov3_splus16": ("facebook/dinov3-vits16plus-pretrain-lvd1689m", 256),
    "dinov3_b16": ("facebook/dinov3-vitb16-pretrain-lvd1689m", 256),
    "dinov3_l16": ("facebook/dinov3-vitl16-pretrain-lvd1689m", 256),  # the pipeline's model
    "dinov3_l16_sat": ("facebook/dinov3-vitl16-pretrain-sat493m", 256),
    "convnext_t": ("facebook/dinov3-convnext-tiny-pretrain-lvd1689m", 256),
    "convnext_s": ("facebook/dinov3-convnext-small-pretrain-lvd1689m", 256),
    "convnext_b": ("facebook/dinov3-convnext-base-pretrain-lvd1689m", 256),
    "convnext_l": ("facebook/dinov3-convnext-large-pretrain-lvd1689m", 256),
}
M_PER_DEG_LAT = 111320.0  # same constant as the preprocessor and benchmark_retrieval.py


def haversine_m(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6371008.8 * np.arcsin(np.sqrt(a))


def points(err, sigma):
    for k, p in ((1, 10), (2, 6), (4, 3), (8, 0)):
        if err <= k * sigma:
            return p
    return -20


def build_tiles(args):
    """Run the pipeline tiler once into <tiles_dir> (skipped if tiles.csv exists) and return tiles.csv."""
    csv_path = args.tiles_dir / "tiles.csv"
    if csv_path.exists():
        info_path = args.tiles_dir / "run_info.json"
        if not info_path.exists():
            sys.exit(f"Cannot verify tile overlap: {info_path} is missing; use a fresh --tiles-dir.")
        info = json.loads(info_path.read_text(encoding="utf-8"))
        if info.get("tile_px") != 256 or info.get("overlap_px") != args.overlap:
            sys.exit(f"{args.tiles_dir} has tile/overlap {info.get('tile_px')}/{info.get('overlap_px')} px, "
                     f"requested 256/{args.overlap}; use a fresh --output or --tiles-dir.")
    if not csv_path.exists():
        cmd = [sys.executable, str(TILER), str(args.tif), str(args.tiles_dir), "--gsd", *map(str, args.gsd),
               "--min-valid", str(args.min_valid), "--tile", "256", "--overlap", str(args.overlap)]
        print(" ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
    tiles = pd.read_csv(csv_path)
    tiles["gsd"] = tiles["gsd"].astype(float)
    missing = sorted(set(args.gsd) - set(tiles.gsd.round(6)))
    if missing:
        sys.exit(f"{csv_path} has no tiles for GSD {missing}; delete {args.tiles_dir} or pass another --tiles-dir.")
    return tiles


def build_queries(rows, args):
    """Run the pipeline preprocessor per frame; keep north_up_preview.png and metadata.json in a cache."""
    metas = []
    for i, row in enumerate(rows.itertuples(index=False), 1):
        out = args.queries_dir / Path(row.filename).stem
        if not (out / "metadata.json").exists():
            res = qip.preprocess(row, args.images / row.filename, args.dem, None, tuple(args.percentiles))
            with tempfile.TemporaryDirectory() as tmp:  # save() also writes large arrays we do not need
                qip.save(res, tmp)
                out.mkdir(parents=True, exist_ok=True)
                for name in ("north_up_preview.png", "metadata.json"):
                    shutil.copy(Path(tmp) / name, out / name)
            if i % 50 == 0:
                print(f"  preprocessed {i}/{len(rows)} queries", flush=True)
        metas.append(json.loads((out / "metadata.json").read_text(encoding="utf-8")))
    return metas


def encoder_image(path, grayscale=False):
    """Convert RGB to luminance and repeat it across three channels before normalisation."""
    with Image.open(path) as im:
        return np.asarray(im.convert("L").convert("RGB") if grayscale else im.convert("RGB"))


def embedding_signature(paths, args, model):
    """Invalidate embeddings when inputs, preprocessing or fine-tuned weights change."""
    def identity(path):
        p = Path(path)
        st = p.stat()
        return [str(p.resolve()), st.st_size, st.st_mtime_ns]

    settings = {"grayscale": args.grayscale, "overlap": args.overlap,
                "ft_base": str(args.ft_base), "ft_act": args.ft_act, "ft_size": args.ft_size,
                "weights_root": str(args.weights_root), "model": model,
                "inputs": [identity(p) for p in paths]}
    return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()


def cached_embeddings(cache, signature):
    if cache.exists():
        with np.load(cache) as z:
            if "signature" in z and str(z["signature"].item()) == signature:
                return z["cls"], z["mean"]
    return None


def embed(model_key, paths, args, cache):
    """(cls, mean) embeddings of the images at `paths`, cached in `cache` (.npz)."""
    signature = embedding_signature(paths, args, model_key)
    cached = cached_embeddings(cache, signature)
    if cached is not None:
        return cached
    from transformers import AutoImageProcessor, AutoModel  # here so --prepare-only works without them
    from ir_eo_similarity import encode
    model_id, side = MODELS[model_key]
    local = args.weights_root / model_key if args.weights_root else None
    src = str(local) if local and local.exists() else model_id
    device = torch.device(args.device)
    dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if device.type == "cuda" \
        else torch.float32
    processor = AutoImageProcessor.from_pretrained(src, local_files_only=bool(local and local.exists()))
    model = AutoModel.from_pretrained(src, dtype=dtype,
                                      local_files_only=bool(local and local.exists())).to(device).eval()
    n_skip = 1 + (getattr(model.config, "num_register_tokens", 0) or 0)
    cls, mean = [], []
    for s in range(0, len(paths), args.batch_size):
        imgs = [encoder_image(p, args.grayscale) for p in paths[s: s + args.batch_size]]
        c, m = encode(model, processor, imgs, (side, side), device, dtype, n_skip)
        cls.append(c)
        mean.append(m)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    cls, mean = np.concatenate(cls), np.concatenate(mean)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, cls=cls, mean=mean, signature=signature)
    return cls, mean


def embed_ft(ckpt_path, modality, paths, args, cache):
    """Like embed(), for the fine-tuned two-tower checkpoint: tiles -> rgb tower, queries -> thermal tower."""
    st = ckpt_path.stat()
    signature = embedding_signature(paths, args, [str(ckpt_path.resolve()), st.st_size, st.st_mtime_ns, modality])
    cached = cached_embeddings(cache, signature)
    if cached is not None:
        return cached
    from ft_two_tower import FinetunedTower, load_checkpoint, load_image_for
    device = torch.device(args.device)
    dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if device.type == "cuda" \
        else torch.float32
    base = args.ft_base or (args.weights_root / "dinov3_l16" if args.weights_root else None)
    base_local = bool(base and Path(base).exists())
    tower = FinetunedTower(load_checkpoint(ckpt_path), modality, device, dtype,
                           base_src=str(base) if base_local else None, local_files_only=base_local, act=args.ft_act)
    side = args.ft_size or tower.default_size
    cls, mean = [], []
    for s in range(0, len(paths), args.batch_size):
        imgs = [encoder_image(p, True) if modality == "rgb" and args.grayscale else load_image_for(modality, p)
                for p in paths[s: s + args.batch_size]]
        c, m = tower.encode(imgs, (side, side))
        cls.append(c)
        mean.append(m)
    tower.close()
    cls, mean = np.concatenate(cls), np.concatenate(mean)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, cls=cls, mean=mean, signature=signature)
    return cls, mean


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def evaluate(q, t, tiles_g, frames, centre):
    """Per-frame results for query embeddings q (F, D) against tile embeddings t (T, D) of one level."""
    if centre:
        t = t - t.mean(0)
        fold = np.arange(len(q)) % 2
        q = q - np.stack([q[fold != f].mean(0) for f in (0, 1)])[fold]
    S = unit(q) @ unit(t).T  # (F, T)
    out = []
    for i, fr in enumerate(frames):
        cand = fr["cand"][tiles_g.index]
        cont = fr["contains"][tiles_g.index] & cand
        rec = {"filename": fr["filename"], "n_candidates": int(cand.sum()), "n_true_tiles": int(cont.sum())}
        if not cand.any():
            out.append({**rec, "rank": np.nan, "chance_rank": np.nan, "error_m": np.nan, "points": 0})
            continue
        s = np.where(cand, S[i], -np.inf)
        order = np.argsort(-s)
        top = tiles_g.iloc[int(order[0])]
        lat_p = top.center_lat + fr["north_off_m"] / M_PER_DEG_LAT
        lon_p = top.center_lon + fr["east_off_m"] / (M_PER_DEG_LAT * math.cos(math.radians(top.center_lat)))
        err = float(haversine_m(lat_p, lon_p, fr["gt_lat"], fr["gt_lon"]))
        rank = np.nan
        if cont.any():
            pos = np.empty(len(order), int)
            pos[order] = np.arange(1, len(order) + 1)
            rank = int(pos[cont].min())
        out.append({**rec, "rank": rank, "chance_rank": (cand.sum() + 1) / (cont.sum() + 1) if cont.any() else np.nan,
                    "error_m": err, "points": points(err, fr["sigma_m"])})
    return out


def summarise(per_frame):
    d = pd.DataFrame(per_frame)
    r = d.dropna(subset=["rank"])
    return {"n_frames": len(d), "n_truth_in_grid": len(r),
            "mean_candidates": float(d.n_candidates.mean()),
            "hit@1": float((r["rank"] <= 1).mean()), "hit@5": float((r["rank"] <= 5).mean()),
            "hit@10": float((r["rank"] <= 10).mean()), "mean_rank": float(r["rank"].mean()),
            "median_rank": float(r["rank"].median()),
            "rank_ratio": float((r["rank"] / r.chance_rank).mean()),
            "median_error_m": float(d.error_m.median()), "score": float(d.points.sum() / (10 * len(d)))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="*", default=list(MODELS), choices=list(MODELS),
                    help="Pretrained encoders. Pass --models with no value to run only --finetuned.")
    ap.add_argument("--finetuned", type=Path, nargs="*", default=[],
                    help="Fine-tuned checkpoints, two-tower or shared-LoRA (e.g. artifacts/best.pt). Tiles go "
                         "through the rgb tower, queries through the thermal tower. Named by ft_two_tower.label: artifacts/best.pt -> dinov3_l16_ft-best, "
                         "artifacts/<run>/best.pt -> dinov3_l16_ft-<run>-best.")
    ap.add_argument("--ft-base", type=Path, default=None,
                    help="Local folder of the base model the checkpoint was trained from (config model_id). "
                         "Default: <weights-root>/dinov3_l16 if it exists, else the HF id in the checkpoint config.")
    ap.add_argument("--ft-act", default="gelu", choices=["gelu", "relu", "silu"],
                    help="Activation between the two head layers (not stored in the checkpoint).")
    ap.add_argument("--ft-size", type=int, default=None,
                    help="Square encoder input for fine-tuned models. Default: data.image_size from the checkpoint (224).")
    ap.add_argument("--gsd", type=float, nargs="+", default=[0.3, 0.6, 1.2, 1.5])
    lv = ap.add_mutually_exclusive_group()
    lv.add_argument("--levels", type=Path, default=None, help="levels.json (gsd_m list) instead of --gsd")
    lv.add_argument("--ladder", type=float, nargs="?", const=SQRT2, default=None, metavar="STEP",
                    help="Ladder spanning the query previews' m/px, ratio STEP (default sqrt 2), instead of --gsd")
    ap.add_argument("--anchor", default="native",
                    help="--ladder anchor: 'native' (the --tif pixel size: 0.3, 0.3*STEP, ...), a GSD in m/px, or "
                         "'need' (Option B: from the coarsest query need downwards)")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--images", type=Path, default=Path("data-reference/d1/images"))
    ap.add_argument("--metadata", type=Path, default=None, help="Default: <images>/metadata.csv")
    ap.add_argument("--tif", type=Path,
                    default=Path("data-reference/small_sat_area/PNEO3_acq20260114_dela3b31007.tif"))
    ap.add_argument("--dem", type=Path, default=None,
                    help="DEM for the preprocessor's AGL estimate. Default none, as benchmark_retrieval.py runs it.")
    ap.add_argument("--percentiles", type=float, nargs=2, default=[2, 98])
    ap.add_argument("--min-valid", type=float, default=0.0, help="Passed to the tiler (its default is 0).")
    ap.add_argument("--grayscale", action="store_true",
                    help="Convert encoder RGB inputs to luminance repeated over 3 channels before normalisation. "
                         "Fine-tuned thermal preprocessing stays as configured in the checkpoint.")
    ap.add_argument("--overlap", type=int, default=0,
                    help="Tile overlap in output pixels: 128 = 50%% overlap, 128 px stride for 256 px tiles.")
    ap.add_argument("--radius-km", type=float, default=5.0, help="0 = all tiles are candidates")
    ap.add_argument("--output", type=Path, default=Path("artifacts/ir-eo-tile-retrieval"))
    ap.add_argument("--tiles-dir", type=Path, default=None, help="Default: <output>/tiles")
    ap.add_argument("--weights-root", type=Path, help="Use <root>/<key> as a local model folder when it exists.")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--prepare-only", action="store_true", help="Build tiles and query previews, then stop.")
    args = ap.parse_args()
    if not 0 <= args.overlap < 256:
        ap.error("--overlap must be between 0 and 255 pixels")
    args.tiles_dir = args.tiles_dir or args.output / "tiles"
    args.queries_dir = args.output / "queries"
    args.output.mkdir(parents=True, exist_ok=True)

    meta_csv = args.metadata or args.images / "metadata.csv"
    rows = pd.read_csv(meta_csv).iloc[args.start: args.start + args.n]
    metas = build_queries(rows, args)  # before the tiles: the ladder is built from the query previews
    if args.levels:
        args.gsd = read_levels(args.levels)
    elif args.ladder:
        need = np.array([m["north_up_preview"]["gsd_m_per_px"] for m in metas])
        anchor = (_gl.native_gsd(args.tif) if args.anchor == "native" else
                  None if args.anchor == "need" else float(args.anchor))
        args.gsd = level_ladder(need, args.ladder, anchor).tolist()
        (args.output / "levels.json").write_text(json.dumps(
            {"gsd_m": args.gsd, "step": args.ladder, "anchor_m_per_px": anchor, "tile_px": 256, "n_frames": len(need),
             "need_range_m_per_px": [float(need.min()), float(need.max())],
             "need": "north_up_preview.gsd_m_per_px"}, indent=2), encoding="utf-8")
        print(f"Ladder (step {args.ladder:.4f}) over preview m/px {need.min():.3f}-{need.max():.3f}: "
              + ", ".join(f"{g:g}" for g in args.gsd), flush=True)
    args.gsd = sorted(round(g, 6) for g in args.gsd)
    tiles = build_tiles(args)
    tiles = tiles[tiles.gsd.round(6).isin(args.gsd)].reset_index(drop=True)

    # per-frame geometry, all tiles at once
    crs = tiles.crs.iloc[0]
    to_crs = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    frames = []
    for row, meta in zip(rows.itertuples(index=False), metas):
        gx, gy = to_crs.transform(row.lon_gtruth, row.lat_gtruth)
        nu = meta["north_up"]
        (ho, wo), g = nu["shape"], nu["gsd_m_per_px"]
        ux, uy = nu["uav_pixel_xy"]
        alt = max(float(row.alt), 100.0)
        pm = meta["north_up_preview"]["gsd_m_per_px"]
        frames.append({
            "filename": row.filename, "gt_lat": row.lat_gtruth, "gt_lon": row.lon_gtruth,
            "sigma_m": math.sqrt(8 ** 2 + (3 * alt / float(row.cam_fx)) ** 2),
            "east_off_m": (ux - (wo - 1) / 2) * g, "north_off_m": ((ho - 1) / 2 - uy) * g,
            "preview_m_per_px": pm, "auto_gsd": min(args.gsd, key=lambda k: abs(math.log(pm / k))),
            "cover_gsd": args.gsd[int(choose_level(args.gsd, pm, "cover"))],
            "cand": (haversine_m(row.lat_sc, row.lon_sc, tiles.center_lat.to_numpy(), tiles.center_lon.to_numpy())
                     <= args.radius_km * 1000) if args.radius_km > 0 else np.ones(len(tiles), bool),
            "contains": ((tiles.left <= gx) & (gx <= tiles.right) & (tiles.bottom <= gy) & (gy <= tiles.top)).to_numpy(),
        })
    pm = np.array([f["preview_m_per_px"] for f in frames])
    print(f"Query preview m/px: median {np.median(pm):.3f} (range {pm.min():.3f}-{pm.max():.3f}); auto level counts: "
          + ", ".join(f"{g:g}: {sum(f['auto_gsd'] == g for f in frames)}" for g in args.gsd)
          + "; cover: " + ", ".join(f"{g:g}: {sum(f['cover_gsd'] == g for f in frames)}" for g in args.gsd),
          flush=True)
    for g in args.gsd:
        n = int((tiles.gsd.round(6) == g).sum())
        print(f"  level {g:g} m/px: {n} tiles of {256 * g:.0f} m", flush=True)
    if args.prepare_only:
        return

    tile_paths = [args.tiles_dir / f for f in tiles.file]
    query_paths = [args.queries_dir / Path(f["filename"]).stem / "north_up_preview.png" for f in frames]
    summary_rows = []
    from ft_two_tower import label as ft_label
    ft = {ft_label(p): p for p in args.finetuned}
    if len(ft) != len(args.finetuned):
        sys.exit(f"--finetuned checkpoints map to duplicate names: {[ft_label(p) for p in args.finetuned]}")
    for p in args.finetuned:
        if not p.exists():
            sys.exit(f"--finetuned {p} not found")
    run_keys = list(args.models) + list(ft)
    for key in run_keys:
        print(f"\n=== {key} ===", flush=True)
        t_cache = args.output / "embeddings" / key / "tiles.npz"
        q_cache = args.output / "embeddings" / key / f"queries_{args.start}_{args.n}.npz"
        if key in ft:
            t_emb = embed_ft(ft[key], "rgb", tile_paths, args, t_cache)
            q_emb = embed_ft(ft[key], "thermal", query_paths, args, q_cache)
        else:
            t_emb = embed(key, tile_paths, args, t_cache)
            q_emb = embed(key, query_paths, args, q_cache)
        per_frame_rows = []
        for e, kind in enumerate(("cls", "mean")):
            for variant, centre in (("raw", False), ("centred", True)):
                level_results = {}
                for g in args.gsd:
                    sel = tiles.gsd.round(6) == g
                    level_results[g] = evaluate(q_emb[e], t_emb[e][sel.to_numpy()], tiles[sel], frames, centre)
                auto = [level_results[f["auto_gsd"]][i] for i, f in enumerate(frames)]
                cover = [level_results[f["cover_gsd"]][i] for i, f in enumerate(frames)]
                for level, res in [*((f"gsd_{g:g}", level_results[g]) for g in args.gsd), ("auto", auto),
                                   ("auto_cover", cover)]:
                    summary_rows.append({"model": key, "level": level, "embedding": kind, "variant": variant,
                                         **summarise(res)})
                    per_frame_rows += [{"level": level, "embedding": kind, "variant": variant, **r} for r in res]
        pd.DataFrame(per_frame_rows).to_csv(args.output / f"per_frame_{key}.csv", index=False)
        pd.DataFrame(summary_rows).to_csv(args.output / "summary.csv", index=False)

    s = pd.DataFrame(summary_rows)
    levels = [f"gsd_{g:g}" for g in args.gsd] + ["auto", "auto_cover"]
    for kind, variant, note in (("cls", "raw", "as the pipeline runs it"), ("mean", "centred", "best in the patch test")):
        sub = s[(s.embedding == kind) & (s.variant == variant)]
        print(f"\n== hit@5 / rank_ratio / mean_rank, {kind} {variant} ({note}) ==")
        print(f"{'model':22s}" + "".join(f"{lv:>24s}" for lv in levels))
        for key in run_keys:
            cells = {r.level: f"{r['hit@5']:.3f} / {r.rank_ratio:.3f} / {r.mean_rank:.0f}"
                     for _, r in sub[sub.model == key].iterrows()}
            print(f"{key:22s}" + "".join(f"{cells.get(lv, '-'):>24s}" for lv in levels))
    print(f"\nWrote {args.output / 'summary.csv'} and per_frame_<model>.csv")


if __name__ == "__main__":
    main()
