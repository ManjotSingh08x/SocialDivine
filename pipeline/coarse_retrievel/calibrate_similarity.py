"""Reproduce the notebook's drone/satellite similarity study with fine-tuned CAEVL MixVPR."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from zipfile import BadZipFile

import cv2
import numpy as np
import pandas as pd
from pyproj import CRS, Transformer

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from pipeline.coarse_retrievel.inference import EXPERIMENT, MixVprExtractor, read_mixvpr_preview
from pipeline.preprocessor.query_image_preprocessor import model_preview, preprocess

sys.path.insert(0, str(EXPERIMENT))
from cre.index import FeatureStore
from cre.qcache import save_npz_atomic

K = (1, 5, 10, 50, 100)
DIM = 1024
BOUNDS = ["left", "bottom", "right", "top", "center_x", "center_y"]
TILE_FIELDS = ["file", "gsd", "crs", *BOUNDS]


def file_stamp(path):
    stat = path.stat()
    return (str(path.resolve()), stat.st_size, stat.st_mtime_ns)


def read_tiles(root, table_path=None):
    """Read flat, per-scene, or notebook-style GSD tile tables."""
    if table_path:
        tables = [(table_path, root)]
    elif (root / "tiles.csv").is_file():
        tables = [(root / "tiles.csv", root)]
    else:
        tables = []
        for folder in sorted(p for p in root.glob("gsd_*") if p.is_dir()):
            paths = [p for p in folder.iterdir()
                     if p.suffix.lower() in (".csv", ".xlsx", ".xls") and not p.name.startswith("~$")]
            if len(paths) != 1:
                raise ValueError(f"{folder}: expected one tile table, found {len(paths)}")
            tables.append((paths[0], folder))
        if not tables:
            tables = [(path, path.parent) for path in sorted(root.glob("*/tiles.csv"))]
    if not tables:
        raise FileNotFoundError(f"{root}: no flat, per-scene, or gsd_* tile tables")

    records = []
    for source, folder in tables:
        table = pd.read_csv(source) if source.suffix.lower() == ".csv" else pd.read_excel(source)
        missing = set(TILE_FIELDS).difference(table.columns)
        if missing:
            raise ValueError(f"{source}: missing columns {sorted(missing)}")
        if table.empty:
            raise ValueError(f"{source}: empty tile table")
        table = table.copy()
        if table[["file", "crs"]].isna().any().any():
            raise ValueError(f"{source}: file and crs are required for every tile")
        table[["gsd", *BOUNDS]] = table[["gsd", *BOUNDS]].apply(pd.to_numeric)
        if not np.isfinite(table[["gsd", *BOUNDS]].to_numpy()).all() or (table["gsd"] <= 0).any():
            raise ValueError(f"{source}: GSD and bounds must be finite, with positive GSD")
        if ((table.right <= table.left) | (table.top <= table.bottom)).any():
            raise ValueError(f"{source}: tile bounds must have positive area")
        table["image_path"] = [folder / str(name).strip() for name in table.file]
        masks = table["mask_file"] if "mask_file" in table else [""] * len(table)
        table["mask_path"] = [folder / str(name).strip() if pd.notna(name) and str(name).strip() else None
                              for name in masks]
        records.append(table)
    tiles = pd.concat(records, ignore_index=True)
    for gsd, level in tiles.groupby("gsd"):
        crs_list = [CRS.from_user_input(c) for c in level.crs.unique()]
        if (any(c != crs_list[0] for c in crs_list) or not crs_list[0].is_projected
                or any(axis.unit_conversion_factor != 1 for axis in crs_list[0].axis_info[:2])):
            raise ValueError(f"GSD {gsd:g}: expected one projected CRS with metre units")
    return tiles


def frame_signature(row, path, settings):
    key = (row._asdict(), file_stamp(path), settings)
    return hashlib.sha256(json.dumps(key, sort_keys=True, default=str).encode()).hexdigest()


def drone_descriptors(args, model, frames):
    cache = args.out / "drone" / "encoded"
    settings = (1, model.weights_sha256, args.percentiles, args.agl_m, args.gsd,
                file_stamp(args.dem) if args.dem else None)
    pending, records = [], {}

    def flush():
        batch = model.encoder.encode_u8(np.stack([p[3] for p in pending]), np.stack([p[4] for p in pending]))
        for (name, path, signature, preview, valid, meta), vector in zip(pending, batch):
            record = dict(filename=name, path=str(path), gsd=meta["gsd_m_per_px"],
                          gsd_x=meta["gsd_m_per_px_x"], gsd_y=meta["gsd_m_per_px_y"])
            if args.write_previews:
                preview_dir = args.out / "drone" / "preprocessed" / path.stem
                preview_dir.mkdir(parents=True, exist_ok=True)
                if not (cv2.imwrite(str(preview_dir / meta["file"]), preview)
                        and cv2.imwrite(str(preview_dir / meta["mask_file"]), valid.astype(np.uint8) * 255)):
                    raise OSError(f"Could not save previews under {preview_dir}")
                (preview_dir / "metadata.json").write_text(json.dumps({"north_up_preview": meta}, indent=2))
            save_npz_atomic(path, signature=signature, embedding=vector,
                            gsd=record["gsd"], gsd_x=record["gsd_x"], gsd_y=record["gsd_y"])
            records[name] = record
        pending.clear()

    for row in frames.itertuples(index=False):
        image = args.images / row.filename
        path = cache / (Path(row.filename).stem + ".npz")
        signature = frame_signature(row, image, settings)
        preview_dir = args.out / "drone" / "preprocessed" / path.stem
        if not args.write_previews or all((preview_dir / name).is_file() for name in
                                          ("metadata.json", "north_up_preview.png", "north_up_preview_valid.png")):
            try:
                with np.load(path) as cached:
                    vector = cached["embedding"]
                    if str(cached["signature"]) == signature and vector.shape == (DIM,) and np.isfinite(vector).all():
                        records[row.filename] = dict(filename=row.filename, path=str(path),
                                                     **{key: float(cached[key]) for key in ("gsd", "gsd_x", "gsd_y")})
                        continue
            except (FileNotFoundError, EOFError, BadZipFile, ValueError, KeyError):
                pass
        processed = preprocess(row, image, args.dem, args.agl_m, args.percentiles, args.gsd)
        preview, valid, meta = model_preview(processed)
        pending.append((row.filename, path, signature, preview, valid, meta))
        if len(pending) == args.batch:
            flush()
    if pending:
        flush()
    index = pd.DataFrame([records[name] for name in frames.filename])
    index.to_csv(args.out / "drone" / "index.csv", index=False)
    print(f"Drone previews encoded or reused: {len(index)}", flush=True)
    return index


def satellite_store(out, gsd, table, model, batch_size):
    signature = hashlib.sha1()
    signature.update(b"mixvpr-tile-preview-v2")
    signature.update(table[TILE_FIELDS].to_csv(index=False).encode())
    for tile in table.itertuples(index=False):
        stamps = (file_stamp(tile.image_path), file_stamp(tile.mask_path) if tile.mask_path else None,
                  getattr(tile, "valid_fraction", None))
        signature.update(repr(stamps).encode())
    identity = signature.hexdigest()
    name = f"gsd_{gsd:g}_{model.weights_sha256[:12]}_{identity[:12]}"
    manifest = out / "stores" / name / "manifest.json"
    if manifest.is_file() and json.loads(manifest.read_text())["complete"]:
        store = FeatureStore(str(out), name)
        store.check(identity, None)
        return store
    writer = FeatureStore.create(str(out), name, (len(table), DIM),
                                 {"tiles_sha1": identity, "weights_sha256": model.weights_sha256})
    print(f"Satellite GSD {gsd:g}: starting at tile {writer.rows_done}/{len(table)}", flush=True)
    for start in range(writer.rows_done, len(table), batch_size):
        tiles = table.iloc[start:start + batch_size]
        previews = [read_mixvpr_preview(tile.image_path, tile.mask_path,
                                        fully_valid=getattr(tile, "valid_fraction", None) == 1)
                    for tile in tiles.itertuples(index=False)]
        images, masks = zip(*previews)
        writer.write(start, model.encoder.encode_u8(np.stack(images), np.stack(masks)))
    writer.close()
    return FeatureStore(str(out), name)


def score_frame(emb, table, x, y, query, exclude_overlap=True, margin=0.0):
    left, bottom, right, top, cx, cy = (table[key].to_numpy() for key in BOUNDS)
    inside = (left <= x) & (x < right) & (bottom <= y) & (y < top)
    candidates = np.flatnonzero(inside)
    if not len(candidates):
        return {"status": "no_tile_contains_point"}, np.empty(0)
    distance = np.hypot(cx[candidates] - x, cy[candidates] - y)
    best = candidates[np.argmin(distance)]
    sims = emb @ (query / max(np.linalg.norm(query), 1e-12))
    excluded = inside
    if exclude_overlap:
        excluded |= ((left < right[best] + margin) & (right > left[best] - margin)
                     & (bottom < top[best] + margin) & (top > bottom[best] - margin))
    pos, neg = float(sims[best]), sims[~excluded]
    tile = table.iloc[best]
    return dict(status="ok", tile_file=tile.file, tile_path=str(tile.get("image_path", tile.file)),
                n_tiles_containing=len(candidates),
                n_excluded=int(excluded.sum()), centre_offset_m=float(distance.min()), cos_sim=pos,
                rank=int(1 + (neg > pos).sum()), n_negatives=len(neg),
                neg_mean=float(neg.mean()) if len(neg) else np.nan,
                neg_max=float(neg.max()) if len(neg) else np.nan,
                margin_vs_best_neg=pos - float(neg.max()) if len(neg) else np.nan), neg


def write_reports(out, rows, samples, plots, settings):
    out.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(rows)
    results.to_csv(out / "per_drone_results.csv", index=False)
    negatives = pd.DataFrame(samples, columns=["sat_gsd", "cos_sim"])
    negatives.to_csv(out / "negative_samples.csv", index=False)
    usable = results[results.status == "ok"]
    summary = {"settings": settings, "n_frames": len(results), "n_usable": len(usable),
               "status_counts": results.status.value_counts().to_dict(), "per_gsd": {}}
    if len(usable):
        def stats(group):
            return {"n": len(group), "cos_mean": float(group.cos_sim.mean()),
                    "cos_std": float(group.cos_sim.std(ddof=0)),
                    "median_rank": float(group["rank"].median()),
                    "cos_quantiles": {str(q): float(group.cos_sim.quantile(q)) for q in (.05, .25, .5, .75, .95)},
                    "recall_at": {str(k): float((group["rank"] <= k).mean()) for k in K}}
        summary.update(stats(usable))
        summary["per_gsd"] = {str(g): stats(group) for g, group in usable.groupby("sat_gsd")}
        if len(negatives):
            summary["negative_cos_mean"] = float(negatives.cos_sim.mean())
            summary["negative_cos_std"] = float(negatives.cos_sim.std(ddof=0))
        margins = usable.margin_vs_best_neg.dropna()
        if len(margins):
            summary["fraction_positive_beats_all_negatives"] = float((margins > 0).mean())
        summary["n_stretched_previews"] = int((usable.drone_aniso_ratio > 1.05).sum())
        summary["n_coarser_than_all_satellite_levels"] = int(usable.drone_coarser_than_all_sat.sum())
        if plots:
            import matplotlib
            matplotlib.use("Agg")
            from matplotlib import pyplot as plt

            groups = [("All frames", usable.cos_sim, negatives.cos_sim)]
            groups += [(f"GSD {g:g} m/px", q.cos_sim, negatives.loc[negatives.sat_gsd == g, "cos_sim"])
                       for g, q in usable.groupby("sat_gsd")]
            fig, axes = plt.subplots(len(groups), figsize=(8, 3 * len(groups)), squeeze=False)
            for ax, (title, pos, neg) in zip(axes[:, 0], groups):
                bins = np.histogram_bin_edges(np.concatenate((pos, neg)), bins=40)
                ax.hist(pos, bins=bins, density=True, alpha=.6, label="Ground-truth tile")
                if len(neg):
                    ax.hist(neg, bins=bins, density=True, alpha=.5, label="Sampled negatives")
                ax.set(title=title, xlabel="Cosine similarity", ylabel="Density")
                ax.legend()
            fig.tight_layout()
            fig.savefig(out / "similarity_distribution.png", dpi=150)
            plt.close(fig)
    text = json.dumps(summary, indent=2)
    (out / "summary.json").write_text(text + "\n", encoding="utf-8")
    print(text, flush=True)
    return len(usable)


def run(args):
    frames = pd.read_csv(args.metadata or args.images / "metadata.csv", dtype={"filename": str})
    gt = pd.read_csv(args.gt_metadata or args.metadata or args.images / "metadata.csv", dtype={"filename": str})
    if frames.empty or frames.filename.isna().any() or frames.filename.map(lambda p: Path(p).stem).duplicated().any():
        raise ValueError("Drone metadata requires rows with unique filename stems")
    if gt.filename.duplicated().any():
        raise ValueError("Ground-truth metadata has duplicate filenames")
    if args.limit:
        frames = frames.iloc[:args.limit]
    tiles = read_tiles(args.tiles, args.tiles_csv)
    args.out.mkdir(parents=True, exist_ok=True)
    model = MixVprExtractor(args.weights, args.device, args.out)
    queries = drone_descriptors(args, model, frames).merge(
        gt[["filename", args.lat_col, args.lon_col]], on="filename", how="left", validate="one_to_one")
    levels = np.sort(tiles.gsd.unique())
    desired = np.searchsorted(levels, queries.gsd, side="left")
    queries["sat_gsd"] = levels[np.minimum(desired, len(levels) - 1)]
    queries["drone_coarser_than_all_sat"] = desired >= len(levels)
    rng = np.random.default_rng(args.seed)
    rows, samples = [], []
    for gsd, table in tiles.groupby("gsd", sort=True):
        table = table.reset_index(drop=True)
        store = satellite_store(args.out / "satellite", gsd, table, model, args.batch)
        emb = np.array(store.data, dtype=np.float32)
        emb /= np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12)
        transform = Transformer.from_crs("EPSG:4326", table.crs.iloc[0], always_xy=True)
        for _, row in queries[queries.sat_gsd == gsd].iterrows():
            base = dict(filename=row.filename, sat_gsd=float(gsd), drone_gsd=row.gsd,
                        drone_gsd_x=row.gsd_x, drone_gsd_y=row.gsd_y,
                        drone_aniso_ratio=max(row.gsd_x, row.gsd_y) / min(row.gsd_x, row.gsd_y),
                        drone_coarser_than_all_sat=bool(row.drone_coarser_than_all_sat))
            lat, lon = row[args.lat_col], row[args.lon_col]
            if pd.isna(lat) or pd.isna(lon):
                rows.append({**base, "status": "no_metadata"})
                continue
            x, y = transform.transform(lon, lat)
            with np.load(row.path) as z:
                scored, negatives = score_frame(emb, table, x, y, z["embedding"],
                                                not args.keep_overlaps, args.negative_margin_m)
            rows.append({**base, "lat": lat, "lon": lon, **scored})
            if len(negatives):
                draw = rng.choice(negatives, size=min(args.neg_samples, len(negatives)), replace=False)
                samples.extend((float(gsd), float(score)) for score in draw)
        del emb, store
    order = {name: i for i, name in enumerate(frames.filename)}
    rows.sort(key=lambda row: order[row["filename"]])
    settings = {"weights": str(model.weights_path), "weights_sha256": model.weights_sha256,
                "percentiles": list(args.percentiles), "exclude_overlaps": not args.keep_overlaps,
                "negative_margin_m": args.negative_margin_m, "neg_samples_per_frame": args.neg_samples,
                "seed": args.seed}
    if not write_reports(args.out / "similarity_results", rows, samples, not args.no_plots, settings):
        raise SystemExit("No usable ground-truth matches. Check the per-frame coverage report and tile geometry.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, default=REPO / "data" / "d1" / "images")
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--gt-metadata", type=Path)
    parser.add_argument("--lat-col", default="lat_gtruth")
    parser.add_argument("--lon-col", default="lon_gtruth")
    parser.add_argument("--tiles", type=Path, required=True)
    parser.add_argument("--tiles-csv", type=Path, help="Tile table when it is outside --tiles")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--out", type=Path, default=REPO / "artifacts" / "mixvpr_calibration")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--limit", type=int, help="Use the first N drone frames for a smoke test")
    parser.add_argument("--agl-m", type=float)
    parser.add_argument("--gsd", type=float, help="Force the drone north-up warp GSD")
    parser.add_argument("--dem", type=Path)
    parser.add_argument("--percentiles", type=float, nargs=2, default=(2.0, 98.0))
    parser.add_argument("--neg-samples", type=int, default=200)
    parser.add_argument("--negative-margin-m", type=float, default=0.0)
    parser.add_argument("--keep-overlaps", action="store_true", help="Keep negatives that overlap the positive tile")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--write-previews", action="store_true")
    parser.add_argument("--no-plots", action="store_true")
    args = parser.parse_args(argv)
    if (args.batch < 1 or (args.limit is not None and args.limit < 1) or args.neg_samples < 0
            or not np.isfinite(args.negative_margin_m) or args.negative_margin_m < 0
            or not 0 <= args.percentiles[0] < args.percentiles[1] <= 100
            or any(x is not None and (not np.isfinite(x) or x <= 0) for x in (args.agl_m, args.gsd))):
        parser.error("invalid batch size, limit, negative sampling parameters, percentiles, altitude or GSD")
    run(args)


if __name__ == "__main__":
    main()
