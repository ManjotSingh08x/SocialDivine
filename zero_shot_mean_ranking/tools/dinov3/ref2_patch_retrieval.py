"""DINOv3-L/16 patch-concat or CLS retrieval on the highest 450 data-ref2 frames.

Reuses the previous experiment's north-up preprocessing, tiler, GSD ladder and
metrics. By default, concatenate all final-layer patch tokens, excluding
CLS/registers. --embedding cls uses only the final-layer CLS token instead.
Both descriptors receive one global L2 normalization for cosine similarity.
Each query searches only its covering GSD level, across all four PAN maps.
Run from the repository root; see zero_shot_mean_ranking/README.md.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import time
from types import SimpleNamespace
import zipfile

import numpy as np
import pandas as pd


MODEL_KEY = "dinov3_l16"
MODEL_ID = "facebook/dinov3-vitl16-pretrain-lvd1689m"
PRODUCTS = ("2684532111", "2684532121", "2684532171", "268453231")
SIDE, DIM = 256, 256 * 1024


def identity(path):
    p = Path(path).resolve()
    s = p.stat()
    return [str(p), s.st_size, s.st_mtime_ns]


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def select_frames(metadata, images, n=450):
    """Stable descending altitude order; ties retain original metadata order."""
    if not 1 <= n <= 450:
        raise ValueError("n must be between 1 and 450")
    rows = pd.read_csv(metadata)
    rows["alt"] = pd.to_numeric(rows.alt, errors="raise")
    if not np.isfinite(rows.alt).all() or rows.filename.duplicated().any():
        raise ValueError("Metadata must have finite altitudes and unique filenames")
    if len(rows) < n:
        raise ValueError(f"Requested {n} frames but metadata has only {len(rows)}")
    rows = rows.sort_values("alt", ascending=False, kind="stable").head(n).reset_index(drop=True)
    missing = [str(images / name) for name in rows.filename if not (images / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Selected images are missing: {missing[:5]}")
    return rows


def discover_maps(data_root):
    """Prefer extracted BAND.tif; otherwise locate the known product in its ZIP."""
    sources = []
    for product in PRODUCTS:
        tif = data_root / product / "BAND.tif"
        if tif.is_file():
            sources.append((product, tif, None))
            continue
        archives = sorted(data_root.glob(f"{product}-*.zip"))
        if len(archives) != 1:
            raise ValueError(f"Expected one ZIP or {tif}; found {archives}")
        with zipfile.ZipFile(archives[0]) as z:
            members = [i.filename for i in z.infolist()
                       if i.filename.lower().endswith("/band.tif")]
        if len(members) != 1:
            raise ValueError(f"Expected exactly one BAND.tif in {archives[0]}")
        sources.append((product, archives[0], members[0]))
    return sources


def materialize_map(product, source, member, root):
    """Sequential ZIP extraction avoids repeated seeking through a deflate stream."""
    if member is None:
        return source
    out = root / product / "BAND.tif"
    stamp = out.with_suffix(".source.json")
    signature = {"source": identity(source), "member": member}
    with zipfile.ZipFile(source) as z:
        size = z.getinfo(member).file_size
        if (out.exists() and out.stat().st_size == size and stamp.exists()
                and json.loads(stamp.read_text()) == signature):
            return out
        out.parent.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(out.parent).free < size:
            raise OSError(f"Need {size / 1e9:.1f} GB free to extract {product}")
        print(f"Extracting {source.name}: {size / 1e9:.1f} GB -> {out}", flush=True)
        part = out.with_suffix(".partial")
        with z.open(member) as src, part.open("wb") as dst:
            shutil.copyfileobj(src, dst, length=8 * 1024 * 1024)
        part.replace(out)
    write_json(stamp, signature)
    return out


def normalized_patch_concat(tokens, n_registers):
    """B x (CLS + registers + 256 patches) x 1024 -> B x 262144."""
    import torch
    patches = tokens[:, 1 + n_registers:]
    if patches.shape[1:] != (256, 1024):
        raise ValueError(f"Expected 256 x 1024 patch tokens; got {tuple(patches.shape)}")
    flat = patches.float().flatten(1)
    if not torch.isfinite(flat).all() or (flat.norm(dim=1) == 0).any():
        raise ValueError("Non-finite or zero patch descriptor")
    return torch.nn.functional.normalize(flat, dim=1)


def normalized_cls(tokens):
    """Use only the final-layer CLS token, with global L2 normalization."""
    import torch
    cls = tokens[:, 0].float()
    if cls.shape[1:] != (1024,) or not torch.isfinite(cls).all() or (cls.norm(dim=1) == 0).any():
        raise ValueError("Expected finite, nonzero 1024-dimensional CLS tokens")
    return torch.nn.functional.normalize(cls, dim=1)


def embedding_dir(args):
    root = args.output / "embeddings" / MODEL_KEY
    return root / "cls" if args.embedding == "cls" else root


def results_dir(args):
    if getattr(args, "embedding", "patch_concat") == "pca_patch_cls":
        return args.output / "pca_patch_cls"
    if getattr(args, "embedding", "patch_concat") == "cls":
        return args.output / ("cls_centred" if getattr(args, "variant", "raw") == "centred" else "cls")
    return args.output


def embed(paths, cache, model, processor, device, dtype, batch_size, model_signature,
          embedding="patch_concat"):
    """Float32, globally normalized descriptors in a disk-backed .npy array."""
    import torch
    from PIL import Image
    dim = 1024 if embedding == "cls" else DIM
    signature = digest({"recipe": f"{embedding}_final_global_l2_fp32_v1", "side": SIDE,
                        "model": model_signature, "inputs": [identity(p) for p in paths]})
    stamp = cache.with_suffix(".json")
    if cache.exists() and stamp.exists() and json.loads(stamp.read_text()).get("signature") == signature:
        arr = np.load(cache, mmap_mode="r")
        if arr.shape == (len(paths), dim) and arr.dtype == np.float32:
            return arr
        del arr
    cache.parent.mkdir(parents=True, exist_ok=True)
    needed = len(paths) * dim * 4
    if shutil.disk_usage(cache.parent).free < needed:
        raise OSError(f"Need {needed / 1e9:.1f} GB free for {cache}")
    # Publish the completion stamp only after every descriptor has been written.
    if stamp.exists():
        stamp.unlink()
    arr = np.lib.format.open_memmap(cache, mode="w+", dtype=np.float32, shape=(len(paths), dim))
    n_registers = getattr(model.config, "num_register_tokens", 0) or 0
    with torch.inference_mode():
        for start in range(0, len(paths), batch_size):
            images = []
            for path in paths[start:start + batch_size]:
                with Image.open(path) as im:
                    images.append(im.convert("RGB"))
            pixels = processor(images=images, size={"height": SIDE, "width": SIDE},
                               do_resize=True, do_center_crop=False,
                               return_tensors="pt")["pixel_values"].to(device, dtype)
            tokens = model(pixel_values=pixels).last_hidden_state
            features = normalized_cls(tokens) if embedding == "cls" else normalized_patch_concat(tokens, n_registers)
            arr[start:start + len(images)] = features.cpu().numpy()
            print(f"  {cache.stem}: {start + len(images)}/{len(paths)}", flush=True)
    arr.flush()
    write_json(stamp, {"signature": signature, "shape": list(arr.shape), "dtype": "float32"})
    return arr


def query_centres(queries):
    """Opposite-fold mean per query, fitted across the full selected query set."""
    if len(queries) < 2:
        raise ValueError("Centred CLS requires at least two queries for opposite-fold means")
    fold = np.arange(len(queries)) % 2
    means = np.stack([np.asarray(queries[fold != f], dtype=np.float64).mean(0)
                      for f in (0, 1)]).astype(np.float32)
    return means[fold]


def reference_centre(tiles, indices, chunk=8192):
    """Mean of ALL reference tiles at this GSD, before radius/candidate filtering."""
    if not len(indices):
        raise ValueError("Cannot centre an empty reference level")
    total = np.zeros(tiles.shape[1], dtype=np.float64)
    for start in range(0, len(indices), chunk):
        total += np.asarray(tiles[indices[start:start + chunk]], dtype=np.float64).sum(0)
    return (total / len(indices)).astype(np.float32)


def cosine_scores(queries, tiles, tile_indices, device, tile_chunk=64, query_chunk=32,
                  query_indices=None, query_offsets=None, tile_offset=None):
    """Keep this level's queries on device; stream each required tile chunk once."""
    import torch
    query_indices = np.arange(len(queries)) if query_indices is None else np.asarray(query_indices)
    scores = np.empty((len(query_indices), len(tile_indices)), dtype=np.float32)
    started = last_print = time.perf_counter()
    with torch.inference_mode():
        q = torch.from_numpy(np.array(queries[query_indices], copy=True)).to(device)
        if query_offsets is not None:
            q = torch.nn.functional.normalize(
                q - torch.from_numpy(query_offsets[query_indices]).to(device), dim=1)
        for ts in range(0, len(tile_indices), tile_chunk):
            indices = tile_indices[ts:ts + tile_chunk]
            t = torch.from_numpy(np.array(tiles[indices], copy=True)).to(device)
            if tile_offset is not None:
                t = torch.nn.functional.normalize(t - torch.from_numpy(tile_offset).to(device), dim=1)
            for qs in range(0, len(q), query_chunk):
                batch = q[qs:qs + query_chunk]
                scores[qs:qs + len(batch), ts:ts + len(t)] = (batch @ t.T).cpu().numpy()
            now = time.perf_counter()
            done = ts + len(indices)
            if now - last_print >= 5 or done == len(tile_indices):
                print(f"  scored {done}/{len(tile_indices)} tiles for {len(q)} queries "
                      f"in {now - started:.1f}s", flush=True)
                last_print = now
    return scores


def geometry(rows, metas, tiles, levels, radius_km, old, search_center="prior"):
    if search_center not in ("prior", "gt"):
        raise ValueError("search_center must be 'prior' or 'gt'")
    from pyproj import Transformer
    # Transform truth separately for each CRS, so multi-scene inputs are safe.
    truth = np.zeros((len(rows), len(tiles)), dtype=bool)
    for crs, group in tiles.groupby("crs"):
        transform = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        x, y = transform.transform(rows.lon_gtruth.to_numpy(), rows.lat_gtruth.to_numpy())
        truth[:, group.index] = ((x[:, None] >= group.left.to_numpy())
                                & (x[:, None] <= group.right.to_numpy())
                                & (y[:, None] >= group.bottom.to_numpy())
                                & (y[:, None] <= group.top.to_numpy()))
    frames = []
    for i, (row, meta) in enumerate(zip(rows.itertuples(index=False), metas)):
        nu = meta["north_up"]
        h, w = nu["shape"]
        ux, uy = nu["uav_pixel_xy"]
        g = nu["gsd_m_per_px"]
        pm = meta["north_up_preview"]["gsd_m_per_px"]
        search_lat, search_lon = ((row.lat_gtruth, row.lon_gtruth) if search_center == "gt"
                                  else (row.lat_sc, row.lon_sc))
        frames.append(dict(filename=row.filename, alt=float(row.alt), gt_lat=row.lat_gtruth,
                           search_center=search_center, search_lat=search_lat, search_lon=search_lon,
                           search_radius_km=radius_km,
                           gt_lon=row.lon_gtruth, sigma_m=math.sqrt(8**2 + (3 * max(row.alt, 100) / row.cam_fx)**2),
                           east_off_m=(ux - (w - 1) / 2) * g, north_off_m=((h - 1) / 2 - uy) * g,
                           auto_gsd=levels[int(old.choose_level(levels, pm, "nearest"))],
                           preview_gsd=pm,
                           cover_gsd=levels[int(old.choose_level(levels, pm, "cover"))],
                           contains=truth[i], cand=(old.haversine_m(search_lat, search_lon,
                               tiles.center_lat.to_numpy(), tiles.center_lon.to_numpy()) <= radius_km * 1000)
                           if radius_km else np.ones(len(tiles), dtype=bool)))
    return frames


def evaluate_scores(scores, tiles, frames, old):
    """Same containment/rank/offset/points rules as the previous experiment."""
    results = []
    for score, frame in zip(scores, frames):
        cand = frame["cand"][tiles.index]
        contains = frame["contains"][tiles.index] & cand
        rec = dict(filename=frame["filename"], alt=frame["alt"], n_candidates=int(cand.sum()),
                   n_true_tiles=int(contains.sum()), rank=np.nan, chance_rank=np.nan,
                   error_m=np.nan, tile_center_distance_m=np.nan,
                   top_tile_center_lat=np.nan, top_tile_center_lon=np.nan,
                   gt_lat=frame["gt_lat"], gt_lon=frame["gt_lon"],
                   points=0, top_tile="", top_product="", top_cosine=np.nan)
        for key in ("search_center", "search_lat", "search_lon", "search_radius_km"):
            if key in frame:
                rec[key] = frame[key]
        if cand.any():
            # Stable tile-order tie break makes identical scores reproducible.
            order = np.flatnonzero(cand)
            order = order[np.argsort(-score[order], kind="stable")]
            top = tiles.iloc[order[0]]
            lat = top.center_lat + frame["north_off_m"] / old.M_PER_DEG_LAT
            lon = top.center_lon + frame["east_off_m"] / (old.M_PER_DEG_LAT * math.cos(math.radians(top.center_lat)))
            err = float(old.haversine_m(lat, lon, frame["gt_lat"], frame["gt_lon"]))
            rec.update(error_m=err, points=old.points(err, frame["sigma_m"]),
                       tile_center_distance_m=float(center_distance_m(top.center_lat, top.center_lon,
                                                                     frame["gt_lat"], frame["gt_lon"])),
                       top_tile_center_lat=float(top.center_lat), top_tile_center_lon=float(top.center_lon),
                       top_tile=top.file, top_product=str(top["product"]), top_cosine=float(score[order[0]]))
            if contains.any():
                rec.update(rank=int(np.flatnonzero(contains[order])[0] + 1),
                           chance_rank=float((cand.sum() + 1) / (contains.sum() + 1)))
        results.append(rec)
    return results


def center_distance_m(lat1, lon1, lat2, lon2):
    """Great-circle distance from the unshifted tile centre to truth, in metres."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2)**2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2)**2
    return 2 * 6371008.8 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def distance_stats(records):
    d = pd.DataFrame(records)["tile_center_distance_m"]
    return {"mean_tile_center_distance_m": float(d.mean()),
            "median_tile_center_distance_m": float(d.median()),
            "n_selected_tiles": int(d.notna().sum())}


def update_saved_distances(output):
    """Enrich all existing variant CSVs without rescoring or loading embeddings."""
    tiles = pd.read_csv(output / "tiles.csv").set_index("file", verify_integrity=True)
    truth = pd.read_csv(output / "selected_frames.csv").set_index("filename", verify_integrity=True)
    updated = 0
    for folder in (output, output / "cls", output / "cls_centred", output / "pca_patch_cls"):
        per_path = folder / f"per_frame_{MODEL_KEY}.csv"
        summary_path = folder / "summary.csv"
        if not per_path.exists():
            continue
        d = pd.read_csv(per_path)
        chosen = d.top_tile.notna() & d.top_tile.ne("")
        missing = set(d.loc[chosen, "top_tile"]) - set(tiles.index)
        if missing:
            raise ValueError(f"Unknown selected tile files in {per_path}: {list(missing)[:3]}")
        for column, values in (("top_tile_center_lat", tiles.center_lat),
                               ("top_tile_center_lon", tiles.center_lon)):
            d[column] = d.top_tile.map(values)
        d["gt_lat"] = d.filename.map(truth.lat_gtruth)
        d["gt_lon"] = d.filename.map(truth.lon_gtruth)
        if d.loc[chosen, ["gt_lat", "gt_lon"]].isna().any().any():
            raise ValueError(f"Ground truth missing for selected frames in {per_path}")
        d["tile_center_distance_m"] = center_distance_m(d.top_tile_center_lat, d.top_tile_center_lon,
                                                       d.gt_lat, d.gt_lon)
        summary = pd.read_csv(summary_path) if summary_path.exists() else None
        if summary is not None:
            for i, row in summary.iterrows():
                subset = d
                for key in ("embedding", "variant"):
                    if key in subset.columns and key in row.index:
                        subset = subset[subset[key] == row[key]]
                if (subset.level == row.level).any():
                    subset = subset[subset.level == row.level]
                elif str(row.level).startswith("gsd_") and "selected_gsd" in subset.columns:
                    subset = subset[np.isclose(subset.selected_gsd, float(row.level[4:]))]
                else:
                    subset = subset.iloc[:0]
                for key, value in distance_stats(subset).items():
                    summary.loc[i, key] = value
        for path, data in ((per_path, d), (summary_path, summary)):
            if data is not None:
                temp = path.with_suffix(".csv.tmp")
                data.to_csv(temp, index=False)
                temp.replace(path)
        updated += 1
        print(f"Updated {per_path.resolve()}; mean tile-centre distance: "
              f"{d.tile_center_distance_m.mean():.2f} m", flush=True)
    if not updated:
        raise FileNotFoundError(f"No per-frame result CSVs found under {output}")


def save_cover_results(output, records, n_expected, old, embedding="patch_concat", variant="raw"):
    """Publish readable CSVs after each level, including an overall median so far."""
    label = dict(model=MODEL_KEY, embedding=embedding, variant=variant)
    per_frame = [{**label, "level": "auto_cover", **r} for r in records]
    summaries = []
    for g in sorted({r["selected_gsd"] for r in records}):
        subset = [r for r in records if r["selected_gsd"] == g]
        summaries.append({**label, "level": f"gsd_{g:g}", **old.summarise(subset), **distance_stats(subset)})
    summaries.append({**label, "level": "auto_cover", **old.summarise(records), **distance_stats(records)})
    for row in summaries:
        row.update(n_completed=len(records), n_expected=n_expected, complete=len(records) == n_expected,
                   selection_rule="cover_only")
    for name, data in ((f"per_frame_{MODEL_KEY}.csv", per_frame), ("summary.csv", summaries)):
        path = output / name
        tmp = path.with_suffix(".csv.tmp")
        pd.DataFrame(data).to_csv(tmp, index=False)
        tmp.replace(path)
    return summaries[-1]


def run_cover_scoring(queries, tile_emb, tiles, frames, levels, args, old):
    """Partition queries by covering level and omit tiles outside their candidate union."""
    output = results_dir(args)
    output.mkdir(parents=True, exist_ok=True)
    embedding = getattr(args, "embedding", "patch_concat")
    variant = getattr(args, "variant", "raw")
    offsets = query_centres(queries) if variant == "centred" else None
    records = []
    write_json(output / "scoring_status.json", {"state": "running", "embedding": embedding, "variant": variant, "selection_rule": "cover_only",
               "n_completed": 0, "n_expected": len(frames)})
    for g in levels:
        ids = [i for i, f in enumerate(frames) if f["cover_gsd"] == g]
        if not ids:
            print(f"Skipping GSD {g:g}: no assigned queries", flush=True)
            continue
        assigned = [frames[i] for i in ids]
        level_tiles = tiles[tiles.gsd.round(6) == g]
        union = np.zeros(len(level_tiles), dtype=bool)
        for f in assigned:
            union |= f["cand"][level_tiles.index]
        subset = level_tiles[union]
        tile_offset = reference_centre(tile_emb, level_tiles.index.to_numpy()) if variant == "centred" else None
        print(f"GSD {g:g}: {len(ids)} assigned queries, {len(subset)}/{len(level_tiles)} candidate tiles", flush=True)
        scores = cosine_scores(queries, tile_emb, subset.index.to_numpy(), args.device,
                               args.tile_chunk, args.query_chunk, query_indices=ids,
                               query_offsets=offsets, tile_offset=tile_offset)
        results = evaluate_scores(scores, subset, assigned, old)
        del scores
        records.extend({**r, "query_index": i, "selected_gsd": g,
                        "thermal_preview_gsd": f["preview_gsd"]}
                       for i, f, r in zip(ids, assigned, results))
        records.sort(key=lambda r: r["query_index"])
        summary = save_cover_results(output, records, len(frames), old, embedding, variant)
        write_json(output / "scoring_status.json", {"state": "complete" if len(records) == len(frames) else "running",
                   "embedding": embedding, "variant": variant, "selection_rule": "cover_only", "n_completed": len(records), "n_expected": len(frames)})
        print(f"Saved {len(records)}/{len(frames)} queries to {output.resolve() / 'summary.csv'}; "
              f"median rank so far: {summary['median_rank']}", flush=True)
    print(f"Finished. Results: {output.resolve() / 'summary.csv'}", flush=True)


def score_cached(args):
    """Run scoring directly from completed caches without map extraction or model loading."""
    import torch
    if torch.device(args.device).type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA unavailable; run in your CUDA environment or pass --device cpu")
        torch.backends.cuda.matmul.allow_tf32 = False
    import ir_eo_tile_retrieval as old
    output = args.output
    rows = pd.read_csv(output / "selected_frames.csv")
    if not 1 <= len(rows) <= 450:
        raise ValueError("Cached selection must contain 1..450 queries")
    tiles = pd.read_csv(output / "tiles.csv")
    levels = sorted(json.loads((output / "levels.json").read_text())["gsd_m"])
    settings = json.loads((output / "experiment.json").read_text())
    metas = [json.loads((output / "queries" / Path(f).stem / "metadata.json").read_text())
             for f in rows.filename]
    arrays = []
    for name, count in (("queries", len(rows)), ("tiles", len(tiles))):
        path = embedding_dir(args) / f"{name}.npy"
        stamp = path.with_suffix(".json")
        if not stamp.exists():
            raise ValueError(f"Completed embedding stamp missing: {stamp}; run without --score-only")
        arr = np.load(path, mmap_mode="r")
        info = json.loads(stamp.read_text())
        dim = 1024 if args.embedding == "cls" else DIM
        if arr.shape != (count, dim) or arr.dtype != np.float32 or info.get("shape") != list(arr.shape):
            raise ValueError(f"Cache shape/dtype mismatch: {path}")
        arrays.append(arr)
    print(f"Scoring completed caches from {output.resolve()} (using saved candidate radius)", flush=True)
    frames = geometry(rows, metas, tiles, levels, settings["radius_km"], old)
    run_cover_scoring(*arrays, tiles, frames, levels, args, old)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, default=Path("data-ref2"))
    ap.add_argument("--output", type=Path, default=Path("artifacts/ref2-dinov3-l16-patch-concat-top450"))
    ap.add_argument("--weights-root", type=Path, help="Local encoders directory containing dinov3_l16/")
    ap.add_argument("--embedding", choices=["patch_concat", "cls"], default="patch_concat",
                    help="Descriptor to encode/score; CLS has separate caches and results under <output>/cls/")
    ap.add_argument("--variant", choices=["raw", "centred"], default="raw",
                    help="Centred CLS reuses CLS embeddings; results go to <output>/cls_centred/")
    ap.add_argument("--n", type=int, default=450, help="Highest-altitude queries, maximum 450")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--tile-chunk", type=int, default=64)
    ap.add_argument("--query-chunk", type=int, default=32)
    ap.add_argument("--overlap", type=int, default=128, help="256 px tiles; default 50%% overlap")
    ap.add_argument("--radius-km", type=float, default=5.0, help="Prior-centred radius; 0 uses all maps' tiles")
    ap.add_argument("--select-only", action="store_true", help="Validate inputs and save selection; no raster/GPU work")
    ap.add_argument("--prepare-only", action="store_true", help="Build previews/tiles without loading the encoder")
    ap.add_argument("--score-only", action="store_true",
                    help="Use completed caches in --output; skip map preparation and encoder loading")
    ap.add_argument("--update-distances-only", action="store_true",
                    help="Add centre-distance metrics to all existing variant CSVs; no encoding/scoring")
    args = ap.parse_args()
    if args.variant == "centred" and args.embedding != "cls":
        ap.error("--variant centred requires --embedding cls")
    if not 1 <= args.n <= 450 or not 0 <= args.overlap < SIDE or args.radius_km < 0:
        ap.error("Require 1 <= n <= 450, 0 <= overlap < 256 and radius-km >= 0")
    if min(args.batch_size, args.tile_chunk, args.query_chunk) < 1:
        ap.error("Batch/chunk sizes must be positive")
    if args.update_distances_only:
        if args.score_only or args.select_only or args.prepare_only:
            ap.error("--update-distances-only cannot be combined with other operation flags")
        update_saved_distances(args.output)
        return
    if args.score_only:
        if args.select_only or args.prepare_only:
            ap.error("--score-only cannot be combined with --select-only or --prepare-only")
        score_cached(args)
        return
    images = args.data_root / "images"
    if not (images / "metadata.csv").exists():
        images = args.data_root / "d1/images"
    rows = select_frames(images / "metadata.csv", images, args.n)
    sources = discover_maps(args.data_root)
    args.output.mkdir(parents=True, exist_ok=True)
    # Refuse stale previews/tiles when source data or preparation settings change.
    settings = {"version": 1, "model": MODEL_ID, "descriptor": args.embedding, "side": SIDE,
                "images": [identity(images / f) for f in rows.filename],
                "metadata_rows": json.loads(rows.to_json(orient="records")),
                "maps": [[p, identity(s), m] for p, s, m in sources],
                "overlap": args.overlap, "percentiles": [2, 98], "ladder_step": 2**0.5,
                "radius_km": args.radius_km}
    manifest = args.output / "experiment.json"
    if manifest.exists():
        previous = json.loads(manifest.read_text())
        # Image/tile preparation is shared across descriptors; keep the initial manifest.
        if {k: v for k, v in previous.items() if k != "descriptor"} != {k: v for k, v in settings.items() if k != "descriptor"}:
            ap.error("Output contains different input/preparation settings; use a fresh --output directory")
    else:
        write_json(manifest, settings)
    rows.to_csv(args.output / "selected_frames.csv", index=False)
    print(f"Selected {len(rows)} frames, alt {rows.alt.min():.3f}..{rows.alt.max():.3f} m; maps: {PRODUCTS}", flush=True)
    if args.select_only:
        return
    if not args.prepare_only:
        import torch
        if torch.device(args.device).type == "cuda" and not torch.cuda.is_available():
            ap.error("CUDA unavailable; run in your CUDA environment or explicitly pass --device cpu")
    import ir_eo_tile_retrieval as old
    prep = SimpleNamespace(images=images, queries_dir=args.output / "queries", dem=None, percentiles=[2, 98])
    metas = old.build_queries(rows, prep)
    maps = [(p, materialize_map(p, s, m, args.output / "maps")) for p, s, m in sources]
    native = [old._gl.native_gsd(path) for _, path in maps]
    if not np.allclose(native, native[0]):
        ap.error(f"Maps must share a native GSD for a common ladder: {native}")
    needs = [m["north_up_preview"]["gsd_m_per_px"] for m in metas]
    levels = old.level_ladder(needs, anchor=native[0]).tolist()
    write_json(args.output / "levels.json", {"gsd_m": levels, "anchor_m_per_px": native[0],
               "step": old.SQRT2, "tile_px": SIDE, "n_frames": len(rows)})
    groups = []
    for product, path in maps:
        tile_args = SimpleNamespace(tiles_dir=args.output / "tiles" / product, tif=path,
                                    gsd=levels, overlap=args.overlap, min_valid=0.0)
        tiles = old.build_tiles(tile_args)
        tiles = tiles[tiles.gsd.round(6).isin(levels)].copy()
        tiles["product"] = product
        tiles["file"] = [f"{product}/{f}" for f in tiles.file]
        groups.append(tiles)
    tiles = pd.concat(groups, ignore_index=True)
    tiles.to_csv(args.output / "tiles.csv", index=False)
    frames = geometry(rows, metas, tiles, levels, args.radius_km, old)
    coverage = [{"filename": f["filename"], "alt": f["alt"], "n_candidates": int(f["cand"].sum()),
                 "n_true_tiles": int((f["cand"] & f["contains"]).sum())} for f in frames]
    pd.DataFrame(coverage).to_csv(args.output / "coverage.csv", index=False)
    print(f"Prepared {len(tiles)} tiles at GSDs {levels}; truth in candidate bank for "
          f"{sum(c['n_true_tiles'] > 0 for c in coverage)}/{len(rows)} frames", flush=True)
    if args.prepare_only:
        return
    dim = 1024 if args.embedding == "cls" else DIM
    print(f"Descriptor: {args.embedding}; storage: {(len(tiles) + len(rows)) * dim * 4 / 1e9:.1f} GB "
          "(float32, disk-backed)", flush=True)
    import torch
    from transformers import AutoImageProcessor, AutoModel
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        ap.error("CUDA unavailable; run in your CUDA environment or explicitly pass --device cpu")
    # FP32 scoring, including on CUDA: keep cosine comparisons out of TF32.
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
    dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if device.type == "cuda" else torch.float32
    local = args.weights_root / MODEL_KEY if args.weights_root else None
    if local is not None and not local.is_dir():
        ap.error(f"Local model directory missing: {local}")
    src = str(local) if local else MODEL_ID
    model_signature = {"source": src, "dtype": str(dtype), "transformers": __import__('transformers').__version__}
    if local:
        model_signature["files"] = [identity(p) for p in sorted(local.rglob("*")) if p.is_file()]
    processor = AutoImageProcessor.from_pretrained(src, local_files_only=bool(local))
    model = AutoModel.from_pretrained(src, dtype=dtype, local_files_only=bool(local)).to(device).eval()
    model_signature["commit"] = getattr(model.config, "_commit_hash", None)
    embdir = embedding_dir(args)
    queries = embed([prep.queries_dir / Path(f).stem / "north_up_preview.png" for f in rows.filename],
                    embdir / "queries.npy", model, processor, device, dtype, args.batch_size, model_signature, args.embedding)
    tile_emb = embed([args.output / "tiles" / f for f in tiles.file], embdir / "tiles.npy",
                     model, processor, device, dtype, args.batch_size, model_signature, args.embedding)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    run_cover_scoring(queries, tile_emb, tiles, frames, levels, args, old)


if __name__ == "__main__":
    main()
