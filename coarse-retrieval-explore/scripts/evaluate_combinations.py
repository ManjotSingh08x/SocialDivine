"""Evaluate CAEVL retrieval, DSMAC proposals, and CFOG/RIFT reranking on the shared Pokhran split."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
from itertools import chain, combinations, zip_longest
import json
import math
from multiprocessing import get_context
import os
from pathlib import Path
import sys
from types import SimpleNamespace
from zipfile import BadZipFile

import cv2
import numpy as np
from scipy.spatial import cKDTree
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from cre import config
from cre.ext import ext_query_path, load_ext_query
from cre.index import TileIndex
from cre.levels import make_policy
from cre.qcache import load_frames, save_npz_atomic
from cre.querying import make_query, prepare_frame
from cre.registry import build_scorer, load_config
from cre.retriever import CoarseRetriever, _greedy_nms, _zscore
from cre.vendor import geo, handcrafted as hc
from evaluate import footprint

SIGNALS = ("cosine", "dsmac", "cfog", "rift")
KS = (1, 4, 8, 16, 32, 64, 128, 200)
_WORKER = {}


def dsmac_field(maps, query, radius, device, min_gsd):
    """Return the orientation correlation field, its grid origin and NMS-ed peaks."""
    from dsmac_eval import peaks, score_maps

    gsd = max(query.level, min_gsd)
    scale = query.preview_gsd / gsd
    h, w = (max(8, round(n * scale)) for n in query.preview.shape)
    template = cv2.resize(query.preview.astype(np.float32) / 255, (w, h), interpolation=cv2.INTER_AREA)
    mask = cv2.resize(query.preview_valid.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    side = math.ceil(2 * radius / gsd) + max(h, w)
    image, valid = maps.render(query.lat_sc, query.lon_sc, gsd, side, side)
    e0, n0 = (w - side) * gsd / 2, (side - h) * gsd / 2

    def match(dev):
        scores, overlap = score_maps(torch.from_numpy(image).to(dev), torch.from_numpy(valid).to(dev),
                                     torch.from_numpy(template).to(dev), torch.from_numpy(mask).to(dev),
                                     ("orient",))
        score = scores["orient"]
        e = e0 + gsd * torch.arange(score.shape[1], device=dev)
        n = n0 - gsd * torch.arange(score.shape[0], device=dev)
        ok = (overlap >= 0.6) & (e[None, :] ** 2 + n[:, None] ** 2 <= radius ** 2)
        points = peaks(score, ok, 0.5 * config.TILE_PX * query.level / gsd, k=config.EVAL_MAX_K)
        return score.masked_fill(~ok, torch.nan).cpu().numpy(), points

    try:
        field, points = match(device)
    except torch.OutOfMemoryError:
        torch.cuda.empty_cache()
        field, points = match("cpu")
    return field, np.array([(e0 + x * gsd, n0 - y * gsd) for y, x in points]).reshape(-1, 2), (e0, n0, gsd)


def sample_field(field, origin, xy):
    e0, n0, gsd = origin
    x = np.rint((xy[:, 0] - e0) / gsd).astype(int)
    y = np.rint((n0 - xy[:, 1]) / gsd).astype(int)
    good = (x >= 0) & (x < field.shape[1]) & (y >= 0) & (y < field.shape[0])
    scores = np.full(len(xy), np.nan)
    scores[good] = field[y[good], x[good]]
    return scores


def interleave(a, b, xy, half_tile):
    order = [i for pair in zip_longest(a, b) for i in pair if i is not None]
    if not order:
        return np.empty(0, dtype=int)
    return np.asarray(_greedy_nms(order, xy[:, 0], xy[:, 1], half_tile, config.EVAL_MAX_K), dtype=int)


def init_worker(processed, sat, map_index):
    from cre.vendor.mapsrc import MapSet

    cv2.setNumThreads(1)
    _WORKER.update(maps=MapSet.from_index(map_index, sat, processed),
                   rows=np.load(Path(processed) / "tiles.npy", mmap_mode="r"),
                   images=np.load(Path(processed) / "tiles_u8.npy", mmap_mode="r"))


def score_candidates(task):
    """Compute both historical handcrafted scores for a chunk of one frame's candidates."""
    image, valid, extent, gsd, rows = task
    q, qvalid = hc.resample_query(image, valid, extent, gsd)
    qvalid = hc.clean_mask(qvalid)
    qf, qi = hc.cfog_features(q, qvalid)
    pq, dq = hc.rift_features(q, qvalid)
    fft_cache = {}
    px = config.TILE_PX
    scores = []
    for pos, tile, lat, lon in rows:
        if tile >= 0 and _WORKER["rows"][tile, 3] == 1:
            gray = _WORKER["images"][tile].astype(np.float32) / 255
            valid = np.ones(gray.shape, dtype=bool)
        else:
            gray, valid = _WORKER["maps"].render(lat, lon, gsd, px, px)
        valid = hc.clean_mask(valid)
        tf, ti = hc.cfog_features(gray, valid)
        shifts, overlap, _, _ = hc.fft_shift_scores(tf, ti, qf, qi, qcache=fft_cache)
        cfog = float(shifts.max()) if overlap.any() else np.nan
        pt, dt = hc.rift_features(gray, valid)
        rift, _, _ = hc.rift_match(pq, dq, pt, dt)
        scores.append((pos, cfog, rift))
    return scores


def measure_frame(frame, index, models, maps, device, pool_size, min_gsd, pool, workers):
    prepared = prepare_frame(frame)
    query = make_query(prepared, frame, "squash", make_policy("nearest", index.levels))
    native = make_query(prepared, frame, "native", make_policy("nearest", [query.level]))
    tile_m = config.TILE_PX * query.level
    radius = config.SEARCH_RADIUS_M + config.SEARCH_MARGIN_M + math.hypot(*query.centre_offset_m) + tile_m / 2
    field, peaks_xy, origin = dsmac_field(maps, native, radius, device, min_gsd)

    results = {name: retriever.retrieve(query, SimpleNamespace(ext=descriptors[frame.frame_id]),
                                       max_k=config.EVAL_MAX_K)
               for name, (retriever, descriptors) in models.items()}
    tile_ids = np.array(sorted({c.row for result in results.values() for c in result.candidates}), dtype=int)
    tile_xy = np.column_stack(geo.approx_offsets_m(index.lat[tile_ids], index.lon[tile_ids],
                                                  frame.lat_sc, frame.lon_sc))
    xy = np.concatenate((tile_xy, peaks_xy))
    peak_ids = np.arange(len(tile_ids), len(xy))
    ids = {row: k for k, row in enumerate(tile_ids)}
    orders = {"dsmac": peak_ids}
    cosine = {}
    for name, result in results.items():
        ranked = np.array([ids[c.row] for c in result.candidates], dtype=int)
        orders[name] = ranked
        orders[name + "_dsmac"] = interleave(ranked, peak_ids, xy, tile_m / 2)
        # Each DSMAC peak uses the cosine score of the nearest eligible tile at the same GSD.
        if len(result.disc_rows):
            rows = result.disc_rows
            disc_xy = np.column_stack(geo.approx_offsets_m(index.lat[rows], index.lon[rows],
                                                          frame.lat_sc, frame.lon_sc))
            distances, nearest = cKDTree(disc_xy).query(xy)
            scores = np.where(distances <= tile_m / 2, result.disc_scores[nearest], np.nan)
        else:
            scores = np.full(len(xy), np.nan)
        for pos, candidate in zip(ranked, result.candidates):
            scores[pos] = candidate.global_score
        cosine[name] = scores

    lat, lon = geo.local_to_latlon(xy[:, 0], xy[:, 1], frame.lat_sc, frame.lon_sc)
    lat[:len(tile_ids)], lon[:len(tile_ids)] = index.lat[tile_ids], index.lon[tile_ids]
    dsmac = sample_field(field, origin, xy)
    del field
    hit = geo.haversine_m(lat, lon, *footprint(frame)) <= tile_m / 2
    shortlist = sorted(set(chain.from_iterable(order[:pool_size] for order in orders.values())))
    rows = [(i, int(tile_ids[i]) if i < len(tile_ids) else -1, float(lat[i]), float(lon[i])) for i in shortlist]
    h, w = prepared["info"]["shape"]
    g = prepared["info"]["gsd"]
    step = max(1, math.ceil(len(rows) / workers))
    tasks = ((prepared["image"], prepared["valid"], (w * g, h * g), query.level, rows[i:i + step])
             for i in range(0, len(rows), step))
    cfog = np.full(len(xy), np.nan)
    rift = np.full(len(xy), np.nan)
    for chunk in pool.map(score_candidates, tasks):
        for pos, c, r in chunk:
            cfog[pos], rift[pos] = c, r

    arrays = {}
    for name, order in orders.items():
        model_name = name.removesuffix("_dsmac")
        scores = np.column_stack((cosine.get(model_name, np.full(len(xy), np.nan)), dsmac, cfog, rift))
        arrays[name + "_scores"] = scores[order]
        arrays[name + "_hit"] = hit[order]
    return arrays


def member_rankings(scores):
    finite = np.isfinite(scores)
    if not finite.any():
        return np.zeros(len(scores)), np.zeros(len(scores))
    values = np.where(finite, scores, np.min(scores[finite]))
    order = np.argsort(-values, kind="stable")
    ranks = np.empty(len(order), dtype=float)
    ranks[order] = np.arange(1, len(order) + 1)
    return _zscore(values), 1 / (60 + ranks)


def first_hits(data, members, kind, weights=None):
    out = []
    for hit, z, ranks in data:
        if kind == "base":
            ordered = hit
        else:
            if kind == "rrf":
                score = ranks[:, members].sum(axis=1)
            else:
                score = z[:, members] @ weights
            order = np.argsort(-score, kind="stable")
            ordered = np.concatenate((hit[order], hit[len(score):]))
        hits = np.flatnonzero(ordered)
        out.append(int(hits[0] + 1) if len(hits) else config.EVAL_MAX_K + 1)
    return np.asarray(out)


def weight_grid(n):
    for cuts in combinations(range(1, 10), n - 1):
        yield np.diff([0, *cuts, 10]) / 10


def rank_variants(method, frames, frame_paths, pool_size):
    dsmac_only = method == "dsmac"
    mixed = method.endswith("_dsmac")
    available = ([1] if dsmac_only else [0]) + ([1] if mixed else []) + [2, 3]
    data = []
    for frame in frames:
        with np.load(frame_paths[frame.frame_id]) as z:
            hit = z[method + "_hit"]
            columns = [member_rankings(c) for c in z[method + "_scores"][:pool_size].T]
            data.append((hit, np.column_stack([c[0] for c in columns]),
                         np.column_stack([c[1] for c in columns])))
    tuning = [d for d, frame in zip(data, frames) if frame.split == "tune"]
    yield "interleave" if mixed else "retrieval", [], first_hits(data, (), "base")
    for size in range(1, len(available) + 1):
        for members in combinations(available, size):
            tag = "+".join(SIGNALS[i] for i in members)
            eq = np.ones(size) / size
            if size == 1:
                yield tag, eq.tolist(), first_hits(data, members, "z", eq)
                continue
            yield "rrf(" + tag + ")", [], first_hits(data, members, "rrf")
            yield "z(" + tag + ")", eq.tolist(), first_hits(data, members, "z", eq)

            def objective(weights):
                ranks = first_hits(tuning, members, "z", weights)
                return ((ranks <= 16).sum() + (ranks <= 32).sum(), (ranks <= 8).sum())

            weights = max(weight_grid(size), key=objective)
            yield "zw(" + tag + ")", weights.tolist(), first_hits(data, members, "z", weights)


def report(frames, methods, frame_paths, out, split, pool_size):
    selected = {s: [] for s in ("tune", "test") if split in ("all", s)}
    for method in methods:
        for variant, weights, ranks in rank_variants(method, frames, frame_paths, pool_size):
            for s, rows in selected.items():
                keep = np.asarray([f.split == s for f in frames])
                if not keep.any():
                    continue
                by_band = {}
                for _, _, band in config.ALT_BANDS:
                    mask = keep & np.asarray([f.band == band for f in frames])
                    if mask.any():
                        by_band[band] = {str(k): float(np.mean(ranks[mask] <= k)) for k in KS}
                counts = np.bincount(ranks[keep], minlength=config.EVAL_MAX_K + 2)
                curve = np.cumsum(counts) / keep.sum()
                rows.append({"pool": method, "variant": variant, "weights": weights,
                             "n_frames": int(keep.sum()), "hit_at_by_band": by_band,
                             "hit_at": {str(k): float(curve[k]) for k in range(1, config.EVAL_MAX_K + 1)}})
    for s, rows in selected.items():
        directory = out / s / "caevl_combinations"
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "summary.json").write_text(json.dumps({"split": s, "pool_size": pool_size,
                                                            "methods": rows}, indent=2), encoding="utf-8")
        with (directory / "recall.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["pool", "variant", "n_frames", *[f"recall@{k}" for k in KS]])
            for r in rows:
                writer.writerow([r["pool"], r["variant"], r["n_frames"], *[r["hit_at"][str(k)] for k in KS]])
        print(f"{s}: {len(rows)} comparisons written to {directory / 'recall.csv'}", flush=True)


def valid_cache(path, methods):
    try:
        with np.load(path) as z:
            return all(z[name + "_scores"].shape == (len(z[name + "_hit"]), len(SIGNALS)) for name in methods)
    except (FileNotFoundError, ValueError, EOFError, BadZipFile, KeyError):
        return False


def cached_frame(frame_id, cache, original_cache, methods):
    filename = frame_id + ".npz"
    for root in dict.fromkeys((cache, original_cache)):
        path = root / filename
        if valid_cache(path, methods):
            return path
    return None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("configs", nargs="+", type=Path)
    parser.add_argument("--split", choices=("all", "tune", "test"), default="all")
    parser.add_argument("--processed-dir", type=Path, default=Path(config.PROCESSED_DIR))
    parser.add_argument("--cache-dir", type=Path, default=os.getenv("CRE_CAEVL_CACHE"),
                        help="directory for new candidate-score files (also CRE_CAEVL_CACHE)")
    parser.add_argument("--reports-dir", type=Path, default=Path(config.REPORTS_DIR))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--pool-size", type=int, default=128)
    parser.add_argument("--min-gsd", type=float, default=2.26)
    args = parser.parse_args(argv)
    if args.workers < 1 or not 1 <= args.pool_size <= config.EVAL_MAX_K or args.min_gsd <= 0:
        parser.error("workers, pool size, and min GSD must be positive, with pool size at most 200")
    torch.set_num_threads(args.workers)
    cv2.setNumThreads(1)
    os.environ.setdefault("GDAL_CACHEMAX", "128")
    from cre.vendor.mapsrc import MapSet

    index = TileIndex(str(args.processed_dir))
    frames = [f for f in load_frames(str(args.processed_dir)) if args.split != "tune" or f.split == "tune"]
    maps = MapSet.from_index(index.map_index, config.SAT_DIR, str(args.processed_dir))
    models = {}
    signature = [1, index.map_index, args.pool_size, args.min_gsd, args.device]
    for path in args.configs:
        cfg = load_config(path)
        if cfg["scorer"]["type"] != "ext" or cfg["aspect"] != "squash" or cfg["reranker"] is not None:
            parser.error(f"{path}: expected an external squash-only global scorer")
        name = cfg["scorer"]["name"]
        scorer, store = build_scorer(cfg["scorer"], str(args.processed_dir), index)
        descriptors = {f.frame_id: load_ext_query(str(args.processed_dir), name, "squash", f.frame_id) for f in frames}
        scorer.prepare(store, index.level, [descriptors[f.frame_id] for f in frames if f.split == "tune"],
                       cache_gallery=False)
        models[name] = CoarseRetriever(index, scorer, store), descriptors
        query_file = Path(ext_query_path(str(args.processed_dir), name, "squash"))
        signature.append((cfg, store.manifest, hashlib.sha256(query_file.read_bytes()).hexdigest()))
    cache_id = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:16]
    original_cache = args.processed_dir / "caevl_combinations" / cache_id
    cache = args.cache_dir / cache_id if args.cache_dir is not None else original_cache
    print(f"candidate score cache: {cache}", flush=True)
    if cache != original_cache:
        print(f"reusing valid scores from: {original_cache}", flush=True)
    methods = ["dsmac", *models, *(name + "_dsmac" for name in models)]
    frame_paths = {}
    with ProcessPoolExecutor(args.workers, mp_context=get_context("spawn"), initializer=init_worker,
                             initargs=(str(args.processed_dir), config.SAT_DIR, index.map_index)) as pool:
        for i, frame in enumerate(frames, 1):
            path = cached_frame(frame.frame_id, cache, original_cache, methods)
            if path is None:
                data = measure_frame(frame, index, models, maps, args.device, args.pool_size, args.min_gsd,
                                     pool, args.workers)
                path = cache / (frame.frame_id + ".npz")
                save_npz_atomic(path, compressed=True, **data)
            frame_paths[frame.frame_id] = path
            if i % 10 == 0 or i == len(frames):
                print(f"candidate scores {i}/{len(frames)}", flush=True)
    report(frames, methods, frame_paths, args.reports_dir, args.split, args.pool_size)


if __name__ == "__main__":
    main()
