#!/usr/bin/env python3
"""Compare precomputed-tile loading (evaluate_combinations.py) vs live map cropping (fusion_sweep/match.py)
on MixVPR + CFOG + RIFT: Recall@k and average per-query latency breakdown.

Designed to run on the remote GPU box where processed_data/ (tiles.npy, tiles_u8.npy, map_index.json,
pyramid/, stores/ext_*, ext_queries/*) and satellite GeoTIFFs are already present.

Example (from coarse-retrieval-explore/):
    python scripts/exp_precomputed_vs_live_crop.py \
        --config configs/ext/x3_caevl_mixvpr_all.json \
        --split test --pool-size 128 --backend gpu --workers 6 --limit 50
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import torch

CRE_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = CRE_ROOT / "scripts"
for _p in (str(CRE_ROOT), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cre import config  # noqa: E402
from cre.ext import load_ext_query  # noqa: E402
from cre.index import TileIndex  # noqa: E402
from cre.levels import make_policy  # noqa: E402
from cre.qcache import load_frames  # noqa: E402
from cre.querying import make_query, prepare_frame  # noqa: E402
from cre.registry import build_scorer, load_config  # noqa: E402
from cre.retriever import CoarseRetriever, _zscore  # noqa: E402
from cre.vendor import geo, handcrafted as hc  # noqa: E402
from cre.vendor.mapsrc import MapSet  # noqa: E402


def footprint(frame):
    lat, lon = geo.local_to_latlon(frame.centre_off_e, frame.centre_off_n, frame.lat_gt, frame.lon_gt)
    return float(lat), float(lon)

KS = (1, 4, 8, 16, 32, 64, 128)
TILE = config.TILE_PX
MIN_OVERLAP = 0.5
RIFT_TOL = 3.0

_W = {}


# ------------------------------------------------------------------ worker functions
def _init_loader_worker(map_index: dict, sat_dir: str, processed_dir: str):
    cv2.setNumThreads(1)
    _W["maps"] = MapSet.from_index(map_index, sat_dir, processed_dir)
    _W["rows"] = np.load(os.path.join(processed_dir, "tiles.npy"), mmap_mode="r")
    _W["images"] = np.load(os.path.join(processed_dir, "tiles_u8.npy"), mmap_mode="r")


def _load_tiles_chunk(task):
    """Load/render a chunk of candidates.
    mode == 'precomputed':         evaluate_combinations.py path (tiles_u8.npy if valid_frac == 1, else maps.render).
    mode == 'live_crop':           fusion_sweep/match.py path (always maps.render at discrete level gsd, 256x256).
    mode == 'live_crop_exact_gsd': always maps.render at query's exact continuous gsd (no query resizing).
    Returns (gray [k,px,px] f32, valid [k,px,px] bool, t_ms [k] f64, used_pre [k] bool).
    """
    mode, gsd, tile_px, rows = task
    k = len(rows)
    gray = np.empty((k, tile_px, tile_px), dtype=np.float32)
    valid = np.empty((k, tile_px, tile_px), dtype=bool)
    t_ms = np.empty(k, dtype=np.float64)
    used_pre = np.zeros(k, dtype=bool)
    for i, (_, tile_idx, lat, lon) in enumerate(rows):
        t0 = time.perf_counter()
        if mode == "precomputed" and tile_px == TILE and tile_idx >= 0 and _W["rows"][tile_idx, 3] == 1:
            g = _W["images"][tile_idx].astype(np.float32) / 255.0
            v = np.ones((tile_px, tile_px), dtype=bool)
            used_pre[i] = True
        else:
            img, v = _W["maps"].render(lat, lon, gsd, tile_px, tile_px)
            g = np.round(np.clip(img, 0, 1) * 255.0).astype(np.float32) / 255.0
        v = hc.clean_mask(v, 7, 3)
        t_ms[i] = (time.perf_counter() - t0) * 1e3
        gray[i] = g
        valid[i] = v
    return gray, valid, t_ms, used_pre


def _init_cv1():
    cv2.setNumThreads(1)


def _cpu_match_chunk(task):
    """Reference CPU CFOG + RIFT scoring (evaluate_combinations.py math) on pre-loaded tiles."""
    qg, qv, tg, tv = task
    qf, qi = hc.cfog_features(qg, qv)
    pq, dq = hc.rift_features(qg, qv)
    fft_cache = {}
    k = len(tg)
    cfog = np.full(k, np.nan, dtype=np.float64)
    rift = np.full(k, np.nan, dtype=np.float64)
    t_cfog = np.zeros(k, dtype=np.float64)
    t_rift = np.zeros(k, dtype=np.float64)
    for i in range(k):
        t0 = time.perf_counter()
        tf, ti = hc.cfog_features(tg[i], tv[i])
        shifts, overlap, _, _ = hc.fft_shift_scores(tf, ti, qf, qi, MIN_OVERLAP, qcache=fft_cache)
        cfog[i] = float(shifts.max()) if overlap.any() else float("nan")
        t1 = time.perf_counter()
        pt, dt = hc.rift_features(tg[i], tv[i])
        inl, _, _ = hc.rift_match(pq, dq, pt, dt, RIFT_TOL)
        rift[i] = float(inl)
        t2 = time.perf_counter()
        t_cfog[i] = (t1 - t0) * 1e3
        t_rift[i] = (t2 - t1) * 1e3
    return cfog, rift, t_cfog, t_rift


def _rift_from_pc_chunk(task):
    """CPU FAST + MIM + translation consensus from GPU phase-congruency outputs (fusion_sweep/match.py path)."""
    from fusion_sweep.rift_cpu import rift_from_pc
    pq, dq, tv, Ms, ms_, mims = task
    k = len(tv)
    rift = np.zeros(k, dtype=np.float64)
    t_ms = np.zeros(k, dtype=np.float64)
    for i in range(k):
        t0 = time.perf_counter()
        pt, dt = rift_from_pc(None, tv[i], Ms[i], ms_[i], mims[i])
        inl, _, _ = hc.rift_match(pq, dq, pt, dt, RIFT_TOL)
        rift[i] = float(inl)
        t_ms[i] = (time.perf_counter() - t0) * 1e3
    return rift, t_ms


# ------------------------------------------------------------------ scoring / fusion
def _z_and_rrf(scores: np.ndarray):
    finite = np.isfinite(scores)
    if not finite.any():
        return np.zeros(len(scores)), np.zeros(len(scores))
    vals = np.where(finite, scores, float(np.min(scores[finite])))
    order = np.argsort(-vals, kind="stable")
    ranks = np.empty(len(order), dtype=np.float64)
    ranks[order] = np.arange(1, len(order) + 1)
    return _zscore(vals), 1.0 / (60.0 + ranks)


def _rank_variants(hit: np.ndarray, cosine: np.ndarray, cfog: np.ndarray, rift: np.ndarray) -> dict[str, int]:
    z_cos, r_cos = _z_and_rrf(cosine)
    z_cf, r_cf = _z_and_rrf(cfog)
    z_rf, r_rf = _z_and_rrf(rift)
    combos = {
        "mixvpr_only": cosine,
        "z(mixvpr+cfog)": z_cos + z_cf,
        "z(mixvpr+rift)": z_cos + z_rf,
        "z(mixvpr+cfog+rift)": z_cos + z_cf + z_rf,
        "rrf(mixvpr+cfog+rift)": r_cos + r_cf + r_rf,
    }
    out = {}
    for name, score in combos.items():
        order = np.argsort(-score, kind="stable")
        hits = np.flatnonzero(hit[order])
        out[name] = int(hits[0] + 1) if len(hits) else len(hit) + 1
    return out


def _sync_cuda(enabled: bool):
    if enabled and torch.cuda.is_available():
        torch.cuda.synchronize()


def _run_with_oom_backoff(gm, fn, *args, **kwargs):
    while True:
        try:
            return fn(*args, **kwargs)
        except torch.OutOfMemoryError:
            if gm.device.type != "cuda" or gm.chunk <= 1:
                raise
            gm.chunk = max(1, gm.chunk // 2)
            torch.cuda.empty_cache()
            print(f"[warn] CUDA OOM -> reducing GpuMatcher chunk to {gm.chunk}", flush=True)


def _match_candidates_gpu(gm, qg, qv, tg, tv, batch: int, match_pool):
    from fusion_sweep.rift_cpu import rift_from_pc
    n = len(tg)
    is_cuda = gm.device.type == "cuda"

    t0 = time.perf_counter()
    q = gm.prep_query(qg, qv)
    Mq, mq, mimq = _run_with_oom_backoff(gm, gm.pc_batch, qg[None], qv[None])
    _sync_cuda(is_cuda)
    pq, dq = rift_from_pc(qg, qv, Mq[0], mq[0], mimq[0])
    t_qfeat_ms = (time.perf_counter() - t0) * 1e3

    cfog = np.full(n, np.nan, dtype=np.float64)
    rift = np.full(n, np.nan, dtype=np.float64)
    t_cfog = np.zeros(n, dtype=np.float64)
    t_rift_gpu = np.zeros(n, dtype=np.float64)
    t_rift_cpu = np.zeros(n, dtype=np.float64)

    rift_futs = []
    for a in range(0, n, batch):
        sl = slice(a, min(n, a + batch))
        bs = sl.stop - sl.start

        t1 = time.perf_counter()
        peak, _, _ = _run_with_oom_backoff(gm, gm.cfog_batch, q, tg[sl], tv[sl], MIN_OVERLAP)
        _sync_cuda(is_cuda)
        t_cfog[sl] = (time.perf_counter() - t1) * 1e3 / bs
        cfog[sl] = peak

        t2 = time.perf_counter()
        M, m, mim = _run_with_oom_backoff(gm, gm.pc_batch, tg[sl], tv[sl])
        _sync_cuda(is_cuda)
        t_rift_gpu[sl] = (time.perf_counter() - t2) * 1e3 / bs

        # Split RIFT CPU extraction across worker pool
        chunk = max(1, math.ceil(bs / max(1, match_pool._max_workers)))
        for b in range(0, bs, chunk):
            r_local = slice(b, min(bs, b + chunk))
            r_global = slice(sl.start + b, sl.start + min(bs, b + chunk))
            rift_futs.append((
                r_global,
                match_pool.submit(_rift_from_pc_chunk, (pq, dq, tv[r_global], M[r_local], m[r_local], mim[r_local])),
            ))

    for r_global, fut in rift_futs:
        inl, t_cpu = fut.result()
        rift[r_global] = inl
        t_rift_cpu[r_global] = t_cpu

    q["qcache"].clear()
    gm._banks.clear()  # prevent caching a separate log-Gabor bank per unique exact-GSD crop size
    if is_cuda:
        torch.cuda.empty_cache()

    return cfog, rift, t_qfeat_ms, t_cfog, t_rift_gpu + t_rift_cpu


def _match_candidates_cpu(qg, qv, tg, tv, match_pool):
    n = len(tg)
    t0 = time.perf_counter()
    hc.cfog_features(qg, qv)
    hc.rift_features(qg, qv)
    t_qfeat_ms = (time.perf_counter() - t0) * 1e3

    step = max(1, math.ceil(n / max(1, match_pool._max_workers)))
    tasks = [(qg, qv, tg[i:i + step], tv[i:i + step]) for i in range(0, n, step)]
    parts = list(match_pool.map(_cpu_match_chunk, tasks))
    cfog = np.concatenate([p[0] for p in parts]) if parts else np.zeros(0)
    rift = np.concatenate([p[1] for p in parts]) if parts else np.zeros(0)
    t_cfog = np.concatenate([p[2] for p in parts]) if parts else np.zeros(0)
    t_rift = np.concatenate([p[3] for p in parts]) if parts else np.zeros(0)
    return cfog, rift, t_qfeat_ms, t_cfog, t_rift


# ------------------------------------------------------------------ main experiment
def run(args):
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"
    cv2.setNumThreads(1)
    os.environ.setdefault("GDAL_CACHEMAX", "128")

    processed_dir = Path(args.processed_dir)
    sat_dir = Path(args.sat_dir)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_config(Path(args.config))
    if cfg["scorer"]["type"] != "ext" or cfg["aspect"] != "squash":
        raise SystemExit(f"{args.config}: expected an external squash-only global scorer (e.g. x3_caevl_mixvpr_all.json)")
    model_name = cfg["scorer"]["name"]

    index = TileIndex(str(processed_dir))
    all_frames = load_frames(str(processed_dir))
    frames = [f for f in all_frames if args.split == "all" or f.split == args.split]
    if args.limit > 0:
        frames = frames[:args.limit]

    scorer, store = build_scorer(cfg["scorer"], str(processed_dir), index)
    tune_descs = [load_ext_query(str(processed_dir), model_name, "squash", f.frame_id)
                  for f in all_frames if f.split == "tune"]
    eval_descs = {f.frame_id: load_ext_query(str(processed_dir), model_name, "squash", f.frame_id)
                  for f in frames}
    scorer.prepare(store, index.level, tune_descs, cache_gallery=False)
    retriever = CoarseRetriever(index, scorer, store)
    policy = make_policy("nearest", index.levels)

    use_gpu = (args.backend == "gpu")
    gm = None
    if use_gpu:
        from fusion_sweep.handcrafted_gpu import GpuMatcher
        gm = GpuMatcher("cuda" if torch.cuda.is_available() else "cpu", chunk=args.batch)
        # Warm up GPU kernels so query #1 timing is clean
        dummy = np.zeros((2, TILE, TILE), dtype=np.float32)
        dmask = np.ones((2, TILE, TILE), dtype=bool)
        dq = gm.prep_query(dummy[0], dmask[0])
        _run_with_oom_backoff(gm, gm.cfog_batch, dq, dummy, dmask, MIN_OVERLAP)
        _run_with_oom_backoff(gm, gm.pc_batch, dummy, dmask)
        dq["qcache"].clear()
        _sync_cuda(gm.device.type == "cuda")
        if gm.device.type == "cuda":
            torch.cuda.empty_cache()

    modes = tuple(m.strip() for m in args.modes.split(",") if m.strip())
    valid_modes = {"precomputed", "live_crop", "live_crop_exact_gsd"}
    bad = [m for m in modes if m not in valid_modes]
    if bad:
        raise SystemExit(f"Unknown mode(s): {bad}. Choose from {sorted(valid_modes)}")

    print(f"model={model_name} split={args.split} frames={len(frames)} pool_size={args.pool_size} "
          f"modes={list(modes)} backend={args.backend} (device={gm.device if gm else 'cpu'}) workers={args.workers}",
          flush=True)

    ctx = get_context("spawn")
    mode_results = {m: [] for m in modes}

    with ProcessPoolExecutor(
        args.workers, mp_context=ctx, initializer=_init_loader_worker,
        initargs=(index.map_index, str(sat_dir), str(processed_dir)),
    ) as load_pool, ProcessPoolExecutor(
        args.workers, mp_context=ctx, initializer=_init_cv1,
    ) as match_pool:
        for fi, frame in enumerate(frames, 1):
            t_ret0 = time.perf_counter()
            prepared = prepare_frame(frame)
            query = make_query(prepared, frame, "squash", policy)
            result = retriever.retrieve(query, SimpleNamespace(ext=eval_descs[frame.frame_id]),
                                        max_k=args.pool_size)
            t_ret_ms = (time.perf_counter() - t_ret0) * 1e3

            cands = result.candidates[:args.pool_size]
            tile_ids = np.array([c.row for c in cands], dtype=int)
            cand_cos = np.array([c.global_score for c in cands], dtype=np.float64)
            cand_lat = index.lat[tile_ids]
            cand_lon = index.lon[tile_ids]
            tile_m = TILE * query.level
            hit = geo.haversine_m(cand_lat, cand_lon, *footprint(frame)) <= tile_m / 2.0

            h, w = prepared["info"]["shape"]
            g_q = float(prepared["info"]["gsd"])
            # Discrete-ladder query (resized to query.level)
            qg_lvl, qv_lvl = hc.resample_query(prepared["image"], prepared["valid"], (w * g_q, h * g_q), query.level)
            qv_lvl = hc.clean_mask(qv_lvl, 7, 3)
            # Exact-GSD query (no resizing at all)
            qg_exact = np.asarray(prepared["image"], dtype=np.float32)
            qv_exact = hc.clean_mask(np.asarray(prepared["valid"], dtype=bool), 7, 3)
            tile_px_exact = max(64, int(round(tile_m / g_q)))

            rows_arg = [(i, int(tile_ids[i]), float(cand_lat[i]), float(cand_lon[i]))
                        for i in range(len(tile_ids))]
            step = max(1, math.ceil(len(rows_arg) / args.workers))

            for mode in modes:
                if mode == "live_crop_exact_gsd":
                    crop_gsd, crop_px = g_q, tile_px_exact
                    qg, qv = qg_exact, qv_exact
                else:
                    crop_gsd, crop_px = float(query.level), TILE
                    qg, qv = qg_lvl, qv_lvl

                t_wall0 = time.perf_counter()
                load_tasks = [(mode, crop_gsd, crop_px, rows_arg[i:i + step])
                              for i in range(0, len(rows_arg), step)]
                parts = list(load_pool.map(_load_tiles_chunk, load_tasks))
                tg = np.concatenate([p[0] for p in parts]) if parts else np.zeros((0, crop_px, crop_px), np.float32)
                tv = np.concatenate([p[1] for p in parts]) if parts else np.zeros((0, crop_px, crop_px), bool)
                t_load = np.concatenate([p[2] for p in parts]) if parts else np.zeros(0)
                used_pre = np.concatenate([p[3] for p in parts]) if parts else np.zeros(0, dtype=bool)
                t_load_wall_ms = (time.perf_counter() - t_wall0) * 1e3

                t_match_wall0 = time.perf_counter()
                if use_gpu:
                    cfog, rift, t_qfeat_ms, t_cfog, t_rift = _match_candidates_gpu(
                        gm, qg, qv, tg, tv, args.batch, match_pool
                    )
                else:
                    cfog, rift, t_qfeat_ms, t_cfog, t_rift = _match_candidates_cpu(
                        qg, qv, tg, tv, match_pool
                    )
                t_match_wall_ms = (time.perf_counter() - t_match_wall0) * 1e3

                ranks = _rank_variants(hit, cand_cos, cfog, rift)
                mode_results[mode].append({
                    "frame_id": frame.frame_id,
                    "band": frame.band,
                    "alt": float(frame.alt),
                    "level": float(query.level),
                    "crop_gsd": float(crop_gsd),
                    "crop_px": int(crop_px),
                    "n_cand": len(rows_arg),
                    "n_precomputed": int(used_pre.sum()),
                    "hit_in_pool": bool(hit.any()),
                    "ranks": ranks,
                    "t_ret_ms": t_ret_ms,
                    "t_qfeat_ms": t_qfeat_ms,
                    "t_load_sum_ms": float(t_load.sum()),
                    "t_load_med_ms": float(np.median(t_load)) if len(t_load) else 0.0,
                    "t_load_wall_ms": t_load_wall_ms,
                    "t_cfog_sum_ms": float(t_cfog.sum()),
                    "t_rift_sum_ms": float(t_rift.sum()),
                    "t_match_wall_ms": t_match_wall_ms,
                    "t_total_1core_ms": t_ret_ms + t_qfeat_ms + float(t_load.sum() + t_cfog.sum() + t_rift.sum()),
                    "t_total_wall_ms": t_ret_ms + t_load_wall_ms + t_match_wall_ms,
                })

            if fi % 5 == 0 or fi == len(frames):
                parts_log = [
                    f"{m}: load={mode_results[m][-1]['t_load_sum_ms']:.0f}ms "
                    f"px={mode_results[m][-1]['crop_px']} "
                    f"r={mode_results[m][-1]['ranks']['z(mixvpr+cfog+rift)']}"
                    for m in modes
                ]
                print(f"[{fi}/{len(frames)}] {frame.frame_id} lvl={query.level:.2f} q_gsd={g_q:.2f} n={len(rows_arg)} | "
                      + " | ".join(parts_log), flush=True)

    _report(mode_results, model_name, args, out_dir)


def _report(mode_results: dict, model_name: str, args, out_dir: Path):
    variants = ["mixvpr_only", "z(mixvpr+cfog)", "z(mixvpr+rift)", "z(mixvpr+cfog+rift)", "rrf(mixvpr+cfog+rift)"]
    summary = {
        "model": model_name,
        "config": str(args.config),
        "split": args.split,
        "pool_size": args.pool_size,
        "backend": args.backend,
        "workers": args.workers,
        "modes": {},
    }

    first_mode = next(iter(mode_results))
    print("\n" + "=" * 100)
    print(f"MIXVPR + CFOG + RIFT: PRECOMPUTED TILES vs LIVE MAP CROPPING "
          f"(model={model_name}, split={args.split}, N={len(mode_results[first_mode])}, pool={args.pool_size}, backend={args.backend})")
    print("=" * 100)

    csv_rows = []
    for mode, rows in mode_results.items():
        n = len(rows)
        hit_pool = float(np.mean([r["hit_in_pool"] for r in rows])) if n else 0.0
        fine = [r for r in rows if r["level"] <= 1.13]
        coarse = [r for r in rows if r["level"] > 1.13]

        def avg(k, sub=rows):
            return float(np.mean([r[k] for r in sub])) if sub else float("nan")

        def p50(k, sub=rows):
            return float(np.percentile([r[k] for r in sub], 50)) if sub else float("nan")

        def p90(k, sub=rows):
            return float(np.percentile([r[k] for r in sub], 90)) if sub else float("nan")

        print(f"\n--- {mode.upper()} (avg_cands={avg('n_cand'):.1f}, avg_crop_px={avg('crop_px'):.1f}, "
              f"precomputed_used={avg('n_precomputed'):.1f}, upper_bound={hit_pool:.3f}) ---")
        print(f"  Avg query time (1-core sum):   {avg('t_total_1core_ms'):8.1f} ms  (p50={p50('t_total_1core_ms'):.1f}, p90={p90('t_total_1core_ms'):.1f})")
        print(f"  Avg query time (wall {args.workers}w):     {avg('t_total_wall_ms'):8.1f} ms  (p50={p50('t_total_wall_ms'):.1f}, p90={p90('t_total_wall_ms'):.1f})")
        print(f"    MixVPR retrieval:            {avg('t_ret_ms'):8.1f} ms")
        print(f"    Query CFOG+RIFT prep:        {avg('t_qfeat_ms'):8.1f} ms")
        print(f"    Tile load / live crop (1c):  {avg('t_load_sum_ms'):8.1f} ms  "
              f"({avg('t_load_med_ms'):.3f} ms/cand | fine<=1.13: {avg('t_load_sum_ms', fine):.1f} ms | coarse>=1.6: {avg('t_load_sum_ms', coarse):.1f} ms)")
        print(f"    CFOG (all cands):            {avg('t_cfog_sum_ms'):8.1f} ms")
        print(f"    RIFT (all cands):            {avg('t_rift_sum_ms'):8.1f} ms")

        print(f"  {'variant':24s}" + "".join(f"  R@{k:<3d}" for k in KS))
        recall_map = {}
        for v in variants:
            rs = np.asarray([r["ranks"][v] for r in rows])
            rec = {str(k): float(np.mean(rs <= k)) for k in KS}
            recall_map[v] = rec
            print(f"  {v:24s}" + "".join(f"  {rec[str(k)]:.3f}" for k in KS))
            csv_rows.append([
                mode, v, n, round(avg("t_load_sum_ms"), 2), round(avg("t_total_1core_ms"), 2),
                round(avg("t_total_wall_ms"), 2), *[round(rec[str(k)], 4) for k in KS],
            ])

        summary["modes"][mode] = {
            "n_queries": n,
            "avg_candidates": avg("n_cand"),
            "avg_crop_px": avg("crop_px"),
            "avg_precomputed_used": avg("n_precomputed"),
            "upper_bound": hit_pool,
            "timing_ms": {
                "retrieval_mean": avg("t_ret_ms"),
                "query_cfog_rift_mean": avg("t_qfeat_ms"),
                "tile_load_or_crop_1core_mean": avg("t_load_sum_ms"),
                "tile_load_or_crop_per_cand_med": avg("t_load_med_ms"),
                "tile_load_fine_1core_mean": avg("t_load_sum_ms", fine),
                "tile_load_coarse_1core_mean": avg("t_load_sum_ms", coarse),
                "tile_load_wall_mean": avg("t_load_wall_ms"),
                "cfog_sum_mean": avg("t_cfog_sum_ms"),
                "rift_sum_mean": avg("t_rift_sum_ms"),
                "total_1core_mean": avg("t_total_1core_ms"),
                "total_1core_p50": p50("t_total_1core_ms"),
                "total_1core_p90": p90("t_total_1core_ms"),
                "total_wall_mean": avg("t_total_wall_ms"),
                "total_wall_p50": p50("t_total_wall_ms"),
                "total_wall_p90": p90("t_total_wall_ms"),
            },
            "recall": recall_map,
        }

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (out_dir / "recall.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["mode", "variant", "n_queries", "avg_load_1core_ms", "avg_total_1core_ms",
                    "avg_total_wall_ms", *[f"R@{k}" for k in KS]])
        w.writerows(csv_rows)
    with (out_dir / "per_query.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["mode", "frame_id", "band", "alt", "level", "n_cand", "n_precomputed", "hit_in_pool",
                    "t_ret_ms", "t_qfeat_ms", "t_load_sum_ms", "t_load_med_ms", "t_cfog_sum_ms",
                    "t_rift_sum_ms", "t_total_1core_ms", "t_total_wall_ms", *variants])
        for mode, rows in mode_results.items():
            for r in rows:
                w.writerow([
                    mode, r["frame_id"], r["band"], r["alt"], r["level"], r["n_cand"], r["n_precomputed"],
                    int(r["hit_in_pool"]), round(r["t_ret_ms"], 3), round(r["t_qfeat_ms"], 3),
                    round(r["t_load_sum_ms"], 3), round(r["t_load_med_ms"], 4),
                    round(r["t_cfog_sum_ms"], 3), round(r["t_rift_sum_ms"], 3),
                    round(r["t_total_1core_ms"], 3), round(r["t_total_wall_ms"], 3),
                    *[r["ranks"][v] for v in variants],
                ])
    print(f"\nWrote {out_dir / 'summary.json'}, {out_dir / 'recall.csv'}, {out_dir / 'per_query.csv'}", flush=True)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(CRE_ROOT / "configs" / "ext" / "x3_caevl_mixvpr_all.json"),
                    help="MixVPR config JSON (e.g. configs/ext/x3_caevl_mixvpr_all.json or x4_caevl_mixvpr_heldout.json)")
    ap.add_argument("--split", choices=("test", "tune", "all"), default="test")
    ap.add_argument("--limit", type=int, default=0, help="Limit number of frames (0 = all in split)")
    ap.add_argument("--pool-size", type=int, default=128)
    ap.add_argument("--backend", choices=("gpu", "cpu"), default="gpu",
                    help="gpu = fusion_sweep GpuMatcher (CFOG+PC on GPU, RIFT match on CPU); cpu = handcrafted ref")
    ap.add_argument("--modes", default="precomputed,live_crop,live_crop_exact_gsd",
                    help="Comma-separated modes: precomputed, live_crop, live_crop_exact_gsd")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--processed-dir", default=config.PROCESSED_DIR)
    ap.add_argument("--sat-dir", default=config.SAT_DIR)
    ap.add_argument("--out", default=str(CRE_ROOT / "results" / "exp_precomputed_vs_live"))
    return ap.parse_args(argv)


if __name__ == "__main__":
    run(parse_args())
