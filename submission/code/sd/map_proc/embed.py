"""Parallel 3,000 m AGL tile rendering + Canny edge extraction + multi-GPU embedding + streaming pre-centring.

Completely decoupled from mid-term submission/code/: uses standalone raster_ops.MapSet and pluggable encoders.py
(built-in CAEVL / MixVPR / CAEVL-DINOv3-LoRA / DINOv3, plus --encoder-dir / --encoder-spec for any future folder).
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
import os
import random
import shutil
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import cv2
import numpy as np
import torch

from .encoders import CANNY_TILE_THR, GPUEncoderReplica, TILE_PX, resolve_encoder_kind
from .raster_ops import MapSet, drop_page_cache, m_per_deg, render_worker_chunk, render_worker_init

# 13 sqrt(2) GSD levels covering 100 m up to 3,000 m AGL (including oblique tilt up to ~30 deg)
DEFAULT_LEVELS_3000M = (0.57, 0.8, 1.13, 1.6, 2.26, 3.2, 4.5, 6.4, 9.0, 12.8, 18.0, 25.6, 36.0)
DEFAULT_BLOCK_M = 2500.0
DEFAULT_STRIDE_FRACTION = 0.5
DEFAULT_MIN_VALID = 0.6
SAT_MEANS_FILE = "sat_means.npz"
CENTRE_CHUNK_ROWS = 65536


def seed_all(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    cv2.setRNGSeed(seed)
    torch.backends.cudnn.benchmark = False


def tile_centres_blocked(
    maps,
    gsd,
    block_m=DEFAULT_BLOCK_M,
    tile_px=TILE_PX,
    stride_fraction=DEFAULT_STRIDE_FRACTION,
    bbox=None,
):
    """Fixed north-up lat/lon grid, vectorized and ordered in 2D spatial blocks for sequential SSD mmap reads."""
    w = min(m.bounds_wgs84[0] for m in maps)
    s = min(m.bounds_wgs84[1] for m in maps)
    e = max(m.bounds_wgs84[2] for m in maps)
    n = max(m.bounds_wgs84[3] for m in maps)
    lat_ref = (s + n) / 2.0
    m_lat, m_lon = m_per_deg(lat_ref)
    step = stride_fraction * tile_px * gsd
    lats = np.arange(n, s, -step / m_lat)
    lons = np.arange(w, e, step / m_lon)
    if bbox is not None:
        lats = lats[(lats >= bbox[1]) & (lats <= bbox[3])]
        lons = lons[(lons >= bbox[0]) & (lons <= bbox[2])]
    if lats.size == 0 or lons.size == 0:
        return np.empty((0, 2), dtype=np.float64)

    keep = np.zeros((lats.size, lons.size), dtype=bool)
    for m in maps:
        bw, bs, be, bn = m.bounds_wgs84
        lat_ok = (lats >= bs) & (lats <= bn)
        lon_ok = (lons >= bw) & (lons <= be)
        if lat_ok.any() and lon_ok.any():
            keep |= lat_ok[:, None] & lon_ok[None, :]
    ii, jj = np.nonzero(keep)
    if ii.size == 0:
        return np.empty((0, 2), dtype=np.float64)
    la = lats[ii]
    lo = lons[jj]

    if block_m and block_m > 0:
        by = np.floor((n - la) * m_lat / block_m).astype(np.int64)
        bx = np.floor((lo - w) * m_lon / block_m).astype(np.int64)
        order = np.lexsort((lo, -la, bx, by))
        la, lo = la[order], lo[order]
    return np.column_stack((la, lo))


def resolve_devices(devices_arg="auto"):
    """Parse --devices ('auto' | 'cpu' | 'cuda:0' | 'cuda:0,cuda:1') -> list[torch.device]."""
    if devices_arg == "auto":
        n = torch.cuda.device_count() if torch.cuda.is_available() else 0
        return [torch.device(f"cuda:{i}") for i in range(n)] if n > 0 else [torch.device("cpu")]
    return [torch.device(d.strip()) for d in devices_arg.split(",") if d.strip()]


def _centre_level_inplace(tok_bin_path, count, dim, mean_f32):
    """Centre and L2-normalize float16 tokens in-place in CENTRE_CHUNK_ROWS chunks (~256 MB RAM).
    For a 1-tile level (or any tile identical to the level mean), keep the original unit vector
    instead of collapsing it to zeros."""
    if count <= 1:
        return
    mm = np.memmap(tok_bin_path, dtype=np.float16, mode="r+", shape=(count, dim))
    mu = mean_f32.astype(np.float32)[None, :]
    for i0 in range(0, count, CENTRE_CHUNK_ROWS):
        i1 = min(count, i0 + CENTRE_CHUNK_ROWS)
        raw = mm[i0:i1].astype(np.float32)
        blk = raw - mu
        norms = np.linalg.norm(blk, axis=1, keepdims=True)
        degenerate = norms[:, 0] < 1e-6
        blk = np.where(degenerate[:, None], raw, blk / np.maximum(norms, 1e-12))
        mm[i0:i1] = blk.astype(np.float16)
    mm.flush()
    del mm
    drop_page_cache(tok_bin_path)


def embed_all_levels(
    raw_index,
    raw_dir,
    out_dir,
    encoder="auto",
    weights=None,
    dinov3_dir=None,
    encoder_dir=None,
    encoder_spec=None,
    devices="auto",
    workers=16,
    batch_size=None,
    chunk_size=256,
    levels=DEFAULT_LEVELS_3000M,
    block_m=DEFAULT_BLOCK_M,
    bbox=None,
    pre_centre=True,
    amp=None,
    canny_thr=CANNY_TILE_THR,
    tile_px=TILE_PX,
    min_valid=DEFAULT_MIN_VALID,
    stride_fraction=DEFAULT_STRIDE_FRACTION,
    log=print,
):
    """Render tiles + Canny in parallel CPU workers, embed on 1+ GPUs, stream pre-centred tokens to disk."""
    seed_all(0)
    encoder_dir = encoder_dir or os.environ.get("MAP_ENCODER_DIR")
    kind = resolve_encoder_kind(encoder, weights, dinov3_dir, encoder_spec=encoder_spec)
    devs = resolve_devices(devices)
    if batch_size is None:
        batch_size = 128 if kind in ("dinov3", "dinov3_canny", "caevl_dino") else 256

    replicas = [
        GPUEncoderReplica(
            kind, weights, dinov3_dir, d, amp=amp, encoder_dir=encoder_dir, encoder_spec=encoder_spec
        )
        for d in devs
    ]
    r0 = replicas[0]
    dim = r0.dim
    log(
        f"encoder: {kind} (arch={r0.arch}, tag={r0.retrieval_encoder_tag}, dim={dim}, "
        f"canny={r0.needs_canny}, amp={r0.amp_dtype}) on {[str(d) for d in devs]} (batch={batch_size})"
    )

    maps_meta = MapSet.from_index(raw_index, raw_dir, out_dir)
    tmp_dir = os.path.join(out_dir, "_tmp_embed")
    os.makedirs(tmp_dir, exist_ok=True)
    weights_sha = None
    if weights and os.path.isfile(weights):
        h = hashlib.sha256()
        with open(weights, "rb") as wf:
            for chunk in iter(lambda: wf.read(1 << 20), b""):
                h.update(chunk)
        weights_sha = h.hexdigest()
    run_sig = {
        "kind": kind,
        "arch": r0.arch,
        "encoder_spec": encoder_spec,
        "encoder_dir": os.path.abspath(encoder_dir) if encoder_dir else None,
        "weights": os.path.abspath(weights) if weights else None,
        "weights_sha256": weights_sha,
        "pre_centre": bool(pre_centre),
        "block_m": float(block_m),
        "bbox": list(bbox) if bbox else None,
        "dim": dim,
    }

    n_workers = max(1, min(int(workers), os.cpu_count() or 1))
    max_pending = max(4, 2 * n_workers)
    gpu_pool = ThreadPoolExecutor(len(replicas)) if len(replicas) > 1 else None

    def run_gpu_batches(batches_u8):
        if len(replicas) == 1 or len(batches_u8) == 1:
            return [r0.encode_prepared(b) for b in batches_u8]
        futs = [gpu_pool.submit(replicas[i % len(replicas)].encode_prepared, b) for i, b in enumerate(batches_u8)]
        return [f.result() for f in futs]

    level_records = []
    try:
        with ProcessPoolExecutor(
            n_workers,
            mp_context=mp.get_context("spawn"),
            initializer=render_worker_init,
            initargs=(
                raw_index,
                raw_dir,
                out_dir,
                r0.needs_canny,
                r0.canny_scale,
                tuple(canny_thr),
                int(tile_px),
                float(min_valid),
            ),
        ) as cpu_pool:
            for li, g in enumerate(levels):
                g = float(g)
                done_file = os.path.join(tmp_dir, f"L{li:02d}.done")
                tiles_bin = os.path.join(tmp_dir, f"L{li:02d}_tiles.bin")
                toks_bin = os.path.join(tmp_dir, f"L{li:02d}_tokens.bin")
                mean_npy = os.path.join(tmp_dir, f"L{li:02d}_mean.npy")

                if os.path.isfile(done_file):
                    try:
                        with open(done_file) as f:
                            rec = json.load(f)
                        if rec.get("sig") == run_sig and abs(rec.get("gsd", -1) - g) < 1e-6:
                            if rec["count"] == 0 or (
                                os.path.isfile(tiles_bin) and os.path.isfile(toks_bin) and os.path.isfile(mean_npy)
                            ):
                                log(f"level {g:5.2f} m/px: resumed ({rec['count']:,} tiles)")
                                level_records.append(rec)
                                continue
                    except Exception:
                        pass

                t_lvl = time.time()
                centres = tile_centres_blocked(
                    maps_meta.sources, g, block_m=block_m, tile_px=tile_px,
                    stride_fraction=stride_fraction, bbox=bbox,
                )
                n_cand = len(centres)
                log(f"level {g:5.2f} m/px: {n_cand:,} candidate centres ({n_workers} CPU workers)")

                kept = 0
                sum_f64 = np.zeros(dim, dtype=np.float64)
                t_gpu = 0.0
                meta_buf, img_buf = [], []
                buf_rows = 0

                def flush_buf(f_t, f_k, force=False):
                    nonlocal kept, t_gpu, meta_buf, img_buf, buf_rows
                    if buf_rows == 0:
                        return
                    if not force and buf_rows < batch_size * len(replicas):
                        return
                    all_m = np.concatenate(meta_buf, axis=0)
                    all_x = np.concatenate(img_buf, axis=0)
                    n_emit = len(all_m) if force else (len(all_m) // batch_size) * batch_size
                    if n_emit == 0:
                        return
                    emit_m, emit_x = all_m[:n_emit], all_x[:n_emit]
                    if n_emit < len(all_m):
                        meta_buf, img_buf, buf_rows = [all_m[n_emit:]], [all_x[n_emit:]], len(all_m) - n_emit
                    else:
                        meta_buf, img_buf, buf_rows = [], [], 0

                    batches = [emit_x[i : i + batch_size] for i in range(0, n_emit, batch_size)]
                    tg0 = time.time()
                    outs = run_gpu_batches(batches)
                    t_gpu += time.time() - tg0
                    toks_f16 = np.concatenate(outs, axis=0).astype(np.float16)
                    sum_f64[:] += toks_f16.astype(np.float64).sum(axis=0)
                    f_t.write(np.ascontiguousarray(emit_m, dtype=np.float64).tobytes())
                    f_k.write(np.ascontiguousarray(toks_f16, dtype=np.float16).tobytes())
                    kept += n_emit

                pending = deque()
                chunks = [centres[i : i + chunk_size] for i in range(0, n_cand, chunk_size)]
                next_log = 50000

                with open(tiles_bin, "wb") as f_t, open(toks_bin, "wb") as f_k:
                    for ch in chunks:
                        pending.append(cpu_pool.submit(render_worker_chunk, (g, ch)))
                        if len(pending) >= max_pending:
                            m_out, x_out = pending.popleft().result()
                            if len(m_out):
                                meta_buf.append(m_out)
                                img_buf.append(x_out)
                                buf_rows += len(m_out)
                                flush_buf(f_t, f_k, force=False)
                            if kept >= next_log:
                                dt = time.time() - t_lvl
                                log(f"  level {g:5.2f}: {kept:,} kept ({kept / max(dt, 1e-3):.0f} tiles/s, gpu {t_gpu:.1f} s)")
                                next_log += 50000
                    while pending:
                        m_out, x_out = pending.popleft().result()
                        if len(m_out):
                            meta_buf.append(m_out)
                            img_buf.append(x_out)
                            buf_rows += len(m_out)
                            flush_buf(f_t, f_k, force=False)
                    flush_buf(f_t, f_k, force=True)

                if kept > 0:
                    mu_g = (sum_f64 / float(kept)).astype(np.float32)
                    np.save(mean_npy, mu_g)
                    if pre_centre:
                        _centre_level_inplace(toks_bin, kept, dim, mu_g)
                else:
                    np.save(mean_npy, np.zeros(dim, dtype=np.float32))

                rec = {
                    "li": li,
                    "gsd": g,
                    "count": int(kept),
                    "candidates": int(n_cand),
                    "dim": int(dim),
                    "sig": run_sig,
                }
                with open(done_file + ".part", "w") as f:
                    json.dump(rec, f)
                os.replace(done_file + ".part", done_file)
                level_records.append(rec)
                dt = time.time() - t_lvl
                log(
                    f"level {g:5.2f} m/px: {kept:,}/{n_cand:,} tiles in {dt:.1f} s "
                    f"({kept / max(dt, 1e-3):.0f} tiles/s, gpu {t_gpu:.1f} s, pre_centred={pre_centre})"
                )
    finally:
        if gpu_pool is not None:
            gpu_pool.shutdown(wait=True)

    kept_levels = [r for r in level_records if r["count"] > 0]
    if not kept_levels:
        raise SystemExit("no tiles with enough valid map")
    total_rows = sum(r["count"] for r in kept_levels)
    log(f"merging {len(kept_levels)} non-empty levels ({total_rows:,} tiles) -> tiles.npy, tokens.npy")

    tiles_path = os.path.join(out_dir, "tiles.npy")
    tokens_path = os.path.join(out_dir, "tokens.npy")
    mm_tiles = np.lib.format.open_memmap(tiles_path, mode="w+", dtype=np.float64, shape=(total_rows, 4))
    mm_tokens = np.lib.format.open_memmap(tokens_path, mode="w+", dtype=np.float16, shape=(total_rows, dim))

    mean_levels, mean_vecs, level_slices = [], [], {}
    offset = 0
    for r in kept_levels:
        li, g, cnt = r["li"], r["gsd"], r["count"]
        t_src = np.memmap(os.path.join(tmp_dir, f"L{li:02d}_tiles.bin"), dtype=np.float64, mode="r", shape=(cnt, 4))
        k_src = np.memmap(os.path.join(tmp_dir, f"L{li:02d}_tokens.bin"), dtype=np.float16, mode="r", shape=(cnt, dim))
        for i0 in range(0, cnt, CENTRE_CHUNK_ROWS):
            i1 = min(cnt, i0 + CENTRE_CHUNK_ROWS)
            mm_tiles[offset + i0 : offset + i1] = t_src[i0:i1]
            mm_tokens[offset + i0 : offset + i1] = k_src[i0:i1]
        del t_src, k_src
        mean_levels.append(g)
        mean_vecs.append(np.load(os.path.join(tmp_dir, f"L{li:02d}_mean.npy")))
        level_slices[str(g)] = [int(offset), int(offset + cnt)]
        offset += cnt

    mm_tiles.flush()
    mm_tokens.flush()
    del mm_tiles, mm_tokens
    drop_page_cache(tiles_path, tokens_path)

    np.savez(
        os.path.join(out_dir, SAT_MEANS_FILE),
        levels=np.array(mean_levels, dtype=np.float64),
        means=np.stack(mean_vecs, axis=0).astype(np.float32),
    )
    shutil.rmtree(tmp_dir, ignore_errors=True)

    return {
        "total_tiles": int(total_rows),
        "dim": int(dim),
        "encoder": kind,
        "encoder_arch": r0.arch,
        "retrieval_encoder_tag": r0.retrieval_encoder_tag,
        "tokens_centred": bool(pre_centre),
        "spatial_block_m": float(block_m),
        "level_slices": level_slices,
        "levels_used": [float(g) for g in mean_levels],
    }
