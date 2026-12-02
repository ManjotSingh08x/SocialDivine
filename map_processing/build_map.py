#!/usr/bin/env python3
"""Parallel offline map-processing CLI for end-term Jetson deployment (fine_ret_cascade_integration T8/T9/T10).

Standalone: zero hardcoded dependency on mid-term submission/code/. Point --encoder-dir or --encoder-spec
at any new end-term encoder/weights folder without modifying this toolkit.

Outputs <out_dir>/:
  map/            lossless tiled 256x256 DEFLATE copy of every satellite raster
  pyramid/        power-of-2 uint8 overview memmaps (d4..d256 default; 2-step hierarchical pooling)
  dem/            Copernicus/SRTM DEM tile(s) excluded from satellite indexing
  tiles.npy       (N, 4) float64 [gsd, lat, lon, valid_frac] in 2D spatial blocks (up to 3,000 m AGL)
  tokens.npy      (N, D) float16 L2-normalised, pre-centred coarse retrieval descriptors
  sat_means.npz   per-level mean vectors (float32)
  index.json      self-contained manifest (maps, dem, levels, level_slices, tokens_centred)
  preprocess.log  timed step log
"""
from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time

# Must be set BEFORE importing numpy/cv2/torch so spawned CPU workers don't spawn 32x OpenBLAS/OMP threads each
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from embed import (  # noqa: E402
    DEFAULT_BLOCK_M,
    DEFAULT_LEVELS_3000M,
    DEFAULT_MIN_VALID,
    DEFAULT_STRIDE_FRACTION,
    embed_all_levels,
)
from encoders import CANNY_TILE_THR, TILE_PX  # noqa: E402
from raster_ops import (  # noqa: E402
    DEFAULT_PYRAMID_FACTORS,
    STRETCH_PERCENTILES,
    build_pyramids,
    copy_dems,
    copy_rasters,
    discover_rasters,
)
from verify import verify_artefacts  # noqa: E402


class Log:
    def __init__(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.f = open(path, "a", buffering=1)

    def __call__(self, *args):
        line = time.strftime("%Y-%m-%d %H:%M:%S ") + " ".join(str(a) for a in args)
        print(line, flush=True)
        self.f.write(line + "\n")

    def close(self):
        self.f.close()


def _parse_csv_floats(s):
    return tuple(float(x.strip()) for x in s.split(",") if x.strip())


def _parse_csv_ints(s):
    return tuple(int(x.strip()) for x in s.split(",") if x.strip())


def _dir_bytes(path):
    tot = 0
    for root, _, files in os.walk(path):
        for fn in files:
            p = os.path.join(root, fn)
            if os.path.isfile(p) and not os.path.islink(p):
                tot += os.path.getsize(p)
    return tot


def parse_args(argv=None):
    cpu = os.cpu_count() or 8
    ap = argparse.ArgumentParser(description="Standalone parallel map preprocessing builder for end-term Jetson deployment.")
    ap.add_argument("raw_dir", help="Input directory containing raw satellite GeoTIFFs (and optionally DEMs)")
    ap.add_argument("out_dir", help="Output artefacts directory")
    ap.add_argument(
        "--encoder",
        default="auto",
        choices=("auto", "caevl", "mixvpr", "caevl_dino", "dinov3", "dinov3_canny"),
        help="Coarse retrieval encoder ('auto' detects arch from --weights checkpoint/dir)",
    )
    ap.add_argument("--weights", default=None, help="Path to encoder checkpoint (.pt) or DINOv3 model directory")
    ap.add_argument("--dinov3-dir", default=None, help="DINOv3 base model dir (required for dinov3 / caevl_dino)")
    ap.add_argument(
        "--encoder-dir",
        default=None,
        help="Optional folder containing custom/end-term encoder code (or set env MAP_ENCODER_DIR)",
    )
    ap.add_argument(
        "--encoder-spec",
        default=None,
        help="Custom encoder plugin 'path/to/file.py:factory_fn' or 'pkg.mod:factory_fn' (overrides --encoder)",
    )
    ap.add_argument("--dem-dir", default=None, help="Optional extra directory containing DEM GeoTIFF tile(s)")
    ap.add_argument("--devices", default="auto", help="CUDA devices: 'auto' (all GPUs), 'cuda:0', 'cuda:0,cuda:1', 'cpu'")
    ap.add_argument("--workers", type=int, default=min(16, cpu), help="CPU workers for tile rendering + Canny")
    ap.add_argument("--copy-workers", type=int, default=min(8, cpu), help="CPU workers for DEFLATE map copy")
    ap.add_argument("--pyr-workers", type=int, default=min(8, cpu), help="CPU workers for 2-step pyramid build")
    ap.add_argument("--batch-size", type=int, default=None, help="GPU batch size (default: 256 CAEVL/MixVPR, 128 DINOv3)")
    ap.add_argument("--chunk-size", type=int, default=256, help="Candidate centres per CPU worker task")
    ap.add_argument(
        "--levels",
        default=",".join(str(x) for x in DEFAULT_LEVELS_3000M),
        help="Comma-separated coarse tile GSD levels in m/px (default: 13 levels 0.57..36.0 for up to 3000 m AGL)",
    )
    ap.add_argument(
        "--pyramid-factors",
        default=",".join(str(x) for x in DEFAULT_PYRAMID_FACTORS),
        help="Comma-separated power-of-2 overview pyramid factors (default: 4,8,16,32,64,128,256)",
    )
    ap.add_argument(
        "--block-m",
        type=float,
        default=DEFAULT_BLOCK_M,
        help="2D spatial block size (m) for sorting tiles within each level (0 = disable)",
    )
    ap.add_argument("--bbox", default=None, help="Optional WGS84 bbox 'west,south,east,north' (dev / smoke tests)")
    ap.add_argument("--amp", default=None, choices=("none", "bf16", "fp16"), help="Optional CUDA autocast for CAEVL/MixVPR")
    ap.add_argument("--no-pre-centre", action="store_true", help="Store raw uncentred tokens (legacy layout)")
    ap.add_argument("--no-copy-map", action="store_true", help="Skip lossless DEFLATE copy into <out_dir>/map/")
    ap.add_argument("--skip-verify", action="store_true", help="Skip Stage 4 verification checks")
    return ap.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    raw_dir = os.path.abspath(args.raw_dir)
    out_dir = os.path.abspath(args.out_dir)
    os.makedirs(out_dir, exist_ok=True)
    log = Log(os.path.join(out_dir, "preprocess.log"))

    levels = _parse_csv_floats(args.levels)
    factors = _parse_csv_ints(args.pyramid_factors)
    bbox = _parse_csv_floats(args.bbox) if args.bbox else None
    if bbox is not None and len(bbox) != 4:
        raise SystemExit("--bbox must have 4 comma-separated floats: west,south,east,north")

    t_all = time.time()
    log(f"map_processing start: raw={raw_dir} -> out={out_dir}")
    log(f"  levels ({len(levels)}): {levels}")
    log(f"  pyramid_factors: {factors} | pre_centre={not args.no_pre_centre} | block_m={args.block_m}")

    # Stage 0: Discover satellite rasters and separate DEMs
    sat_files, dem_files = discover_rasters(raw_dir, dem_dir=args.dem_dir)
    if not sat_files:
        raise SystemExit(f"no satellite georeferenced raster found in {raw_dir}")
    log(f"discovered {len(sat_files)} satellite raster(s), {len(dem_files)} DEM tile(s)")
    dem_entries = copy_dems(dem_files, os.path.join(out_dir, "dem"), log=log)

    # Stage 1: Parallel lossless DEFLATE map copy
    t1 = time.time()
    if args.no_copy_map:
        stored_rels = list(sat_files)
        log("stage 1 (map copy): skipped (--no-copy-map)")
    else:
        log(f"stage 1 (map copy): {len(sat_files)} scene(s), workers={args.copy_workers}")
        stored_rels = copy_rasters(sat_files, raw_dir, os.path.join(out_dir, "map"), workers=args.copy_workers, log=log)
    dt_copy = time.time() - t1

    # Stage 2: Parallel 2-step hierarchical uint8 pyramid (always read from uncompressed raw_dir!)
    t2 = time.time()
    log(f"stage 2 (2-step pyramid): {len(sat_files)} scene(s), workers={args.pyr_workers}, reading raw_dir")
    map_entries = build_pyramids(
        sat_files,
        stored_rels,
        raw_dir,
        out_dir,
        factors=factors,
        workers=args.pyr_workers,
        log=log,
    )
    dt_pyr = time.time() - t2

    raw_index = {
        "maps": [
            {"file": raw_rel, "stretch": entry["stretch"], "pyramid": entry["pyramid"]}
            for raw_rel, entry in zip(sat_files, map_entries)
        ]
    }

    # Stage 3: Parallel CPU render + Canny -> GPU batched embedding + streaming pre-centring
    t3 = time.time()
    log(f"stage 3 (embed): workers={args.workers}, devices={args.devices}")
    embed_info = embed_all_levels(
        raw_index=raw_index,
        raw_dir=raw_dir,
        out_dir=out_dir,
        encoder=args.encoder,
        weights=args.weights,
        dinov3_dir=args.dinov3_dir,
        encoder_dir=args.encoder_dir,
        encoder_spec=args.encoder_spec,
        devices=args.devices,
        workers=args.workers,
        batch_size=args.batch_size,
        chunk_size=args.chunk_size,
        levels=levels,
        block_m=args.block_m,
        bbox=bbox,
        pre_centre=not args.no_pre_centre,
        amp=args.amp,
        log=log,
    )
    dt_embed = time.time() - t3

    index = {
        "version": 1,
        "settings": {
            "RETRIEVAL_ENCODER": embed_info["retrieval_encoder_tag"],
            "TILE_PX": TILE_PX,
            "TILE_STRIDE_FRACTION": DEFAULT_STRIDE_FRACTION,
            "TILE_MIN_VALID": DEFAULT_MIN_VALID,
            "TILE_GSD_LEVELS": list(levels),
            "PYRAMID_FACTORS": list(factors),
            "STRETCH_PERCENTILES": list(STRETCH_PERCENTILES),
            "CAEVL_CANNY_TILE": list(CANNY_TILE_THR),
            "CENTRE_DESCRIPTORS": True,
        },
        "maps": map_entries,
        "dem": dem_entries,
        "levels": list(levels),
        "tile_px": TILE_PX,
        "stride_fraction": DEFAULT_STRIDE_FRACTION,
        "tokens_centred": embed_info["tokens_centred"],
        "spatial_block_m": embed_info["spatial_block_m"],
        "level_slices": embed_info["level_slices"],
        "builder": {
            "tool": "map_processing/build_map.py",
            "encoder": embed_info["encoder"],
            "encoder_arch": embed_info["encoder_arch"],
            "encoder_dir": args.encoder_dir,
            "encoder_spec": args.encoder_spec,
            "weights": os.path.basename(args.weights) if args.weights else None,
            "copy_map": not args.no_copy_map,
            "total_tiles": embed_info["total_tiles"],
            "dim": embed_info["dim"],
        },
    }
    with open(os.path.join(out_dir, "index.json") + ".part", "w") as f:
        json.dump(index, f, indent=1)
    os.replace(os.path.join(out_dir, "index.json") + ".part", os.path.join(out_dir, "index.json"))

    # Stage 4: Verification
    dt_ver = 0.0
    if not args.skip_verify:
        t4 = time.time()
        log("stage 4 (verify): checking lossless copy, pyramids, and tokens")
        verify_artefacts(raw_dir if not args.no_copy_map else None, out_dir, log=log)
        dt_ver = time.time() - t4

    tot_s = time.time() - t_all
    rss_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
    out_gib = _dir_bytes(out_dir) / 2**30
    log(
        f"DONE in {tot_s:.1f} s (copy {dt_copy:.1f}s | pyr {dt_pyr:.1f}s | embed {dt_embed:.1f}s | verify {dt_ver:.1f}s) "
        f"| tiles={embed_info['total_tiles']:,} | output={out_gib:.2f} GiB | main_max_rss={rss_gb:.2f} GiB"
    )
    log.close()


if __name__ == "__main__":
    main()
