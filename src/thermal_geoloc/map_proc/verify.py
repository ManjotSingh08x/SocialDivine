#!/usr/bin/env python3
"""Verification and parity checks for preprocessed reference map artefacts."""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import rasterio
from rasterio.windows import Window


def verify_artefacts(raw_dir, out_dir, n_windows=4, win_px=256, log=print):
    """Validate index.json, lossless map/*.tif copy, pyramids, tiles.npy, and tokens.npy."""
    idx_path = os.path.join(out_dir, "index.json")
    assert os.path.isfile(idx_path), f"missing {idx_path}"
    with open(idx_path) as f:
        index = json.load(f)

    # 1. Check lossless map copy on random windows (if raw_dir provided and map/ exists)
    map_dir = os.path.join(out_dir, "map")
    if raw_dir and os.path.isdir(map_dir):
        rng = np.random.default_rng(0)
        for m in index["maps"]:
            dst = os.path.join(map_dir, m["file"])
            assert os.path.isfile(dst), f"missing compressed raster {dst}"
            # Match raw file by stem (raw may have been .tif/.jp2/etc.)
            stem = os.path.splitext(m["file"])[0]
            raw_candidates = [os.path.join(raw_dir, stem + ext) for ext in (".tif", ".tiff", ".TIF", ".TIFF", ".jp2", ".vrt")]
            src = next((p for p in raw_candidates if os.path.isfile(p)), None)
            with rasterio.open(dst) as d:
                # rasterio reports tiled=False when one block spans the whole width (maps no wider than one tile)
                assert d.profile.get("tiled") or d.width <= d.block_shapes[0][1], f"{dst} is not internally tiled"
                assert d.compression is not None, f"{dst} is not compressed"
                if src:
                    with rasterio.open(src) as s:
                        assert (d.width, d.height, d.count, d.dtypes) == (s.width, s.height, s.count, s.dtypes)
                        assert d.crs == s.crs and d.transform == s.transform
                        wh = min(win_px, s.height)
                        ww = min(win_px, s.width)
                        for _ in range(n_windows):
                            r0 = int(rng.integers(0, max(1, s.height - wh + 1)))
                            c0 = int(rng.integers(0, max(1, s.width - ww + 1)))
                            w = Window(c0, r0, ww, wh)
                            diff = int(np.count_nonzero(s.read(window=w) != d.read(window=w)))
                            assert diff == 0, f"lossless mismatch ({diff} px) in {dst} at ({r0},{c0})"
        log(f"  verify map copy: {len(index['maps'])} raster(s), 0 pixel diffs")

    # 2. Check pyramids
    pyr_count = 0
    for m in index["maps"]:
        for f_str, rel_p in m["pyramid"].items():
            p = os.path.join(out_dir, rel_p)
            assert os.path.isfile(p), f"missing pyramid {p}"
            arr = np.load(p, mmap_mode="r")
            assert arr.dtype == np.uint8 and arr.ndim == 2
            pyr_count += 1
    log(f"  verify pyramids: {pyr_count} uint8 memmap(s) OK")

    # 3. Check DEMs (if recorded)
    for d_ent in index.get("dem", []):
        dp = os.path.join(out_dir, d_ent["file"])
        assert os.path.isfile(dp), f"missing DEM {dp}"

    # 4. Check tiles.npy, tokens.npy, sat_means.npz (chunked so RAM stays tiny even at 3.8M rows)
    tiles = np.load(os.path.join(out_dir, "tiles.npy"), mmap_mode="r")
    tokens = np.load(os.path.join(out_dir, "tokens.npy"), mmap_mode="r")
    assert tiles.ndim == 2 and tiles.shape[1] == 4 and tiles.dtype == np.float64
    assert tokens.ndim == 2 and tokens.dtype == np.float16
    assert len(tiles) == len(tokens) and len(tiles) > 0, f"row mismatch: {tiles.shape} vs {tokens.shape}"

    n = len(tokens)
    max_norm_err = 0.0
    for i0 in range(0, n, 65536):
        blk = np.asarray(tokens[i0 : i0 + 65536], dtype=np.float32)
        assert np.isfinite(blk).all(), f"non-finite tokens in rows {i0}:{i0 + len(blk)}"
        norms = np.linalg.norm(blk, axis=1)
        max_norm_err = max(max_norm_err, float(np.max(np.abs(norms - 1.0))))
    assert max_norm_err < 0.02, f"tokens not unit-normalized (max |norm-1| = {max_norm_err:.4f})"

    sat_means = np.load(os.path.join(out_dir, "sat_means.npz"))
    assert len(sat_means["levels"]) > 0 and sat_means["means"].shape[1] == tokens.shape[1]
    assert np.isfinite(sat_means["means"]).all()

    centred = bool(index.get("tokens_centred", False))
    log(
        f"  verify tokens: {n:,} x {tokens.shape[1]} float16, finite=True, "
        f"max|norm-1|={max_norm_err:.4f}, tokens_centred={centred}"
    )
    return True


def main():
    ap = argparse.ArgumentParser(description="Verify preprocessed reference map artefacts.")
    ap.add_argument("out_dir", help="Preprocessed reference artefacts directory")
    ap.add_argument("--raw-dir", default=None, help="Optional raw map dir to verify lossless map copy")
    ap.add_argument("--windows", type=int, default=4, help="Random windows per raster for lossless check")
    args = ap.parse_args()
    verify_artefacts(args.raw_dir, args.out_dir, n_windows=args.windows)


if __name__ == "__main__":
    main()
