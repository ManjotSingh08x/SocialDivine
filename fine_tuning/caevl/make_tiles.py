#!/usr/bin/env python3
"""Render random satellite training tiles for CAEVL (satellite only: no UAV image is read).

    python make_tiles.py PRE_DIR MAP_DIR OUT_DIR --n 130000 [--frames metadata.csv] [--workers 16]

PRE_DIR holds index.json + pyramid from submission sd.build.build_maps. Each tile is a fully valid RENDER_PX
square, north-up on the submission's metric grid (sd/mapsrc.py), at a random TILE_GSD_LEVELS level and a
uniformly random position inside the maps. Writes OUT_DIR/tiles.u8 (N x RENDER_PX x RENDER_PX memmap) and
OUT_DIR/meta.npz (level, lat, lon, dist_km = distance to the nearest --frames ground truth, the tile's extent
included). A tile with dist_km > 0 does not overlap any frame's search disk (held-out training uses only those).
"""
import argparse
import csv
import math
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "submission", "code"))
from sd import geo, settings  # noqa: E402
from sd.mapsrc import MapSet, load_index  # noqa: E402

RENDER_PX = 512  # view 2 (rotated, scaled, shifted) and view 1 both fit inside; see train.py augment()
SEARCH_DISK_M = settings.SEARCH_RADIUS_M + settings.SEARCH_MARGIN_M + 2000.0  # + footprint centre offset at 2 km AGL

_maps = None


def _init(pre, map_dir):
    global _maps
    import cv2
    cv2.setNumThreads(1)  # the pool is the parallelism
    _maps = MapSet.from_index(load_index(pre), map_dir, pre)


def _render(job):
    seed, g = job
    rng = np.random.default_rng(seed)
    w, s, e, n = (min(m.bounds_wgs84[0] for m in _maps.sources), min(m.bounds_wgs84[1] for m in _maps.sources),
                  max(m.bounds_wgs84[2] for m in _maps.sources), max(m.bounds_wgs84[3] for m in _maps.sources))
    for _ in range(50):  # rejection sampling of fully valid positions
        lat, lon = rng.uniform(s, n), rng.uniform(w, e)
        img, valid = _maps.render(lat, lon, g, RENDER_PX, RENDER_PX)
        if valid.all():
            return g, lat, lon, np.rint(img * 255).astype(np.uint8)
    return None


def frame_distance_km(lat, lon, g, frames):
    """Distance from the tile's extent to the nearest frame's search disk, km (<= 0: overlaps it)."""
    if not len(frames):
        return np.full(len(lat), np.inf)
    out = np.empty(len(lat))
    for i in range(len(lat)):
        e, n = geo.approx_offsets_m(frames[:, 0], frames[:, 1], lat[i], lon[i])
        out[i] = (np.sqrt(e * e + n * n).min() - SEARCH_DISK_M - RENDER_PX * g[i] / math.sqrt(2)) / 1000
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pre")
    ap.add_argument("map_dir")
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=130000)
    ap.add_argument("--frames", help="metadata.csv whose ground truths define the held-out zone")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    levels = rng.choice(np.array(settings.TILE_GSD_LEVELS), a.n)
    jobs = [(a.seed * 10_000_000 + i, float(g)) for i, g in enumerate(levels)]
    tiles = np.lib.format.open_memmap(os.path.join(a.out, "tiles.npy"), "w+", np.uint8, (a.n, RENDER_PX, RENDER_PX))
    meta = np.full((a.n, 3), np.nan)
    with Pool(a.workers, _init, (a.pre, a.map_dir)) as pool:
        for i, r in enumerate(pool.imap(_render, jobs, chunksize=64)):
            if r is not None:
                meta[i] = r[:3]
                tiles[i] = r[3]
            if i % 5000 == 0:
                print(f"{i}/{a.n}", flush=True)
    tiles.flush()
    ok = ~np.isnan(meta[:, 0])
    frames = np.zeros((0, 2))
    if a.frames:
        with open(a.frames, newline="") as f:
            frames = np.array([(float(r["lat_gtruth"]), float(r["lon_gtruth"])) for r in csv.DictReader(f)])
    dist = frame_distance_km(meta[:, 1], meta[:, 2], meta[:, 0], frames)
    np.savez(os.path.join(a.out, "meta.npz"), level=meta[:, 0], lat=meta[:, 1], lon=meta[:, 2], dist_km=dist, ok=ok,
             render_px=RENDER_PX)
    print(f"{ok.sum()}/{a.n} tiles rendered, {(ok & (dist > 0)).sum()} outside every frame's search disk")


if __name__ == "__main__":
    main()
