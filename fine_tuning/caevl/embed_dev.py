#!/usr/bin/env python3
"""Dev only: tile tokens for one retrieval encoder, reusing an existing map pyramid (no rebuild per variant).

    SD_OVERRIDES=variant.json python embed_dev.py BASE_PRE MAP_DIR OUT_PRE [--cache DIR] [--workers 48]

Same tiles and maths as code/preprocess (sd.build.embed_tiles), with the settings of SD_OVERRIDES
(RETRIEVAL_ENCODER, CAEVL_WEIGHTS, TILE_BBOX ...) recorded in OUT_PRE/index.json.
--cache renders the tile grid once, in parallel, and replays it for every later variant with the same
TILE_BBOX / levels / tile size: embed_tiles then only encodes (rendering is ~3 h serial per variant).
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "submission", "code"))
from sd import build, settings  # noqa: E402
from sd.mapsrc import MapSet  # noqa: E402
from sd.models import make_encoder, seed_all  # noqa: E402

CHUNK = 256
_W = {}


def _winit(index, map_dir, pre, cache):
    import cv2
    cv2.setNumThreads(1)  # the pool is the parallelism
    _W["cache"] = cache
    _W["maps"] = MapSet.from_index(index, map_dir, pre)
    _W["img"] = np.load(os.path.join(cache, "img.npy"), mmap_mode="r+")
    _W["msk"] = np.load(os.path.join(cache, "mask.npy"), mmap_mode="r+")


def _wrender(job):
    i0, g, centres = job
    T, kept = settings.TILE_PX, []
    for k, (la, lo) in enumerate(centres):
        im, m = _W["maps"].render(la, lo, g, T, T)
        if m.mean() >= settings.TILE_MIN_VALID:  # embed_tiles' own filter; dropped tiles are replayed as empty
            _W["img"][i0 + k] = np.rint(im * 255).astype(np.uint8)
            _W["msk"][i0 + k] = np.packbits(m, axis=-1)
            kept.append(i0 + k)
    # marker after the writes: a killed worker leaves no marker, so a rerun redoes exactly that chunk
    np.save(os.path.join(_W["cache"], "done", f"{i0}.npy"), np.array(kept, np.int64))
    return len(kept)


class Replay:
    """Stands in for MapSet in embed_tiles: same sources (tile grid), renders read from the cache."""

    def __init__(self, sources, keys, img, msk):
        self.sources, self.img, self.msk = sources, img, msk
        self.at = {(float(g), float(la), float(lo)): i for i, (g, la, lo) in keys}

    def render(self, lat0, lon0, gsd, w, h):
        i = self.at.get((float(gsd), float(lat0), float(lon0)))
        if i is None:
            return np.zeros((h, w), np.float32), np.zeros((h, w), bool)
        valid = np.unpackbits(self.msk[i], axis=-1, count=w).astype(bool)
        return self.img[i].astype(np.float32) / 255, valid


def cached(index, map_dir, pre, maps, cache, workers, log):
    T = settings.TILE_PX
    spec = {"bbox": settings.TILE_BBOX, "levels": list(settings.TILE_GSD_LEVELS), "tile_px": T,
            "stride": settings.TILE_STRIDE_FRACTION, "min_valid": settings.TILE_MIN_VALID,
            "maps": [m["file"] for m in index["maps"]]}
    keys_f = os.path.join(cache, "keys.npz")
    if not os.path.exists(keys_f):
        os.makedirs(os.path.join(cache, "done"), exist_ok=True)
        cent = [(g, la, lo) for g in settings.TILE_GSD_LEVELS for la, lo in build.tile_centres(maps.sources, g)]
        n = len(cent)
        for name, shape in (("img.npy", (n, T, T)), ("mask.npy", (n, T, T // 8))):
            if not os.path.exists(os.path.join(cache, name)):  # resume keeps the chunks already written
                np.lib.format.open_memmap(os.path.join(cache, name), "w+", np.uint8, shape).flush()
        jobs = []  # chunks of one level each
        i = 0
        while i < n:
            g = cent[i][0]
            j = i
            while j < n and j - i < CHUNK and cent[j][0] == g:
                j += 1
            jobs.append((i, g, [(la, lo) for _, la, lo in cent[i:j]]))
            i = j
        done = lambda: {int(f[:-4]) for f in os.listdir(os.path.join(cache, "done"))}  # noqa: E731
        todo = [j for j in jobs if j[0] not in done()]
        log(f"cache: {n} centres, {len(jobs)} chunks, {len(todo)} to render with {workers} workers -> {cache}")
        os.environ.setdefault("GDAL_CACHEMAX", "256")  # MB per worker; GDAL's default is 5% of RAM each
        # ProcessPoolExecutor raises BrokenProcessPool if a worker dies (multiprocessing.Pool hangs forever)
        with ProcessPoolExecutor(workers, initializer=_winit, initargs=(index, map_dir, pre, cache)) as ex:
            for k, _ in enumerate(ex.map(_wrender, todo, chunksize=1)):
                if k % 100 == 0:
                    log(f"  cache {k}/{len(todo)} chunks")
        if done() != {j[0] for j in jobs}:
            raise SystemExit("cache incomplete: rerun to render the missing chunks")
        kept = np.sort(np.concatenate([np.load(os.path.join(cache, "done", f"{j[0]}.npy")) for j in jobs]))
        np.savez(keys_f, cent=np.array(cent, np.float64), kept=kept, spec=json.dumps(spec))
        log(f"cache: {len(kept)}/{n} tiles kept")
    z = np.load(keys_f)
    if json.loads(str(z["spec"])) != spec:
        raise SystemExit(f"cache {cache} was built for {z['spec']}, not {spec}")
    cent, kept = z["cent"], z["kept"]
    img = np.load(os.path.join(cache, "img.npy"), mmap_mode="r")
    msk = np.load(os.path.join(cache, "mask.npy"), mmap_mode="r")
    return Replay(maps.sources, [(i, cent[i]) for i in kept], img, msk)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("base")
    ap.add_argument("map_dir")
    ap.add_argument("out")
    ap.add_argument("--cache")
    ap.add_argument("--workers", type=int, default=48)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if not os.path.exists(os.path.join(a.out, "pyramid")):
        os.symlink(os.path.abspath(os.path.join(a.base, "pyramid")), os.path.join(a.out, "pyramid"))
    with open(os.path.join(a.base, "index.json")) as f:
        index = json.load(f)
    index["settings"] = {k: v for k, v in settings.snapshot().items() if not k.endswith(("_DIR", "_CKPT", "_REPO"))}
    seed_all(settings.SEED)
    log = build.Log(os.path.join(a.out, "preprocess.log"))
    log(f"encoder {settings.RETRIEVAL_ENCODER}, bbox {settings.TILE_BBOX}, levels {settings.TILE_GSD_LEVELS}")
    maps = MapSet.from_index(index, a.map_dir, a.base)
    if a.cache:
        maps = cached(index, a.map_dir, a.base, maps, a.cache, a.workers, log)
    build.embed_tiles(index, maps, make_encoder(), a.out, log)


if __name__ == "__main__":
    main()
