"""Tile stores of coarse mode "h_heldout": preprocess/tokens_hh_<variant>_{caevl,cvlad}.npy (N, 1024) float16, rows
aligned with tiles.npy, + hh_<variant>_means.npz (float32 mean row per level, as ClsScorer.prepare) + hh_manifest.json.

Same tile pixels and encoding as the reference stores (coarse-retrieval-explore build_tiles.py + build_external_store.py
at 83b20b4): the tile rendered at its level, 256 px, u8 = rint(img * 255); NO render mask: validity is
caevl.tile_valid (zero regions surviving a 7 x 7 opening), as the reference encoded tiles_u8.npy rows; CAEVL query=False
(Canny 70/200, no blur); one CNN pass gives the CAEVL descriptor and the conv3 map for CNN-VLAD.

Two entry points:
  * code/preprocess with COARSE = "h_heldout": sd/build.embed_tiles renders each tile once and calls Writer.add.
  * encode_rows(): add the stores to an existing preprocess folder (its tiles.npy re-rendered), e.g.
    tools/hheld_build.py for the kratos dev-bbox store.
"""
from __future__ import annotations

import concurrent.futures as cf
import json
import multiprocessing
import os
import time

import numpy as np

from .. import settings
from .caevl import HHEncoder
from .pipeline import MANIFEST, PARTS, level_means, means_file, sha256_file, token_file, weights_paths


def update_manifest(out_dir, variant, entry):
    path = os.path.join(out_dir, MANIFEST)
    man = json.load(open(path)) if os.path.isfile(path) else {}
    man[variant] = entry
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(man, f, indent=1)
    os.replace(tmp, path)


def write_means(out_dir, variant, tiles, tokens=None):
    """hh_<variant>_means.npz from the stored float16 rows (what the retriever reads)."""
    tokens = tokens or {p: np.load(token_file(out_dir, variant, p), mmap_mode="r") for p in PARTS}
    mu = {p: level_means(tiles, tokens[p]) for p in PARTS}
    levels = sorted(mu[PARTS[0]])
    np.savez(means_file(out_dir, variant), levels=np.array(levels, np.float64),
             **{p: np.stack([mu[p][g] for g in levels]) for p in PARTS})


def finish(out_dir, variant, tiles, source, seconds):
    write_means(out_dir, variant, tiles)
    wpath, vdir = weights_paths(variant)
    update_manifest(out_dir, variant, {
        "rows": int(len(tiles)), "weights": os.path.basename(wpath), "weights_sha256": sha256_file(wpath),
        "vlad_dir": os.path.basename(os.path.normpath(vdir)),
        "vlad_sha256": {f: sha256_file(os.path.join(vdir, f)) for f in ("pca.npz", "vladproj.npz", "vocab.npz")},
        "source": source, "seconds": round(seconds, 1), "created": time.strftime("%Y-%m-%d %H:%M:%S")})


class Writer:
    """Encodes uint8 tiles in order and keeps the float16 rows (sd/build.embed_tiles, COARSE "h_heldout")."""

    BATCH = 256          # CNN batch of the reference stores (HHEncoder.encode_tiles)

    def __init__(self, variants, device):
        self.encs = {v: HHEncoder(*weights_paths(v), device) for v in variants}
        self.rows = {v: {p: [] for p in PARTS} for v in variants}
        self.pending = []
        self.t_embed = 0.0

    def _flush(self, final=False):
        n = sum(len(x) for x in self.pending)
        if not n or (n < self.BATCH and not final):
            return
        tiles = np.concatenate(self.pending)
        take = len(tiles) if final else (len(tiles) // self.BATCH) * self.BATCH
        t = time.time()
        for v, enc in self.encs.items():
            c, d = enc.encode_tiles(tiles[:take], self.BATCH)
            self.rows[v]["caevl"].append(c.astype(np.float16))
            self.rows[v]["cvlad"].append(d.astype(np.float16))
        self.t_embed += time.time() - t
        self.pending = [tiles[take:]] if take < len(tiles) else []

    def add(self, tiles_u8):
        self.pending.append(np.asarray(tiles_u8, np.uint8))
        self._flush()

    def save(self, out_dir, tiles, seconds, log=print):
        self._flush(final=True)
        for v in self.encs:
            for p in PARTS:
                arr = np.concatenate(self.rows[v][p]) if self.rows[v][p] else np.zeros((0, 1024), np.float16)
                if len(arr) != len(tiles):
                    raise ValueError(f"h_heldout {v}/{p}: {len(arr)} rows for {len(tiles)} tiles")
                np.save(token_file(out_dir, v, p), arr)
            finish(out_dir, v, tiles, "code/preprocess", seconds)
            log(f"h_heldout store {v}: {len(tiles)} rows (embed {self.t_embed:.0f} s)")


# ------------------------------------------------------------------ re-render an existing tile table
_MAPS = None


def _init(index, map_dir, pre_dir):
    global _MAPS
    import cv2
    cv2.setNumThreads(1)
    from ..mapsrc import MapSet
    _MAPS = MapSet.from_index(index, map_dir, pre_dir)


def render_rows(rows):
    """(k, >=3) tile rows (level, lat, lon, ...) -> (k, 256, 256) uint8 = rint(render * 255), as the reference."""
    T = settings.TILE_PX
    out = np.empty((len(rows), T, T), np.uint8)
    for i, r in enumerate(rows):
        img, _ = _MAPS.render(float(r[1]), float(r[2]), float(r[0]), T, T)
        out[i] = np.rint(img * 255).astype(np.uint8)
    return out


def encode_rows(pre_dir, out_dir, variants, map_dir=None, device="cuda", workers=8, batch=256, log=print,
                limit=None):
    """Render every row of pre_dir/tiles.npy and write the h_heldout stores of `variants` into out_dir
    (resumable: progress in out_dir/hh_progress.json)."""
    with open(os.path.join(pre_dir, "index.json")) as f:
        index = json.load(f)
    tiles = np.load(os.path.join(pre_dir, "tiles.npy"))
    n = len(tiles) if limit is None else min(limit, len(tiles))
    encs = {v: HHEncoder(*weights_paths(v), device) for v in variants}
    os.makedirs(out_dir, exist_ok=True)
    prog_path = os.path.join(out_dir, "hh_progress.json")
    prog = json.load(open(prog_path)) if os.path.isfile(prog_path) else {}
    if prog and (prog.get("variants") != list(variants) or prog.get("n") != n):
        raise ValueError(f"{prog_path}: a different build is in progress ({prog}); remove it to restart")
    start = int(prog.get("done", 0))
    mms = {}
    for v in variants:
        for p in PARTS:
            path = token_file(out_dir, v, p) + ".partial"
            mode = "r+" if start and os.path.isfile(path) else "w+"
            if mode == "w+":
                start = 0
            mms[v, p] = np.lib.format.open_memmap(path, mode=mode, dtype=np.float16, shape=(n, 1024))
    ctx = multiprocessing.get_context("spawn")
    t0, t_enc = time.time(), 0.0
    chunk = 64
    with cf.ProcessPoolExecutor(workers, mp_context=ctx, initializer=_init, initargs=(index, map_dir, pre_dir)) as ex:
        for b in range(start, n, batch):
            stop = min(n, b + batch)
            parts = list(ex.map(render_rows, [tiles[s:min(stop, s + chunk)] for s in range(b, stop, chunk)]))
            u8 = np.concatenate(parts)
            t = time.time()
            for v, enc in encs.items():
                c, d = enc.encode_tiles(u8, Writer.BATCH)
                mms[v, "caevl"][b:stop] = c.astype(np.float16)
                mms[v, "cvlad"][b:stop] = d.astype(np.float16)
            t_enc += time.time() - t
            if (b // batch) % 20 == 0 or stop == n:
                for mm in mms.values():
                    mm.flush()
                with open(prog_path, "w") as f:
                    json.dump({"variants": list(variants), "n": n, "done": stop}, f)
                el = time.time() - t0
                log(f"  {stop}/{n} tiles, {(stop - start) / max(el, 1e-9):.0f}/s (encode {t_enc:.0f} s of {el:.0f} s)")
    for mm in mms.values():
        mm.flush()
    del mms
    for v in variants:
        for p in PARTS:
            os.replace(token_file(out_dir, v, p) + ".partial", token_file(out_dir, v, p))
        finish(out_dir, v, tiles[:n], f"encode_rows({pre_dir})", time.time() - t0)
    if os.path.isfile(prog_path):
        os.remove(prog_path)
    log(f"h_heldout stores {list(variants)}: {n} tiles in {time.time() - t0:.0f} s (encode {t_enc:.0f} s)")
