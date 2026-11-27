#!/usr/bin/env python3
"""Build every tile feature store in one pass over tiles_u8.npy (CONTRACTS.md section 3).

    python scripts/build_features.py [--spec configs/store_specs/default.json] [--processed-dir DIR] [--batch 32]
                                     [--limit N] [--device auto]

Global stores are computed with the scorer classes' encode() (ClsScorer, GemScorer, VladScorer), the same code the
queries use. Patch stores use project_patches(patches, PCAModel.load(pca_L{l}), k, pool).
Stores are resumable: FeatureStore.create resumes from progress.json, and the pass starts at the smallest rows_done.
--limit N builds only the first N rows (smoke test); the stores are then left incomplete on purpose.
A spec may add "k_in" and "d_out" to a vlad entry (defaults 256 and 1024, as in VladScorer).
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import sys
import threading
import time
from typing import Callable, Dict, List, Optional

import numpy as np
import torch

CRE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if CRE_ROOT not in sys.path:
    sys.path.insert(0, CRE_ROOT)

from cre import config  # noqa: E402
from cre.index import FeatureStore  # noqa: E402
from cre.pca import PCAModel, project_patches  # noqa: E402
from cre.scorers import ClsScorer, GemScorer, VladScorer  # noqa: E402

KINDS = ("cls", "gem", "vlad", "patch")
POOLS = (1, 2, 4)
GRID_PATCHES = config.TILE_PX // config.DINO_PATCH   # 16 patches per tile side


def _log(msg: str) -> None:
    print(f"[features {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def normalise_spec(s: dict) -> dict:
    """Validate one store spec and fill defaults. Returns a new dict."""
    kind = s.get("kind")
    if kind not in KINDS:
        raise ValueError(f"unknown store kind {kind!r} in {s}")
    out = {"kind": kind, "layer": int(s["layer"])}
    if kind == "vlad":
        out.update(clusters=int(s.get("clusters", 32)), k_in=int(s.get("k_in", 256)),
                   d_out=int(s.get("d_out", 1024)))
        out["name"] = f"vlad_L{out['layer']}_c{out['clusters']}"
    elif kind == "patch":
        out.update(k=int(s["k"]), pool=int(s.get("pool", 1)))
        if out["pool"] not in POOLS:
            raise ValueError(f"pool {out['pool']} not in {POOLS}")
        out["name"] = f"patch_L{out['layer']}_pca{out['k']}_g{GRID_PATCHES // out['pool']}"
    else:
        out["name"] = f"{kind}_L{out['layer']}"
    return out


def load_specs(path: str) -> List[dict]:
    with open(path) as f:
        specs = [normalise_spec(s) for s in json.load(f)]
    names = [s["name"] for s in specs]
    if len(set(names)) != len(names):
        raise ValueError(f"duplicate store names in {path}: {names}")
    return specs


class _Stage:
    """One store: how to turn a batch of extractor outputs into its rows."""

    def __init__(self, spec: dict, models_dir: str):
        self.spec = spec
        self.name = spec["name"]
        self.kind = spec["kind"]
        self.layer = spec["layer"]
        if self.kind == "cls":
            self.scorer = ClsScorer(layer=self.layer)
        elif self.kind == "gem":
            self.scorer = GemScorer(layer=self.layer)
        elif self.kind == "vlad":
            self.scorer = VladScorer(layer=self.layer, clusters=spec["clusters"], k_in=spec["k_in"],
                                     d_out=spec["d_out"], models_dir=models_dir)
        else:
            self.pca = PCAModel.load(os.path.join(models_dir, f"pca_L{self.layer}.npz"))
        self.writer = None
        self.shape: Optional[tuple] = None

    def block(self, cls: torch.Tensor, patches: torch.Tensor) -> np.ndarray:
        if self.kind == "patch":
            out = project_patches(patches, self.pca, self.spec["k"], self.spec["pool"])
            return out.detach().float().cpu().numpy()
        out = self.scorer.encode(cls, patches, None)     # all tile patches valid, as in fit_map_models
        return out.detach().float().cpu().numpy()

    def manifest(self, tiles_sha1: str, priors_sha1: str, dim: int, grid, pool) -> dict:
        s = self.spec
        pca = None
        vlad = None
        if self.kind == "patch":
            pca = {"model": f"pca_L{self.layer}", "k": s["k"]}
        if self.kind == "vlad":
            vlad = {"vocab": f"vocab_L{self.layer}_c{s['clusters']}",
                    "proj": f"vladproj_L{self.layer}_c{s['clusters']}",
                    "k_in": s["k_in"], "d_out": s["d_out"]}
        return {"name": self.name, "kind": self.kind, "layer": self.layer, "dim": int(dim),
                "grid": None if grid is None else [int(grid[0]), int(grid[1])],
                "pca": pca, "pool": pool, "vlad": vlad, "l2": True, "dtype": "float16",
                "tiles_sha1": tiles_sha1, "priors_sha1": priors_sha1}


def _prefetch(tiles_u8, ranges, depth: int = 3):
    """Yield (s, e, contiguous uint8 block) for each (s, e) in ranges, reading on a background thread."""
    done = object()
    q: "queue.Queue" = queue.Queue(maxsize=depth)
    stop = threading.Event()

    def run():
        try:
            for s, e in ranges:
                item = (s, e, np.ascontiguousarray(tiles_u8[s:e]))
                while not stop.is_set():
                    try:
                        q.put(item, timeout=0.1)
                        break
                    except queue.Full:
                        continue
                if stop.is_set():
                    return
            q.put(done)
        except BaseException as ex:  # re-raised in the consumer
            q.put(ex)

    t = threading.Thread(target=run, daemon=True)
    t.start()
    try:
        while True:
            item = q.get()
            if item is done:
                return
            if isinstance(item, BaseException):
                raise item
            yield item
    finally:
        stop.set()


def build_features(processed_dir: str,
                   extractor: Callable,
                   specs: List[dict],
                   batch: int = config.EMBED_BATCH,
                   limit: Optional[int] = None,
                   models_dir: Optional[str] = None,
                   log_every: int = 100) -> Dict[str, str]:
    """Write every store in `specs` (normalised) in one pass. extractor(images_u8, layers) -> {l: (cls, patches)}.
    Returns {store name: "complete" | "partial" | "skipped"}."""
    models_dir = models_dir or os.path.join(processed_dir, config.MODELS_SUBDIR)
    with open(os.path.join(processed_dir, "map_index.json")) as f:
        mi = json.load(f)
    tiles_sha1, priors_sha1 = mi.get("tiles_sha1"), mi.get("priors_sha1")
    if not tiles_sha1 or not priors_sha1:
        raise ValueError("map_index.json lacks tiles_sha1 / priors_sha1")
    tiles_u8 = np.load(os.path.join(processed_dir, "tiles_u8.npy"), mmap_mode="r")
    N = int(tiles_u8.shape[0])
    end = N if limit is None else min(N, int(limit))
    partial = end < N
    if end < 1:
        raise ValueError("nothing to build (limit < 1)")

    status: Dict[str, str] = {}
    stages: List[_Stage] = []
    for spec in specs:
        man = os.path.join(processed_dir, "stores", spec["name"], "manifest.json")
        if os.path.exists(man):
            with open(man) as f:
                if json.load(f).get("complete", False):
                    status[spec["name"]] = "skipped"
                    _log(f"{spec['name']}: already complete, skipped")
                    continue
        stages.append(_Stage(spec, models_dir))
    if not stages:
        return status

    layers = sorted(set(st.layer for st in stages))

    # probe one tile: output shapes of every stage
    probe_cls, probe_patch = _run_extractor(extractor, tiles_u8[0:1], layers)
    for st in stages:
        blk = st.block(probe_cls[st.layer], probe_patch[st.layer])
        grid = None
        pool = None
        if st.kind == "patch":
            grid = (blk.shape[1], blk.shape[2])
            pool = st.spec["pool"]
        st.shape = (N,) + tuple(blk.shape[1:])
        st.manifest_base = st.manifest(tiles_sha1, priors_sha1, blk.shape[-1], grid, pool)
    del probe_cls, probe_patch

    for st in stages:
        st.writer = FeatureStore.create(processed_dir, st.name, st.shape, st.manifest_base)
        _log(f"{st.name}: shape {st.shape}, rows_done {st.writer.rows_done}")
    start = min(st.writer.rows_done for st in stages)
    start = min(start, end)
    ranges = [(s, min(s + batch, end)) for s in range(start, end, batch)]
    total_rows = end - start
    _log(f"building {len(stages)} stores, rows [{start}, {end}) in {len(ranges)} batches, layers {layers}")

    t0 = time.time()
    done_rows = 0
    for bi, (s, e, imgs) in enumerate(_prefetch(tiles_u8, ranges), start=1):
        cls_map, patch_map = _run_extractor(extractor, imgs, layers)
        for st in stages:
            st.writer.write(s, st.block(cls_map[st.layer], patch_map[st.layer]))
        done_rows += e - s
        del cls_map, patch_map
        if bi % log_every == 0 or e == end:
            el = time.time() - t0
            rate = done_rows / max(el, 1e-9)
            eta = (total_rows - done_rows) / max(rate, 1e-9)
            _log(f"batch {bi}/{len(ranges)} rows {e}/{end}: {rate:.1f} rows/s, ETA {eta / 60:.1f} min")

    if partial:
        _log(f"--limit {limit}: built the first {end} of {N} rows. Stores left incomplete on purpose (smoke run).")
        for st in stages:
            status[st.name] = "partial"
    else:
        for st in stages:
            st.writer.close()
            status[st.name] = "complete"
            _log(f"{st.name}: complete")
    _log(f"done in {time.time() - t0:.1f}s")
    return status


def _run_extractor(extractor, imgs, layers):
    """Run the extractor once; returns ({l: cls}, {l: patches}) as torch tensors on the extractor's device."""
    out = extractor(np.asarray(imgs), list(layers))
    cls_map = {l: out[l][0] for l in layers}
    patch_map = {l: out[l][1] for l in layers}
    return cls_map, patch_map


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--processed-dir", default=config.PROCESSED_DIR)
    ap.add_argument("--spec", default=os.path.join(CRE_ROOT, "configs", "store_specs", "default.json"))
    ap.add_argument("--batch", type=int, default=config.EMBED_BATCH)
    ap.add_argument("--limit", type=int, default=None, help="build only the first N rows (smoke run)")
    ap.add_argument("--models-dir", default=None)
    args = ap.parse_args(argv)

    specs = load_specs(args.spec)
    from cre.extract import DinoExtractor  # imported here: needs the DINOv3 weights
    extractor = DinoExtractor(model_dir=config.DINO_DIR, device="auto", dtype=config.DINO_DTYPE)
    status = build_features(args.processed_dir, extractor, specs, batch=args.batch, limit=args.limit,
                            models_dir=args.models_dir)
    _log(f"status: {status}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
