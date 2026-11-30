#!/usr/bin/env python3
"""Fit the map-side models (CONTRACTS.md section 4) on MAP TILES ONLY. Drone frames are never read.

    python scripts/fit_map_models.py [--processed-dir DIR] [--n-sample 8000] [--layers 12 16 20 24]
                                     [--vlad-layers 20 24] [--clusters 32] [--patches-per-tile 48] [--force]

Sample: --n-sample tiles, stratified by tile level (equal quota per level, capped by availability, remainder
to the levels with more tiles), seeded with config.SEED, rows sorted.

Pass A  per layer: CovAccumulator over all patch tokens of the sample -> pca_L{l}.npz (kmax = --kmax-pca).
Pass B  per VLAD layer: project_patches(k=k_in, pool=1), random --patches-per-tile patches per tile (seeded torch
        generator), spherical_kmeans per cluster count -> vocab_L{l}_c{C}.npz (centroids).
Pass C  per (VLAD layer, C): raw_vlad of every sample tile -> CovAccumulator (float64) -> vladproj_L{l}_c{C}.npz
        (kmax = --vlad-kmax).
Each pass streams tiles_u8 in batches of --batch through one extractor forward per batch.
Outputs that already exist are skipped unless --force. models/fit_manifest.json records the run.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
import torch

CRE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if CRE_ROOT not in sys.path:
    sys.path.insert(0, CRE_ROOT)

from cre import config  # noqa: E402
from cre.pca import CovAccumulator, PCAModel, project_patches  # noqa: E402
from cre.scorers import raw_vlad, spherical_kmeans  # noqa: E402


def _log(msg: str) -> None:
    print(f"[fit {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def resolve_device(device: str) -> str:
    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return device


def stratified_sample(levels: np.ndarray, n: int, seed: int) -> np.ndarray:
    """levels (N,) tile level per row -> sorted int64 rows, n of them (or all, if fewer exist).

    Equal quota per level, capped by availability; the remaining quota is spread over the levels that still have
    tiles left, largest availability first (ties: level order)."""
    levels = np.asarray(levels, np.float64)
    uniq = sorted(set(float(g) for g in levels))
    rows_by = {g: np.flatnonzero(np.isclose(levels, g)) for g in uniq}
    avail = {g: len(rows_by[g]) for g in uniq}
    alloc = {g: 0 for g in uniq}
    remaining = min(int(n), int(sum(avail.values())))
    open_ = [g for g in uniq if avail[g] > 0]
    while remaining > 0 and open_:
        share = remaining // len(open_)
        if share == 0:
            break
        nxt = []
        for g in open_:
            take = min(share, avail[g] - alloc[g])
            alloc[g] += take
            remaining -= take
            if alloc[g] < avail[g]:
                nxt.append(g)
        open_ = nxt
    if remaining > 0:
        cand = [g for g in uniq if alloc[g] < avail[g]]
        cand.sort(key=lambda g: (-avail[g], uniq.index(g)))
        for g in cand[:remaining]:
            alloc[g] += 1
        remaining = 0
    rng = np.random.default_rng(seed)
    picked = []
    for g in uniq:
        if alloc[g] > 0:
            picked.append(rng.choice(rows_by[g], size=alloc[g], replace=False))
    if not picked:
        return np.zeros(0, np.int64)
    return np.sort(np.concatenate(picked)).astype(np.int64)


def _batches(rows: np.ndarray, batch: int):
    for s in range(0, len(rows), batch):
        yield rows[s:s + batch]


def _read_tiles(tiles_u8: np.ndarray, rows: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(tiles_u8[rows])  # rows are sorted: sequential-ish mmap read


def _outputs_exist(paths: Sequence[str]) -> bool:
    return all(os.path.exists(p) for p in paths)


def fit_map_models(processed_dir: str,
                   extractor: Callable,
                   n_sample: int = 8000,
                   layers: Sequence[int] = config.CACHE_LAYERS,
                   vlad_layers: Sequence[int] = (20, 24),
                   clusters: Sequence[int] = (32,),
                   patches_per_tile: int = 48,
                   batch: int = config.EMBED_BATCH,
                   force: bool = False,
                   kmax_pca: int = 256,
                   k_in: int = 256,
                   vlad_kmax: int = 1024,
                   kmeans_iters: int = 30,
                   seed: int = config.SEED,
                   device: str = "auto",
                   models_dir: Optional[str] = None) -> Dict[str, object]:
    """Fit and save every map model. `extractor(images_u8 (B,H,W) uint8, layers) -> {l: (cls, patches)}` (torch).
    Returns the manifest dict (also written to models/fit_manifest.json)."""
    layers = sorted(set(int(l) for l in layers))
    vlad_layers = sorted(set(int(l) for l in vlad_layers))
    clusters = sorted(set(int(c) for c in clusters))
    if not set(vlad_layers) <= set(layers):
        raise ValueError(f"vlad layers {vlad_layers} must be a subset of layers {layers}")
    dev = resolve_device(device)
    models_dir = models_dir or os.path.join(processed_dir, config.MODELS_SUBDIR)
    os.makedirs(models_dir, exist_ok=True)

    def mp(name: str) -> str:
        return os.path.join(models_dir, name)

    with open(os.path.join(processed_dir, "map_index.json")) as f:
        map_index = json.load(f)
    tiles = np.load(os.path.join(processed_dir, "tiles.npy"), mmap_mode="r")
    tiles_u8 = np.load(os.path.join(processed_dir, "tiles_u8.npy"), mmap_mode="r")
    if tiles_u8.shape[0] != tiles.shape[0]:
        raise ValueError("tiles_u8 and tiles.npy disagree on N")

    rows = stratified_sample(np.asarray(tiles[:, 0]), n_sample, seed)
    if len(rows) < 2:
        raise ValueError("too few sample tiles to fit")
    sample_sha1 = hashlib.sha1(rows.astype(np.int64).tobytes()).hexdigest()
    levels_count = {str(g): int(np.sum(np.isclose(np.asarray(tiles[rows, 0]), g)))
                    for g in sorted(set(float(x) for x in tiles[rows, 0]))}
    _log(f"sample: {len(rows)} tiles, per level {levels_count}, device {dev}")

    times: Dict[str, float] = {}
    t_all = time.time()

    # ---------------- pass A: PCA per layer ----------------
    pca_todo = [l for l in layers if force or not os.path.exists(mp(f"pca_L{l}.npz"))]
    pcas: Dict[int, PCAModel] = {}
    for l in layers:
        if l not in pca_todo:
            pcas[l] = PCAModel.load(mp(f"pca_L{l}.npz"))
    if pca_todo:
        t0 = time.time()
        accs: Dict[int, CovAccumulator] = {}
        for b in _batches(rows, batch):
            cls_out = extractor(_read_tiles(tiles_u8, b), pca_todo)
            for l in pca_todo:
                p = cls_out[l][1]
                if l not in accs:
                    accs[l] = CovAccumulator(p.shape[-1], device=dev)
                accs[l].update(p.to(dev).reshape(-1, p.shape[-1]))
            del cls_out
        for l in pca_todo:
            pca = accs[l].finalize(kmax=kmax_pca)
            pca.save(mp(f"pca_L{l}.npz"))
            pcas[l] = pca
            _log(f"pass A: pca_L{l} n={pca.n} dim={pca.mean.shape[0]} kmax={kmax_pca}")
        times["pass_a_s"] = round(time.time() - t0, 3)
    else:
        _log("pass A: all PCA models exist, skipped")

    # ---------------- pass B: vocabularies ----------------
    vocab_todo = [(l, c) for l in vlad_layers for c in clusters
                  if force or not os.path.exists(mp(f"vocab_L{l}_c{c}.npz"))]
    if vocab_todo:
        t0 = time.time()
        b_layers = sorted(set(l for l, _ in vocab_todo))
        gen = torch.Generator().manual_seed(int(seed))
        samples: Dict[int, List[torch.Tensor]] = {l: [] for l in b_layers}
        for b in _batches(rows, batch):
            cls_out = extractor(_read_tiles(tiles_u8, b), b_layers)
            for l in b_layers:
                p = cls_out[l][1].to(dev)                      # (B, h, w, D)
                proj = project_patches(p, pcas[l], k_in, 1)    # (B, h, w, k_in), L2 per patch
                B = proj.shape[0]
                flat = proj.reshape(B, -1, k_in)
                P = flat.shape[1]
                if patches_per_tile > P:
                    raise ValueError(f"patches_per_tile {patches_per_tile} > {P} patches per tile")
                keys = torch.rand((B, P), generator=gen)
                idx = keys.argsort(dim=1)[:, :patches_per_tile].to(dev)
                sel = flat.gather(1, idx.unsqueeze(-1).expand(-1, -1, k_in))
                samples[l].append(sel.reshape(-1, k_in).cpu())
            del cls_out
        for l in b_layers:
            X = torch.cat(samples[l], 0)
            samples[l] = []
            for c in clusters:
                if (l, c) not in vocab_todo:
                    continue
                t1 = time.time()
                cent = spherical_kmeans(X.to(dev), c, iters=kmeans_iters, seed=seed).cpu().numpy()
                np.savez(mp(f"vocab_L{l}_c{c}.npz"), centroids=cent.astype(np.float32),
                         n_points=np.int64(X.shape[0]))
                _log(f"pass B: vocab_L{l}_c{c} from {X.shape[0]} points in {time.time() - t1:.1f}s")
            del X
        times["pass_b_s"] = round(time.time() - t0, 3)
    else:
        _log("pass B: all vocabularies exist, skipped")

    # ---------------- pass C: VLAD projections ----------------
    proj_todo = [(l, c) for l in vlad_layers for c in clusters
                 if force or not os.path.exists(mp(f"vladproj_L{l}_c{c}.npz"))]
    if proj_todo:
        t0 = time.time()
        c_layers = sorted(set(l for l, _ in proj_todo))
        vocabs = {}
        for l, c in proj_todo:
            with np.load(mp(f"vocab_L{l}_c{c}.npz")) as z:
                vocabs[(l, c)] = torch.from_numpy(np.asarray(z["centroids"], np.float32)).to(dev)
        accs2: Dict[tuple, CovAccumulator] = {}
        for key in proj_todo:
            accs2[key] = CovAccumulator(key[1] * k_in, device=dev)
        for b in _batches(rows, batch):
            cls_out = extractor(_read_tiles(tiles_u8, b), c_layers)
            for l in c_layers:
                p = cls_out[l][1].to(dev)
                proj = project_patches(p, pcas[l], k_in, 1)    # all patches valid
                B = proj.shape[0]
                flat = proj.reshape(B, -1, k_in)
                for (ll, c) in proj_todo:
                    if ll != l:
                        continue
                    v = raw_vlad(flat, None, vocabs[(ll, c)])   # (B, C*k_in), L2-normalised
                    accs2[(ll, c)].update(v)
            del cls_out
        for (l, c) in proj_todo:
            vp = accs2[(l, c)].finalize(kmax=vlad_kmax)
            vp.save(mp(f"vladproj_L{l}_c{c}.npz"))
            _log(f"pass C: vladproj_L{l}_c{c} dim={c * k_in} kmax={vlad_kmax} n={vp.n}")
        del accs2, vocabs
        times["pass_c_s"] = round(time.time() - t0, 3)
    else:
        _log("pass C: all VLAD projections exist, skipped")

    times["total_s"] = round(time.time() - t_all, 3)
    manifest = {
        "sample_rows_sha1": sample_sha1,
        "sample_rows": [int(r) for r in rows],
        "sample_levels": levels_count,
        "layers": layers,
        "vlad_layers": vlad_layers,
        "clusters": clusters,
        "n_sample": int(len(rows)),
        "patches_per_tile": int(patches_per_tile),
        "kmax_pca": int(kmax_pca),
        "k_in": int(k_in),
        "vlad_kmax": int(vlad_kmax),
        "seed": int(seed),
        "tiles_sha1": map_index.get("tiles_sha1"),
        "priors_sha1": map_index.get("priors_sha1"),
        "times": times,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    with open(mp("fit_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=1)
    _log(f"done in {times['total_s']:.1f}s; manifest {mp('fit_manifest.json')}")
    return manifest


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--processed-dir", default=config.PROCESSED_DIR)
    ap.add_argument("--n-sample", type=int, default=8000)
    ap.add_argument("--layers", type=int, nargs="+", default=list(config.CACHE_LAYERS))
    ap.add_argument("--vlad-layers", type=int, nargs="+", default=[20, 24])
    ap.add_argument("--clusters", type=int, nargs="+", default=[32])
    ap.add_argument("--patches-per-tile", type=int, default=48)
    ap.add_argument("--batch", type=int, default=config.EMBED_BATCH)
    ap.add_argument("--kmax-pca", type=int, default=256)
    ap.add_argument("--k-in", type=int, default=256)
    ap.add_argument("--vlad-kmax", type=int, default=1024)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--force", action="store_true", help="recompute outputs that already exist")
    args = ap.parse_args(argv)

    from cre.extract import DinoExtractor  # imported here: needs the DINOv3 weights
    extractor = DinoExtractor(model_dir=config.DINO_DIR, device="auto", dtype=config.DINO_DTYPE)
    fit_map_models(args.processed_dir, extractor, n_sample=args.n_sample, layers=args.layers,
                   vlad_layers=args.vlad_layers, clusters=args.clusters,
                   patches_per_tile=args.patches_per_tile, batch=args.batch, force=args.force,
                   kmax_pca=args.kmax_pca, k_in=args.k_in, vlad_kmax=args.vlad_kmax, device=args.device)
    return 0


if __name__ == "__main__":
    sys.exit(main())
