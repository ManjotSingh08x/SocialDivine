#!/usr/bin/env python3
"""Fit VLAD over a CAEVL conv map on MAP TILES ONLY (drone frames are never read).

    fit_caevl_vlad.py --weights CKPT --layer 4 --clusters 32 [--k-in 128] [--d-out 1024] [--n-sample 20000]
                      [--cells-per-tile 64] [--processed-dir DIR] [--device cuda] [--force]

Sample: --n-sample tiles stratified by level (fit_map_models.stratified_sample, seed config.SEED).
Pass A  CovAccumulator over the valid cells of the conv map -> pca.npz (whitening to k_in).
Pass B  PCA-whitened k_in, L2, up to --cells-per-tile random valid cells per tile -> spherical_kmeans -> vocab.npz.
Pass C  raw_vlad of every sample tile -> CovAccumulator -> vladproj.npz (d_out).
Output: models/<checkpoint>_conv<layer>_c<clusters>/{pca,vocab,vladproj}.npz + vlad.json. Encode with
build_external_store.py --encoder caevl_vlad --vlad-dir <that folder>.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
CRE_ROOT = os.path.dirname(HERE)
for p in (CRE_ROOT, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

from cre import config  # noqa: E402
from cre.ext.caevl import CONV_LAYERS, CaevlNet, CaevlVladNet, tile_valid, vlad_model_dir  # noqa: E402
from cre.index import TileIndex  # noqa: E402
from cre.pca import CovAccumulator  # noqa: E402
from cre.scorers.vlad import _l2, raw_vlad, spherical_kmeans  # noqa: E402
from fit_map_models import stratified_sample  # noqa: E402


def _log(msg):
    print(f"[caevl-vlad {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def fit(processed_dir, weights, layer, clusters, k_in=128, d_out=1024, n_sample=20000, cells_per_tile=64,
        batch=128, device="cuda", force=False, models_dir=None):
    if layer not in CONV_LAYERS:
        raise ValueError(f"layer must be one of {CONV_LAYERS}")
    models_dir = models_dir or os.path.join(processed_dir, config.MODELS_SUBDIR)
    out = vlad_model_dir(models_dir, weights, layer, clusters)
    if os.path.exists(os.path.join(out, "vlad.json")) and not force:
        _log(f"{out}: exists, skipped")
        return out
    os.makedirs(out, exist_ok=True)
    net = CaevlNet(weights, device)
    tiles_u8 = np.load(os.path.join(processed_dir, "tiles_u8.npy"), mmap_mode="r")
    index = TileIndex(processed_dir)
    rows = stratified_sample(index.level, n_sample, config.SEED)
    _log(f"{len(rows)} sample tiles, conv{layer}, C={clusters}, k_in={k_in}, d_out={d_out}")

    def maps():
        for s in range(0, len(rows), batch):
            imgs = np.ascontiguousarray(tiles_u8[rows[s:s + batch]])
            valid = [tile_valid(t) for t in imgs]
            m = net.conv_maps(imgs, valid, query=False, layer=layer)        # (B, h, w, C)
            cv = CaevlVladNet.cell_valid(np.stack(valid), m.shape[1])       # (B, h, w)
            yield m, torch.from_numpy(cv).to(m.device)

    # pass A: PCA of the conv cells
    acc = None
    for m, cv in maps():
        x = m[cv]
        if acc is None:
            acc = CovAccumulator(m.shape[-1], device=str(m.device))
        acc.update(x)
    pca = acc.finalize(m.shape[-1])
    pca.save(os.path.join(out, "pca.npz"))
    _log(f"pass A: pca dim {m.shape[-1]} from {acc.n} cells")

    # pass B: vocabulary
    gen = torch.Generator().manual_seed(config.SEED)
    pts = []
    for m, cv in maps():
        B, h, w, C = m.shape
        x = _l2(torch.as_tensor(pca.transform(m, k_in, whiten=True), dtype=torch.float32)).reshape(B, h * w, k_in)
        v = cv.reshape(B, h * w).cpu()
        for i in range(B):
            idx = torch.nonzero(v[i]).flatten()
            if idx.numel() > cells_per_tile:
                idx = idx[torch.randperm(idx.numel(), generator=gen)[:cells_per_tile]]
            pts.append(x[i, idx.to(x.device)].cpu())
    X = torch.cat(pts).to(m.device)
    cent = spherical_kmeans(X, clusters, seed=config.SEED)
    np.savez(os.path.join(out, "vocab.npz"), centroids=cent.cpu().numpy().astype(np.float32))
    _log(f"pass B: vocab from {X.shape[0]} cells")
    del X, pts

    # pass C: projection of the raw VLAD vectors
    vacc = CovAccumulator(clusters * k_in, device="cpu")
    for m, cv in maps():
        B, h, w, C = m.shape
        x = _l2(torch.as_tensor(pca.transform(m, k_in, whiten=True), dtype=torch.float32)).reshape(B, h * w, k_in)
        vacc.update(raw_vlad(x, cv.reshape(B, h * w), cent).cpu())
    kmax = min(d_out, clusters * k_in, vacc.n - 1)
    vacc.finalize(kmax).save(os.path.join(out, "vladproj.npz"))
    meta = {"weights": os.path.abspath(weights), "layer": layer, "clusters": clusters, "k_in": k_in,
            "d_out": kmax, "n_sample": int(len(rows)), "cells_per_tile": cells_per_tile, "seed": config.SEED}
    with open(os.path.join(out, "vlad.json"), "w") as f:
        json.dump(meta, f, indent=1)
    _log(f"pass C: vladproj {clusters * k_in} -> {kmax}; wrote {out}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--layer", type=int, default=4)
    ap.add_argument("--clusters", type=int, default=32)
    ap.add_argument("--k-in", type=int, default=128)
    ap.add_argument("--d-out", type=int, default=1024)
    ap.add_argument("--n-sample", type=int, default=20000)
    ap.add_argument("--cells-per-tile", type=int, default=64)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--processed-dir", default=config.PROCESSED_DIR)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    print(fit(a.processed_dir, a.weights, a.layer, a.clusters, a.k_in, a.d_out, a.n_sample, a.cells_per_tile,
              a.batch, a.device, a.force))


if __name__ == "__main__":
    main()
