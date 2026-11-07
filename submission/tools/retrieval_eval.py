#!/usr/bin/env python3
"""Retrieval-only evaluation of one or more preprocess/ outputs (dev set with ground truth).

    SD_MODELS=... SD_MAP=... python3 retrieval_eval.py DATASET_DIR NAME=PRE_DIR[:MODEL_DIR] [NAME=...] [--n 100]

For each query: the tile level chosen like the solution (closest to the preview GSD), the tiles inside the
search radius of lat_sc/lon_sc, and the rank of the "right" tile = the one nearest to the true footprint
centre (it is within half a stride of it). Reports recall@1/8/32 and the median rank per variant, with the
same queries for all variants. MODEL_DIR is the DINOv3 folder that made PRE_DIR (default SD_MODELS/dinov3).
NAME=PRE_DIR[:MODEL_DIR][@DTYPE]: DTYPE (bf16 | fp32 | fp16) is the query encoder precision, which must match the
one PRE_DIR was built with (default settings.DINO_DTYPE). --ranks FILE also writes every query's rank per variant
(for paired comparisons).
"""
import argparse
import csv
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
from sd import geo, settings  # noqa: E402
from sd.models import DinoEncoder  # noqa: E402
from sd.query import prepare  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset")
    ap.add_argument("variants", nargs="+")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--out", default="retrieval_eval.csv")
    ap.add_argument("--ranks", help="also write filename,variant,rank per query")
    a = ap.parse_args()
    meta_path = os.path.join(a.dataset, "metadata.csv")
    if not os.path.isfile(meta_path):
        meta_path = os.path.join(a.dataset, "images", "metadata.csv")
    with open(meta_path, newline="") as f:
        rows = list(csv.DictReader(f))
    rows = rows[:: max(1, len(rows) // a.n)][: a.n]
    queries = []
    for r in rows:
        q = prepare(r, os.path.join(a.dataset, "images", r["filename"]))
        ce, cn = q["centre_offset_m"]
        fc = geo.local_to_latlon(ce, cn, float(r["lat_gtruth"]), float(r["lon_gtruth"]))
        queries.append((r, q, fc))

    import torch
    table, rank_rows = [], []
    for spec in a.variants:
        name, rest = spec.split("=", 1)
        rest, _, dt = rest.partition("@")
        pre, _, model_dir = rest.partition(":")
        dtype = {"": None, "bf16": torch.bfloat16, "fp32": torch.float32, "fp16": torch.float16}[dt]
        tiles = np.load(os.path.join(pre, "tiles.npy"))
        tokens = np.load(os.path.join(pre, "tokens.npy")).astype(np.float32)
        levels = sorted(set(float(g) for g in tiles[:, 0]))
        enc = DinoEncoder(model_dir=model_dir or settings.DINOV3_DIR, dtype=dtype)
        ranks = []
        for r, q, (flat, flon) in queries:
            g = min(levels, key=lambda L: abs(math.log(q["preview_gsd"] / L)))
            sel = np.flatnonzero(np.isclose(tiles[:, 0], g))
            e, n = geo.approx_offsets_m(tiles[sel, 1], tiles[sel, 2], float(r["lat_sc"]), float(r["lon_sc"]))
            ce, cn = q["centre_offset_m"]
            radius = settings.SEARCH_RADIUS_M + settings.SEARCH_MARGIN_M + math.hypot(ce, cn) + settings.TILE_PX * g / 2
            sel = sel[e * e + n * n <= radius * radius]
            if sel.size == 0:
                ranks.append(None)
                continue
            te, tn = geo.approx_offsets_m(tiles[sel, 1], tiles[sel, 2], flat, flon)
            right = int(np.argmin(te * te + tn * tn))
            scores = tokens[sel] @ enc(q["preview"])[0]
            ranks.append(int((scores > scores[right]).sum()) + 1)
        rank_rows += [{"filename": r["filename"], "variant": name, "rank": k if k is not None else ""}
                      for (r, _, _), k in zip(queries, ranks)]
        del enc
        ok = [k for k in ranks if k is not None]
        row = {"variant": name, "queries": len(ranks),
               **{f"recall@{k}": round(sum(x <= k for x in ok) / len(ranks), 3) for k in (1, 8, 16, 32)},
               "median_rank": int(np.median(ok)) if ok else ""}
        table.append(row)
        print(row, flush=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    if a.ranks:
        with open(a.ranks, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["filename", "variant", "rank"])
            w.writeheader()
            w.writerows(rank_rows)


if __name__ == "__main__":
    main()
