#!/usr/bin/env python3
"""Dump the coarse rerank's inputs per frame (DEV sets only), for offline rerank replays (scripts/rerank_equiv.py).

Runs the production Localiser.candidates (level, retrieval disc, centred encoder, NMS, DSMAC interleave) with the
reranker replaced by a recorder, no fine matching. Per frame OUT_DIR/<frame>.npz holds what HandcraftedReranker
reads: the prepared query's full image, validity and GSD, the level g, the pool [(lat, lon, cosine)] (pre-rerank
order) and, as labels only, the true footprint centre.

    SD_MAP=... SD_MODELS=... SD_PREPROCESS=... python3 scripts/rerank_dump.py DATASET OUT_DIR [--limit N]
"""
import argparse
import csv
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
from sd import geo, settings  # noqa: E402
import sd.localise as sl  # noqa: E402
from sd.query import prepare  # noqa: E402


class Recorder:
    def __call__(self, q, g, cands):
        self.last = (q, g, list(cands))
        return cands, {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("out")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    rows = list(csv.DictReader(open(os.path.join(a.dataset, "metadata.csv"))))[: a.limit]
    os.makedirs(a.out, exist_ok=True)
    settings.MATCHER2 = None                       # fine matching is not run: skip loading the matchers
    real = sl.XoFTRMatcher, sl.MinimaMatcher, sl.warmup
    sl.XoFTRMatcher = sl.MinimaMatcher = (lambda *x, **k: None)
    sl.warmup = lambda *x, **k: None
    try:
        loc = sl.Localiser()
    finally:
        sl.XoFTRMatcher, sl.MinimaMatcher, sl.warmup = real
    rec = Recorder()
    loc.reranker = rec
    for i, r in enumerate(rows):
        name = r["filename"]
        dst = os.path.join(a.out, name.rsplit(".", 1)[0] + ".npz")
        if os.path.exists(dst):
            continue
        t0 = time.time()
        meta = {k: v for k, v in r.items() if "gtruth" not in k}
        q = prepare(meta, os.path.join(a.dataset, "images", name))
        rec.last = None
        g, _ = loc.candidates(q, float(r["lat_sc"]), float(r["lon_sc"]), {})
        if rec.last is None:
            print(f"{i} {name} no pool", flush=True)
            continue
        q, g, cands = rec.last
        ce, cn = q["centre_offset_m"]
        fc = geo.local_to_latlon(ce, cn, float(r["lat_gtruth"]), float(r["lon_gtruth"]))
        np.savez(dst, image=q["image"], valid=q["valid"], gsd=float(q["info"]["gsd"]), g=float(g),
                 cands=np.array(cands, np.float64), fc=np.array(fc, np.float64), alt=float(r["alt"]))
        print(f"{i} {name[:10]} L{g} pool {len(cands)} img {q['image'].shape} {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
