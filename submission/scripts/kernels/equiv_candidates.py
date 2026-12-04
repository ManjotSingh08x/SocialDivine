#!/usr/bin/env python3
"""End-to-end check of sd/kernels on the coarse stage: Localiser.candidates() with settings.KERNELS off vs on.

Per frame the production candidates() runs off, on, off, on (the second run of each is timed, so both see a warm
page cache). The pool handed to the rerank (lat, lon, cosine, in order) and the DSMAC peaks must be identical.
The rerank itself is replaced by a recorder: with RERANK_BUDGET_S its output depends on wall time, not on inputs.

    SD_MAP=... SD_MODELS=... SD_PREPROCESS=... python3 scripts/kernels/equiv_candidates.py DATASET \
        --kernels retrieval,dsmac_peaks [--n 30]
Exit 0 only if every frame is identical.
"""
import argparse
import csv
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "code"))
from sd import kernels, settings  # noqa: E402
import sd.disklg.lightglue  # noqa: E402,F401  production cuDNN flags (deterministic), as the T-tier Localiser sets them
import sd.localise as sl  # noqa: E402
from sd.query import prepare  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dump_coarse import t_tier_k  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--kernels", required=True, help="comma-separated settings.KERNELS names to switch on")
    ap.add_argument("--n", type=int, default=30)
    a = ap.parse_args()
    names = [s for s in a.kernels.split(",") if s]
    assert kernels.load() is not None, kernels.error()
    rows = list(csv.DictReader(open(os.path.join(a.dataset, "metadata.csv"))))
    rows.sort(key=lambda r: float(r["alt"]))
    pick = np.unique(np.linspace(0, len(rows) - 1, min(a.n, len(rows))).round().astype(int))
    rows = [rows[i] for i in pick]

    k_cand = t_tier_k()
    settings.FINE_SCHEDULE, settings.MATCHER2, settings.PNP = "legacy_final", None, False
    real = sl.XoFTRMatcher, sl.MinimaMatcher, sl.warmup
    sl.XoFTRMatcher = sl.MinimaMatcher = (lambda *x, **k: None)
    sl.warmup = lambda *x, **k: None
    try:
        loc = sl.Localiser()
    finally:
        sl.XoFTRMatcher, sl.MinimaMatcher, sl.warmup = real

    rec = {}

    class RerankRec:
        def __call__(self, q, g, cands):
            rec["pool"] = np.array(cands, np.float64).reshape(-1, 3)
            return cands, {}
    loc.reranker = RerankRec()
    dsmac_call = loc.dsmac.__call__

    class DsmacRec:
        def __call__(self, *args):
            out, info = dsmac_call(*args)
            rec["dsmac"] = np.array(out, np.float64).reshape(-1, 3)
            return out, info
    loc.dsmac = DsmacRec()

    def run(on, q, lat_sc, lon_sc):
        settings.KERNELS.clear()
        settings.KERNELS.update({n: True for n in names} if on else {})
        rec.clear()
        loc._tl, loc._t0 = [], time.time()
        t = time.perf_counter()
        g, cands = loc.candidates(q, lat_sc, lon_sc, {}, k_cand)
        total = time.perf_counter() - t
        tl = {s: b - a_ for s, a_, b in loc._tl}
        return (g, np.array(cands, np.float64).reshape(-1, 3), rec.get("pool"), rec.get("dsmac"),
                {"search": tl.get("search", 0.0), "dsmac": tl.get("dsmac", 0.0), "total": total})

    print(f"kernels on: {names}; k {k_cand}", flush=True)
    print(f"{'frame':10s} {'alt':>6s} {'L':>5s} {'pool':>4s} {'same':>5s} {'search off':>10s} {'on':>6s} "
          f"{'dsmac off':>9s} {'on':>6s} {'total off':>9s} {'on':>6s}", flush=True)
    n_same, sums = 0, np.zeros(6)
    for r in rows:
        meta = {k: v for k, v in r.items() if "gtruth" not in k}
        lat_sc, lon_sc = float(r["lat_sc"]), float(r["lon_sc"])
        q = prepare(meta, os.path.join(a.dataset, "images", r["filename"]))
        runs = [run(on, q, lat_sc, lon_sc) for on in (False, True, False, True)]
        off, on = runs[2], runs[3]
        same = all(off[0] == x[0] and np.array_equal(off[1], x[1]) and np.array_equal(off[2], x[2])
                   and np.array_equal(off[3], x[3]) for x in runs)
        n_same += same
        t = [off[4]["search"], on[4]["search"], off[4]["dsmac"], on[4]["dsmac"], off[4]["total"], on[4]["total"]]
        sums += np.array(t)
        print(f"{r['filename'][:10]} {float(r['alt']):6.0f} {off[0]:5g} {len(off[2]):4d} {str(same):>5s} "
              + " ".join(f"{x * 1e3:{w}.0f}" for x, w in zip(t, (10, 6, 9, 6, 9, 6))), flush=True)
    print(f"{n_same}/{len(rows)} frames identical (pool, DSMAC peaks, candidates, level); totals off/on ms: "
          f"search {sums[0] * 1e3:.0f}/{sums[1] * 1e3:.0f}, dsmac {sums[2] * 1e3:.0f}/{sums[3] * 1e3:.0f}, "
          f"candidates {sums[4] * 1e3:.0f}/{sums[5] * 1e3:.0f}", flush=True)
    sys.exit(0 if n_same == len(rows) else 1)


if __name__ == "__main__":
    main()
