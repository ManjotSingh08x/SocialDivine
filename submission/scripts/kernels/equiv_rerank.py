#!/usr/bin/env python3
"""End-to-end check of sd/kernels in the coarse rerank: HandcraftedReranker with settings.KERNELS[names] off vs on.

On frames dumped by scripts/rerank_dump.py (query, level, pool), each frame is reranked off, on, off, on with the
budget lifted (RERANK_BUDGET_S = inf: both variants score the whole pool, as serve does on 399/400 real400 frames).
The output order and every signal (CFOG peak, RIFT inliers, cosine) must be identical; times are the second run of
each. Run inside the production image:

    python3 scripts/kernels/equiv_rerank.py DUMP_DIR --kernels phasecong
Exit 0 only if every frame is identical.
"""
import argparse
import glob
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "code"))
import sd.disklg.lightglue  # noqa: E402,F401  production cuDNN flags
from sd import blas, kernels, rerank, settings  # noqa: E402
from sd.mapsrc import MapSet, load_index  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dumps")
    ap.add_argument("--kernels", required=True)
    ap.add_argument("--set", action="append", default=[], metavar="NAME=PYVALUE",
                    help="settings of the 'on' variant besides the kernels (e.g. RERANK_CFOG_GPU_SHARE=1.0)")
    a = ap.parse_args()
    import ast
    sets = {k: ast.literal_eval(v) for k, v in (x.split("=", 1) for x in a.set)}
    for k in sets:
        if not hasattr(settings, k):
            raise SystemExit(f"unknown setting {k}")
    orig = {k: getattr(settings, k) for k in sets}
    names = [s for s in a.kernels.split(",") if s]
    assert kernels.load() is not None, kernels.error()
    blas.set_threads(settings.BLAS_THREADS)
    settings.RERANK_BUDGET_S = float("inf")
    base = dict(settings.KERNELS)
    maps = MapSet.from_index(load_index(settings.PREPROCESS_DIR), settings.MAP_DIR, settings.PREPROCESS_DIR)
    rr_of = {False: rerank.make_reranker(maps, "cuda")}
    for k, v in sets.items():            # settings read at construction (e.g. RERANK_PROCS): a reranker per variant
        setattr(settings, k, v)
    rr_of[True] = rerank.make_reranker(maps, "cuda")
    for k, v in orig.items():
        setattr(settings, k, v)

    def run(on, q, g, cands):
        rr = rr_of[on]
        settings.KERNELS.clear()
        settings.KERNELS.update(base)
        settings.KERNELS.update({n: on for n in names})
        for k, v in (sets if on else orig).items():
            setattr(settings, k, v)
        t = time.perf_counter()
        out, info = rr(q, g, cands)
        dt = time.perf_counter() - t
        sig = {k: np.asarray(v, np.float64) for k, v in rr.last_signals.items()}
        return np.array(out, np.float64), sig, dt, info.get("rerank_t", {})

    print(f"kernels switched: {names} (others as settings: {base}); 'on' also sets {sets}", flush=True)
    print(f"{'frame':10s} {'pool':>4s} {'same':>5s} {'off s':>6s} {'on s':>6s}  on rerank_t", flush=True)
    n_same, t_off, t_on = 0, 0.0, 0.0
    paths = sorted(glob.glob(os.path.join(a.dumps, "*.npz")))
    for p in paths:
        d = np.load(p)
        q = {"image": d["image"], "valid": d["valid"], "info": {"gsd": float(d["gsd"])}}
        cands = [tuple(c) for c in d["cands"]]
        g = float(d["g"])
        runs = [run(on, q, g, cands) for on in (False, True, False, True)]
        same = all(np.array_equal(runs[0][0], r[0]) and
                   all(np.array_equal(runs[0][1][k], r[1][k], equal_nan=True) for k in runs[0][1]) for r in runs[1:])
        n_same += same
        t_off += runs[2][2]
        t_on += runs[3][2]
        print(f"{os.path.basename(p)[:10]} {len(cands):4d} {str(same):>5s} {runs[2][2]:6.2f} {runs[3][2]:6.2f}  "
              f"{runs[3][3]}", flush=True)
    print(f"{n_same}/{len(paths)} frames identical (order, CFOG peaks, RIFT inliers, cosine); rerank total off "
          f"{t_off:.1f} s, on {t_on:.1f} s ({t_off / t_on:.2f}x)", flush=True)
    sys.exit(0 if n_same == len(paths) else 1)


if __name__ == "__main__":
    main()
