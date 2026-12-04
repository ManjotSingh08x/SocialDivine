"""CAEVL retrieval kernels (sd/kernels/retrieval.py) against Localiser.candidates' own expressions.

    SD_KERNEL_DUMPS=~/kernels_dev/dumps/tune100 python -m pytest -q -s tests/test_kernels_retrieval.py

Equivalence bar: bit-identical. Scores (np.array_equal on the float32 bits), picked lists equal, both against the
reference recomputed here and against the production values recorded by scripts/kernels/dump_coarse.py.
"""
import glob
import os
import statistics
import sys
import time

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))

from sd import blas, kernels, settings  # noqa: E402
from sd.kernels import retrieval as kret  # noqa: E402
import sd.localise as sl  # noqa: E402

OPS = kernels.load()
needs_lib = pytest.mark.skipif(OPS is None, reason=f"sd/kernels library unavailable: {kernels.error()}")
DUMP_DIR = os.path.expanduser(os.environ.get("SD_KERNEL_DUMPS", "/nonexistent"))
DUMPS = sorted(glob.glob(os.path.join(DUMP_DIR, "*.npz")))
needs_dumps = pytest.mark.skipif(not DUMPS, reason="SD_KERNEL_DUMPS not set or empty")


def bits_equal(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a.view(np.uint32), b.view(np.uint32))


def gather(toks, idx):
    out = np.empty((len(idx), toks.shape[1]), np.float32)
    OPS.gather_f16_f32(kret._t(toks), kret._t(np.ascontiguousarray(idx, np.int64)), kret._t(out))
    return out


# ---- synthetic -------------------------------------------------------------------------------------------------
@needs_lib
def test_every_fp16_value_converts_like_numpy():
    allh = np.arange(1 << 16, dtype=np.uint16).view(np.float16)
    toks = np.ascontiguousarray(np.resize(allh, (1 << 16) // 64 * 64).reshape(-1, 64))
    idx = np.arange(len(toks))
    ref, ker = toks.astype(np.float32), gather(toks, idx)
    nan = np.isnan(ref)
    assert np.array_equal(np.isnan(ker), nan)
    assert bits_equal(np.where(nan, 0, ref).astype(np.float32), np.where(nan, 0, ker).astype(np.float32))


@needs_lib
@pytest.mark.parametrize("N,D,n", [(1, 1, 1), (50, 13, 200), (1000, 1024, 3000), (20000, 1024, 18527), (7, 8, 0)])
def test_gather_matches_astype(N, D, n):
    rng = np.random.default_rng(N + D)
    toks = (rng.standard_normal((N, D)) * np.exp(rng.uniform(-18, 10, (N, 1)))).astype(np.float16)
    idx = rng.integers(0, N, n)                       # unsorted, with duplicates
    assert bits_equal(gather(toks, idx), toks[idx].astype(np.float32))
    q = rng.standard_normal(D).astype(np.float32)
    if n:
        assert bits_equal(kret.tile_scores(toks, idx, q), toks[idx].astype(np.float32) @ q)


@needs_lib
@pytest.mark.parametrize("seed", range(6))
def test_nms_matches_reference(seed):
    rng = np.random.default_rng(seed)
    m = int(rng.integers(1, 5000))
    scale = 10.0 ** rng.uniform(-2, 6)                 # metres from 1 cm to 1000 km: pow vs x*x differences show
    e, n = rng.standard_normal(m) * scale, rng.standard_normal(m) * scale
    scores = rng.standard_normal(m).astype(np.float32)
    if seed % 2:
        scores = np.round(scores, 1).astype(np.float32)   # many exact ties
    tile_m = float(scale / rng.uniform(1, 50))
    for k in (0, 1, 7, 128, m + 5):
        ref = sl.nms_topk(scores, e, n, tile_m, k)
        ker = kret.nms_topk(scores, e, n, tile_m, k)
        assert ker.dtype == ref.dtype and np.array_equal(ker, ref), (m, k)


# ---- real frames -----------------------------------------------------------------------------------------------
def timed(fn, reps=7):
    fn()
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t)
    return statistics.median(ts) * 1e3


@needs_lib
@needs_dumps
def test_real_frames_bit_identical():
    if settings.BLAS_THREADS:
        blas.set_threads(settings.BLAS_THREADS)       # as Localiser.__init__
    levels, rows, bad = {}, [], []
    for path in DUMPS:
        d = np.load(path)
        g = float(d["g"])
        if g not in levels:
            levels[g] = np.load(os.path.join(DUMP_DIR, "levels", f"L{g:g}.npy"))
        toks, near, qt = levels[g], d["near"], d["qt"]
        en, nn, tile_m = d["en"], d["nn"], float(d["tile_m"])
        pool = max(int(d["k_cand"]), settings.RERANK_N)     # candidates(): max(k, RERANK_N) with the reranker on
        ref_s = toks[near].astype(np.float32) @ qt
        ker_s = kret.tile_scores(toks, near, qt)
        ref_p = sl.nms_topk(ref_s, en, nn, tile_m, pool)
        ker_p = kret.nms_topk(ker_s, en, nn, tile_m, pool)
        ok_s = bits_equal(ker_s, ref_s) and bits_equal(ref_s, d["scores"])
        ok_p = np.array_equal(ker_p, ref_p) and np.array_equal(ref_p, d["picked"])
        t = [timed(lambda: toks[near].astype(np.float32) @ qt), timed(lambda: kret.tile_scores(toks, near, qt)),
             timed(lambda: sl.nms_topk(ref_s, en, nn, tile_m, pool)),
             timed(lambda: kret.nms_topk(ref_s, en, nn, tile_m, pool))]
        name = os.path.basename(path)[:10]
        rows.append((name, g, len(near), len(ref_p), ok_s, ok_p, *t))
        if not (ok_s and ok_p):
            bad.append(name)
    print(f"\n{'frame':10s} {'L':>5s} {'near':>6s} {'pick':>4s} {'s==':>5s} {'p==':>5s} "
          f"{'scores ref':>10s} {'kern':>6s} {'nms ref':>8s} {'kern':>6s} {'total x':>7s}")
    for nm, g, nr, npk, a, b, sr, sk, nr_, nk in rows:
        print(f"{nm:10s} {g:5g} {nr:6d} {npk:4d} {str(a):>5s} {str(b):>5s} {sr:10.2f} {sk:6.2f} {nr_:8.2f} {nk:6.2f} "
              f"{(sr + nr_) / (sk + nk):7.1f}")
    tr = sum(r[6] + r[8] for r in rows)
    tk = sum(r[7] + r[9] for r in rows)
    print(f"{len(rows)} frames: scores bit-identical {sum(r[4] for r in rows)}/{len(rows)}, picked identical "
          f"{sum(r[5] for r in rows)}/{len(rows)}; search total ref {tr:.0f} ms, kernel {tk:.0f} ms ({tr / tk:.1f}x)")
    assert not bad, f"not bit-identical: {bad}"
