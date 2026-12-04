"""DSMAC kernels (sd/kernels) against the Python reference in sd/dsmac.py, on synthetic edge cases and on real frames.

Real frames: dumps from scripts/kernels/dump_coarse.py (the production I, Vi, T, Vt, ok of each frame):

    SD_KERNEL_DUMPS=~/kernels_dev/dumps/tune100 python -m pytest -q -s tests/test_kernels_dsmac.py

Equivalence bar: dsmac_window_max and dsmac_peaks are comparisons only, so they must be bit-identical (torch.equal,
identical peak lists). -s prints per-frame timings, reference vs kernel.
"""
import glob
import os
import statistics
import sys
import time

import numpy as np
import pytest
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))

from sd import kernels, settings  # noqa: E402
import sd.dsmac as sdm  # noqa: E402

CUDA = torch.cuda.is_available()
OPS = kernels.load() if CUDA else None
needs_lib = pytest.mark.skipif(OPS is None, reason=f"sd/kernels library unavailable: {kernels.error()}")
DUMPS = sorted(glob.glob(os.path.join(os.path.expanduser(os.environ.get("SD_KERNEL_DUMPS", "/nonexistent")),
                                      "*.npz")))
needs_dumps = pytest.mark.skipif(not DUMPS, reason="SD_KERNEL_DUMPS not set or empty")


@pytest.fixture(autouse=True)
def python_reference(monkeypatch):
    """sdm.peaks must run its Python body here (settings.KERNELS turns the kernel on in production)."""
    monkeypatch.setattr(settings, "KERNELS", {})


def ref_window_max(S, ok, nms_px):
    """The max filter exactly as sd/dsmac.peaks computes it."""
    S = torch.where(ok, S, torch.full_like(S, -1e9))
    r = max(1, int(nms_px))
    mx = F.max_pool2d(S[None, None], (1, 2 * r + 1), stride=1, padding=(0, r))
    return F.max_pool2d(mx, (2 * r + 1, 1), stride=1, padding=(r, 0))[0, 0]


def kernel_peaks(S, ok, nms_px, k):
    return [tuple(p) for p in OPS.dsmac_peaks(S, ok, float(nms_px), int(k)).tolist()]


def timed(fn, reps=5):
    fn()
    ts = []
    for _ in range(reps):
        torch.cuda.synchronize()
        t = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t)
    return statistics.median(ts) * 1e3


# ---- synthetic edge cases: odd shapes, r beyond the map, plateaus / ties, all-invalid, sparse ok -------------
CASES = [  # (H, W, nms_px, ok fraction, integer-valued scores = many exact ties)
    (1, 1, 1.0, 1.0, False), (7, 5, 3.0, 1.0, True), (64, 64, 0.4, 0.9, False), (100, 37, 128.0, 0.7, True),
    (257, 300, 128.0, 0.6, False), (513, 1000, 40.5, 0.8, True), (1200, 1100, 128.0, 0.95, False),
    (300, 300, 17.9, 0.0, False), (2000, 2001, 64.0, 0.02, True),
    (3, 25000, 128.0, 0.9, False), (5, 30001, 5.0, 0.5, True),   # rows wider than shared memory: global path
]


@needs_lib
@pytest.mark.parametrize("H,W,nms_px,okp,ties", CASES)
def test_synthetic_bit_identical(H, W, nms_px, okp, ties):
    g = torch.Generator(device="cuda").manual_seed(H * 7919 + W)
    if ties:
        S = torch.randint(-3, 4, (H, W), device="cuda", generator=g).float()
    else:
        S = torch.randn(H, W, device="cuda", generator=g)
    ok = torch.rand(H, W, device="cuda", generator=g) < okp
    assert torch.equal(OPS.dsmac_window_max(S, ok, nms_px), ref_window_max(S, ok, nms_px))
    for k in (1, 16, 200):
        assert kernel_peaks(S, ok, nms_px, k) == sdm.peaks(S, ok, nms_px, k)


@needs_lib
def test_setting_switches_peaks(monkeypatch):
    assert not kernels.enabled("dsmac_peaks")   # fixture: reference path
    S = torch.randn(300, 280, device="cuda")
    ok = torch.rand(300, 280, device="cuda") < 0.8
    ref = sdm.peaks(S, ok, 40.0, 16)
    monkeypatch.setitem(settings.KERNELS, "dsmac_peaks", True)
    assert kernels.enabled("dsmac_peaks") and sdm.peaks(S, ok, 40.0, 16) == ref


# ---- real frames --------------------------------------------------------------------------------------------
def load_frame(path):
    d = np.load(path)
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a, np.float32)).cuda()  # noqa: E731  (as DSMAC.run)
    S, vfrac = sdm.orient_scores(t(d["I"]), t(d["Vi"]), t(d["T"]), t(d["Vt"]))
    ok = torch.from_numpy(np.unpackbits(d["ok_bits"])[: int(np.prod(d["ok_shape"]))]
                          .reshape(tuple(d["ok_shape"])).astype(bool)).cuda()
    return d, S, vfrac, ok


@needs_lib
@needs_dumps
def test_real_frames_bit_identical():
    rows, bad = [], []
    for path in DUMPS:
        d, S, _, ok = load_frame(path)
        nms_px, k = float(d["nms_px"]), int(d["peaks_k"])
        same_mx = torch.equal(OPS.dsmac_window_max(S, ok, nms_px), ref_window_max(S, ok, nms_px))
        ref = sdm.peaks(S, ok, nms_px, k)
        ker = kernel_peaks(S, ok, nms_px, k)
        dumped = [tuple(p) for p in d["peaks"].tolist()]
        t_ref = timed(lambda: sdm.peaks(S, ok, nms_px, k))
        t_ker = timed(lambda: OPS.dsmac_peaks(S, ok, nms_px, k))
        name = os.path.basename(path)[:10]
        rows.append((name, tuple(S.shape), int(nms_px), len(ref), same_mx, ker == ref, ref == dumped, t_ref, t_ker))
        if not (same_mx and ker == ref and ref == dumped):
            bad.append(name)
    print(f"\n{'frame':10s} {'S':>12s} {'r':>4s} {'n':>3s} {'mx==':>5s} {'pk==':>5s} {'dump==':>6s} "
          f"{'ref ms':>8s} {'kern ms':>8s} {'x':>6s}")
    for n, sh, r, npk, a, b, c, tr, tk in rows:
        print(f"{n:10s} {str(sh):>12s} {r:4d} {npk:3d} {str(a):>5s} {str(b):>5s} {str(c):>6s} {tr:8.1f} {tk:8.1f} "
              f"{tr / tk:6.1f}")
    tr, tk = sum(r[7] for r in rows), sum(r[8] for r in rows)
    print(f"{len(rows)} frames: peaks identical {sum(r[5] for r in rows)}/{len(rows)}, "
          f"total ref {tr:.0f} ms, kernel {tk:.0f} ms ({tr / tk:.1f}x)")
    assert not bad, f"not bit-identical: {bad}"
