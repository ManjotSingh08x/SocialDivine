"""DSMAC orientation-field kernels (sd/kernels/csrc/dsmac_grad.cu) against sd/dsmac.py, on real dumped frames.

    SD_KERNEL_DUMPS=~/kernels_dev/dumps/tune100 python -m pytest -q -s tests/test_kernels_dsmac_grad.py

cuDNN runs with the production flags: sd.disklg.lightglue is imported (it sets cudnn.deterministic = True, as the
T-tier Localiser does); TF32 stays at torch's default.

1. Experiment: which accumulation mode of the kernel's 7x7 blur / Sobel reproduces cuDNN (exact pixels, max |diff|).
2. Proof of the wired path (KERNELS["dsmac_grad"], dsmac.GRAD_MODE = 0, the mode the experiment found exact): DSMAC
   scores and valid fraction bit-identical (torch.equal), DSMAC peaks identical, and peak GPU memory no higher than
   the reference's (OOM is what limits DSMAC_MIN_GSD on the Orin), on every frame.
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
import sd.disklg.lightglue  # noqa: E402,F401  (production cuDNN flags)
import sd.dsmac as sdm  # noqa: E402

CUDA = torch.cuda.is_available()
OPS = kernels.load() if CUDA else None
needs_lib = pytest.mark.skipif(OPS is None, reason=f"sd/kernels library unavailable: {kernels.error()}")
DUMPS = sorted(glob.glob(os.path.join(os.path.expanduser(os.environ.get("SD_KERNEL_DUMPS", "/nonexistent")),
                                      "*.npz")))
needs_dumps = pytest.mark.skipif(not DUMPS, reason="SD_KERNEL_DUMPS not set or empty")
MODES = {0: "fma row-major", 1: "tf32 fma", 2: "mul+add", 3: "fma col-major"}


@pytest.fixture(autouse=True)
def python_reference(monkeypatch):
    monkeypatch.setattr(settings, "KERNELS", {})


def frame(path):
    d = np.load(path)
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a, np.float32)).cuda()  # noqa: E731  (as DSMAC.run)
    return d, t(d["I"]), t(d["Vi"]), t(d["T"]), t(d["Vt"])


def ref_blur(x):
    g = torch.from_numpy(sdm._GAUSS).to(x)[None, None]
    return F.conv2d(F.pad(x[None, None], (3, 3, 3, 3), mode="replicate"), g)[0, 0]


def ref_sobel(xb):
    sx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=xb.dtype, device=xb.device)[None, None] / 8
    p = F.pad(xb[None, None], (1, 1, 1, 1), mode="replicate")
    return F.conv2d(p, sx)[0, 0], F.conv2d(p, sx.transpose(-1, -2))[0, 0]


def cmp(a, b):
    return int((a == b).sum()), a.numel(), float((a - b).abs().max())


def peak_and_leak(fn):
    """(peak MiB above the baseline during fn, bytes still allocated once fn's outputs are dropped)."""
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    out = fn()
    torch.cuda.synchronize()
    peak = (torch.cuda.max_memory_allocated() - base) / 2 ** 20
    del out
    return peak, torch.cuda.memory_allocated() - base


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


@needs_lib
@needs_dumps
def test_experiment_conv_modes():
    """Report only: how close each accumulation mode gets to cuDNN on 5 real maps (+ the template)."""
    print(f"\ncudnn deterministic={torch.backends.cudnn.deterministic} benchmark={torch.backends.cudnn.benchmark} "
          f"allow_tf32={torch.backends.cudnn.allow_tf32}")
    for path in DUMPS[:5]:
        _, I, Vi, T, _ = frame(path)
        for name, img in (("map", I), ("tpl", T)):
            xb = ref_blur(img)
            gx, gy = ref_sobel(xb)
            parts = []
            for m in MODES:
                be, bn, bd = cmp(OPS.gauss7(img, torch.from_numpy(sdm._GAUSS).cuda(), m), xb)
                _, _, kgx, kgy = OPS.sobel_orient(xb, torch.ones_like(xb), xb.shape[0], xb.shape[1], m, True, 3)
                ge, gn, gd = cmp(kgx, gx)
                he, _, hd = cmp(kgy, gy)
                parts.append(f"m{m} blur {be / bn:6.1%} {bd:.1e} | sobel {(ge + he) / (2 * gn):6.1%} {max(gd, hd):.1e}")
            print(f"{os.path.basename(path)[:8]} {name} {tuple(img.shape)}  " + "  ||  ".join(parts))


@needs_lib
@needs_dumps
def test_orient_scores_and_peaks():
    rows, bad, leaks = [], [], []
    for path in DUMPS:
        d, I, Vi, T, Vt = frame(path)
        ok = torch.from_numpy(np.unpackbits(d["ok_bits"])[: int(np.prod(d["ok_shape"]))]
                              .reshape(tuple(d["ok_shape"])).astype(bool)).cuda()
        nms_px, k = float(d["nms_px"]), int(d["peaks_k"])
        S_ref, vf_ref = sdm.orient_scores(I, Vi, T, Vt)
        t_ref = timed(lambda: sdm.orient_scores(I, Vi, T, Vt))
        mem_ref, leak_ref = peak_and_leak(lambda: sdm.orient_scores(I, Vi, T, Vt))
        settings.KERNELS["dsmac_grad"] = True
        S_k, vf_k = sdm.orient_scores(I, Vi, T, Vt)
        t_k = timed(lambda: sdm.orient_scores(I, Vi, T, Vt))
        mem_k, leak_k = peak_and_leak(lambda: sdm.orient_scores(I, Vi, T, Vt))
        settings.KERNELS.clear()
        dS = float((S_k - S_ref).abs().max())
        exact = float((S_k == S_ref).float().mean())
        pk_ref, pk_k = sdm.peaks(S_ref, ok, nms_px, k), sdm.peaks(S_k, ok, nms_px, k)
        same_vf = torch.equal(vf_k, vf_ref)
        name = os.path.basename(path)[:10]
        rows.append((name, tuple(I.shape), dS, exact, same_vf, pk_k == pk_ref, t_ref, t_k, mem_ref, mem_k))
        leaks.append((leak_ref, leak_k))
        if not (torch.equal(S_k, S_ref) and same_vf and pk_k == pk_ref and mem_k <= mem_ref + 1.0
                and leak_ref == 0 and leak_k == 0):
            bad.append(name)
    print(f"\nGRAD_MODE {sdm.GRAD_MODE} ({MODES[sdm.GRAD_MODE]})")
    print(f"{'frame':10s} {'I':>12s} {'max|dS|':>8s} {'S exact':>7s} {'vf==':>5s} {'pk==':>5s} {'ref ms':>7s} "
          f"{'kern ms':>7s} {'x':>5s} {'ref MB':>7s} {'kern MB':>7s}")
    for n, sh, dS, ex, a, b, tr, tk, mr, mk in rows:
        print(f"{n:10s} {str(sh):>12s} {dS:8.1e} {ex:7.1%} {str(a):>5s} {str(b):>5s} {tr:7.1f} {tk:7.1f} "
              f"{tr / tk:5.1f} {mr:7.0f} {mk:7.0f}")
    tr, tk = sum(r[6] for r in rows), sum(r[7] for r in rows)
    print(f"{len(rows)} frames: peaks identical {sum(r[5] for r in rows)}/{len(rows)}, max |dS| "
          f"{max(r[2] for r in rows):.1e}; orient_scores ref {tr:.0f} ms, kernel {tk:.0f} ms ({tr / tk:.1f}x)")
    print(f"GPU bytes still allocated after a call's outputs are dropped (leak), ref / kernel: max "
          f"{max(a for a, _ in leaks)} / {max(b for _, b in leaks)}")
    assert not bad, f"over the bar: {bad}"
