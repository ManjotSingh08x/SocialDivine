"""Rerank phase-congruency CUDA kernels against rerank._phase_congruency_torch(fast=True).

    GEOLOC_RERANK_DUMPS=/dumps python3 -m pytest -q -s tests/test_kernels_phasecong.py

1. Experiment (report only): |z| mode x scale-sum mode against torch's abs / sum(2);
   orientation-sum mode against the final moments.
2. Proof: with rerank.PC_MODES, M, m (float32) and A (uint8) are bit-identical on every tile;
   no GPU memory leaks.
"""
import glob
import math
import os
import statistics
import time

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("cv2")
pytest.importorskip("rasterio")

import thermal_geoloc.disklg.lightglue  # noqa: F401  (production flags)
from thermal_geoloc import kernels, rerank, settings
from thermal_geoloc.mapsrc import MapSet, load_index

CUDA = torch.cuda.is_available()
OPS = kernels.load() if CUDA else None
needs_lib = pytest.mark.skipif(
    OPS is None, reason=f"thermal_geoloc.kernels library unavailable: {kernels.error()}"
)
DUMPS = sorted(glob.glob(os.path.join(os.environ.get("GEOLOC_RERANK_DUMPS", "/nonexistent"), "*.npz")))
HAVE_MAP = os.path.isfile(os.path.join(settings.PREPROCESS_DIR, "index.json"))
needs_data = pytest.mark.skipif(not (DUMPS and HAVE_MAP), reason="needs GEOLOC_RERANK_DUMPS + map + preprocess")
DEV = torch.device("cuda") if CUDA else None


@pytest.fixture(scope="module")
def batches():
    maps = MapSet.from_index(load_index(settings.PREPROCESS_DIR), settings.MAP_DIR, settings.PREPROCESS_DIR)
    rr = rerank.HandcraftedReranker(maps, "cuda")
    out = []
    for p in DUMPS:
        d = np.load(p)
        g = float(d["g"])
        tiles = [rr._tile(la, lo, g) for la, lo, _ in d["cands"]]
        B = int(settings.RERANK_BATCH)
        for a in range(0, len(tiles), B):
            out.append(
                (
                    os.path.basename(p)[:10],
                    np.stack([t[0] for t in tiles[a:a + B]]),
                    np.stack([t[1] for t in tiles[a:a + B]]),
                )
            )
    return out


def frac(a, b):
    return float((a.contiguous().view(torch.int32) == b.contiguous().view(torch.int32)).float().mean())


def ref_parts(grays, valids, nscale=4, norient=6, mult=1.6):
    """eo and the reference intermediates, as _phase_congruency_torch computes them."""
    filt = rerank._log_gabor_filters(grays.shape[1], grays.shape[2], nscale, norient, mult, DEV)
    x = torch.from_numpy(np.ascontiguousarray(grays, np.float32)).to(DEV)
    v = torch.from_numpy(np.ascontiguousarray(valids, bool)).to(DEV)
    nv = v.flatten(1).sum(1)
    fill = torch.where(nv > 0, (x * v).flatten(1).sum(1) / nv.clamp(min=1), torch.zeros_like(nv, dtype=x.dtype))
    img = torch.where(v, x, fill[:, None, None])
    eo = torch.fft.ifft2(torch.fft.fft2(img)[:, None, None] * filt[None])
    an = eo.abs()
    sumAn, maxAn = an.sum(2), an.amax(2)
    sumE, sumO = eo.real.sum(2), eo.imag.sum(2)
    xe = torch.sqrt(sumE ** 2 + sumO ** 2) + 1e-4
    me, mo = (sumE / xe)[:, :, None], (sumO / xe)[:, :, None]
    e, od = eo.real, eo.imag
    energy = (e * me + od * mo - (e * mo - od * me).abs()).sum(2)
    vm = v.flatten(1)
    vm = torch.where(vm.any(1, keepdim=True), vm, torch.ones_like(vm))
    tau = rerank._median_like_quantile(an[:, :, 0].flatten(2), vm[:, None]).float() / math.sqrt(math.log(4))
    total_tau = (tau * (1 - (1 / mult) ** nscale) / (1 - 1 / mult))[:, :, None, None]
    noise = total_tau * math.sqrt(math.pi / 2) + 2.0 * total_tau * math.sqrt((4 - math.pi) / 2)
    return eo, an[:, :, 0].contiguous(), sumAn, maxAn, energy, noise


@needs_lib
@needs_data
def test_experiment_modes(batches):
    print()
    ang = torch.arange(6, device=DEV, dtype=torch.float32) * math.pi / 6
    cs, sn = torch.cos(ang).contiguous(), torch.sin(ang).contiguous()
    for name, grays, valids in batches[::30][:6]:
        eo, an0, sumAn, maxAn, energy, noise = ref_parts(grays, valids)
        ref = rerank._phase_congruency_torch(grays, valids, DEV, fast=True)
        rM = torch.from_numpy(np.stack([r[0] for r in ref]))
        rA = torch.from_numpy(np.stack([r[2] for r in ref]))
        parts = []
        for am in range(2):
            for sm in range(2):
                kA, kX, kE, k0 = OPS.pc_scales(eo.contiguous(), 1e-4, am, sm)
                parts.append(
                    f"a{am}s{sm} an0 {frac(k0, an0):6.1%} sumAn {frac(kA, sumAn):6.1%} "
                    f"energy {frac(kE, energy):6.1%}"
                )
        kA, kX, kE, _ = OPS.pc_scales(eo.contiguous(), 1e-4, rerank.PC_MODES[0], rerank.PC_MODES[1])
        for om in range(3):
            M, m, A = OPS.pc_moments(kA, kX, kE, noise.reshape(len(grays), 6).contiguous(), cs, sn, 1e-4, 0.5, 10.0, om)
            parts.append(f"o{om} M {frac(M.cpu(), rM):6.1%} A {float((A.cpu() == rA).float().mean()):6.1%}")
        print(f"{name} {tuple(grays.shape)}  " + " | ".join(parts), flush=True)


def timed(fn, reps=3):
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
@needs_data
def test_bit_identical(batches):
    bad, leaks, t_ref, t_k, n_tiles = [], [], 0.0, 0.0, 0
    for i, (name, grays, valids) in enumerate(batches):
        ref = rerank._phase_congruency_torch(grays, valids, DEV, fast=True)
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        ker = rerank._phase_congruency_kernel(grays, valids, DEV)
        torch.cuda.synchronize()
        leaks.append(torch.cuda.memory_allocated() - base)
        same = all(
            np.array_equal(a.view(np.uint32), b.view(np.uint32))
            and np.array_equal(c.view(np.uint32), d.view(np.uint32))
            and np.array_equal(e, f)
            for (a, c, e), (b, d, f) in zip(ker, ref)
        )
        n_tiles += len(grays)
        if not same:
            bad.append((name, i))
        if i % 4 == 0:
            t_ref += timed(lambda: rerank._phase_congruency_torch(grays, valids, DEV, fast=True))
            t_k += timed(lambda: rerank._phase_congruency_kernel(grays, valids, DEV))
    print(
        f"\nPC_MODES {rerank.PC_MODES}: {len(batches)} batches / {n_tiles} tiles; bit-identical "
        f"{len(batches) - len(bad)}/{len(batches)}; max leak {max(leaks)} B; timed batches: torch {t_ref:.0f} ms, "
        f"kernel {t_k:.0f} ms ({t_ref / t_k:.2f}x)"
    )
    assert not bad and max(leaks) == 0, bad[:10]
