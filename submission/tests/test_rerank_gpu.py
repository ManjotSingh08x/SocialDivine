"""Rerank speed-ups are output-preserving (sd/rerank.py RERANK_CFOG_GPU, RERANK_RENDER_THREADS; sd/blas.py).

    python -m pytest -q tests/test_rerank_gpu.py

  - cfog_features_torch == hc.cfog_features (float32 values; on CUDA bit-identical on these scenes)
  - TorchNCC.peak == TorchNCC.peaks' peak, bit for bit
  - the reranker gives the same signals and order with CFOG on the GPU / renders in threads as without
  - OpenBLAS thread count does not change a render
  - with SD_RERANK_DUMP=dir of scripts/rerank_dump.py frames (and SD_MAP / SD_PREPROCESS): the same on real frames
"""
import glob
import math
import os
import sys

import cv2
import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))
sys.path.insert(0, HERE)

from sd import blas, rerank, settings  # noqa: E402
from sd import handcrafted as hc  # noqa: E402
from test_rerank import FakeMaps, scene, thermal_crop  # noqa: E402

CUDA = torch.cuda.is_available()
DEVICES = ["cpu"] + (["cuda"] if CUDA else [])
needs_cuda = pytest.mark.skipif(not CUDA, reason="RERANK_CFOG_GPU runs on CUDA only")


def masks(size=256):
    """Full, map edge, irregular footprint, tiny, empty."""
    out = [np.ones((size, size), bool)]
    m = np.ones((size, size), bool)
    m[:, 170:] = False
    out.append(m)
    m = np.zeros((size, size), np.uint8)
    cv2.ellipse(m, (120, 140), (110, 70), 30, 0, 360, 1, -1)
    m[90:100, 60:200] = 0
    out.append(m > 0)
    m = np.zeros((size, size), bool)
    m[100:112, 50:60] = True
    out.append(m)
    out.append(np.zeros((size, size), bool))
    return out


def tiles_and_masks():
    grays, valids = [], []
    for s, v in enumerate(masks()):
        t = scene(s)
        t = (np.rint(t * 255) / 255).astype(np.float32)          # as HandcraftedReranker._tile
        grays.append(np.where(v, t, 0).astype(np.float32))        # MapSet.render: 0 where invalid
        valids.append(hc.clean_mask(v, 7, 3))
    return np.stack(grays), np.stack(valids)


@pytest.mark.parametrize("device", DEVICES)
def test_cfog_features_torch_matches_numpy(device):
    grays, valids = tiles_and_masks()
    T, inner = rerank.cfog_features_torch(grays, valids, torch.device(device))
    T, inner = T.cpu().numpy(), inner.cpu().numpy()
    for b in range(len(grays)):
        ref, rin = hc.cfog_features(grays[b], valids[b])
        assert T[b].dtype == ref.dtype == np.float32
        assert np.array_equal(inner[b], rin)
        if device == "cuda":     # float64 throughout, rounded to float32: no differing value on these scenes
            assert np.array_equal(T[b], ref), np.abs(T[b] - ref).max()
        else:                    # torch CPU conv sums in another order: at most a float32 ulp here and there
            assert np.abs(T[b] - ref).max() <= 1e-6 and (T[b] == ref).mean() > 0.999


@pytest.mark.parametrize("device", DEVICES)
def test_peak_equals_peaks(device):
    grays, valids = tiles_and_masks()
    q = thermal_crop(scene(0), 37, 21)
    qv = np.ones(q.shape, bool)
    qv[:12, :30] = False
    Qf, qin = hc.cfog_features(q, qv)
    feats = [hc.cfog_features(g, v) for g, v in zip(grays, valids)]
    T, M = np.stack([f[0] for f in feats]), np.stack([f[1] for f in feats])
    ncc = rerank.TorchNCC(Qf, qin, 256, 256, torch.device(device), 0.5)
    pk = ncc.peak(T, M)
    ref = [p for p, _ in ncc.peaks(T, M)]
    assert np.isnan(pk[-1]) and math.isnan(ref[-1])               # empty tile: no valid overlap
    assert np.array_equal(pk, np.array(ref), equal_nan=True)
    # tensors (the GPU path) and numpy give the same peaks
    pk_t = ncc.peak(torch.from_numpy(T), torch.from_numpy(M))
    assert np.array_equal(pk, pk_t, equal_nan=True)


class CloneMaps(FakeMaps):
    def clone(self):
        return CloneMaps(self.scenes)

    def render(self, lat, lon, g, w, h):
        img, v = super().render(lat, lon, g, w, h)
        k = int(round(lat))
        if k % 3 == 1:
            v[:, 200:] = False                                    # some tiles at the map edge
            img[~v] = 0
        return img, v


def run(rr, q, cands, gpu, nthreads, g=1.0):
    from concurrent.futures import ThreadPoolExecutor
    rr.cfog_gpu = gpu
    rr.rpool = ThreadPoolExecutor(nthreads) if nthreads else None
    out, info = rr(q, g, cands)
    return out, info, {k: v.copy() for k, v in rr.last_signals.items()}


@pytest.mark.parametrize("gpu", [False] + ([True] if CUDA else []))
def test_reranker_same_order(monkeypatch, gpu):
    monkeypatch.setattr(settings, "RERANK_BUDGET_S", 600.0)
    monkeypatch.setattr(settings, "RERANK_BATCH", 4)              # several batches: exercises the lookahead
    monkeypatch.setattr(settings, "TOP_K", 4)
    scenes = [scene(s) for s in range(11)]
    qimg = thermal_crop(scenes[6], 40, 30)
    q = {"image": qimg, "valid": np.ones(qimg.shape, bool), "info": {"gsd": 1.0}}
    cands = [(float(i), 0.0, 0.5 - 0.01 * i) for i in range(11)]
    rr = rerank.HandcraftedReranker(CloneMaps(scenes), torch.device("cuda" if gpu else "cpu"))
    ref, rinfo, rsig = run(rr, q, cands, False, 0)
    got, info, sig = run(rr, q, cands, gpu, 3)
    assert ref[0][0] == 6.0
    assert got == ref and info["rerank_from"] == rinfo["rerank_from"]
    assert info["rerank_scored"] == rinfo["rerank_scored"] == 11
    for k in rsig:
        assert np.array_equal(sig[k], rsig[k], equal_nan=True), k


def test_render_threads_off_without_clone(monkeypatch):
    monkeypatch.setattr(settings, "RERANK_RENDER_THREADS", 4)
    rr = rerank.HandcraftedReranker(FakeMaps([scene(0)]), torch.device("cpu"))
    assert rr.rpool is None


@needs_cuda
def test_budget_still_truncates(monkeypatch):
    monkeypatch.setattr(settings, "RERANK_BUDGET_S", -1.0)
    scenes = [scene(s) for s in range(3)]
    qimg = thermal_crop(scenes[2], 10, 10)
    q = {"image": qimg, "valid": np.ones(qimg.shape, bool), "info": {"gsd": 1.0}}
    cands = [(float(i), 0.0, 0.5 - 0.1 * i) for i in range(3)]
    rr = rerank.HandcraftedReranker(CloneMaps(scenes), torch.device("cuda"))
    out, info, _ = run(rr, q, cands, True, 2)
    assert out == cands and info["rerank_scored"] == 0


def test_blas_threads_roundtrip():
    before = blas.get_threads()
    if not before:
        pytest.skip("numpy is not using OpenBLAS")
    try:
        blas.set_threads(1)
        assert set(blas.get_threads().values()) == {1}
    finally:
        blas.set_threads(before)
    assert blas.get_threads() == before


DUMP = os.environ.get("SD_RERANK_DUMP")


@needs_cuda
@pytest.mark.skipif(not DUMP, reason="set SD_RERANK_DUMP to a scripts/rerank_dump.py directory (and SD_MAP etc.)")
def test_real_frames_same_order(monkeypatch):
    from sd.mapsrc import MapSet, load_index
    monkeypatch.setattr(settings, "RERANK_BUDGET_S", math.inf)
    maps = MapSet.from_index(load_index())
    rr = rerank.HandcraftedReranker(maps, torch.device("cuda"))
    b0 = blas.get_threads()
    files = sorted(glob.glob(os.path.join(DUMP, "*.npz")))
    assert files
    files = files[:: max(1, len(files) // 8)]
    try:
        for f in files[:8]:
            d = np.load(f)
            q = {"image": d["image"], "valid": d["valid"], "info": {"gsd": float(d["gsd"])}}
            cands = [tuple(map(float, c)) for c in d["cands"]]
            if b0:
                blas.set_threads(b0)
            rr.cfog_gpu, rr.rpool = False, None
            ref, _ = rr(q, float(d["g"]), cands)
            rsig = {k: v.copy() for k, v in rr.last_signals.items()}
            if b0:
                blas.set_threads(1)
            got, _, sig = run(rr, q, cands, True, 4, float(d["g"]))
            assert got == ref, f
            for k in rsig:
                assert np.array_equal(sig[k], rsig[k], equal_nan=True), (f, k)
    finally:
        if b0:
            blas.set_threads(b0)
