"""Rerank speed-ups are output-preserving (sd/rerank.py RERANK_CFOG_GPU, RERANK_RENDER_THREADS; sd/blas.py).

    python -m pytest -q tests/test_rerank_gpu.py

  - cfog_features_torch == hc.cfog_features (float32 values; on CUDA bit-identical on these scenes)
  - TorchNCC.peak == TorchNCC.peaks' peak, bit for bit; phase_congruency_torch(fast=True) == fast=False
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
    rr.cfog_gpu = bool(gpu) and rr.device.type == "cuda"
    rr.rpool = ThreadPoolExecutor(nthreads) if nthreads else None
    out, info = rr(q, g, cands)
    return out, info, {k: v.copy() for k, v in rr.last_signals.items()}


OLD = dict(RERANK_CFOG_GPU=False, RERANK_PC_FAST=False, RERANK_CFOG_PIPELINE=False, RERANK_CFOG_DTYPE="float64",
           RERANK_CFOG_GPU_SHARE=1.0)
VARIANTS = [dict(RERANK_CFOG_GPU=False, RERANK_PC_FAST=True, RERANK_CFOG_PIPELINE=True),
            dict(RERANK_CFOG_GPU=False, RERANK_PC_FAST=True, RERANK_CFOG_PIPELINE=False)]
if CUDA:
    VARIANTS += [dict(RERANK_CFOG_GPU=True, RERANK_PC_FAST=False), dict(RERANK_CFOG_GPU=True, RERANK_PC_FAST=True),
                 dict(RERANK_CFOG_GPU=True, RERANK_PC_FAST=True, RERANK_CFOG_GPU_SHARE=0.5),
                 dict(RERANK_CFOG_GPU=True, RERANK_PC_FAST=True, RERANK_CFOG_GPU_SHARE=0.0)]


@pytest.mark.parametrize("cfg", VARIANTS, ids=lambda c: ",".join(f"{k[7:]}={v}" for k, v in c.items()))
def test_reranker_same_order(monkeypatch, cfg):
    monkeypatch.setattr(settings, "RERANK_BUDGET_S", 600.0)
    monkeypatch.setattr(settings, "RERANK_BATCH", 4)              # several batches: exercises the lookahead
    monkeypatch.setattr(settings, "TOP_K", 4)
    scenes = [scene(s) for s in range(11)]
    qimg = thermal_crop(scenes[6], 40, 30)
    q = {"image": qimg, "valid": np.ones(qimg.shape, bool), "info": {"gsd": 1.0}}
    cands = [(float(i), 0.0, 0.5 - 0.01 * i) for i in range(11)]
    rr = rerank.HandcraftedReranker(CloneMaps(scenes), torch.device("cuda" if CUDA else "cpu"))
    for k, v in OLD.items():
        monkeypatch.setattr(settings, k, v)
    ref, rinfo, rsig = run(rr, q, cands, False, 0)
    for k, v in cfg.items():
        monkeypatch.setattr(settings, k, v)
    got, info, sig = run(rr, q, cands, settings.RERANK_CFOG_GPU, 3)
    assert ref[0][0] == 6.0
    assert got == ref and info["rerank_from"] == rinfo["rerank_from"]
    assert info["rerank_scored"] == rinfo["rerank_scored"] == 11
    for k in rsig:
        assert np.array_equal(sig[k], rsig[k], equal_nan=True), k


@pytest.mark.parametrize("device", DEVICES)
def test_phase_congruency_fast_identical(device):
    grays, valids = tiles_and_masks()
    dev = torch.device(device)
    ref = rerank.phase_congruency_torch(grays, valids, dev)
    got = rerank.phase_congruency_torch(grays, valids, dev, fast=True)
    for (M, m, A), (M2, m2, mim) in zip(ref, got):
        assert np.array_equal(M, M2) and np.array_equal(m, m2)
        assert mim.dtype == np.uint8 and np.array_equal(A.argmax(0), mim)


def test_median_like_quantile():
    torch.manual_seed(0)
    for n in (1, 2, 7, 1000, 1001):
        x = torch.rand(3, 6, n)
        x[0, 0, : n // 2] = 0.25                                 # ties
        m = torch.rand(3, n) > 0.4
        m[:, 0] = True
        ref = torch.stack([torch.quantile(x[b][:, m[b]].double(), 0.5, dim=1) for b in range(3)])
        got = rerank._median_like_quantile(x, m[:, None])
        assert torch.equal(ref, got)


def test_rift_from_pc_takes_index_map():
    tile = scene(0)
    v = np.ones(tile.shape, bool)
    M, m, A = hc.phase_congruency(tile, v)
    p1, d1 = hc.rift_from_pc(tile, v, M, m, A)
    p2, d2 = hc.rift_from_pc(tile, v, M, m, A.argmax(0).astype(np.uint8))
    assert np.array_equal(p1, p2) and np.array_equal(d1, d2)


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
NEW = {k: getattr(settings, k) for k in OLD}         # serve's settings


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
            for k, v in OLD.items():
                monkeypatch.setattr(settings, k, v)
            rr.cfog_gpu, rr.rpool = False, None
            ref, _ = rr(q, float(d["g"]), cands)
            rsig = {k: v.copy() for k, v in rr.last_signals.items()}
            if b0:
                blas.set_threads(1)
            for k, v in NEW.items():
                monkeypatch.setattr(settings, k, v)
            got, _, sig = run(rr, q, cands, NEW["RERANK_CFOG_GPU"], 4, float(d["g"]))
            assert got == ref, f
            for k in rsig:
                assert np.array_equal(sig[k], rsig[k], equal_nan=True), (f, k)
    finally:
        if b0:
            blas.set_threads(b0)


@needs_cuda
@pytest.mark.parametrize("device", ["cuda"])
def test_chunking_identical_and_caches_bounded(monkeypatch, device):
    """RERANK_GPU_CHUNK_MB splits the batched GPU calls without changing a value; the filter / bank caches stay small
    when the query size changes every frame (f1c6f38 grew GPU memory ~6.5 MB per frame on the Orin)."""
    dev = torch.device(device)
    grays, valids = tiles_and_masks()
    q = thermal_crop(scene(0), 37, 21)
    qv = np.ones(q.shape, bool)
    Qf, qin = hc.cfog_features(q, qv)
    monkeypatch.setattr(settings, "RERANK_GPU_CHUNK_MB", 1 << 20)          # one piece
    pc_ref = rerank.phase_congruency_torch(grays, valids, dev, fast=True)
    T_ref, i_ref = rerank.cfog_features_torch(grays, valids, dev)
    ncc = rerank.TorchNCC(Qf, qin, 256, 256, dev, 0.5)
    pk_ref = ncc.peak(T_ref, i_ref)
    monkeypatch.setattr(settings, "RERANK_GPU_CHUNK_MB", 1)                # one image per call
    pc = rerank.phase_congruency_torch(grays, valids, dev, fast=True)
    T, i = rerank.cfog_features_torch(grays, valids, dev)
    assert torch.equal(T, T_ref) and torch.equal(i, i_ref)
    assert np.array_equal(ncc.peak(T, i), pk_ref, equal_nan=True)
    for a, b in zip(pc, pc_ref):
        assert all(np.array_equal(x, y) for x, y in zip(a, b))
    for h in range(40, 60):                                                # a new query size per "frame"
        img = np.zeros((h, h + 3), np.float32)
        rerank.phase_congruency_torch(img[None], np.ones((1, h, h + 3), bool), dev, fast=True)
    assert len(rerank._FILT) <= 2 and len(hc._BANKS) <= 4
