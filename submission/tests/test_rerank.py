"""Coarse rerank (sd/rerank.py): torch CFOG NCC equals the numpy reference, fusion rules, end-to-end reorder.

    python -m pytest -q tests/test_rerank.py          (CPU; the NCC test also runs on CUDA when available)
"""
import math
import os
import sys

import cv2
import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))

from sd import handcrafted as hc  # noqa: E402
from sd import rerank, settings  # noqa: E402


def scene(seed=0, size=256):
    """PAN-like tile with sharp structures (fields, roads) so CFOG and RIFT have something to lock on."""
    rng = np.random.default_rng(seed)
    base = cv2.GaussianBlur(rng.random((size, size)).astype(np.float32), (0, 0), 4)
    base = cv2.normalize(base, None, 0, 1, cv2.NORM_MINMAX)
    blobs = np.zeros((size, size), np.float32)
    for _ in range(40):
        x, y, w, h = rng.integers(0, size - 26, 4)
        cv2.rectangle(blobs, (int(x), int(y)), (int(x + w % 40 + 5), int(y + h % 40 + 5)), float(rng.random()), -1)
    return np.clip(0.4 * base + 0.6 * blobs, 0, 1).astype(np.float32)


def thermal_crop(tile, dx, dy, h=160, w=180, seed=1):
    rng = np.random.default_rng(seed)
    q = 1 - tile[dy:dy + h, dx:dx + w]  # contrast inversion (PAN vs LWIR)
    return np.clip(cv2.GaussianBlur(q, (0, 0), 0.8) + rng.normal(0, 0.01, q.shape), 0, 1).astype(np.float32)


def test_next_fast_len():
    def smooth(m):
        for p in (2, 3, 5):
            while m % p == 0:
                m //= p
        return m == 1
    for n in range(1, 2000):
        f = hc.next_fast_len(n)
        assert f >= n and smooth(f) and not any(smooth(k) for k in range(n, f))


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
def test_torch_ncc_matches_numpy(device):
    tile = scene(0)
    q = thermal_crop(tile, 37, 21)
    qv = np.ones(q.shape, bool)
    qv[:12, :30] = False                                  # irregular footprint
    Qf, qin = hc.cfog_features(q, qv)
    tiles, ref = [], []
    for s in range(4):
        t = scene(s) if s else tile
        tv = np.ones(t.shape, bool)
        tv[200:, :] = s % 2 == 0                          # some tiles with missing map
        Tf, tin = hc.cfog_features(t, tv)
        tiles.append((Tf, tin))
        ref.append(hc.cfog_match(Qf, qin, Tf, tin, 0.5, {}))
    ncc = rerank.TorchNCC(Qf, qin, 256, 256, torch.device(device), 0.5)
    got = ncc.peaks(np.stack([t[0] for t in tiles]), np.stack([t[1] for t in tiles]))
    for (pk, z), (rpk, rz, _) in zip(got, ref):
        assert pk == pytest.approx(rpk, abs=2e-4)
        assert z == pytest.approx(rz, rel=2e-3)
    score, ok = ncc.scores(tiles[0][0][None], tiles[0][1][None])
    i, j = np.unravel_index(int(torch.argmax(score[0])), score.shape[1:])
    assert (j - (q.shape[1] - 1), i - (q.shape[0] - 1)) == (37, 21)   # shift of the query's top-left corner


def test_fuse_missing_and_ties():
    order, total = rerank.fuse([[0.9, 0.8, 0.7], [np.nan, 0.9, 0.1]])
    assert order[0] == 1 and np.isfinite(total).all()
    order, _ = rerank.fuse([[1.0, 1.0, 1.0]])            # all equal: pool order
    assert order == [0, 1, 2]


class FakeMaps:
    """MapSet.render stand-in: one scene per candidate latitude."""

    def __init__(self, scenes):
        self.scenes = scenes

    def render(self, lat, lon, g, w, h):
        return self.scenes[int(round(lat))].copy(), np.ones((h, w), bool)


def test_rerank_moves_true_tile_up(monkeypatch):
    monkeypatch.setattr(settings, "RERANK_WORKERS", 2)
    monkeypatch.setattr(settings, "RERANK_BUDGET_S", 60.0)
    monkeypatch.setattr(settings, "TOP_K", 4)
    scenes = [scene(s) for s in range(6)]
    true = 4
    qimg = thermal_crop(scenes[true], 40, 30)
    q = {"image": qimg, "valid": np.ones(qimg.shape, bool), "info": {"gsd": 1.0}}
    cands = [(float(i), 0.0, 0.5 - 0.01 * i) for i in range(6)]   # cosine puts the true tile 5th
    rr = rerank.HandcraftedReranker(FakeMaps(scenes), torch.device("cpu"))
    out, info = rr(q, 1.0, cands)
    assert out[0][0] == float(true), info
    assert info["rerank_n"] == 6 and info["rerank_scored"] == 6
    assert sorted(c[0] for c in out) == [c[0] for c in cands]


def test_rerank_budget_keeps_cosine(monkeypatch):
    monkeypatch.setattr(settings, "RERANK_BUDGET_S", -1.0)  # nothing scored
    scenes = [scene(s) for s in range(3)]
    qimg = thermal_crop(scenes[2], 10, 10)
    q = {"image": qimg, "valid": np.ones(qimg.shape, bool), "info": {"gsd": 1.0}}
    cands = [(float(i), 0.0, 0.5 - 0.1 * i) for i in range(3)]
    out, info = rerank.HandcraftedReranker(FakeMaps(scenes), torch.device("cpu"))(q, 1.0, cands)
    assert out == cands and info["rerank_scored"] == 0


def test_make_reranker(monkeypatch):
    monkeypatch.setattr(settings, "RERANK", "none")
    assert rerank.make_reranker(None) is None
    monkeypatch.setattr(settings, "RERANK", "bogus")
    with pytest.raises(ValueError):
        rerank.make_reranker(None)


@pytest.mark.parametrize("device", DEVICES)
def test_torch_phase_congruency_matches_numpy(device):
    imgs = [scene(0), scene(1)]
    vals = [np.ones((256, 256), bool), np.ones((256, 256), bool)]
    vals[1][:40, :] = False
    got = rerank.phase_congruency_torch(np.stack(imgs), np.stack(vals), torch.device(device))
    for img, v, (M, m, A) in zip(imgs, vals, got):
        rM, rm, rA = hc.phase_congruency(img, v)
        for a, r in ((M, rM), (m, rm), (A, rA)):
            assert np.abs(a - r).max() <= 1e-3 * max(1.0, np.abs(r).max())
        assert (A.argmax(0) == rA.argmax(0)).mean() > 0.999


@pytest.mark.parametrize("device", DEVICES)
def test_rift_from_torch_pc_recovers_shift(device):
    tile = scene(0)
    q = thermal_crop(tile, 37, 21)
    qv, tv = np.ones(q.shape, bool), np.ones(tile.shape, bool)
    dev = torch.device(device)
    pq, dq = hc.rift_from_pc(q, qv, *rerank.phase_congruency_torch(q[None], qv[None], dev)[0])
    pt, dt = hc.rift_from_pc(tile, tv, *rerank.phase_congruency_torch(tile[None], tv[None], dev)[0])
    inl, _, (sx, sy) = hc.rift_match(pq, dq, pt, dt)
    assert inl >= 5 and abs(sx - 37) <= 2 and abs(sy - 21) <= 2
