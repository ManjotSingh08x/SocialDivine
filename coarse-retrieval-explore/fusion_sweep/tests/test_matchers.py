"""Matcher tests (synthetic only): goku's selftest on the CPU reference and the GPU port, and GPU-vs-ref parity.
The GPU port runs on CUDA when available, else on torch CPU."""
import cv2
import numpy as np
import pytest
import torch

from fusion_sweep import handcrafted_ref as hc
from fusion_sweep.handcrafted_gpu import GpuMatcher, rift_from_pc, synth_tile

DEV = "cuda" if torch.cuda.is_available() else "cpu"


@pytest.fixture(scope="module")
def gm():
    return GpuMatcher(DEV)


def _selftest_scene():
    rng = np.random.default_rng(0)
    tile = synth_tile(rng, 256)
    dx, dy = 37, 21
    qimg = 1 - tile[dy:dy + 160, dx:dx + 180]  # contrast inversion (PAN vs LWIR)
    qimg = np.clip(cv2.GaussianBlur(qimg, (0, 0), 0.8) + rng.normal(0, 0.01, qimg.shape), 0, 1).astype(np.float32)
    return tile, qimg, dx, dy


def test_selftest_ref():
    tile, qimg, dx, dy = _selftest_scene()
    qv, tv = np.ones(qimg.shape, bool), np.ones(tile.shape, bool)
    Qf, qin = hc.cfog_features(qimg, qv)
    Tf, tin = hc.cfog_features(tile, tv)
    peak, z, s = hc.cfog_match(Qf, qin, Tf, tin)
    assert abs(s[0] - dx) <= 1 and abs(s[1] - dy) <= 1, ("cfog", s, peak)
    pq, dq = hc.rift_features(qimg, qv)
    pt, dt = hc.rift_features(tile, tv)
    inl, nm, sr = hc.rift_match(pq, dq, pt, dt)
    assert inl >= 5 and abs(sr[0] - dx) <= 2 and abs(sr[1] - dy) <= 2, ("rift", inl, sr)


def test_selftest_gpu(gm):
    tile, qimg, dx, dy = _selftest_scene()
    qv, tv = np.ones(qimg.shape, bool), np.ones(tile.shape, bool)
    q = gm.prep_query(qimg, qv)
    peak, z, s = gm.cfog_batch(q, tile[None], tv[None])
    assert abs(s[0, 0] - dx) <= 1 and abs(s[0, 1] - dy) <= 1, ("cfog", s, peak)
    M, m, mim = gm.pc_batch(qimg[None], qv[None])
    pq, dq = rift_from_pc(qimg, qv, M[0], m[0], mim[0])
    M, m, mim = gm.pc_batch(tile[None], tv[None])
    pt, dt = rift_from_pc(tile, tv, M[0], m[0], mim[0])
    inl, nm, sr = hc.rift_match(pq, dq, pt, dt)
    assert inl >= 5 and abs(sr[0] - dx) <= 2 and abs(sr[1] - dy) <= 2, ("rift", inl, sr)


def _pair(seed, invalid):
    rng = np.random.default_rng(seed)
    tile = synth_tile(rng, 256)
    dx, dy = int(rng.integers(0, 80)), int(rng.integers(0, 80))
    qh, qw = int(rng.integers(120, 176)), int(rng.integers(120, 176))
    big = seed == 5  # query larger than the tile (300x180)
    if big:
        qh, qw = 300, 180
        tile = synth_tile(rng, 256)
        ext = np.pad(tile, ((0, 100), (0, 0)), mode="reflect")
        qimg = ext[dy:dy + qh, dx:dx + qw]
    else:
        qimg = tile[dy:dy + qh, dx:dx + qw]
    qimg = 1 - qimg if seed % 2 else qimg
    qimg = np.clip(cv2.GaussianBlur(qimg, (0, 0), 0.8) + rng.normal(0, 0.01, qimg.shape), 0, 1).astype(np.float32)
    qv, tv = np.ones(qimg.shape, bool), np.ones(tile.shape, bool)
    if invalid:  # black corner / disc-like footprint, as in real candidate crops
        yy, xx = np.mgrid[:256, :256]
        tv = (yy - 128) ** 2 + (xx - 128 - rng.integers(-40, 40)) ** 2 < 125 ** 2
        qv[:, : int(rng.integers(5, 30))] = False
        qv[int(qh - rng.integers(5, 30)):] = False
    return tile, tv, qimg, qv, (dx, dy)


def test_parity(gm):
    n_pairs = 20
    rift_eq = 0
    mim_fracs = []
    for i in range(n_pairs):
        tile, tv, qimg, qv, _ = _pair(i, invalid=i % 2 == 1)
        qv_c, tv_c = hc.clean_mask(qv, 7, 3), hc.clean_mask(tv, 7, 3)
        # CFOG
        Qf, qin = hc.cfog_features(qimg, qv_c)
        Tf, tin = hc.cfog_features(tile, tv_c)
        rp, rz, rs = hc.cfog_match(Qf, qin, Tf, tin)
        q = gm.prep_query(qimg, qv_c)
        gp, gz, gs = gm.cfog_batch(q, tile[None], tv_c[None])
        assert abs(gp[0] - rp) <= 1e-4, (i, gp[0], rp)
        assert tuple(gs[0]) == tuple(rs), (i, gs[0], rs)
        assert gz[0] == pytest.approx(rz, rel=1e-3), (i, gz[0], rz)
        # phase congruency
        Mr, mr, Ar = hc.phase_congruency(tile, tv_c)
        Mg, mg, mimg = gm.pc_batch(tile[None], tv_c[None])
        assert np.abs(Mg[0] - Mr).max() <= 1e-4 and np.abs(mg[0] - mr).max() <= 1e-4, i
        As = np.sort(Ar, 0)
        sel = tv_c & ((As[-1] - As[-2]) >= 1e-6)
        mim_fracs.append((mimg[0] == Ar.argmax(0))[sel].mean())
        # RIFT
        pq, dq = hc.rift_features(qimg, qv_c)
        pt, dt = hc.rift_features(tile, tv_c)
        r_inl = hc.rift_match(pq, dq, pt, dt)[0]
        Mq, mq, mimq = gm.pc_batch(qimg[None], qv_c[None])
        pq2, dq2 = rift_from_pc(qimg, qv_c, Mq[0], mq[0], mimq[0])
        pt2, dt2 = rift_from_pc(tile, tv_c, Mg[0], mg[0], mimg[0])
        g_inl = hc.rift_match(pq2, dq2, pt2, dt2)[0]
        rift_eq += g_inl == r_inl
    assert min(mim_fracs) >= 0.999, mim_fracs
    assert rift_eq >= 0.95 * n_pairs, rift_eq


def test_cfog_batch_matches_single_and_nan(gm):
    tile, tv, qimg, qv, _ = _pair(3, False)
    q = gm.prep_query(qimg, qv)
    tiles = np.stack([tile, tile * 0.5 + 0.2])
    valids = np.stack([tv, np.zeros_like(tv)])      # second tile has no valid pixels
    p, z, s = gm.cfog_batch(q, tiles, valids)
    assert np.isfinite(p[0]) and np.isnan(p[1]) and np.isnan(z[1]) and np.isnan(s[1]).all()
    p1, _, s1 = gm.cfog_batch(q, tiles[:1], valids[:1])
    assert p1[0] == pytest.approx(p[0], abs=1e-9) and (s1[0] == s[0]).all()


def test_nan_in_invalid_pixels_like_ref(gm):
    tile, tv, qimg, qv, _ = _pair(7, True)
    tv_c, qv_c = hc.clean_mask(tv, 7, 3), hc.clean_mask(qv, 7, 3)
    tn, qn = tile.copy(), qimg.copy()
    tn[~tv_c] = np.nan
    qn[~qv_c] = np.nan
    Qf, qin = hc.cfog_features(np.nan_to_num(qn), qv_c)
    Tf, tin = hc.cfog_features(np.nan_to_num(tn), tv_c)
    rp, _, rs = hc.cfog_match(Qf, qin, Tf, tin)
    gp, _, gs = gm.cfog_batch(gm.prep_query(qn, qv_c), tn[None], tv_c[None])
    assert np.isfinite(gp[0]) and abs(gp[0] - rp) <= 1e-4 and tuple(gs[0]) == tuple(rs)


def test_empty_pc_batch(gm):
    M, m, mim = gm.pc_batch(np.zeros((0, 64, 64), np.float32), np.zeros((0, 64, 64), bool))
    assert M.shape == m.shape == mim.shape == (0, 64, 64) and mim.dtype == np.uint8
