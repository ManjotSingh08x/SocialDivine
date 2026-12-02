"""Unit tests for Tier-1 #1 training pipeline hardening:
- deterministic cell_class across PYTHONHASHSEED
- negative-pair masking & reference parity in lgtrain
- configurable crop_pair shift_frac
- WIDE_META_ERR in camsim and SimDataset
"""
from __future__ import annotations

import json
import os
import subprocess
import sys

import cv2
import numpy as np
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from fre import paths  # noqa: E402

paths.setup()


def _warped_corr(d):
    h0, w0 = d["img0"].shape
    back = cv2.warpPerspective(d["img1"], d["H_0to1"], (w0, h0), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    vb = cv2.warpPerspective(d["mask1"].astype(np.uint8), d["H_0to1"], (w0, h0),
                             flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0
    m = d["mask0"] & vb
    m = cv2.erode(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    if int(m.sum()) < 64:
        return None
    return float(np.corrcoef(back[m], d["img0"][m])[0, 1])


def test_cell_class_deterministic_across_hash_seeds():
    snippet = (
        "import json, sys; "
        f"sys.path.insert(0, {HERE!r}); "
        "from fre import sites; "
        "ex = sites.Excluder({'lat0': 26.9, 'lon0': 71.9, 'buffer_m': 1000.0, "
        "'exclusion': [{'lat': 26.9, 'lon': 71.9, 'r_m': 100.0}]}); "
        "out = [sites.cell_class(ex, 26.9 + 0.05 * i, 71.9 + 0.05 * j) "
        "for i in range(-7, 8) for j in range(-7, 8)]; "
        "print(json.dumps(out))"
    )
    results = []
    for seed in ("1", "999"):
        env = {**os.environ, "PYTHONHASHSEED": seed}
        r = subprocess.run([sys.executable, "-c", snippet], capture_output=True, text=True, env=env)
        assert r.returncode == 0, r.stderr
        results.append(json.loads(r.stdout))
    assert results[0] == results[1]
    assert "val" in results[0] and "train" in results[0]


def _rand_lg_batch(torch, lgtrain, g, counts):
    sizes = [(320, 256), (288, 224), (256, 256)]
    f0s, f1s, Hs, m0s, m1s = [], [], [], [], []
    for (n0, n1), (w, h) in zip(counts, sizes):
        H = torch.eye(3) + 0.03 * torch.randn(3, 3, generator=g)
        H[2, :2] *= 0.01
        H[2, 2] = 1.0
        kp0 = torch.rand(1, n0, 2, generator=g) * torch.tensor([w - 1.0, h - 1.0])
        k = min(n0, n1)
        kp1 = torch.rand(1, n1, 2, generator=g) * torch.tensor([w - 1.0, h - 1.0])
        kp1[0, :k] = lgtrain.warp(H, kp0[0, :k]) + 1.5 * torch.randn(k, 2, generator=g)

        def f(kp):
            return {
                "keypoints": kp,
                "descriptors": torch.nn.functional.normalize(torch.randn(1, kp.shape[1], 128, generator=g), dim=-1),
                "image_size": torch.tensor([[w, h]], dtype=torch.float32),
            }

        f0s.append(f(kp0))
        f1s.append(f(kp1))
        Hs.append(H)
        m0s.append(torch.rand(h, w, generator=g) > 0.05)
        m1s.append(torch.rand(h + 3, w - 5, generator=g) > 0.05)
    return f0s, f1s, Hs, m0s, m1s


def test_lgtrain_neg_mask_and_ref_parity():
    torch = pytest.importorskip("torch")
    from fre import lgtrain

    torch.manual_seed(0)
    lg = lgtrain.make_lg("disk", flash=False).train()
    g = torch.Generator().manual_seed(7)
    batch = _rand_lg_batch(torch, lgtrain, g, [(60, 80), (45, 40), (20, 50)])
    f0s, f1s, Hs, m0s, m1s = batch

    # Check gt_assignment_batched directly with mixed neg_mask
    M = max(f["keypoints"].shape[1] for f in f0s) + 1
    N = max(f["keypoints"].shape[1] for f in f1s) + 1
    v0 = torch.stack([torch.arange(M) < f["keypoints"].shape[1] for f in f0s])
    v1 = torch.stack([torch.arange(N) < f["keypoints"].shape[1] for f in f1s])
    mixed = torch.tensor([False, True, False], dtype=torch.bool)
    b0, b1 = lgtrain.gt_assignment_batched(
        lgtrain._pad_feats(f0s, "keypoints", M), lgtrain._pad_feats(f1s, "keypoints", N),
        v0, v1, torch.stack(Hs), lgtrain._pad_masks(m0s), lgtrain._pad_masks(m1s), neg_mask=mixed,
    )
    n0_neg, n1_neg = f0s[1]["keypoints"].shape[1], f1s[1]["keypoints"].shape[1]
    assert (b0[1, :n0_neg] == -1).all() and (b0[1, n0_neg:] == -2).all()
    assert (b1[1, :n1_neg] == -1).all() and (b1[1, n1_neg:] == -2).all()
    for i in (0, 2):
        g0, g1 = lgtrain.gt_assignment(f0s[i]["keypoints"][0], f1s[i]["keypoints"][0], Hs[i], m0s[i], m1s[i])
        assert (b0[i, :len(g0)] == g0).all() and (b1[i, :len(g1)] == g1).all()

    # Check pair_losses_batched vs pair_losses_batched_ref on mixed and all-negative masks
    for neg_mask in (mixed, torch.tensor([True, True, True], dtype=torch.bool)):
        outs = []
        for fn in (lgtrain.pair_losses_batched_ref, lgtrain.pair_losses_batched):
            lg.zero_grad()
            loss, st = fn(lg, *batch, conf_weight=1.0, neg_mask=neg_mask)
            loss.backward()
            grad = torch.cat([p.grad.flatten() for p in lg.parameters() if p.grad is not None])
            outs.append((loss.detach(), st, grad))
        (lr, sr, gr), (ln, sn, gn) = outs
        assert torch.isfinite(ln) and float(ln) > 0.0
        assert abs(float(lr) - float(ln)) <= 1e-5 * abs(float(lr)), (float(lr), float(ln))
        assert gn.abs().sum() > 0
        assert torch.nn.functional.cosine_similarity(gr, gn, dim=0) > 0.9999
        for i, (a, b) in enumerate(zip(sr, sn)):
            assert all(a[k] == b[k] for k in ("n_gt", "n_pred", "correct", "neg_pred")), (a, b)
            assert all(abs(a[k] - b[k]) <= 1e-5 * max(1.0, abs(a[k])) for k in ("nll", "nll_last", "conf")), (a, b)
            if neg_mask[i]:
                assert b["n_gt"] == 0 and b["correct"] == 0 and b["neg_pred"] == b["n_pred"]
            else:
                assert b["neg_pred"] == 0
        if not neg_mask.all():
            assert sum(sn[i]["n_gt"] for i in range(len(sn)) if not neg_mask[i]) > 0


def test_crop_pair_shift_frac():
    pytest.importorskip("torch")
    import margin_sweep as MS
    import train
    from fre import camsim, fakemap

    # 1. Exact shift-amplitude check on an unclipped synthetic pair
    H_syn = np.array([[1.0, 0.0, 128.0], [0.0, 1.0, 128.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    syn = {
        "img0": np.zeros((256, 256), dtype=np.float32),
        "mask0": np.ones((256, 256), dtype=bool),
        "img1": np.zeros((512, 512), dtype=np.float32),
        "mask1": np.ones((512, 512), dtype=bool),
        "H_0to1": H_syn,
    }
    size = 128

    def max_shift(sf, n_trials=40):
        c0 = np.array([size / 2 - 0.5, size / 2 - 0.5, 1.0])
        c1 = np.array([size / 2 - 0.5, size / 2 - 0.5])
        mx = 0.0
        for k in range(n_trials):
            e = train.crop_pair(syn, size, np.random.default_rng(k), shift_frac=sf)
            assert e["img0"].shape == (size, size) and e["img1"].shape == (size, size)
            assert np.isfinite(e["H_0to1"]).all() and np.isclose(e["H_0to1"][2, 2], 1.0)
            p = e["H_0to1"] @ c0
            d = np.abs(p[:2] / p[2] - c1).max()
            mx = max(mx, float(d))
        return mx

    assert max_shift(0.0, 10) <= 1.0
    m_small = max_shift(0.125, 40)
    m_large = max_shift(0.40, 40)
    assert m_small <= int(round(size * 0.125)) + 1.0
    assert m_large > size * 0.25 and m_large > m_small + 10.0

    # 2. Homography alignment check on a real simulated visible pair
    fm = fakemap.FakeMap()
    site = fakemap.fake_site(fm)
    rng = np.random.default_rng(11)
    c = camsim.sample_camera(site["camera"], rng, alt=600.0)
    d = camsim.simulate(fm, fm.lat0, fm.lon0, c, rng, MS.CONFIGS["m0.30"], 1.0, site["camera"], modality="visible")
    assert d is not None and _warped_corr(d) > 0.8
    checked = 0
    for sf in (0.0, 0.125, 0.40):
        for k in range(4):
            e = train.crop_pair(d, size, np.random.default_rng(100 + k), shift_frac=sf)
            assert max(e["img0"].shape) <= size and max(e["img1"].shape) <= size
            assert np.isfinite(e["H_0to1"]).all() and np.isclose(e["H_0to1"][2, 2], 1.0)
            corr = _warped_corr(e)
            if corr is not None:
                assert corr > 0.70, (sf, k, corr)
                checked += 1
    assert checked >= 6


def test_camsim_wide_meta_err(tmp_path, monkeypatch):
    import margin_sweep as MS
    from fre import camsim, fakemap, sites

    assert hasattr(camsim, "WIDE_META_ERR")
    assert camsim.WIDE_META_ERR == {"alt_frac": 0.08, "yaw_deg": 6.0, "tilt_deg": 2.0}
    for k in ("alt_frac", "yaw_deg", "tilt_deg"):
        assert camsim.WIDE_META_ERR[k] > camsim.META_ERR[k]

    monkeypatch.setenv("FRE_FAKE_MAP", "1")
    fm = sites.load_maps()
    site = fakemap.fake_site(fm)
    rng = np.random.default_rng(42)
    c = camsim.sample_camera(site["camera"], rng, alt=600.0)
    d = camsim.simulate(fm, fm.lat0, fm.lon0, c, rng, MS.CONFIGS["m0.20"], 1.0, site["camera"],
                        modality="visible", meta_err=camsim.WIDE_META_ERR)
    assert d is not None
    assert _warped_corr(d) > 0.75

    # SimDataset forwards meta_err cleanly
    json.dump(site, open(tmp_path / "sites.json", "w"))
    ds = sites.SimDataset(str(tmp_path), "train", epoch_len=2, seed=0, maps=fm, meta_err=camsim.WIDE_META_ERR)
    assert ds.meta_err == camsim.WIDE_META_ERR
    sample = ds[0]
    assert sample is not None and np.isfinite(sample["H_0to1"]).all()
