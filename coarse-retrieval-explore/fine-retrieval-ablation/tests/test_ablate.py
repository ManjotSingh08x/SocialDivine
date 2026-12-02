"""ablate.py / matchers_extra.py: synthetic checks, no GPU or data."""
import os
import sys

import numpy as np
import pandas as pd
import pytest
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

import ablate as A  # noqa: E402
import matchers_extra as X  # noqa: E402


def _unit(n, d=16, seed=0):
    v = np.random.default_rng(seed).normal(size=(n, d))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def test_mutual_nn_identity_and_ratio():
    d = torch.tensor(_unit(20), dtype=torch.float32)
    i0, i1 = X.mutual_nn(d, d)
    assert (i0 == i1).all() and len(i0) == 20
    perm = torch.randperm(20)
    i0, i1 = X.mutual_nn(d, d[perm])
    assert (perm[i1] == i0).all()
    g = torch.Generator().manual_seed(0)
    noisy = lambda x: torch.nn.functional.normalize(x + 0.01 * torch.randn(x.shape, generator=g), dim=1)
    crop = noisy(d)
    twins = torch.cat([crop, crop[:5]], 0)              # two identical partners for the first 5: ratio 1
    i0, _ = X.mutual_nn(d, twins, ratio=0.8)
    assert set(i0.tolist()) == set(range(5, 20))
    e = torch.zeros(0, 16)
    assert len(X.mutual_nn(e, d)[0]) == 0


def test_gt_shift_maps_nadir_to_truth():
    quav = (100.0, 80.0)
    s = A.gt_shift(27.0, 71.0, 27.0, 71.0, 2.0, 400, 300, quav)
    assert np.allclose(np.array(quav) + s, [199.5, 149.5])          # crop centre pixel
    s2 = A.gt_shift(27.0, 71.0 + 10 / 99000, 27.0, 71.0, 2.0, 400, 300, quav)   # truth ~10 m east
    assert 4.0 < (s2 - s)[0] < 6.0 and abs((s2 - s)[1]) < 1e-6


def test_funnel_metrics_perfect_and_broken():
    rng = np.random.default_rng(1)
    kp0 = rng.uniform(10, 90, size=(30, 2))
    shift = np.array([50.0, 20.0])
    kp1 = kp0 + shift
    d = _unit(30)
    mask = np.ones((200, 200), bool)
    inl = np.ones(30, bool)
    H = np.array([[1, 0, 50.0], [0, 1, 20.0], [0, 0, 1]])
    f = A.funnel_metrics(kp0, d, kp1, d, shift, mask, kp0, kp1, inl, H, (40.0, 40.0))
    assert f["rep3"] == 1.0 and f["nnprec3"] == 1.0 and f["mnn_gt3"] == 30
    assert 0 < f["rep3_chance"] < 0.1                               # 30 keypoints on 200 x 200 px
    assert f["match_gt3"] == 30 and f["inl_gt3"] == 30 and f["h_err_px"] < 1e-9
    f = A.funnel_metrics(kp0, d, kp1, _unit(30, seed=9), shift, mask, kp0, kp1[::-1], inl, None, (40.0, 40.0))
    assert f["rep3"] == 1.0 and f["nnprec3"] < 0.3                  # detector fine, descriptors broken
    assert f["match_gt3"] <= 2 and np.isnan(f["h_err_px"])
    f = A.funnel_metrics(None, None, None, None, shift, mask, np.zeros((0, 2)), np.zeros((0, 2)), [], None, (0, 0))
    assert f["n_match"] == 0 and "rep3" not in f                     # detector-free: matcher / RANSAC stages only


def test_with_threshold():
    Z = {"fail": np.array([0, 1, 1 | 2, -2, 8]), "inliers": np.array([40, 20, 20, 3, 50]),
         "accepted": np.array([True, False, False, False, False])}
    z = A.with_threshold(Z, 15)
    assert z["accepted"].tolist() == [True, True, False, False, False]
    assert z["fail"].tolist() == [0, 0, 2, -2, 8]
    z = A.with_threshold(Z, 45)
    assert z["accepted"].tolist() == [False] * 5 and z["fail"][0] == 1


def test_affine4_recovers_translation():
    rng = np.random.default_rng(2)
    p0 = rng.uniform(0, 300, size=(40, 2)).astype(np.float32)
    p1 = p0 + np.array([12.0, -7.0], np.float32)
    p1[:10] = rng.uniform(0, 300, size=(10, 2))                      # 25 % outliers
    H, inl = A.homography_variant("affine4")(p0, p1)
    assert np.allclose(H[:2, 2], [12, -7], atol=0.5) and inl[10:].all()


def test_arms_table_valid():
    import live
    assert set(A.ARM_DOCS) == set(A.ARMS) and all(len(d) == 5 and all(d) for d in A.ARM_DOCS.values())
    for k, (inner, sets, what) in A.ARMS.items():
        assert sets and what
        for s in sets:
            assert set(s) == {"ov", "kw", "x"}
            assert set(s["ov"]) <= set(live.OVERRIDE_KEYS), k
            assert set(s["x"]) <= {"fp32", "ransac_method", "query_pre"}, k
        assert inner in A.FM.MATCHERS or inner in ("sp_mnn", "sp_superglue") or inner.startswith("lg_")


def test_preprocess():
    img = np.linspace(0, 1, 64 * 64, dtype=np.float32).reshape(64, 64)
    mask = np.ones_like(img, bool)
    mask[:, :8] = False
    inv = A.preprocess("invert", img, mask)
    assert np.allclose(inv[:, 8:], 1 - img[:, 8:]) and np.allclose(inv[:, :8], img[:, :8])
    assert A.preprocess("clahe", img, mask).shape == img.shape


def test_select_baseline_safe_best(monkeypatch, tmp_path):
    monkeypatch.setattr(A, "FROZEN", str(tmp_path))
    monkeypatch.setattr(A, "ARMS", {"T1": ("sp_mnn", [A.St(), A.St(kw={"ratio": 0.9})], "x")})
    monkeypatch.setattr(A.MS, "frames", lambda split, *a, **k: [None] * 4)
    rows = []
    for f in range(4):
        for s in (0, 1):
            for t in A.THRESHOLDS:
                pts = {(0, 30): 2.0, (1, 20): 5.0, (1, 25): 4.9}.get((s, t), 1.0)
                for coarse in A.MS.COARSES:
                    rows.append(dict(frame_id=f"f{f}", config=f"s{s}_t{t}", setting=s, thr=t, rule=A.MS.OBJ_RULE,
                                     k=A.MS.OBJ_K, coarse=coarse, points=pts))
    monkeypatch.setattr(A, "score", lambda *a, **k: pd.DataFrame(rows))
    fz = A.select("T1", "m0.50", log=lambda *a: None)
    v = {k: x["cfg"] for k, x in fz["variants"].items()}
    assert v == {"arm_default": "s0_t30", "best": "s1_t20", "safe": "s1_t25"}
    with pytest.raises(SystemExit):
        A.select("T1", "m0.50", log=lambda *a: None)
    loaded, sha = A.load_frozen("T1", "m0.50")
    assert loaded["variants"]["best"]["thr"] == 20 and len(sha) == 64


def test_run_refuses_test_split():
    with pytest.raises(SystemExit):
        A.main(["run", "--split", "test", "--arms", "A0"])
    with pytest.raises(SystemExit):
        A.run("test", ["A0"], ["m0.50"])


def test_test_refuses_overwrite(monkeypatch, tmp_path):
    monkeypatch.setattr(A, "OUT", str(tmp_path))
    (tmp_path / "test_T1_m0.50.csv").write_text("x\n")
    with pytest.raises(SystemExit):
        A.test("T1", "m0.50", log=lambda *a: None)
