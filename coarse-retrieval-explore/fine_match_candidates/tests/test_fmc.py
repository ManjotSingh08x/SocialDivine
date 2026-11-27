"""Synthetic data only: crop geometry, K maths of report.py, SP+LG mask filtering with random weights (CPU)."""
import os

import numpy as np
import pandas as pd
import pytest

import geometry
import report


def test_match_geometry_hand_values():
    # 400 x 300 query at 1 m/px, level 2 m/px -> margin 0.5 * 256 * 2 = 256 m per side
    g = geometry.match_geometry({"shape": (300, 400), "gsd": 1.0, "uav_px": (199.5, 149.5)}, 2.0)
    # crop 912 x 812 m; g_m = max(1/1.5, 912/960) = 0.95
    assert g["g_m"] == pytest.approx(0.95)
    assert (g["wc"], g["hc"]) == (960, 855)
    assert (g["rw"], g["rh"]) == (421, 316)
    assert g["quav"][0] == pytest.approx(200 * 421 / 400 - 0.5)


def test_largest_k():
    c = np.array([1.0, 2.0, 3.0, 4.0])
    assert report.largest_k(c, 2.5) == 2
    assert report.largest_k(c, 0.5) == 0
    assert report.largest_k(c, 10) == 4


def _fake_pairs(tmp_path):
    rows = []
    for v, per in (("xoftr_fp16", 1000.0), ("splg_2048_adapt_cache", 100.0)):
        for f in range(3):
            n = 4 if v.startswith("xoftr") else 8
            for k in range(1, n + 1):
                rows.append({"variant": v, "frame_id": f"f{f}", "band": "a", "alt": 100, "level": 1, "g_m": 1,
                             "q_w": 10, "q_h": 10, "crop_w": 20, "crop_h": 20, "rank": k, "hit": int(k == 1),
                             "query_prep_ms": 10.0, "qfeat_ms": 0.0, "render_ms": 0.0, "feat_ms": 0.0,
                             "match_ms": per * (1 + f), "ransac_ms": 0.0, "n_kp0": 1, "n_kp1": 1,
                             "n_matches": 0, "inliers": 0, "lg_layers": ""})
    pd.DataFrame(rows).to_csv(tmp_path / "pairs.csv", index=False)


def test_report_k_equal_and_extrapolation(tmp_path):
    _fake_pairs(tmp_path)
    report.main([str(tmp_path), "--budget-k", "16", "--deadline-s", "24", "--coarse-ms", "0", "--k-cap", "256"])
    import json
    s = json.load(open(tmp_path / "k_summary.json"))
    # XoFTR K=16 extrapolated: median frame (f1) 10 + 16 * 2000 = 32010 ms; SP+LG median frame: 10 + K * 200
    assert s["budget_ms"]["median"] == pytest.approx(32010)
    assert s["variants"]["splg_2048_adapt_cache"]["k_equal_median"] == 160
    # deadline 24000: SP+LG max frame (300 ms/candidate) -> (24000 - 10) / 300 = 79
    assert s["variants"]["splg_2048_adapt_cache"]["k_deadline_max"] == 79
    assert os.path.exists(tmp_path / "latency_vs_k.png")


def test_splg_drops_keypoints_on_invalid_pixels():
    torch = pytest.importorskip("torch")
    from matchers import SPLGMatcher
    torch.manual_seed(0)
    m = SPLGMatcher(None, None, max_kp=256, fp16=False, device="cpu")  # random weights
    rng = np.random.default_rng(0)
    img = rng.random((96, 128), dtype=np.float32)
    mask = np.ones(img.shape, bool)
    mask[:, 64:] = False
    m.prepare_query(img, mask)
    kp = m._qfeat["keypoints"][0].numpy()
    assert len(kp) > 0 and (kp[:, 0] < 64.5).all()
    out = m.match_crops([img, img], [mask, mask])
    assert len(out) == 2 and all(r["p0"].shape[1] == 2 for r in out)


def test_frame_that_runs_out_stays_flat():
    rows = []
    for f, n in (("full", 6), ("short", 3)):
        for k in range(1, n + 1):
            rows.append({"variant": "v", "frame_id": f, "rank": k, "query_prep_ms": 0.0, "qfeat_ms": 0.0,
                         "render_ms": 0.0, "feat_ms": 0.0, "match_ms": 10.0, "ransac_ms": 0.0})
    curves, measured, kmax = report.frame_curves(pd.DataFrame(rows), 10)
    assert kmax["v"] == 6
    full, short = curves["v"]
    assert full[9] == pytest.approx(100.0)      # beyond K_max: extrapolated
    assert short[9] == pytest.approx(30.0)      # ran out after 3: flat
