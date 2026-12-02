"""Unit tests for zero-training DISK+LightGlue inference improvements and position consensus."""
import inspect
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from fre import paths  # noqa: E402

paths.setup()
torch = pytest.importorskip("torch")


def test_parabolic_subpixel_refinement():
    from fre.feats import refine_keypoints_parabolic

    H, W = 32, 32
    tx, ty = 10.35, 14.25
    ys = torch.arange(H, dtype=torch.float32)[:, None]
    xs = torch.arange(W, dtype=torch.float32)[None, :]
    sigma = 1.5
    heatmap = torch.exp(-((xs - tx) ** 2 + (ys - ty) ** 2) / (2.0 * sigma ** 2))

    # Interior peak recovery + boundary safety + flat/non-concave interior safety
    kps = torch.tensor([
        [10.0, 14.0],         # integer peak near (10.35, 14.25)
        [0.0, 0.0],           # top-left boundary
        [W - 1.0, 0.0],       # top-right boundary
        [0.0, H - 1.0],       # bottom-left boundary
        [W - 1.0, H - 1.0],   # bottom-right boundary
    ], dtype=torch.float32)

    refined = refine_keypoints_parabolic(heatmap, kps)
    assert refined.shape == kps.shape
    assert torch.isfinite(refined).all()

    err = torch.hypot(refined[0, 0] - tx, refined[0, 1] - ty).item()
    assert err < 0.06, f"sub-pixel refinement error {err:.4f} px >= 0.06 px (got {refined[0].tolist()})"

    # Boundary points must stay clamped and unshifted
    assert torch.allclose(refined[1:], kps[1:])
    assert (refined[:, 0] >= 0.0).all() and (refined[:, 0] <= W - 1.0).all()
    assert (refined[:, 1] >= 0.0).all() and (refined[:, 1] <= H - 1.0).all()

    # Empty keypoints and tiny heatmaps stay safe
    empty = refine_keypoints_parabolic(heatmap, torch.zeros((0, 2), dtype=torch.float32))
    assert empty.shape == (0, 2)
    tiny = refine_keypoints_parabolic(torch.ones((2, 2)), torch.tensor([[0.0, 1.0]]))
    assert tiny.shape == (1, 2) and torch.isfinite(tiny).all()


def test_exp_diagnostic_arms_and_docs_parity():
    import exp

    exp.register()
    assert set(exp.A.ARM_DOCS) == set(exp.A.ARMS)

    for arm, doc in exp.A.ARM_DOCS.items():
        assert isinstance(doc, tuple) and len(doc) == 5, (arm, doc)
        assert all(isinstance(s, str) and len(s.strip()) > 0 for s in doc), (arm, doc)

    diag_expected = {
        "F_disk_subpx": {"subpixel": True},
        "F_disk_notr": {"det_thr": -1e9, "subpixel": True},
        "F_disk_fp16": {"fp16": True},
    }
    for arm, want_kw in diag_expected.items():
        assert arm in exp.A.ARMS and arm in exp.A.ARM_DOCS
        inner, sets, _ = exp.A.ARMS[arm]
        assert inner == "fre|disk|disk|official"
        assert len(sets) == len(exp.SETTINGS)
        for st in sets:
            for k, v in want_kw.items():
                assert st["kw"].get(k) == v, (arm, st["kw"])

    valid_params = set(inspect.signature(exp.FreLG.__init__).parameters) - {"self"}
    for arm, (inner, sets, _) in exp.A.ARMS.items():
        if not inner.startswith("fre|"):
            continue
        for st in sets:
            bad = set(st["kw"]) - valid_params
            assert not bad, f"{arm}: invalid FreLG kwarg(s) {bad}"


def _make_synthetic_frame(fid, band, alt, cands, lat0=26.9, lon0=71.9, tile_m=200.0, cam_fx=320.0):
    """Build (L, Z) in the exact fine_retrieval_exp / ablate.py cache schema."""
    import consensus

    sigma = consensus.SC.reference_sigma(alt, cam_fx)
    n = len(cands)
    pos = np.array([c["pos"] for c in cands], dtype=np.float64)
    est_lat = np.empty(n, dtype=np.float64)
    est_lon = np.empty(n, dtype=np.float64)
    for i, c in enumerate(cands):
        dx, dy = c["offset_sigma"][0] * sigma, c["offset_sigma"][1] * sigma
        est_lat[i], est_lon[i] = consensus._xy_to_latlon(np.array([dx, dy], dtype=np.float64), lat0, lon0)

    L = {
        "frame_id": fid,
        "band": band,
        "alt": float(alt),
        "cam_fx": float(cam_fx),
        "lat_gt": float(lat0),
        "lon_gt": float(lon0),
        "tile_m": float(tile_m),
        "pos": pos,
        "hit": np.array([c.get("hit", False) for c in cands], dtype=bool),
        "idx": {
            "H_heldout": np.arange(n, dtype=np.int64),
            "I_heldout": np.arange(n, dtype=np.int64),
        },
    }
    Z = {
        "rows": np.arange(n, dtype=np.int32),
        "est_lat": est_lat,
        "est_lon": est_lon,
        "inliers": np.array([c["inliers"] for c in cands], dtype=np.int32),
        "n_matches": np.array([c.get("n_matches", c["inliers"] * 2) for c in cands], dtype=np.int32),
        "fail": np.array([c["fail"] for c in cands], dtype=np.int32),
        "scale": np.ones(n, dtype=np.float64),
        "rot_deg": np.zeros(n, dtype=np.float64),
    }
    return L, Z


def test_consensus_clustering_and_oof_guard(tmp_path, monkeypatch):
    import consensus

    band_alts = [("150-300", 200.0), ("300-500", 400.0), ("500-800", 600.0), ("800-1200", 1000.0), ("ge1200", 1500.0)]
    frames = []
    for i in range(10):
        band, alt = band_alts[i % len(band_alts)]
        if i < 9:
            # Rank 0: isolated wrong candidate with 14 inliers (> 8 sigma)
            # Ranks 1 & 2: two distinct candidates (tile centres 160m > tile_m/2 apart) at 10 inliers each near truth (< 1 sigma)
            cands = [
                {"pos": [1000.0, 1000.0], "offset_sigma": (12.0, 0.0), "inliers": 14, "fail": 1, "hit": False},
                {"pos": [0.0, 0.0], "offset_sigma": (0.2, 0.1), "inliers": 10, "fail": 1, "hit": True},
                {"pos": [160.0, 0.0], "offset_sigma": (-0.1, 0.2), "inliers": 10, "fail": 1, "hit": True},
            ]
        else:
            # Trap frame: only an isolated 14-inlier wrong candidate + a scale-failed candidate (fail=3)
            cands = [
                {"pos": [1000.0, 1000.0], "offset_sigma": (12.0, 0.0), "inliers": 14, "fail": 1, "hit": False},
                {"pos": [0.0, 0.0], "offset_sigma": (0.1, 0.1), "inliers": 10, "fail": 3, "hit": True},
            ]
        L, Z = _make_synthetic_frame(f"f{i:02d}", band, alt, cands)
        frames.append(consensus.Frame(L, Z))

    # 1. Direct clustering check: consensus recovers the true position (< 1 sigma) over the 14-inlier wrong candidate
    F0 = frames[0]
    cl = consensus.best_cluster(F0, F0.sel("H_heldout", 32), n_low=10, r=2)
    assert cl is not None
    assert cl["sum"] == 20.0 and cl["count"] == 2
    assert np.hypot(*cl["mean_xy"]) < F0.sigma

    # 2. Vote dedupe check: candidates with tile centres within tile_m/2 and agreeing estimates collapse to 1 vote
    Ld, Zd = _make_synthetic_frame(
        "f_dedupe", "500-800", 600.0,
        [
            {"pos": [0.0, 0.0], "offset_sigma": (0.1, 0.0), "inliers": 10, "fail": 1, "hit": True},
            {"pos": [40.0, 0.0], "offset_sigma": (0.15, 0.0), "inliers": 11, "fail": 1, "hit": True},
        ],
    )
    Fd = consensus.Frame(Ld, Zd)
    cld = consensus.best_cluster(Fd, Fd.sel("H_heldout", 32), n_low=10, r=2)
    assert cld is not None and cld["count"] == 1 and cld["sum"] == 11.0 and cld["best_row"] == 1

    # 3. 5-fold OOF CV respects the hard wrong <= 0.5% guard and beats baseline first_accepted@12
    res = consensus.cv_evaluate(frames, base_thr=12, guard_wrong=0.005)
    assert res["baseline"]["wrong"] == 1.0
    assert res["baseline"]["mean_points"] == -20.0
    assert res["full_tune"]["guard_passed"] is True
    assert res["full_tune"]["wrong"] <= 0.005
    assert res["oof"]["n_folds"] == 5
    assert res["oof"]["wrong"] <= 0.005
    assert res["oof"]["mean_points"] > 8.0
    assert res["oof"]["delta_points"] > 25.0
    assert set(res["by_band"]) == {"<300", "300-800", "800-1200", ">=1200"}
    assert all(row["oof_delta"] > 0 for row in res["by_band"].values())

    # 4. Freeze + test guard rails (refuse without --allow-test / frozen file, paired bootstrap works when allowed)
    monkeypatch.setattr(consensus.A, "FROZEN", str(tmp_path / "frozen"))
    monkeypatch.setattr(consensus.A, "OUT", str(tmp_path / "results"))
    monkeypatch.setattr(consensus, "load_frames", lambda split, arm, margin, setting, limit=None: frames)

    with pytest.raises(SystemExit):
        consensus.cmd_test("F_disk", "m0.30", 0, allow_test=False)
    with pytest.raises(SystemExit):
        consensus.cmd_test("F_disk", "m0.30", 0, allow_test=True)

    consensus.cmd_tune("F_disk", "m0.30", 0, base_thr=12, freeze=True)
    assert os.path.exists(consensus.frozen_path("F_disk", "m0.30", 0))

    test_res = consensus.cmd_test("F_disk", "m0.30", 0, allow_test=True)
    assert test_res["consensus"]["wrong"] <= 0.005
    assert test_res["paired_bootstrap"]["n"] == 10
    assert test_res["paired_bootstrap"]["delta"] > 25.0
    assert test_res["paired_bootstrap"]["gained"] == 10 and test_res["paired_bootstrap"]["lost"] == 0
