"""margin_sweep: the gsd_margin resolution control, config table, selection (global / schedule / CV) and guards."""
import json

import numpy as np
import pandas as pd
import pytest

import live
import margin_sweep as M

S, geometry = live.S, live.geometry
INFO = {"shape": (480, 640), "gsd": 2.0, "uav_px": (320.0, 240.0)}


def test_gsd_margin_equal_is_identity_and_holds_resolution():
    with live.patched([(S, "CROP_MARGIN_TILES", 0.3)]):
        ref = geometry.match_geometry(INFO, 4.0)
        same = live.gsd_margin_geometry(0.3)(INFO, 4.0)
        held = live.gsd_margin_geometry(0.5)(INFO, 4.0)
    with live.patched([(S, "CROP_MARGIN_TILES", 0.5)]):
        base = geometry.match_geometry(INFO, 4.0)
    assert same == ref
    assert held["g_m"] == base["g_m"] and (held["rw"], held["rh"]) == (base["rw"], base["rh"])
    assert held["wc"] < base["wc"]                  # smaller crop, same pixels
    assert S.CROP_MARGIN_TILES == 0.5                # restored by patched


def test_gsd_margin_patch_restores_geometry():
    orig = geometry.match_geometry

    class Dummy:
        name, min_inliers = "minimalg2048", 30
    with live.patched(live.override_patches(Dummy(), {"crop_margin": 0.1, "gsd_margin": 0.5})):
        assert geometry.match_geometry is not orig and S.CROP_MARGIN_TILES == 0.1
    assert geometry.match_geometry is orig and S.CROP_MARGIN_TILES == 0.5


def test_configs_table():
    assert M.CONFIGS[M.BASELINE] == {"crop_margin": 0.5}
    assert {"m0.10_g0.50", "m0.50_g0.10", "m0.00"} <= set(M.CONFIGS)
    assert all(set(v) <= {"crop_margin", "gsd_margin"} for v in M.CONFIGS.values())


def _toy_points():
    """40 frames: low-altitude frames prefer m0.10, high-altitude ones prefer m0.50."""
    rows, groups = {}, {}
    for i in range(40):
        fid = f"f{i:02d}"
        low = i % 2 == 0
        groups[fid] = "<300" if low else ">=1200"
        rows[fid] = {"m0.50": 0 if low else 6, "m0.10": 10 if low else -20, "m0.20": 4.0}
    return pd.DataFrame(rows).T, pd.Series(groups)


def test_pick_global_schedule_and_cv():
    P, g = _toy_points()
    order = ["m0.50", "m0.20", "m0.10"]
    assert M.pick_global(P, order) == "m0.20"            # means: m0.50 3, m0.20 4, m0.10 -5
    sched = M.pick_schedule(P, g, order)
    assert sched == {"<300": "m0.10", ">=1200": "m0.50"}
    cg, cs = M.cv_compare(P, g, order)
    assert cs > cg + 1


def test_pick_global_tie_prefers_order():
    P = pd.DataFrame({"a": [1.0, 1.0], "b": [1.0, 1.0]}, index=["x", "y"])
    assert M.pick_global(P, ["b", "a"]) == "b"


def test_select_guard_and_frozen(monkeypatch, tmp_path):
    monkeypatch.setattr(M, "frozen_path", lambda m: str(tmp_path / f"margin_{m}.json"))
    rows = []
    for i in range(10):
        for c, pts in (("m0.50", 3), ("m0.10", 6)):
            for coarse in M.COARSES:
                rows.append({"config": c, "frame_id": f"f{i}", "group": "<300", "rule": M.OBJ_RULE, "k": M.OBJ_K,
                             "coarse": coarse, "points": pts, "err_sigma": 1.0})
    monkeypatch.setattr(M, "score", lambda split, matcher, *a, **k: rows if split == "tune" else [])
    monkeypatch.setattr(M, "CONFIGS", {"m0.50": {"crop_margin": 0.5}, "m0.10": {"crop_margin": 0.1}})
    monkeypatch.setattr(M, "frames", lambda split, *a, **k: [None] * 10)
    fz = M.select("minimalg2048", log=lambda *a: None)
    assert fz["global_best"] == "m0.10" and fz["use_schedule"] is False
    assert fz["variants"] == {"baseline": "m0.50", "safe": "m0.10", "best": "m0.10"}
    with pytest.raises(SystemExit):
        M.select("minimalg2048", log=lambda *a: None)       # once
    M.select("minimalg2048", force=True, log=lambda *a: None)
    loaded, sha = M.load_frozen("minimalg2048")
    assert loaded["global_best"] == "m0.10" and len(sha) == 64
    with pytest.raises(SystemExit):
        M.load_frozen("splg2048")                          # no file for that matcher


def test_load_frozen_rejects_other_matcher(monkeypatch, tmp_path):
    p = tmp_path / "margin_minimalg2048.json"
    p.write_text(json.dumps({"matcher": "splg2048", "global_best": "m0.10", "schedule": {}, "use_schedule": False,
                             "configs": {}, "baseline": "m0.50"}))
    monkeypatch.setattr(M, "frozen_path", lambda m: str(p))
    with pytest.raises(SystemExit):
        M.load_frozen("minimalg2048")


def test_run_refuses_test_split():
    with pytest.raises(SystemExit):
        M.main(["run", "--split", "test", "--limit", "1"])


def test_test_refuses_overwrite(monkeypatch, tmp_path):
    monkeypatch.setattr(M, "results_root", lambda: str(tmp_path))
    (tmp_path / "margin_test.csv").write_text("x\n")
    with pytest.raises(SystemExit):
        M.test("minimalg2048", log=lambda *a: None)


def test_coverage():
    assert M.coverage(0, 0, 100, 100, 200, 200) == 1.0
    assert M.coverage(50, 0, 100, 100, 100, 100) == pytest.approx(0.5)
    assert M.coverage(300, 0, 100, 100, 200, 200) == 0.0
    assert M.coverage(np.array([0, 75]), 0, 100, 100, 200, 200).tolist() == [1.0, 0.75]


def test_select_requires_all_tune_frames(monkeypatch, tmp_path):
    monkeypatch.setattr(M, "frozen_path", lambda m: str(tmp_path / f"margin_{m}.json"))
    rows = [{"config": "m0.50", "frame_id": "f0", "group": "<300", "rule": M.OBJ_RULE, "k": M.OBJ_K,
             "coarse": c, "points": 1, "err_sigma": 1.0} for c in M.COARSES]
    monkeypatch.setattr(M, "score", lambda *a, **k: rows)
    monkeypatch.setattr(M, "frames", lambda split, *a, **k: [None] * 180)
    with pytest.raises(SystemExit, match="1 of 180"):
        M.select("minimalg2048", log=lambda *a: None)


def test_rendercheck_refuses_test_split():
    with pytest.raises(SystemExit):
        M.main(["rendercheck", "--split", "test", "--config", "m0.10"])


def test_pick_safe_prefers_larger_margin_within_tol():
    P = pd.DataFrame({"m0.50": [2.0], "m0.20_g0.50": [4.4], "m0.10_g0.50": [4.6], "m0.05_g0.50": [4.7]}, index=["f"])
    order = ["m0.50", "m0.20_g0.50", "m0.10_g0.50", "m0.05_g0.50"]
    assert M.pick_safe(P, order, "m0.05_g0.50") == "m0.10_g0.50"
    assert M.pick_safe(P, order, "m0.05_g0.50", tol=0.01) == "m0.05_g0.50"
