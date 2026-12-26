"""Tests for cascade config overrides, coarse operations (erode/sweep/flatfield/DEM AGL), and budget/cancel guards."""
from __future__ import annotations

import importlib
import json
import threading
import types

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("cv2")
pytest.importorskip("scipy")
pytest.importorskip("rasterio")

from thermal_geoloc import cascade, coarse_ops, dsmac, settings


# ---- 1. Cascade Defaults & GEOLOC_OVERRIDES Resolution ---------------------------------------------

def test_default_cascade_config_and_kernels():
    assert settings.FINE_SCHEDULE == "cascade"
    for k_on in ("retrieval", "dsmac_peaks", "dsmac_grad", "render", "phasecong"):
        assert settings.KERNELS[k_on] is True
    assert settings.KERNELS["rerank_render"] is False

    cfg = settings.resolve_cascade_config()
    assert cfg["name"] == "cascade"
    assert cfg["dsmac_border_erode"] is True
    assert cfg["dsmac_sweep_k"] == 9
    assert cfg["coarse_flatfield"] is True
    assert cfg["dem_agl_correction"] is True
    assert cfg["dem_agl_deadband_m"] == 40.0
    assert cfg["orient_rescue_enabled"] is True
    assert cfg["orient_rescue_min_inl"] == 170
    assert cfg["orient_rescue_max_reproj"] == pytest.approx(1.52)
    assert cfg["orient_rescue_max_try"] == 6
    assert cfg["orient_rescue_global_min_inl"] == 200
    assert cfg["orient_rescue_global_min_occ"] == pytest.approx(0.4375)
    assert cfg["orient_rescue_max_global_peaks"] == 2
    assert cfg["dem_patch_polish"] is False
    assert cfg["polish_view_carryover"] is True
    assert cfg["opt_shared_flatfield_cache"] is True
    assert cfg["opt_rc_qfeat_cache"] is True
    assert cfg["s1_k"] == 24
    assert cfg["s2b_k_tail_max"] == 28
    assert cfg["low_alt_max_agl_m"] == 200.0

    # Per-call overrides return a fresh dict without mutating CASCADE_CONFIG
    custom = settings.resolve_cascade_config(
        {"s1_k": 16, "dem_patch_polish": True, "verify_max_yaw_deg": -1.0}
    )
    assert custom["s1_k"] == 16
    assert custom["dem_patch_polish"] is True
    assert custom["verify_max_yaw_deg"] is None
    assert settings.CASCADE_CONFIG["s1_k"] == 24
    assert settings.CASCADE_CONFIG["dem_patch_polish"] is False


def test_geoloc_overrides_composes_cascade_and_kernel_toggles(tmp_path, monkeypatch):
    ov = tmp_path / "ov.json"
    ov.write_text(
        json.dumps(
            {
                "CASCADE_CONFIG.dsmac_border_erode": False,
                "CASCADE_CONFIG.dsmac_sweep_k": 5,
                "CASCADE_CONFIG.orient_rescue_enabled": False,
                "CASCADE_CONFIG.dem_patch_polish": True,
                "CASCADE_CONFIG.s1_k": 20,
            }
        )
    )
    monkeypatch.setenv("GEOLOC_OVERRIDES", str(ov))
    s2 = importlib.reload(settings)
    try:
        cfg = s2.resolve_cascade_config()
        assert cfg["s1_k"] == 20
        assert cfg["dsmac_border_erode"] is False
        assert cfg["dsmac_sweep_k"] == 5
        assert cfg["orient_rescue_enabled"] is False
        assert cfg["dem_patch_polish"] is True

        # Unknown nested key fails loudly
        ov.write_text(json.dumps({"CASCADE_CONFIG.no_such_option": True}))
        with pytest.raises(KeyError):
            importlib.reload(settings)

        # Selective per-kernel toggling
        ov.write_text(
            json.dumps(
                {
                    "KERNELS.phasecong": False,
                    "KERNELS.render": False,
                    "KERNELS.rerank_render": True,
                }
            )
        )
        s3 = importlib.reload(settings)
        assert s3.KERNELS["retrieval"] is True
        assert s3.KERNELS["dsmac_peaks"] is True
        assert s3.KERNELS["dsmac_grad"] is True
        assert s3.KERNELS["phasecong"] is False
        assert s3.KERNELS["render"] is False
        assert s3.KERNELS["rerank_render"] is True
    finally:
        monkeypatch.delenv("GEOLOC_OVERRIDES")
        importlib.reload(settings)


# ---- 2. Template Erosion, DSMAC Sweep, Shared Flat-Field, DEM AGL & Feature Cache ------------------

def test_erode_template_mask_and_sweep_opt():
    # Small template (< 12 px) is preserved verbatim
    tiny = np.ones((8, 8), dtype=bool)
    assert np.array_equal(coarse_ops.erode_template_mask(tiny), tiny)

    # Larger template erodes border pixels inward
    mask = np.zeros((40, 48), dtype=bool)
    mask[1:-1, 1:-1] = True
    er = coarse_ops.erode_template_mask(mask)
    assert er.dtype == bool and er.shape == mask.shape
    assert er.sum() < mask.sum() and not er[1, 1] and er[20, 24]

    # Explicit ks=3 erodes less than default ks=5
    er3 = coarse_ops.erode_template_mask(mask, ks=3)
    assert er.sum() < er3.sum() < mask.sum()

    rng = np.random.default_rng(7)
    I = rng.random((96, 96)).astype(np.float32)
    Vi = np.ones((96, 96), dtype=np.float32)
    T = rng.random((32, 32)).astype(np.float32)
    Vt = np.ones((32, 32), dtype=bool)
    Vt[:2, :] = False

    # k=1 sweep matches dsmac.orient_scores directly
    ts1, m1 = coarse_ops.build_sweep_templates(T, Vt, coarse_ops.SWEEP_GRIDS[1], erode_border=True)
    assert len(ts1) == 1 and np.array_equal(ts1[0], T)
    s_ref, vf_ref = dsmac.orient_scores(
        torch.from_numpy(I), torch.from_numpy(Vi), torch.from_numpy(ts1[0]), torch.from_numpy(m1.astype(np.float32))
    )
    s_opt, vf_opt, bi_opt = coarse_ops.orient_scores_sweep_opt(
        torch.from_numpy(I),
        torch.from_numpy(Vi),
        [torch.from_numpy(ts1[0])],
        torch.from_numpy(m1.astype(np.float32)),
        return_best_idx=True,
    )
    assert torch.allclose(s_opt, s_ref, atol=1e-6)
    assert torch.allclose(vf_opt, vf_ref, atol=1e-6)
    assert torch.all(bi_opt == 0)

    # k=5 sweep returns element-wise max across templates and valid best indices
    ts5, m5 = coarse_ops.build_sweep_templates(T, Vt, coarse_ops.SWEEP_GRIDS[5], erode_border=True)
    assert len(ts5) == 5
    s5, vf5, bi5 = coarse_ops.orient_scores_sweep_opt(
        torch.from_numpy(I),
        torch.from_numpy(Vi),
        [torch.from_numpy(x) for x in ts5],
        torch.from_numpy(m5.astype(np.float32)),
        return_best_idx=True,
    )
    assert s5.shape == (65, 65) and vf5.shape == (65, 65)
    assert int(bi5.min()) >= 0 and int(bi5.max()) < 5
    for idx, tpl in enumerate(ts5):
        si, _ = dsmac.orient_scores(
            torch.from_numpy(I), torch.from_numpy(Vi), torch.from_numpy(tpl), torch.from_numpy(m5.astype(np.float32))
        )
        assert torch.all(s5 >= si - 1e-6)
        sel = bi5 == idx
        if sel.any():
            assert torch.allclose(s5[sel], si[sel], atol=1e-6)

    # Cancel event aborts sweep cleanly
    ev = threading.Event()
    ev.set()
    assert coarse_ops.orient_scores_sweep_opt(
        torch.from_numpy(I),
        torch.from_numpy(Vi),
        [torch.from_numpy(x) for x in ts5],
        torch.from_numpy(m5.astype(np.float32)),
        cancel=ev,
    ) == (None, None, None)


def test_prepare_modes_fast_matches_reference():
    rng = np.random.default_rng(42)
    und = (rng.random((64, 80)) * 4000.0 + 1000.0).astype(np.float32)
    valid = np.ones((64, 80), dtype=bool)
    valid[:3, :] = False
    K = np.array([[100.0, 0.0, 40.0], [0.0, 100.0, 32.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    q1 = {"K": K, "und": und.copy(), "und_valid": valid.copy(), "agl": 500.0}
    q2 = {"K": K, "und": und.copy(), "und_valid": valid.copy(), "agl": 500.0}
    meta = {"yaw": "25.0", "pitch": "2.0", "roll": "-1.5", "alt": "500.0"}

    _, _, _, m_ref = cascade.prepare_modes(q1, use_fast=False)
    coarse_ops.ensure_shared_flatfield(q2, meta)
    _, _, _, m_fast = cascade.prepare_modes(q2, use_fast=True)

    for k in ("raw", "ff_clahe", "ff_dde"):
        assert np.allclose(m_ref[k], m_fast[k], atol=1e-6), k


def test_dem_agl_correction_modes():
    class _ConstDem:
        def __init__(self, val):
            self.val = float(val)
            self.transform = (0.01, 0.0, 10.0, 0.0, -0.01, 46.0)
            self.w = self.h = 100

        def sample(self, lats, lons):
            a = np.asarray(lats, dtype=np.float64)
            return np.full(a.shape, self.val, dtype=np.float64) if a.ndim else self.val

    # 1. Within deadband (diff = 15 m <= 40 m) -> inactive
    m1 = {"alt": "500.0", "alt_takeoff_pt_dem": "200.0", "lat_sc": "45.5", "lon_sc": "10.5"}
    me1, to1, i1 = coarse_ops.apply_dem_agl_correction(m1, _ConstDem(215.0), 45.5, 10.5, deadband_m=40.0)
    assert i1["active"] is False and i1["reason"] == "within_deadband" and to1 is None
    assert me1["alt"] == "500.0"

    # 2. Large plateau jump (takeoff=100, ground=350, alt=600 -> z_asl=700 -> agl_eff=350)
    m2 = {"alt": "600.0", "alt_takeoff_pt_dem": "100.0", "lat_sc": "45.5", "lon_sc": "10.5"}
    me2, to2, i2 = coarse_ops.apply_dem_agl_correction(m2, _ConstDem(350.0), 45.5, 10.5, deadband_m=40.0)
    assert i2["active"] is True and i2["reason"] == "datum_jump_corrected"
    assert float(me2["alt"]) == pytest.approx(350.0) and to2 == pytest.approx(350.0)
    assert float(me2["alt"]) + to2 == pytest.approx(700.0)

    # 3. Missing alt_takeoff_pt_dem -> stay datum-free (None) to avoid hilly-terrain altitude bias
    m3 = {"alt": "450.0", "lat_sc": "45.5", "lon_sc": "10.5"}
    me3, to3, i3 = coarse_ops.apply_dem_agl_correction(m3, _ConstDem(310.0), 45.5, 10.5, deadband_m=40.0)
    assert i3["active"] is False and i3["reason"] == "missing_takeoff_datum_free"
    assert float(me3["alt"]) == pytest.approx(450.0) and to3 is None

    # 4. Missing DEM -> inactive
    me4, to4, i4 = coarse_ops.apply_dem_agl_correction(m2, None, 45.5, 10.5, deadband_m=40.0)
    assert i4["active"] is False and i4["reason"] == "missing_dem" and to4 is None
    assert me4["alt"] == "600.0"


def test_qfeat_cache_avoids_duplicate_disk_extracts(monkeypatch):
    extract_calls = []

    def _fake_extract(matcher, img, mask, subpixel=False):
        extract_calls.append((img.shape, float(img.mean())))
        return {"kp": np.zeros((20, 2)), "desc": np.zeros((20, 128))}

    def _fake_match(matcher, qf, sf, filter_threshold=0.10):
        return {"p0": np.zeros((0, 2)), "p1": np.zeros((0, 2)), "scores": np.zeros((0,))}

    class _Maps:
        def render(self, la, lo, g, w, h):
            return np.full((h, w), 0.5, dtype=np.float32), np.ones((h, w), dtype=bool)

    class _Dem:
        def sample(self, la, lo):
            return 200.0

    monkeypatch.setattr(cascade, "extract_disk_features", _fake_extract)
    monkeypatch.setattr(cascade, "match_preextracted_disk", _fake_match)
    monkeypatch.setattr(
        cascade,
        "render_dem_perspective",
        lambda *a, **kw: (
            np.full((64, 80), 0.5, np.float32),
            np.ones((64, 80), bool),
            np.zeros((64, 80, 3), np.float64),
        ),
    )

    q_val = np.ones((64, 80), dtype=bool)
    K = np.array([[100.0, 0.0, 40.0], [0.0, 100.0, 32.0], [0.0, 0.0, 1.0]])
    v1 = np.full((64, 80), 0.2, np.float32)
    v2 = np.full((64, 80), 0.8, np.float32)
    R = np.eye(3)
    cfg = cascade.cascade_cfg(settings.resolve_cascade_config())
    qfc, qmc = {}, {}

    # Call 1: extracts s_feat (1) + 2 query views (2) = 3 calls
    cascade.run_pass2_dual_render_compare(
        None, _Maps(), _Dem(), [v1, v2], q_val, K, 0.0, 0.0, 0.0, 500.0,
        45.1, 10.45, R, 700.0, cfg, view_keys=("raw", "ff_dde"), qfeat_cache=qfc, qmask_cache=qmc,
    )
    assert len(extract_calls) == 3

    # Call 2 with same (view_keys, W_r, H_r): extracts ONLY s_feat (1) -> total 4 (not 6!)
    cascade.run_pass2_dual_render_compare(
        None, _Maps(), _Dem(), [v1, v2], q_val, K, 0.0, 0.0, 0.0, 500.0,
        45.1, 10.45, R, 700.0, cfg, view_keys=("raw", "ff_dde"), qfeat_cache=qfc, qmask_cache=qmc,
    )
    assert len(extract_calls) == 4


# ---- 3. Budget & Hard-Deadline Cancellation Guards in Orient Rescue & DEM Patch Polish -------------

def test_orient_rescue_and_dem_patch_respect_budget_and_cancel():
    cfg = cascade.cascade_cfg(settings.resolve_cascade_config())
    # Expired budget (t0=0.0): both ops must abort immediately without touching maps/matcher
    expired = cascade.Budget(0.0, 29.0, settings.CASCADE_COST_PRIOR_S)
    res_rescue = coarse_ops.run_orient_rescue(
        {"matcher": None, "maps": None, "dem": None},
        {},
        {"yaw": "0", "pitch": "0", "roll": "0", "alt": "500"},
        1.6,
        45.1,
        10.45,
        [(45.1, 10.45)],
        cfg,
        {},
        {},
        budget=expired,
    )
    assert res_rescue is None
    assert any(r[0] == "stage2e_orient_rc" for r in expired.refused)

    pose = types.SimpleNamespace(est_lat=45.1, est_lon=10.45, used_pnp=False)
    p_out, patch_info = coarse_ops.run_dem_patch_polish(
        None,
        None,
        np.zeros((64, 80), np.float32),
        np.ones((64, 80), bool),
        np.eye(3),
        0.0,
        0.0,
        0.0,
        500.0,
        45.1,
        10.45,
        pose,
        cfg,
        budget=expired,
    )
    assert p_out is pose
    assert patch_info["dem_patch_applied"] is False and patch_info["reason"] == "budget_refused"

    # Cancelled event: both ops must abort immediately
    ev = threading.Event()
    ev.set()
    b_cancel = cascade.Budget(1e18, 29.0, settings.CASCADE_COST_PRIOR_S, cancel=ev)
    res_rescue_c = coarse_ops.run_orient_rescue(
        {"matcher": None, "maps": None, "dem": None},
        {},
        {"yaw": "0", "pitch": "0", "roll": "0", "alt": "500"},
        1.6,
        45.1,
        10.45,
        [(45.1, 10.45)],
        cfg,
        {},
        {},
        budget=b_cancel,
    )
    assert res_rescue_c is None
    p_out2, patch_info2 = coarse_ops.run_dem_patch_polish(
        None,
        None,
        np.zeros((64, 80), np.float32),
        np.ones((64, 80), bool),
        np.eye(3),
        0.0,
        0.0,
        0.0,
        500.0,
        45.1,
        10.45,
        pose,
        cfg,
        budget=b_cancel,
    )
    assert p_out2 is pose and patch_info2["dem_patch_applied"] is False


# ---- 4. Localiser Coarse/Fine Dispatch Wiring (CAEVL Raw vs Shared Flat-Field) ---------------------

def test_localiser_candidates_wiring_keeps_caevl_raw():
    from thermal_geoloc import localise as L

    loc = L.Localiser.__new__(L.Localiser)
    loc.levels = [3.2]
    loc.by_level = {
        3.2: (
            np.array([45.10, 45.11]),
            np.array([10.45, 10.46]),
            np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float16),
        )
    }
    loc._mark = lambda *a, **kw: None
    seen = {}

    def _fake_qdesc(preview, valid=None):
        seen["caevl_preview_mean"] = float(preview.mean())
        return np.array([1.0, 0.0], dtype=np.float32)

    def _fake_dsmac(q_arg, g, lat_sc, lon_sc, k, **kw):
        seen["dsmac_is_q_ff"] = ("q_ff" not in q_arg and q_arg is q["q_ff"])
        seen["dsmac_kw"] = kw
        return (
            [(45.10, 10.45, 0.9)],
            {"dsmac_peaks": 1, "global_peaks_uav": [{"score": 0.9, "uav_lat": 45.1, "uav_lon": 10.45}]},
        )

    def _fake_rerank(q_arg, g, cands):
        seen["rerank_is_q_ff"] = (q_arg is q["q_ff"])
        return cands, {"rr": 1}

    loc.query_descriptor = _fake_qdesc
    loc.dsmac = _fake_dsmac
    loc.reranker = _fake_rerank

    rng = np.random.default_rng(1)
    und = (rng.random((64, 80)) * 500.0 + 100.0).astype(np.float32)
    q = {
        "preview": np.full((64, 64), 0.123, dtype=np.float32),
        "preview_valid": np.ones((64, 64), dtype=bool),
        "preview_gsd": 3.2,
        "centre_offset_m": (0.0, 0.0),
        "agl": 500.0,
        "K": np.array([[100.0, 0.0, 40.0], [0.0, 100.0, 32.0], [0.0, 0.0, 1.0]]),
        "und": und,
        "und_valid": np.ones((64, 80), dtype=bool),
        "image": np.full((64, 80), 0.5, dtype=np.float32),
        "valid": np.ones((64, 80), dtype=bool),
        "info": {"shape": (64, 80), "gsd": 3.2, "uav_px": (40.0, 32.0)},
    }
    meta = {"yaw": "0", "pitch": "0", "roll": "0", "alt": "500"}
    blk = settings.resolve_cascade_config()
    info = {}
    loc.candidates(q, 45.1, 10.45, info=info, k=2, meta=meta, blk=blk)

    assert seen["caevl_preview_mean"] == pytest.approx(0.123)
    assert seen["dsmac_is_q_ff"] is True
    assert seen["rerank_is_q_ff"] is True
    assert seen["dsmac_kw"] == {"erode_border": True, "sweep_k": 9, "export_global_peaks": True}
    assert "global_peaks_uav" in info and len(info["global_peaks_uav"]) == 1
