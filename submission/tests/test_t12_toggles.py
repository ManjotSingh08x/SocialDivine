"""Automated tests for modular T8-T12 toggles, T12 ops parity vs sandbox, and Budget/cancel guards."""
from __future__ import annotations

import importlib
import json
import math
import os
import sys
import threading
import types

import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
CODE = os.path.join(HERE, "..", "code")
T12_SANDBOX = os.path.join(REPO, "coarse-retrieval-explore", "T12")
if CODE not in sys.path:
    sys.path.insert(0, CODE)

from sd import dsmac as sd_dsmac  # noqa: E402
from sd import settings  # noqa: E402
from sd import t12_ops  # noqa: E402
from sd import ttiers  # noqa: E402


# ---- 1. Tier Presets & T_BLOCK_OVERRIDES Resolution ------------------------------------------------

def test_default_remains_t11_plus_and_t12_presets_valid():
    assert settings.FINE_SCHEDULE == "t11"
    assert settings.T_FAST_TIER == "t11_fast"
    for k_on in ("retrieval", "dsmac_peaks", "dsmac_grad", "render", "phasecong"):
        assert settings.KERNELS[k_on] is True
    assert settings.KERNELS["rerank_render"] is False

    assert settings.resolve_fast_tier("t11") == "t11_fast"
    assert settings.resolve_fast_tier("t11_fast") == "t11_fast"
    assert settings.resolve_fast_tier("t12") == "t12_fast"
    assert settings.resolve_fast_tier("t12_fast") == "t12_fast"
    assert settings.resolve_fast_tier("t9") is None

    # T8..T11 have all T12 pipeline blocks OFF by default
    for t in ("t8", "t9", "t10", "t11", "t11_fast"):
        cfg = settings.resolve_tier_config(t)
        assert cfg["b1_dsmac_border_erode"] is False
        assert cfg["b2_dsmac_sweep_k"] == 1
        assert cfg["b3_coarse_flatfield"] is False
        assert cfg["b4_flyable_dem_agl"] is False
        assert cfg["b6_stage2e_orient_rc"] is False
        assert cfg["b7_dem_patch_polish"] is False
        assert cfg["b11_polish_view_carryover"] is False
        assert cfg["opt_rc_qfeat_cache"] is False

    # T12 preset has approved defaults (B3=True, hardened B6, B7=False)
    c12 = settings.resolve_tier_config("t12")
    assert c12["b1_dsmac_border_erode"] is True
    assert c12["b2_dsmac_sweep_k"] == 9
    assert c12["b3_coarse_flatfield"] is True
    assert c12["b4_flyable_dem_agl"] is True
    assert c12["b4_deadband_m"] == 40.0
    assert c12["b6_stage2e_orient_rc"] is True
    assert c12["b6_min_inl"] == 170
    assert c12["b6_max_reproj"] == pytest.approx(1.52)
    assert c12["b6_max_try"] == 6
    assert c12["b6_global_min_inl"] == 200
    assert c12["b6_global_min_occ"] == pytest.approx(0.4375)
    assert c12["b6_max_global_peaks"] == 2
    assert c12["b7_dem_patch_polish"] is False
    assert c12["b11_polish_view_carryover"] is True
    assert c12["opt_shared_flatfield_cache"] is True
    assert c12["opt_rc_qfeat_cache"] is True
    assert c12["s1_k"] == 24
    assert c12["s2b_k_tail_max"] == 28

    # T12_FAST trims sweep_k=5, drops quads, trims s1/s2b, caps b6_max_try=2
    c12f = settings.resolve_tier_config("t12_fast")
    assert c12f["b1_dsmac_border_erode"] is True
    assert c12f["b2_dsmac_sweep_k"] == 5
    assert c12f["b3_coarse_flatfield"] is True
    assert c12f["b4_flyable_dem_agl"] is True
    assert c12f["s2c_enabled"] is False and c12f["s2d_enabled"] is False
    assert c12f["s1_k"] == 16 and c12f["s2b_k_tail_max"] == 20
    assert c12f["b6_max_try"] == 2


def test_sd_overrides_composes_arbitrary_t8_to_t12_hybrids(tmp_path, monkeypatch):
    ov = tmp_path / "ov.json"
    # Compose custom hybrid: T9 base + B1 + B2(k=5) + B6 + s1_k=20 + B7=True
    ov.write_text(json.dumps({
        "FINE_SCHEDULE": "t9",
        "T_BLOCK_OVERRIDES.b1_dsmac_border_erode": True,
        "T_BLOCK_OVERRIDES.b2_dsmac_sweep_k": 5,
        "T_BLOCK_OVERRIDES.b6_stage2e_orient_rc": True,
        "T_BLOCK_OVERRIDES.b7_dem_patch_polish": True,
        "T_BLOCK_OVERRIDES.s1_k": 20,
    }))
    monkeypatch.setenv("SD_OVERRIDES", str(ov))
    s2 = importlib.reload(settings)
    try:
        cfg = s2.resolve_tier_config()
        assert cfg["name"] == "T9"
        assert cfg["s1_k"] == 20
        assert cfg["b1_dsmac_border_erode"] is True
        assert cfg["b2_dsmac_sweep_k"] == 5
        assert cfg["b6_stage2e_orient_rc"] is True
        assert cfg["b7_dem_patch_polish"] is True
        # Underlying frozen T_TIERS["t9"] is NEVER mutated
        assert s2.T_TIERS["t9"]["s1_k"] == 16

        # Compose T12 minus B3 & B6
        ov.write_text(json.dumps({
            "FINE_SCHEDULE": "t12",
            "T_BLOCK_OVERRIDES.b3_coarse_flatfield": False,
            "T_BLOCK_OVERRIDES.b6_stage2e_orient_rc": False,
            "T_BLOCK_OVERRIDES.b2_dsmac_sweep_k": 1,
        }))
        s3 = importlib.reload(settings)
        cfg3 = s3.resolve_tier_config()
        assert cfg3["name"] == "T12"
        assert cfg3["b1_dsmac_border_erode"] is True
        assert cfg3["b4_flyable_dem_agl"] is True
        assert cfg3["b3_coarse_flatfield"] is False
        assert cfg3["b6_stage2e_orient_rc"] is False
        assert cfg3["b2_dsmac_sweep_k"] == 1
        assert s3.resolve_fast_tier() == "t12_fast"

        # Unknown key inside T_BLOCK_OVERRIDES fails loudly
        ov.write_text(json.dumps({"T_BLOCK_OVERRIDES.no_such_block": True}))
        with pytest.raises(KeyError):
            importlib.reload(settings)

        # Selective per-kernel toggling on any target tier (e.g. T11 default or T12)
        ov.write_text(json.dumps({
            "FINE_SCHEDULE": "t11",
            "KERNELS.phasecong": False,
            "KERNELS.render": False,
            "KERNELS.rerank_render": True,
        }))
        s4 = importlib.reload(settings)
        assert s4.FINE_SCHEDULE == "t11"
        assert s4.KERNELS["retrieval"] is True
        assert s4.KERNELS["dsmac_peaks"] is True
        assert s4.KERNELS["dsmac_grad"] is True
        assert s4.KERNELS["phasecong"] is False
        assert s4.KERNELS["render"] is False
        assert s4.KERNELS["rerank_render"] is True
    finally:
        monkeypatch.delenv("SD_OVERRIDES")
        importlib.reload(settings)


# ---- 2. Math & Sandbox Parity (B1, B2/OPT-4, B3/OPT-2, B4/GEN-3, OPT-5) --------------------------

def _import_sandbox_t12():
    if not os.path.isfile(os.path.join(T12_SANDBOX, "t12_blocks.py")):
        pytest.skip("T12 sandbox not present")
    if T12_SANDBOX not in sys.path:
        sys.path.insert(0, T12_SANDBOX)
    import t12_blocks
    return t12_blocks


def test_b1_b2_parity_vs_sandbox():
    tb = _import_sandbox_t12()
    rng = np.random.default_rng(7)
    for shape in [(40, 48), (16, 16), (8, 8)]:
        mask = np.zeros(shape, dtype=bool)
        mask[1:-1, 1:-1] = True
        assert np.array_equal(t12_ops.erode_template_mask(mask), tb.erode_template_mask(mask))

    I = rng.random((96, 96)).astype(np.float32)
    Vi = np.ones((96, 96), dtype=np.float32)
    T = rng.random((32, 32)).astype(np.float32)
    Vt = np.ones((32, 32), dtype=bool)
    Vt[:2, :] = False

    ts_a, m_a = t12_ops.build_sweep_templates(T, Vt, t12_ops.SWEEP_GRIDS[5], erode_border=True)
    ts_b, m_b = tb.build_sweep_templates(T, Vt, tb.SWEEP_GRIDS[5], erode_border=True)
    assert np.array_equal(m_a, m_b)
    for a, b in zip(ts_a, ts_b):
        assert np.allclose(a, b, atol=1e-6)

    s_a, vf_a, bi_a = t12_ops.orient_scores_sweep_opt(
        torch.from_numpy(I), torch.from_numpy(Vi),
        [torch.from_numpy(x) for x in ts_a], torch.from_numpy(m_a.astype(np.float32)),
        return_best_idx=True,
    )
    s_b, vf_b, bi_b = tb.orient_scores_sweep_opt(
        torch.from_numpy(I), torch.from_numpy(Vi),
        [torch.from_numpy(x) for x in ts_b], torch.from_numpy(m_b.astype(np.float32)),
        return_best_idx=True,
    )
    assert torch.allclose(s_a, s_b, atol=1e-6)
    assert torch.allclose(vf_a, vf_b, atol=1e-6)
    assert torch.equal(bi_a, bi_b)


def test_b3_opt2_prepare_modes_fast_bit_identical():
    rng = np.random.default_rng(42)
    und = (rng.random((64, 80)) * 4000.0 + 1000.0).astype(np.float32)
    valid = np.ones((64, 80), dtype=bool)
    valid[:3, :] = False
    K = np.array([[100.0, 0.0, 40.0], [0.0, 100.0, 32.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    q1 = {"K": K, "und": und.copy(), "und_valid": valid.copy(), "agl": 500.0}
    q2 = {"K": K, "und": und.copy(), "und_valid": valid.copy(), "agl": 500.0}
    meta = {"yaw": "25.0", "pitch": "2.0", "roll": "-1.5", "alt": "500.0"}

    _, _, _, m_ref = ttiers.prepare_modes(q1, use_fast=False)
    t12_ops.ensure_shared_flatfield(q2, meta)
    _, _, _, m_fast = ttiers.prepare_modes(q2, use_fast=True)

    for k in ("raw", "ff_clahe", "ff_dde"):
        assert np.allclose(m_ref[k], m_fast[k], atol=1e-6), k


def test_b4_flyable_dem_agl_modes_and_parity():
    tb = _import_sandbox_t12()

    class _ConstDem:
        def __init__(self, val):
            self.val = float(val)
            self.transform = (0.01, 0.0, 71.0, 0.0, -0.01, 28.0)
            self.w = self.h = 100

        def sample(self, lats, lons):
            a = np.asarray(lats, dtype=np.float64)
            return np.full(a.shape, self.val, dtype=np.float64) if a.ndim else self.val

    # 1. Within deadband (diff = 15 m <= 40 m) -> inactive
    m1 = {"alt": "500.0", "alt_takeoff_pt_dem": "200.0", "lat_sc": "27.5", "lon_sc": "71.5"}
    me1, to1, i1 = t12_ops.apply_b4_flyable_dem_agl(m1, _ConstDem(215.0), 27.5, 71.5, deadband_m=40.0)
    assert i1["b4_active"] is False and i1["reason"] == "within_deadband" and to1 is None
    assert me1["alt"] == "500.0"

    # 2. Large plateau jump (takeoff=100, ground=350, alt=600 -> z_asl=700 -> agl_eff=350)
    m2 = {"alt": "600.0", "alt_takeoff_pt_dem": "100.0", "lat_sc": "27.5", "lon_sc": "71.5"}
    me2, to2, i2 = t12_ops.apply_b4_flyable_dem_agl(m2, _ConstDem(350.0), 27.5, 71.5, deadband_m=40.0)
    me2_sb, to2_sb, i2_sb = tb.apply_b4_flyable_dem_agl(m2, _ConstDem(350.0), 27.5, 71.5, deadband_m=40.0)
    assert i2["b4_active"] is True and i2["reason"] == "datum_jump_corrected"
    assert float(me2["alt"]) == pytest.approx(350.0) and to2 == pytest.approx(350.0)
    assert float(me2["alt"]) + to2 == pytest.approx(700.0)
    assert float(me2["alt"]) == pytest.approx(float(me2_sb["alt"]))
    assert to2 == pytest.approx(to2_sb)

    # 3. Missing alt_takeoff_pt_dem -> stay datum-free (None) to avoid hilly-terrain altitude bias
    m3 = {"alt": "450.0", "lat_sc": "27.5", "lon_sc": "71.5"}
    me3, to3, i3 = t12_ops.apply_b4_flyable_dem_agl(m3, _ConstDem(310.0), 27.5, 71.5, deadband_m=40.0)
    assert i3["b4_active"] is False and i3["reason"] == "missing_takeoff_datum_free"
    assert float(me3["alt"]) == pytest.approx(450.0) and to3 is None


def test_opt5_qfeat_cache_avoids_duplicate_disk_extracts(monkeypatch):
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

    monkeypatch.setattr(ttiers, "extract_disk_features", _fake_extract)
    monkeypatch.setattr(ttiers, "match_preextracted_disk", _fake_match)
    monkeypatch.setattr(
        ttiers, "render_dem_perspective",
        lambda *a, **kw: (np.full((64, 80), 0.5, np.float32), np.ones((64, 80), bool), np.zeros((64, 80, 3), np.float64)),
    )

    q_val = np.ones((64, 80), dtype=bool)
    K = np.array([[100.0, 0.0, 40.0], [0.0, 100.0, 32.0], [0.0, 0.0, 1.0]])
    v1 = np.full((64, 80), 0.2, np.float32)
    v2 = np.full((64, 80), 0.8, np.float32)
    R = np.eye(3)
    cfg = ttiers.tier_cfg(settings.resolve_tier_config("t12"))
    qfc, qmc = {}, {}

    # Call 1: extracts s_feat (1) + 2 query views (2) = 3 calls
    ttiers.run_pass2_dual_render_compare(
        None, _Maps(), _Dem(), [v1, v2], q_val, K, 0.0, 0.0, 0.0, 500.0,
        27.1, 71.45, R, 700.0, cfg, view_keys=("raw", "ff_dde"), qfeat_cache=qfc, qmask_cache=qmc,
    )
    assert len(extract_calls) == 3

    # Call 2 with same (view_keys, W_r, H_r): extracts ONLY s_feat (1) -> total 4 (not 6!)
    ttiers.run_pass2_dual_render_compare(
        None, _Maps(), _Dem(), [v1, v2], q_val, K, 0.0, 0.0, 0.0, 500.0,
        27.1, 71.45, R, 700.0, cfg, view_keys=("raw", "ff_dde"), qfeat_cache=qfc, qmask_cache=qmc,
    )
    assert len(extract_calls) == 4


# ---- 3. Budget & Hard-Deadline Cancellation Guards in B6 & B7 ------------------------------------

def test_b6_and_b7_respect_budget_and_cancel():
    cfg = ttiers.tier_cfg(settings.resolve_tier_config("t12"))
    # Expired budget (t0=0.0): B6 & B7 must abort immediately without touching maps/matcher
    expired = ttiers.Budget(0.0, 29.0, settings.T_COST_PRIOR_S)
    res_b6 = t12_ops.run_b6_stage2e_orient_rc(
        {"matcher": None, "maps": None, "dem": None}, {}, {"yaw": "0", "pitch": "0", "roll": "0", "alt": "500"},
        1.6, 27.1, 71.45, [(27.1, 71.45)], cfg, {}, {}, budget=expired,
    )
    assert res_b6 is None
    assert any(r[0] == "stage2e_orient_rc" for r in expired.refused)

    pose = types.SimpleNamespace(est_lat=27.1, est_lon=71.45, used_pnp=False)
    p_out, b7_info = t12_ops.run_b7_dem_patch_polish(
        None, None, np.zeros((64, 80), np.float32), np.ones((64, 80), bool),
        np.eye(3), 0.0, 0.0, 0.0, 500.0, 27.1, 71.45, pose, cfg, budget=expired,
    )
    assert p_out is pose
    assert b7_info["b7_applied"] is False and b7_info["reason"] == "budget_refused"

    # Cancelled event: B6 & B7 must abort immediately
    ev = threading.Event()
    ev.set()
    b_cancel = ttiers.Budget(1e18, 29.0, settings.T_COST_PRIOR_S, cancel=ev)
    res_b6_c = t12_ops.run_b6_stage2e_orient_rc(
        {"matcher": None, "maps": None, "dem": None}, {}, {"yaw": "0", "pitch": "0", "roll": "0", "alt": "500"},
        1.6, 27.1, 71.45, [(27.1, 71.45)], cfg, {}, {}, budget=b_cancel,
    )
    assert res_b6_c is None
    p_out2, b7_info2 = t12_ops.run_b7_dem_patch_polish(
        None, None, np.zeros((64, 80), np.float32), np.ones((64, 80), bool),
        np.eye(3), 0.0, 0.0, 0.0, 500.0, 27.1, 71.45, pose, cfg, budget=b_cancel,
    )
    assert p_out2 is pose and b7_info2["b7_applied"] is False


# ---- 4. Localiser Coarse/Fine Dispatch Wiring (CAEVL raw vs B3 flat-field, B1/B2/OPT-3) ---------

def test_localiser_candidates_t12_wiring_keeps_caevl_raw(monkeypatch):
    from sd import localise as L

    loc = L.Localiser.__new__(L.Localiser)
    loc.hh = None
    loc.levels = [3.2]
    loc.by_level = {3.2: (np.array([27.10, 27.11]), np.array([71.45, 71.46]),
                          np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float16))}
    loc._mark = lambda *a, **kw: None
    seen = {}

    def _fake_qdesc(preview, valid=None):
        seen["caevl_preview_mean"] = float(preview.mean())
        return np.array([1.0, 0.0], dtype=np.float32)

    def _fake_dsmac(q_arg, g, lat_sc, lon_sc, k, **kw):
        seen["dsmac_is_q_ff"] = ("q_ff" not in q_arg and q_arg is q["q_ff"])
        seen["dsmac_kw"] = kw
        return [(27.10, 71.45, 0.9)], {"dsmac_peaks": 1, "global_peaks_uav": [{"score": 0.9, "uav_lat": 27.1, "uav_lon": 71.45}]}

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
    blk = settings.resolve_tier_config("t12")
    info = {}
    loc.candidates(q, 27.1, 71.45, info=info, k=2, meta=meta, blk=blk)

    assert seen["caevl_preview_mean"] == pytest.approx(0.123)
    assert seen["dsmac_is_q_ff"] is True
    assert seen["rerank_is_q_ff"] is True
    assert seen["dsmac_kw"] == {"erode_border": True, "sweep_k": 9, "export_global_peaks": True}
    assert "global_peaks_uav" in info and len(info["global_peaks_uav"]) == 1
