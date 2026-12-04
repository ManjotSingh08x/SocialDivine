"""Unit tests for Tier T11 (zero-hardcode T9 + altitude-gated Rung 4/5) and MixVPR encoder integration."""
import json
import os
import sys
import types

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.abspath(os.path.join(HERE, "..", "code"))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
if CODE not in sys.path:
    sys.path.insert(0, CODE)

from sd import centring, settings, ttiers


def test_t11_config_matches_t9_base_with_r4_r5_altitude_gate():
    t9 = settings.T_TIERS["t9"]
    t11 = settings.T_TIERS["t11"]
    assert t11["name"] == "T11"
    assert t11["s2c_enabled"] is True
    assert t11["s2d_enabled"] is True
    assert t11["s2cd_min_alt_m"] == 800.0
    # Zero Pokhran calibration / zero-hardcode invariants
    assert t11["boresight_pitch_deg"] == 0.0
    assert t11["boresight_roll_deg"] == 0.0
    assert t11["focal_scale"] == 1.0
    assert t11["takeoff_dem_m"] is None
    # Verification bounds must match T9 verbatim
    for k in (
        "verify_min_pnp_inliers", "verify_max_reproj_px", "verify_max_pol_px",
        "verify_min_grid_occ", "verify_alt_abs_tol_m", "verify_alt_rel_tol",
        "verify_max_rot_deg", "s1_veto_min_pnp_inliers", "s1_veto_max_reproj_px",
        "rc_up", "rc_polish_up", "rc_inv_st", "p1_inv_st",
    ):
        assert t11[k] == t9[k], f"T11 mismatch vs T9 on {k}"
    assert settings.T_TIER_CKPT["t11"] == "lg_disk_epipolar_v1_p100.pt"
    # T8, T9, T10 must NOT contain s2cd_min_alt_m (preserves frozen manifest exact key parity)
    for frozen_t in ("t8", "t9", "t10"):
        assert "s2cd_min_alt_m" not in settings.T_TIERS[frozen_t]


def test_t11_altitude_gate_skips_r4_r5_below_800m_and_runs_above(monkeypatch):
    """Run ttiers.run_on_list with a scripted zero-inlier matcher and verify Rung 4/5 execute iff alt >= 800 m."""
    stages_seen = []

    def fake_prepare_modes(q):
        z = np.zeros((32, 32), dtype=np.float32)
        m = np.ones((32, 32), dtype=bool)
        K = np.array([[200.0, 0.0, 16.0], [0.0, 200.0, 16.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        return K, m, z, {"raw": z, "ff_clahe": z, "ff_dde": z}

    def fake_prepare_nu(q_nu, g, up, margin=0.10, long_side=1440):
        geo_d = {"g_m": 1.0, "wc": 32, "hc": 32, "rw": 32, "rh": 32, "quav": (16.0, 16.0)}
        return {"geo_d": geo_d, "qimg": np.zeros((32, 32), np.float32), "qmask": np.ones((32, 32), bool)}

    def fake_extract(matcher, img, mask, subpixel=False):
        return {"kp": np.zeros((10, 2), np.float32)}

    def fake_solve(env, q_northup, g, lat_c, lon_c, lat_sc, lon_sc, upsample, margin=0.10, long_side=1440,
                   q_prepared=None, crop_override=None, q_feat=None, s_feat=None, filter_threshold=0.10):
        geo_d = q_prepared["geo_d"] if q_prepared else {"g_m": 1.0, "wc": 32, "hc": 32, "rw": 32, "rh": 32, "quav": (16.0, 16.0)}
        return ({"fail": 1, "inliers": 0, "est_lat": float("nan"), "est_lon": float("nan")},
                {}, geo_d, {"kp": np.zeros((10, 2), np.float32)})

    class FakeMaps:
        def render(self, la, lo, g_m, wc, hc):
            return np.zeros((hc, wc), np.float32), np.ones((hc, wc), bool)

    class FakeDem:
        def sample_latlon(self, lat, lon):
            return np.zeros_like(np.asarray(lat, dtype=np.float64))

    monkeypatch.setattr(ttiers, "prepare_modes", fake_prepare_modes)
    monkeypatch.setattr(ttiers, "prepare_northup_query", fake_prepare_nu)
    monkeypatch.setattr(ttiers, "extract_disk_features", fake_extract)
    monkeypatch.setattr(ttiers, "solve_northup_candidate", fake_solve)
    monkeypatch.setattr(ttiers, "north_up", lambda img, valid, *a, **kw:
                        (img, valid, {"shape": img.shape, "gsd": 1.0, "uav_px": (16.0, 16.0)}))

    env = {"matcher": object(), "maps": FakeMaps(), "dem": FakeDem(), "evaluate": lambda *a, **k: {}}
    z32 = np.zeros((32, 32), np.float32)
    m32 = np.ones((32, 32), bool)
    q = {"K": np.eye(3), "und_valid": m32, "und": z32,
         "image": z32, "valid": m32, "info": {"shape": (32, 32), "gsd": 1.0, "uav_px": (16.0, 16.0)}}
    cands = [(27.1 + i * 1e-4, 71.4 + i * 1e-4) for i in range(6)]
    cfg = ttiers.tier_cfg(settings.T_TIERS["t11"])

    def run_at_alt(alt_m):
        stages_seen.clear()
        meta = {"alt": str(alt_m), "yaw": "0.0", "pitch": "0.0", "roll": "0.0"}
        out = ttiers.run_on_list(env, q, meta, 2.0, 27.1, 71.4, cands, cfg, {},
                                 mark=lambda st, t0: stages_seen.append(st))
        return out, list(stages_seen)

    out_low, st_low = run_at_alt(500.0)
    assert out_low["ops"]["render_quad_area"] == 0.0
    assert "t_s2c_quad" not in st_low and "t_s2d_quad" not in st_low

    out_high, st_high = run_at_alt(900.0)
    assert out_high["ops"]["render_quad_area"] > 0.0
    assert "t_s2c_quad" in st_high and "t_s2d_quad" in st_high


def test_mixvpr_query_mean_and_settings():
    assert os.path.isfile(settings.MIXVPR_QUERY_MEAN)
    assert centring.query_mean_path("mixvpr") == settings.MIXVPR_QUERY_MEAN
    assert centring.query_mean_path("caevl") == settings.CAEVL_QUERY_MEAN
    mu = centring.load_thermal_mean(settings.MIXVPR_QUERY_MEAN, 1024, encoder="mixvpr")
    assert mu.shape == (1024,)
    assert np.isfinite(mu).all()
    with pytest.raises(ValueError):
        centring.load_thermal_mean(settings.MIXVPR_QUERY_MEAN, 1024, encoder="caevl")
    cfg_path = os.path.join(REPO, "submission", "configs", "mixvpr.json")
    assert json.load(open(cfg_path)) == {"RETRIEVAL_ENCODER": "mixvpr"}
