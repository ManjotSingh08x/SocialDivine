#!/usr/bin/env python3
"""Unit, physics, WGS84, and config-invariant tests for T8 / T9 / T10."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

INTEGRATION_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(INTEGRATION_DIR))

from cascade_v2_engine import (  # noqa: E402
    calibrated_orin_nx_15w_s,
    config_t8,
    config_t9,
    config_t10,
)
from render_compare_pnp import (  # noqa: E402
    spatially_stratify_indices,
    wgs84_latlon_to_local,
    wgs84_local_to_latlon,
)
from thermal_preproc import huber_flatfield_2d, restore_thermal_frame  # noqa: E402


def test_tier_invariants() -> None:
    c8, c9, c10 = config_t8(), config_t9(), config_t10()

    # T8 & T9 must have ZERO Pokhran drone-mount or focal-length hardcodes and soft 600 tilt guide
    for c in (c8, c9):
        assert c.boresight_pitch_deg == 0.0 and c.boresight_roll_deg == 0.0
        assert c.focal_scale == 1.0
        assert c.takeoff_dem_m is None
        assert c.p1_inv_st == 600.0 and c.rc_inv_st == 600.0
        assert c.s1_b_inside_min_ratio == 0.0
        assert not c.s2c_enabled and not c.s2d_enabled
        assert c.rc_enabled and c.rc_up == 1.5
        assert c.rc_strat_grid == 12 and c.rc_strat_cap == 12

    # T8 specifics
    assert c8.s2_up15_k == 4 and c8.s2_up15_mode == "ff_clahe"
    assert not c8.s2a_enabled and not c8.s2b_enabled
    assert c8.rc_polish_up == 0.0
    assert c8.verify_min_pnp_inliers == 100 and c8.verify_max_rot_deg == 10.0

    # T9 specifics
    assert c9.s2_up15_k == 0
    assert c9.s2a_enabled and c9.s2b_enabled and c9.s2b_k_tail_max == 20
    assert c9.rc_polish_up == 2.0
    assert c9.verify_min_pnp_inliers == 170 and c9.verify_max_rot_deg == 7.0

    # T10 specifics (full Lab-V9)
    assert c10.boresight_pitch_deg == 0.525 and c10.boresight_roll_deg == -0.212
    assert c10.focal_scale == 0.9758 and c10.takeoff_dem_m is None
    assert c10.s2a_enabled and c10.s2b_enabled and c10.s2c_enabled and c10.s2d_enabled
    assert c10.rc_polish_up == 2.0 and c10.verify_min_pnp_inliers == 200
    print("[PASS] test_tier_invariants")


def test_wgs84_roundtrip() -> None:
    lat0, lon0 = 27.123456, 71.654321
    for e_in, n_in in [(1234.5, -987.25), (-5000.0, 4321.0), (0.0, 0.0)]:
        la, lo = wgs84_local_to_latlon(e_in, n_in, lat0, lon0)
        e_out, n_out = wgs84_latlon_to_local(la, lo, lat0, lon0)
        assert abs(e_out - e_in) < 1e-6 and abs(n_out - n_in) < 1e-6
    print("[PASS] test_wgs84_roundtrip")


def test_huber_flatfield_and_stratify() -> None:
    h, w = 256, 320
    yy, xx = np.meshgrid(np.linspace(-1, 1, h), np.linspace(-1, 1, w), indexing="ij")
    vign = 1500.0 * (1.0 - 0.6 * (xx * xx + yy * yy))
    rng = np.random.default_rng(7)
    raw = (20000.0 + vign + rng.normal(0.0, 20.0, (h, w))).astype(np.float32)
    valid = np.ones((h, w), dtype=bool)
    ff = huber_flatfield_2d(raw, valid)
    assert float(np.std(ff)) < 0.1 * float(np.std(raw))
    out = restore_thermal_frame(raw, valid, mode="flatfield_dde")
    assert out.shape == (h, w) and 0.0 <= float(out.min()) and float(out.max()) <= 1.0

    # Verify stratify caps clustered points even when n <= 144
    uv = np.zeros((50, 2), dtype=np.float64)
    uv[:, 0] = 10.0
    uv[:, 1] = 10.0
    kp = spatially_stratify_indices(uv, np.arange(50, dtype=np.float64), w, h, grid_n=12, max_per_cell=12)
    assert len(kp) == 12
    print("[PASS] test_huber_flatfield_and_stratify")


def test_latency_model_sanity() -> None:
    # Worst-case T8 miss without RC triggers: 16x S1 + 4x 1.5x ff_clahe
    ops_t8 = {
        "qprep": 2, "render_std": 20, "render_quad_area": 0.0,
        "feat_065": 0, "feat_10": 16, "feat_15": 4,
        "lg_065": 0, "lg_10": 16, "lg_15": 4,
        "rc_dual": 0, "rc_dual_up20": 0,
    }
    t8_s = calibrated_orin_nx_15w_s(ops_t8)
    assert 7.0 < t8_s < 8.5, f"Unexpected T8 miss latency: {t8_s}"
    print(f"[PASS] test_latency_model_sanity (T8 miss w/o RC = {t8_s:.2f}s)")


if __name__ == "__main__":
    test_tier_invariants()
    test_wgs84_roundtrip()
    test_huber_flatfield_and_stratify()
    test_latency_model_sanity()
    print("ALL T8/T9/T10 UNIT TESTS PASSED!")
