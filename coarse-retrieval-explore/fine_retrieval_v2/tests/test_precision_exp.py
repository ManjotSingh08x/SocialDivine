"""Pure-Python unit tests for fine_retrieval_v2/precision_and_epipolar_exp.py (zero GPU/data)."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

V2_DIR = Path(__file__).resolve().parents[1]
CRE_DIR = V2_DIR.parent
for p in (str(V2_DIR), str(CRE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import precision_and_epipolar_exp as P  # noqa: E402
from cre.vendor import geo  # noqa: E402


def test_umeyama_4dof_exact_recovery_and_no_reflection():
    rng = np.random.default_rng(42)
    p0 = rng.uniform(0, 500, size=(80, 2))
    theta = math.radians(13.5)
    scale = 1.07
    t = np.array([42.3, -19.8])
    R = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
    p1 = scale * (p0 @ R.T) + t

    H = P.umeyama_4dof(p0, p1)
    assert H is not None
    assert np.linalg.det(H[:2, :2]) > 0
    assert np.allclose(H[2], [0.0, 0.0, 1.0])
    # Extrapolated far-off nadir pixel quav (like 20-deg roll) must map with < 1e-9 px error
    quav = np.array([-600.0, 950.0, 1.0])
    pred = (H @ quav)[:2]
    truth = scale * (R @ quav[:2]) + t
    assert np.linalg.norm(pred - truth) < 1e-9


def test_irls_4dof_rejects_outliers():
    rng = np.random.default_rng(7)
    p0 = rng.uniform(0, 400, size=(60, 2))
    theta = math.radians(-4.2)
    scale = 0.96
    t = np.array([11.0, 25.0])
    R = np.array([[math.cos(theta), -math.sin(theta)], [math.sin(theta), math.cos(theta)]])
    p1 = scale * (p0 @ R.T) + t + rng.normal(0, 0.2, size=p0.shape)
    # Inject 5 gross outliers
    p1[:5] += np.array([40.0, -35.0])

    H_unw = P.umeyama_4dof(p0, p1)
    H_irls = P.irls_4dof(p0, p1, huber_px=1.5, iters=8)
    assert H_unw is not None and H_irls is not None
    quav = np.array([200.0, -400.0, 1.0])
    truth = scale * (R @ quav[:2]) + t
    err_unw = np.linalg.norm((H_unw @ quav)[:2] - truth)
    err_irls = np.linalg.norm((H_irls @ quav)[:2] - truth)
    assert err_irls < err_unw * 0.25


def test_affine_6dof_exact_recovery_with_shear():
    rng = np.random.default_rng(123)
    p0 = rng.uniform(0, 400, size=(50, 2))
    A_true = np.array([[1.05, 0.03], [-0.02, 0.98]])
    t_true = np.array([-14.5, 31.2])
    p1 = p0 @ A_true.T + t_true
    w = rng.uniform(0.2, 1.0, size=50)

    H = P.affine_6dof(p0, p1, weights=w)
    assert H is not None
    assert np.allclose(H[:2, :2], A_true, atol=1e-9)
    assert np.allclose(H[:2, 2], t_true, atol=1e-9)
    assert np.allclose(H[2], [0.0, 0.0, 1.0])


def test_footprint_center_roundtrip_and_pos_conversion():
    lat0, lon0 = 27.127642, 71.458687
    ce, cn = 185.0, -320.0
    lat_f, lon_f = P.footprint_center_latlon(lat0, lon0, ce, cn, geo)
    e_back, n_back = geo.approx_offsets_m(lat_f, lon_f, lat0, lon0)
    assert abs(float(e_back) - ce) < 0.2
    assert abs(float(n_back) - cn) < 0.2


def test_tune_only_guard_blocks_test_split():
    P.enforce_tune_only("tune")
    with pytest.raises(ValueError):
        P.enforce_tune_only("test")


def test_competition_points_and_wrap_deg():
    assert P.competition_points(None, 20.0) == 0.0
    assert P.competition_points(19.9, 20.0) == 10.0
    assert P.competition_points(39.9, 20.0) == 6.0
    assert P.competition_points(79.9, 20.0) == 3.0
    assert P.competition_points(159.9, 20.0) == 0.0
    assert P.competition_points(160.1, 20.0) == -20.0
    assert abs(P.wrap_deg(350.0) - (-10.0)) < 1e-9
    assert abs(P.wrap_deg(10.0) - 10.0) < 1e-9


def test_train_save_cfg_disk_weights_legacy_compat(tmp_path):
    import json
    from types import SimpleNamespace

    fre_dir = str(CRE_DIR / "fine_retrieval_exp")
    if fre_dir not in sys.path:
        sys.path.insert(0, fre_dir)
    import train as T  # noqa: E402

    # Legacy config.json without disk_weights must resume cleanly when disk_weights='depth'
    cfg_path = tmp_path / "config.json"
    cfg_path.write_text(json.dumps({"cmd": "lg", "feature": "disk", "extractor": "official"}))
    T.save_cfg(str(tmp_path), SimpleNamespace(cmd="lg", feature="disk", extractor="official", disk_weights="depth"))

    # Resuming a 'depth' run with disk_weights='epipolar' MUST abort
    with pytest.raises(SystemExit):
        T.save_cfg(str(tmp_path), SimpleNamespace(cmd="lg", feature="disk", extractor="official", disk_weights="epipolar"))

