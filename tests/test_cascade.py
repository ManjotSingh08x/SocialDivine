"""Multi-stage fine-matching cascade, 3D Satellite-on-DEM MAP-PnP, and Localiser DEM guards.

Covers:
  - settings.CASCADE_CONFIG defaults, resolve_cascade_config, and GEOLOC_OVERRIDES dotted overrides;
  - geometry & op-count latency helpers (geodesic_m, 4x4 grid occupancy, Jetson op model);
  - thermal restoration modes (raw, flatfield, flatfield_clahe, flatfield_dde);
  - 3D Satellite-on-DEM perspective projection, bilinear 3D sampling, and stratified Huber MAP-PnP;
  - Pass-1 north-up PnP and Pass-2 dual-view projection matching with a deterministic fake DISK matcher;
  - candidate scheduling across stages, wall-clock Budget admission, and Localiser DEM fallback/OOB guards.

    PYTHONPATH=src:. python3 -m pytest -q tests/test_cascade.py
"""
import copy
import importlib
import json
import math
import time
import types
import zlib

import numpy as np
import pytest

pytest.importorskip("cv2")
pytest.importorskip("torch")
pytest.importorskip("scipy")
pytest.importorskip("rasterio")

from thermal_geoloc import cascade, geo, pnp_pose, render_compare_pnp, settings, thermal_preproc


# ---- settings & overrides --------------------------------------------------------------------------

def test_cascade_settings_and_dotted_override(tmp_path, monkeypatch):
    assert settings.FINE_SCHEDULE == "cascade"
    assert isinstance(settings.CASCADE_CONFIG, dict)
    for key in (
        "s1_k",
        "s1_thr",
        "verify_min_pnp_inliers",
        "dem_agl_correction",
        "coarse_flatfield",
        "dsmac_border_erode",
        "dsmac_sweep_k",
        "orient_rescue_enabled",
        "dem_patch_polish",
        "low_alt_max_agl_m",
    ):
        assert key in settings.CASCADE_CONFIG

    p = tmp_path / "ov.json"
    p.write_text(json.dumps({"CASCADE_CONFIG.verify_min_pnp_inliers": 150, "CASCADE_DISK_AMP": False}))
    monkeypatch.setenv("GEOLOC_OVERRIDES", str(p))
    s2 = importlib.reload(settings)
    try:
        assert s2.CASCADE_CONFIG["verify_min_pnp_inliers"] == 150
        assert s2.CASCADE_DISK_AMP is False
        p.write_text(json.dumps({"CASCADE_CONFIG.no_such_key": 1}))
        with pytest.raises(KeyError):
            importlib.reload(settings)
    finally:
        monkeypatch.delenv("GEOLOC_OVERRIDES")
        importlib.reload(settings)


# ---- geometry, occupancy & op-count model ----------------------------------------------------------

def test_geodesic_occupancy_opmodel():
    assert cascade.geodesic_m(45.0, 10.0, 45.0, 10.0) == pytest.approx(0.0, abs=1e-9)
    assert cascade.geodesic_m(45.0, 10.0, 46.0, 10.0) == pytest.approx(111_195.0, rel=1e-3)

    rng = np.random.default_rng(0)
    for _ in range(100):
        la1, lo1, la2, lo2 = rng.uniform([-80, -180, -80, -180], [80, 180, 80, 180])
        d1 = cascade.geodesic_m(la1, lo1, la2, lo2)
        d2 = cascade.geodesic_m(la2, lo2, la1, lo1)
        assert d1 == pytest.approx(d2, abs=1e-6)
        assert d1 == pytest.approx(float(geo.haversine_m(la1, lo1, la2, lo2)), rel=1e-4, abs=1.0)

    assert cascade._grid_occupancy_4x4(np.zeros((0, 2)), 320, 256) == 0.0
    assert cascade._grid_occupancy_4x4(np.array([[10.0, 10.0]]), 320, 256) == pytest.approx(1.0 / 16.0)
    gx, gy = np.meshgrid(np.linspace(20, 300, 4), np.linspace(20, 236, 4))
    full_uv = np.column_stack([gx.ravel(), gy.ravel()])
    assert cascade._grid_occupancy_4x4(full_uv, 320, 256) == pytest.approx(1.0)

    zero_ops = {
        k: 0.0
        for k in (
            "qprep",
            "render_std",
            "render_quad_area",
            "feat_065",
            "feat_10",
            "feat_15",
            "lg_065",
            "lg_10",
            "lg_15",
            "rc_dual",
            "rc_dual_up20",
        )
    }
    assert cascade.calibrated_orin_nx_15w_s(zero_ops) == 0.0
    one_rc = dict(zero_ops, rc_dual=1.0, rc_dual_up20=1.0)
    assert cascade.calibrated_orin_nx_15w_s(one_rc) == pytest.approx(1.5)


@pytest.mark.parametrize("mode", ["raw", "flatfield", "flatfield_clahe", "flatfield_dde"])
def test_thermal_restoration_modes(mode):
    rng = np.random.default_rng(1)
    h, w = 256, 320
    yy, xx = np.meshgrid(np.linspace(-1, 1, h), np.linspace(-1, 1, w), indexing="ij")
    raw = (21000 + 900 * (1 - 0.5 * (xx ** 2 + yy ** 2)) + rng.normal(0, 60, (h, w))).astype(np.float32)
    valid = np.ones((h, w), bool)
    valid[:12] = False
    out1 = thermal_preproc.restore_thermal_frame(raw, valid, mode)
    out2 = thermal_preproc.restore_thermal_frame(raw, valid, mode)
    assert out1.dtype == np.float32 and out1.shape == (h, w)
    assert np.isfinite(out1).all()
    assert float(out1.min()) >= 0.0 and float(out1.max()) <= 1.0
    assert np.all(out1[~valid] == 0.0)
    assert np.array_equal(out1, out2)


# ---- 3D perspective projection, MAP-PnP & Pass-1/Pass-2 --------------------------------------------

def _scene(rng):
    lat0, lon0 = 45.1 + rng.uniform(-0.05, 0.05), 10.45 + rng.uniform(-0.05, 0.05)
    yaw, pitch, roll = rng.uniform(0, 360), rng.uniform(-4, 4), rng.uniform(-4, 4)
    alt = rng.uniform(200, 1200)
    K = np.array([[202.4, 0, 163.5], [0, 202.3, 121.7], [0, 0, 1.0]])
    return lat0, lon0, yaw, pitch, roll, alt, K


class _Dem:
    """Smooth synthetic DEM."""

    def sample(self, lats, lons):
        la, lo = np.asarray(lats, np.float64), np.asarray(lons, np.float64)
        z = 190.0 + 30.0 * np.sin(la * 900.0) * np.cos(lo * 700.0)
        return float(z) if z.ndim == 0 else z


def test_projection_and_map_pnp_roundtrip():
    rng = np.random.default_rng(2)
    dem = _Dem()
    for _ in range(4):
        lat0, lon0, yaw, pitch, roll, alt, K = _scene(rng)
        R = pnp_pose.body_to_ned(yaw, pitch, roll) @ pnp_pose.R_BODY_FROM_CAM
        sat = rng.random((700, 700)).astype(np.float32)
        val = np.ones_like(sat, bool)
        C = np.array([rng.uniform(-25, 25), rng.uniform(-25, 25), -alt])
        gsd_sat = max(1.1, float(alt) / 160.0)
        I_r, M_r, P_ned = render_compare_pnp.render_dem_perspective(
            sat, val, gsd_sat, lat0, lon0, K, 320, 256, R, C, dem, 190.0, up=1.5
        )
        assert I_r.shape == (384, 480) and M_r.shape == (384, 480) and P_ned.shape == (384, 480, 3)
        assert M_r.mean() > 0.85

        n = 300
        uv = rng.uniform([20, 20], [300, 236], (n, 2))
        P = render_compare_pnp.bilinear_sample_3d(P_ned, uv * 1.5)
        assert P.shape == (n, 3) and np.isfinite(P).all()

        # Verify sampled 3D points reproject back to their query pixel coordinates
        Xc = (P - C[None, :]) @ R
        u_reproj = K[0, 0] * (Xc[:, 0] / Xc[:, 2]) + K[0, 2]
        v_reproj = K[1, 1] * (Xc[:, 1] / Xc[:, 2]) + K[1, 2]
        assert float(np.median(np.hypot(u_reproj - uv[:, 0], v_reproj - uv[:, 1]))) < 1.0

        uvn = uv + rng.normal(0, 0.5, uv.shape)
        uvn[:30] += rng.uniform(-40, 40, (30, 2))
        sc = rng.random(n).astype(np.float32)
        true_lat, true_lon = render_compare_pnp.wgs84_local_to_latlon(C[1], C[0], lat0, lon0)

        for kw in (
            {},
            {
                "two_step_det": True,
                "strat_scores": sc,
                "strat_w": 320,
                "strat_h": 256,
                "strat_grid": 12,
                "strat_cap": 12,
                "return_inliers_uv": True,
                "init_R_cam2ned": R,
                "init_C_ned": C,
            },
            {"boresight_pitch_deg": 0.3, "boresight_roll_deg": -0.2, "inv_sigma_tilt_px_per_rad": 2000.0},
        ):
            res = render_compare_pnp.solve_dem_map_pnp(
                P, uvn, K, lat0, lon0, 190.0, lat0, lon0, yaw, pitch, roll, alt, **kw
            )
            if isinstance(res, tuple):
                res, uv_in = res
                assert uv_in.ndim == 2 and uv_in.shape[1] == 2 and len(uv_in) == res.n_pnp_inliers
            assert res.used_pnp is True
            assert res.n_pnp_inliers >= 150
            assert cascade.geodesic_m(res.est_lat, res.est_lon, true_lat, true_lon) < 25.0


def test_pass1_pnp_from_northup():
    rng = np.random.default_rng(3)
    dem = _Dem()
    cfg = cascade.cascade_cfg(settings.resolve_cascade_config())
    for _ in range(8):
        lat0, lon0, yaw, pitch, roll, alt, K = _scene(rng)
        q_info = {
            "gsd": alt / 202.4,
            "shape": (300, 360),
            "uav_px": (170.0 + rng.normal(0, 5), 150.0 + rng.normal(0, 5)),
            "extent_m": (0, 0, 0, 0),
        }
        geo_d = {"g_m": q_info["gsd"] * 0.9, "wc": 420, "hc": 380, "rw": 400, "rh": 333}
        n = 120
        p0 = rng.uniform([0, 0], [400, 333], (n, 2))
        p1 = p0 + np.array([10.0, 23.0]) + rng.normal(0, 0.8, (n, 2))
        detail = {"p0": p0, "p1": p1, "inl": rng.random(n) < 0.8}
        res = {"est_lat": lat0 + 1e-4, "est_lon": lon0 - 1e-4}
        pnp, R_init, z_asl = cascade.solve_pass1_from_northup(
            res, detail, geo_d, q_info, K, lat0, lon0, yaw, pitch, roll, alt, dem, cfg
        )
        assert R_init.shape == (3, 3)
        assert np.allclose(R_init @ R_init.T, np.eye(3), atol=1e-6)
        assert np.linalg.det(R_init) == pytest.approx(1.0, abs=1e-6)
        assert math.isfinite(z_asl) and math.isfinite(pnp.est_lat) and math.isfinite(pnp.est_lon)


class _FakeDisk:
    """Deterministic stand-in for DISK+LG."""

    def feats(self, img, mask, subpixel):
        h, w = img.shape
        r = np.random.default_rng(zlib.crc32(np.ascontiguousarray(img, np.float32).tobytes()[:4096]) + subpixel)
        kp = r.uniform([0, 0], [w - 1, h - 1], (400, 2))
        return {"kp": kp, "wh": (w, h)}

    def match(self, q, s, ft):
        r = np.random.default_rng(int(ft * 1000) + len(q["kp"]))
        w, h = s["wh"]
        p0 = q["kp"]
        p1 = np.clip(p0 + r.normal(0, 0.6, p0.shape), 0, [w - 1, h - 1])
        return {"p0": p0, "p1": p1, "scores": r.random(len(p0)).astype(np.float32)}


class _FakeMaps:
    def render(self, lat, lon, g, w, h):
        r = np.random.default_rng(zlib.crc32(repr((round(lat, 7), round(lon, 7), round(g, 6), w, h)).encode()))
        return r.random((h, w)).astype(np.float32), np.ones((h, w), bool)


def test_projection_pass_with_fake_matcher(monkeypatch):
    fake = _FakeDisk()
    monkeypatch.setattr(cascade, "extract_disk_features", lambda m, img, mask, subpixel=False: fake.feats(img, mask, subpixel))
    monkeypatch.setattr(cascade, "match_preextracted_disk", lambda m, q, s, filter_threshold=0.1: fake.match(q, s, filter_threshold))
    rng = np.random.default_rng(4)
    dem, maps = _Dem(), _FakeMaps()
    cfg = cascade.cascade_cfg(settings.resolve_cascade_config())
    lat0, lon0, yaw, pitch, roll, alt, K = _scene(rng)
    R = pnp_pose.body_to_ned(yaw, pitch, roll) @ pnp_pose.R_BODY_FROM_CAM
    views = [rng.random((256, 320)).astype(np.float32) for _ in range(2)]
    valid = np.ones((256, 320), bool)
    for up, both, ft in ((1.5, True, 0.05), (2.0, False, 0.10), (1.0, True, 0.05)):
        p_u, p_s, occ, agl_exp, bnd = cascade.run_pass2_dual_render_compare(
            None,
            maps,
            dem,
            views,
            valid,
            K,
            yaw,
            pitch,
            roll,
            alt,
            lat0,
            lon0,
            R,
            190.0 + alt,
            cfg,
            up_override=up,
            return_both_unstrat_and_strat=both,
            filter_threshold=ft,
            return_render_bundle=True,
        )
        assert p_u is not None and p_s is not None
        assert 0.0 <= occ <= 1.0 and agl_exp >= 20.0
        assert bnd is not None and "I_r" in bnd and "P_ned" in bnd


def test_prepare_northup_query_geometry():
    from thermal_geoloc.localise import match_geom

    rng = np.random.default_rng(5)
    for _ in range(50):
        qi = {
            "shape": (int(rng.integers(200, 1200)), int(rng.integers(200, 1200))),
            "gsd": float(rng.uniform(0.3, 8.0)),
            "uav_px": (float(rng.uniform(0, 600)), float(rng.uniform(0, 600))),
        }
        g = float(rng.choice(settings.TILE_GSD_LEVELS))
        up = float(rng.choice([0.65, 1.0, 1.5, 2.0]))
        nu = {
            "info": qi,
            "image": rng.random(qi["shape"]).astype(np.float32),
            "valid": rng.random(qi["shape"]) > 0.1,
        }
        prep = cascade.prepare_northup_query(nu, g, up, 0.1, 1440)
        g_m, wc, hc, rw, rh, quav = match_geom(qi, g, 0.1, up, 1440)
        assert prep["geo_d"] == {"g_m": g_m, "wc": wc, "hc": hc, "rw": rw, "rh": rh, "quav": quav}
        assert prep["qimg"].shape == (rh, rw) and prep["qmask"].shape == (rh, rw)
        assert max(wc, hc) <= 1441


# ---- candidate scheduling & wall-clock budget ------------------------------------------------------

def _h(*key):
    return zlib.crc32(repr(key).encode())


class Oracle:
    """Scripted outcomes of the expensive steps, a pure function of their inputs."""

    def __init__(self, seed):
        self.seed = seed

    def match(self, mode, up, la, lo, ft, crop):
        r = np.random.default_rng(_h(self.seed, mode, round(up, 3), round(la, 7), round(lo, 7), ft, crop))
        if r.random() < 0.06:
            return {"inliers": 0, "fail": -2, "est_lat": float("nan"), "est_lon": float("nan")}
        inl = int(r.choice([r.integers(0, 50), r.integers(40, 140), r.integers(70, 260)], p=[0.5, 0.3, 0.2]))
        fail = 0 if inl >= 20 else 1
        fail |= int(r.choice([0, 0, 0, 8, 2, 16, 8 | 4]))
        return {"inliers": inl, "fail": fail, "est_lat": la + r.normal(0, 1e-4), "est_lon": lo + r.normal(0, 1e-4)}

    def pass1(self, res, lat_c, lon_c):
        r = np.random.default_rng(_h(self.seed, "p1", round(lat_c, 7), round(lon_c, 7), res["inliers"]))
        p = types.SimpleNamespace(
            est_lat=res["est_lat"] + r.normal(0, 1e-5),
            est_lon=res["est_lon"] + r.normal(0, 1e-5),
            used_pnp=True,
            yaw_pnp_deg=0.0,
            pitch_pnp_deg=0.0,
            roll_pnp_deg=0.0,
            z_cam_asl_m=690.0,
        )
        return p, np.eye(3) * (1 + r.random()), float(190 + r.uniform(100, 900))

    def pass2(self, views, lat, lon, up, both, ft, alt):
        r = np.random.default_rng(
            _h(self.seed, "p2", tuple(float(v[0, 0]) for v in views), round(lat, 8), round(lon, 8), up, both, ft)
        )
        if r.random() < 0.1:
            return None, None, 0.0, alt

        def pr():
            return types.SimpleNamespace(
                used_pnp=bool(r.random() < 0.9),
                n_pnp_inliers=int(r.integers(30, 320)),
                reproj_med_px=float(r.uniform(0.8, 2.6)),
                cam_agl_m=float(alt + r.normal(0, 40)),
                rot_diff_deg=float(r.uniform(0, 12)),
                yaw_diff_deg=float(r.uniform(0, 10)),
                est_lat=lat + r.normal(0, 3e-5),
                est_lon=lon + r.normal(0, 3e-5),
                yaw_pnp_deg=0.0,
                pitch_pnp_deg=0.0,
                roll_pnp_deg=0.0,
                z_cam_asl_m=190.0 + alt,
            )

        a = pr()
        b = pr() if both else a
        return a, b, float(r.choice([0.25, 0.3125, 0.375, 0.4375, 0.5, 0.75])), float(alt)


MODE_ID = {"raw": 1.0, "ff_clahe": 2.0, "ff_dde": 3.0}


def _fake_modes():
    modes = {}
    for m, v in MODE_ID.items():
        a = np.full((256, 320), 0.5, np.float32)
        a[0, 0] = v
        modes[m] = a
    return modes


def _fake_nu(img, valid, K, R, alt):
    out = np.full((300, 360), 0.5, np.float32)
    out[0, 0] = img[0, 0]
    return out, np.ones((300, 360), bool), {"gsd": alt / 202.4, "shape": (300, 360), "uav_px": (180.0, 150.0)}


def _patch(monkeypatch, oracle):
    def my_cand(
        env,
        q_northup,
        g,
        lat_c,
        lon_c,
        lat_sc,
        lon_sc,
        upsample,
        margin=0.1,
        long_side=1440,
        q_prepared=None,
        crop_override=None,
        q_feat=None,
        s_feat=None,
        filter_threshold=0.1,
    ):
        crop = (
            "own"
            if crop_override is None
            else (
                "none"
                if crop_override[0] is None
                else f"{crop_override[0].shape}:{float(crop_override[0].sum()):.4f}"
            )
        )
        res = oracle.match(float(q_northup["image"][0, 0]), upsample, lat_c, lon_c, filter_threshold, crop)
        return res, {"p0": np.zeros((0, 2))}, q_prepared["geo_d"], s_feat or "sf"

    def p1(res, detail, geo_d, q_info, K, lat_c, lon_c, *a):
        return oracle.pass1(res, lat_c, lon_c)

    def p2(
        m,
        maps,
        dem,
        views,
        q_val,
        K,
        y,
        p,
        r,
        alt_i,
        lat,
        lon,
        R,
        z,
        cfg,
        up_override=None,
        return_both_unstrat_and_strat=False,
        filter_threshold=0.1,
        **kw,
    ):
        up = cfg.rc_up if up_override is None else up_override
        ret = oracle.pass2(views, lat, lon, up, return_both_unstrat_and_strat, filter_threshold, alt_i)
        if kw.get("return_render_bundle"):
            return (*ret, None)
        return ret

    monkeypatch.setattr(cascade, "solve_northup_candidate", my_cand)
    monkeypatch.setattr(cascade, "solve_pass1_from_northup", p1)
    monkeypatch.setattr(cascade, "run_pass2_dual_render_compare", p2)
    monkeypatch.setattr(cascade, "extract_disk_features", lambda *a, **k: "qf")
    monkeypatch.setattr(cascade, "prepare_modes", lambda q, use_fast=False: (np.eye(3), np.ones((256, 320), bool), None, _fake_modes()))
    monkeypatch.setattr(cascade, "north_up", _fake_nu)


def _random_cfg(rng, base):
    d = copy.deepcopy(base)
    d["opt_shared_flatfield_cache"] = False
    d["orient_rescue_enabled"] = False
    d["dem_patch_polish"] = False
    for k in (
        "s1_thr",
        "s2_up15_thr",
        "s2a_thr",
        "s2b_thr",
        "s2c_thr",
        "s2d_thr",
        "s1_b_inside_thr",
        "verify_min_pnp_inliers",
        "s1_veto_min_pnp_inliers",
    ):
        d[k] = int(d[k] * rng.uniform(0.6, 1.4))
    for k in ("s2_up15_k", "s2a_k_ff", "s2a_k_raw", "s2c_k", "s2d_k"):
        d[k] = int(rng.integers(0, 10))
    for k in ("s2a_enabled", "s2b_enabled", "s2c_enabled", "s2d_enabled"):
        d[k] = bool(rng.random() < 0.7)
    d["s1_k"] = int(rng.integers(2, 18))
    d["s2b_k_tail_max"] = int(rng.integers(0, 24))
    d["s1_b_inside_min_ratio"] = float(rng.choice([0.0, 1.5, 2.0]))
    d["rc_polish_up"] = float(rng.choice([0.0, 2.0]))
    d["s2_up15_mode"] = str(rng.choice(["ff_clahe", "raw", "ff_dde"]))
    return d


def test_cascade_scheduling_stages_and_determinism(monkeypatch):
    rng = np.random.default_rng(100)
    base = settings.resolve_cascade_config({"opt_shared_flatfield_cache": False, "orient_rescue_enabled": False})
    stages = {}
    for i in range(60):
        seed = int(rng.integers(1 << 30))
        oracle = Oracle(seed)
        alt = float(rng.uniform(120, 1800))
        _patch(monkeypatch, oracle)
        meta = {
            "yaw": str(rng.uniform(0, 360)),
            "pitch": str(rng.uniform(-5, 5)),
            "roll": str(rng.uniform(-5, 5)),
            "alt": str(alt),
        }
        g = float(rng.choice(settings.TILE_GSD_LEVELS))
        lat_sc, lon_sc = 45.1, 10.45
        n = int(rng.integers(2, 22))
        cands = [(lat_sc + float(rng.normal(0, 0.02)), lon_sc + float(rng.normal(0, 0.02))) for _ in range(n)]
        if n > 3 and rng.random() < 0.25:
            cands[2] = cands[0]  # duplicate position (memo path)
        d = base if i % 2 == 0 else _random_cfg(rng, base)
        q = {
            "image": _fake_nu(_fake_modes()["raw"], None, None, None, alt)[0],
            "valid": np.ones((300, 360), bool),
            "info": _fake_nu(_fake_modes()["raw"], None, None, None, alt)[2],
        }
        env = {"matcher": None, "maps": _FakeMaps(), "dem": _Dem(), "evaluate": None}
        out1 = cascade.run_on_list(env, q, meta, g, lat_sc, lon_sc, cands, cascade.cascade_cfg(d), {})
        out2 = cascade.run_on_list(env, q, meta, g, lat_sc, lon_sc, cands, cascade.cascade_cfg(d), {})
        for k in ("answered", "stage", "cand_idx", "inliers", "used_rc", "ops"):
            assert out1[k] == out2[k], (i, k)
        for k in ("est_lat", "est_lon", "reproj_px"):
            assert out1[k] == out2[k] or (math.isnan(out1[k]) and math.isnan(out2[k])), (i, k)
        assert cascade.calibrated_orin_nx_15w_s(out1["ops"]) >= 0.0
        stages[out1["stage"]] = stages.get(out1["stage"], 0) + 1
    assert len(stages) >= 3


def test_wall_clock_budget_refuses():
    b = cascade.Budget(0.0, 29.0, {"rc": 1.0, "match10": 0.5})   # t0 = epoch: always late
    assert b.late("x", "rc") and b.refused
    b = cascade.Budget(None, 29.0, {})
    assert not b.late("x", "rc") and b.left() == float("inf")


def test_tight_budget_keeps_full_stage2_until_deadline(monkeypatch):
    """With <10 s left after stage 1, run_on_list runs full stage 2 until Budget.late()."""
    base = settings.resolve_cascade_config({"opt_shared_flatfield_cache": False, "orient_rescue_enabled": False})
    hits = 0
    for seed in range(40):
        oracle = Oracle(seed)
        _patch(monkeypatch, oracle)
        meta = {"yaw": "10", "pitch": "1", "roll": "-1", "alt": "500"}
        cands = [(45.1 + 0.01 * i, 10.45) for i in range(20)]
        q = {
            "image": _fake_nu(_fake_modes()["raw"], None, None, None, 500.0)[0],
            "valid": np.ones((300, 360), bool),
            "info": _fake_nu(_fake_modes()["raw"], None, None, None, 500.0)[2],
        }
        env = {"matcher": None, "maps": _FakeMaps(), "dem": _Dem(), "evaluate": None}
        budget = cascade.Budget(time.time(), 5.0, {})
        tr = []
        out = cascade.run_on_list(
            env, q, meta, 1.13, 45.1, 10.45, cands, cascade.cascade_cfg(base), {}, budget=budget, trace=tr
        )
        if out["stage"] in ("stage1", "stage1_b_inside"):
            continue
        hits += 1
        tags = {x[1] for x in tr if x[0] == "match"}
        assert "s2a_blur" in tags and "s2_up15_ff" not in tags
        assert "fast" not in out
    assert hits > 5


# ---- Localiser: skip unused XoFTR, DEM warning / OOB guard, flat takeoff_dem_m clearing ------------

def test_cascade_init_skips_xoftr(monkeypatch, tmp_path):
    """FINE_SCHEDULE == 'cascade' must not load or warm up XoFTR (only DISK+LG is used)."""
    import thermal_geoloc.disklg as disklg_mod
    from thermal_geoloc import localise as L

    np.save(tmp_path / "tiles.npy", np.array([[1.0, 45.1, 10.45, 1.0]], dtype=np.float64))
    monkeypatch.setattr(L, "load_index", lambda pre: {"settings": {"RETRIEVAL_ENCODER": settings.RETRIEVAL_ENCODER}})
    monkeypatch.setattr(L.MapSet, "from_index", staticmethod(lambda idx, m, p: types.SimpleNamespace(sources=[])))
    monkeypatch.setattr(L.Localiser, "_load_tokens", lambda self, pre, tiles, t: None)
    monkeypatch.setattr(L, "make_encoder", lambda device="auto", **kw: "ENC")
    monkeypatch.setattr(L, "make_reranker", lambda *a, **kw: None)
    monkeypatch.setattr(L, "make_dsmac", lambda *a, **kw: None)
    monkeypatch.setattr(L, "pick_device", lambda d="auto": "cpu")
    monkeypatch.setattr(L.Localiser, "_load_dem", classmethod(lambda cls, *a, **kw: cls._FlatDem()))

    xoftr_calls, disk_calls, warmups = [], [], []

    class _FakeXoFTR:
        def __init__(self, *a, **kw):
            xoftr_calls.append((a, kw))

    class _FakeDiskLG:
        def __init__(self, *a, **kw):
            disk_calls.append((a, kw))

    monkeypatch.setattr(L, "XoFTRMatcher", _FakeXoFTR)
    monkeypatch.setattr(disklg_mod, "DiskLG", _FakeDiskLG)
    monkeypatch.setattr(L, "warmup", lambda enc, m, log_fn=print: warmups.append((enc, m)))
    monkeypatch.setattr(settings, "FINE_SCHEDULE", "cascade")
    monkeypatch.setattr(settings, "PNP_DEM", str(tmp_path / "missing.tif"))

    loc = L.Localiser(preprocess_dir=str(tmp_path), map_dir=str(tmp_path), device="cpu")
    assert loc.use_cascade is True
    assert loc.matcher is None
    assert len(xoftr_calls) == 0
    assert len(disk_calls) == 1
    assert len(warmups) == 1 and warmups[0][1] is loc.matcher2


def test_dem_missing_warns_and_clears_takeoff_override(monkeypatch, tmp_path):
    """Missing DEM logs a WARNING, falls back to 0 m flat ground, and clears any takeoff_dem_m override."""
    from thermal_geoloc import localise as L

    logs = []
    monkeypatch.setattr(L, "log", lambda *a: logs.append(" ".join(str(x) for x in a)))
    monkeypatch.setattr(settings, "PNP_DEM", str(tmp_path / "does_not_exist.tif"))
    monkeypatch.setattr(settings, "FINE_SCHEDULE", "cascade")
    monkeypatch.setitem(settings.CASCADE_CONFIG, "takeoff_dem_m", 191.0)

    loc = L.Localiser.__new__(L.Localiser)
    loc.matcher2 = loc.maps = loc.cancel = None
    loc._mark = lambda *a, **kw: None
    loc.evaluate_matches = None
    loc.dem = loc._load_dem()
    loc.dem_bounds = loc._dem_bounds(loc.dem)
    loc._dem_oob_warned = False

    assert getattr(loc.dem, "is_flat", False) is True
    assert any("WARNING:" in m and "DEM file not found" in m for m in logs)

    seen = {}

    def _fake_run(env, q, meta, g, lat_sc, lon_sc, cands, cfg, fcache, **kw):
        seen["dem"] = env["dem"]
        seen["takeoff_dem_m"] = cfg.takeoff_dem_m
        return {
            "answered": False,
            "stage": "none",
            "cand_idx": -1,
            "inliers": 0,
            "reproj_px": float("nan"),
            "ops": {
                "qprep": 0,
                "render_std": 0,
                "render_quad_area": 0,
                "feat_065": 0,
                "feat_10": 0,
                "feat_15": 0,
                "lg_065": 0,
                "lg_10": 0,
                "lg_15": 0,
                "rc_dual": 0,
            },
        }

    monkeypatch.setattr(cascade, "run_on_list", _fake_run)
    info = {}
    loc.fine_cascade({}, {}, 1.0, [(45.1, 10.45, 0.5)], 45.1, 10.45, None, info)
    assert getattr(seen["dem"], "is_flat", False) is True
    assert seen["takeoff_dem_m"] is None
    assert settings.CASCADE_CONFIG["takeoff_dem_m"] == 191.0   # settings dict is never mutated
    assert info["cascade"]["dem_active"] is False and info["cascade"]["dem_reason"] == "missing"


def test_dem_oob_guard_warns_and_falls_back_flat(monkeypatch):
    """Outside DEM tile bounds, _dem_for warns once, returns flat 0 m ground, and clears takeoff_dem_m."""
    from thermal_geoloc import localise as L

    class _FakeDem:
        # 1 deg x 1 deg tile covering lon [10.0, 11.0], lat [45.0, 46.0]
        transform = (0.01, 0.0, 10.0, 0.0, -0.01, 46.0)
        w, h = 100, 100

        def sample(self, lats, lons):
            return 205.0

    logs = []
    monkeypatch.setattr(L, "log", lambda *a: logs.append(" ".join(str(x) for x in a)))
    monkeypatch.setattr(settings, "FINE_SCHEDULE", "cascade")
    monkeypatch.setitem(settings.CASCADE_CONFIG, "takeoff_dem_m", 191.0)

    loc = L.Localiser.__new__(L.Localiser)
    loc.matcher2 = loc.maps = loc.cancel = None
    loc._mark = lambda *a, **kw: None
    loc.evaluate_matches = None
    loc.dem = _FakeDem()
    loc.dem_bounds = loc._dem_bounds(loc.dem)
    loc._dem_oob_warned = False
    assert loc.dem_bounds == pytest.approx((10.0, 45.0, 11.0, 46.0))

    seen = []

    def _fake_run(env, q, meta, g, lat_sc, lon_sc, cands, cfg, fcache, **kw):
        seen.append((env["dem"], cfg.takeoff_dem_m))
        return {
            "answered": False,
            "stage": "none",
            "cand_idx": -1,
            "inliers": 0,
            "reproj_px": float("nan"),
            "ops": {
                "qprep": 0,
                "render_std": 0,
                "render_quad_area": 0,
                "feat_065": 0,
                "feat_10": 0,
                "feat_15": 0,
                "lg_065": 0,
                "lg_10": 0,
                "lg_15": 0,
                "rc_dual": 0,
            },
        }

    monkeypatch.setattr(cascade, "run_on_list", _fake_run)

    # Inside DEM tile: real DEM active, takeoff_dem_m override is preserved
    info_in = {}
    loc.fine_cascade({}, {}, 1.0, [(45.15, 10.45, 0.5)], 45.15, 10.45, None, info_in)
    assert seen[0][0] is loc.dem and seen[0][1] == 191.0
    assert info_in["cascade"]["dem_active"] is True and info_in["cascade"]["dem_reason"] == "ok"

    # Outside DEM tile: warns once, flat 0 m DEM, takeoff_dem_m cleared
    info_oob1, info_oob2 = {}, {}
    loc.fine_cascade({}, {}, 1.0, [(50.15, 20.58, 0.5)], 50.15, 20.58, None, info_oob1)
    loc.fine_cascade({}, {}, 1.0, [(50.20, 20.60, 0.5)], 50.20, 20.60, None, info_oob2)
    assert getattr(seen[1][0], "is_flat", False) is True and seen[1][1] is None
    assert info_oob1["cascade"]["dem_active"] is False and info_oob1["cascade"]["dem_reason"] == "out_of_bounds"
    assert info_oob2["cascade"]["dem_active"] is False and info_oob2["cascade"]["dem_reason"] == "out_of_bounds"
    assert sum("WARNING:" in m and "outside DEM bounds" in m for m in logs) == 1
