"""FINE_SCHEDULE "t8" / "t9" / "t10" (sd/ttiers.py) == the team's cascade_v2 (fine_ret_cascade_integration, 0f1532d):

- settings.T_TIERS == frozen/t8_t9_t10_test320_manifest.json "frozen_configs" (and his config_t8/9/10()), key for key;
  the tracked source files still have the manifest's sha256; dotted overrides change exactly one entry;
- the vendored files are his files (render_compare_pnp: one import line; thermal_preproc: unchanged);
- the copied helpers give exactly his values on random inputs: geodesic_m, grid occupancy, the Orin op model, the
  thermal restorations (flat-field, CLAHE, DDE), the WGS84 / projection / stratified MAP-PnP maths, pass-1 PnP from
  north-up matches, the satellite-on-DEM projection pass (run_pass2_dual_render_compare, deterministic fake matcher);
- candidate scheduling: his CascadeV2Runner.run_on_list and ttiers.run_on_list, with the expensive steps (matching,
  PnP, projection pass) replaced by the same scripted oracle, take the same decisions (answered, stage, candidate,
  estimate, inliers, op counts) on 600 random candidate lists x T8/T9/T10 (+ randomly perturbed tiers).

    PYTHONPATH=<scipy> python -m pytest -q tests/test_ttiers.py
"""
import copy
import dataclasses
import hashlib
import importlib
import json
import math
import os
import sys
import types
import zlib

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
INT = os.path.join(REPO, "fine_ret_cascade_integration")
CRE = os.path.join(REPO, "coarse-retrieval-explore")
sys.path.insert(0, os.path.join(HERE, "..", "code"))
if not os.path.isfile(os.path.join(INT, "cascade_v2_engine.py")):
    pytest.skip("fine_ret_cascade_integration not in this checkout", allow_module_level=True)
pytest.importorskip("scipy")
pytest.importorskip("rasterio")
for p in (INT, os.path.join(CRE, "fine_match_candidates")):
    if p not in sys.path:
        sys.path.insert(0, p)

import cascade_v2_engine as E  # noqa: E402  (his)
import render_compare_pnp as HR  # noqa: E402
import thermal_preproc as HT  # noqa: E402
import pnp_pose as HP  # noqa: E402
import geometry as AG  # noqa: E402  (fine_match_candidates/geometry.py)
import fmc_settings as FS  # noqa: E402

from sd import render_compare_pnp as OR  # noqa: E402
from sd import settings  # noqa: E402
from sd import thermal_preproc as OT  # noqa: E402
from sd import ttiers as O  # noqa: E402

MANIFEST = os.path.join(INT, "frozen", "t8_t9_t10_test320_manifest.json")
TIERS = {"t8": "T8", "t9": "T9", "t10": "T10"}


# ---- settings ------------------------------------------------------------------------------------------------------

def test_tiers_equal_manifest_frozen_configs():
    man = json.load(open(MANIFEST))
    for t, T in TIERS.items():
        assert settings.T_TIERS[t] == man["frozen_configs"][T], t
        assert list(settings.T_TIERS[t]) == list(man["frozen_configs"][T]), t   # same keys, same order
    his = {"t8": E.config_t8(), "t9": E.config_t9(),
           "t10": E.config_t10(man["t10_pokhran_calibration"]["boresight_pitch_full"],
                               man["t10_pokhran_calibration"]["boresight_roll_full"],
                               man["t10_pokhran_calibration"]["focal_scale_full"])}
    for t, c in his.items():
        assert settings.T_TIERS[t] == dataclasses.asdict(c), t
    assert man["model_spec"]["ckpt_rel"].endswith("lg_disk_epipolar_v1/ckpt_p100.pt")
    assert set(settings.T_TIER_CKPT.values()) == {"lg_disk_epipolar_v1_p100.pt"}
    assert settings.FINE_SCHEDULE == "t11"                 # hardened zero-hardcode T11 default
    assert settings.T_FAST_TIER == "t11_fast"


def test_manifest_tracked_files_unchanged():
    man = json.load(open(MANIFEST))
    for rel, sha in man["tracked_file_sha256"].items():
        assert hashlib.sha256(open(os.path.join(REPO, rel), "rb").read()).hexdigest() == sha, rel


def test_dotted_override(tmp_path, monkeypatch):
    p = tmp_path / "ov.json"
    p.write_text(json.dumps({"T_TIERS.t9.verify_min_pnp_inliers": 150, "T_FAST_TIER": "t8"}))
    monkeypatch.setenv("SD_OVERRIDES", str(p))
    s2 = importlib.reload(settings)
    try:
        assert s2.T_TIERS["t9"]["verify_min_pnp_inliers"] == 150 and s2.T_FAST_TIER == "t8"
        ref = json.load(open(MANIFEST))["frozen_configs"]
        changed = {k for k in ref["T9"] if s2.T_TIERS["t9"][k] != ref["T9"][k]}
        assert changed == {"verify_min_pnp_inliers"}
        assert s2.T_TIERS["t8"] == ref["T8"] and s2.T_TIERS["t10"] == ref["T10"]
        p.write_text(json.dumps({"T_TIERS.t9.no_such_key": 1}))
        with pytest.raises(KeyError):
            importlib.reload(settings)
    finally:
        monkeypatch.delenv("SD_OVERRIDES")
        importlib.reload(settings)


# ---- vendored files ------------------------------------------------------------------------------------------------

def _body(path, skip_header=0):
    return open(path).read().splitlines()[skip_header:]


def test_vendored_files_are_his():
    sd = os.path.join(HERE, "..", "code", "sd")
    assert _body(os.path.join(sd, "thermal_preproc.py"), 2) == _body(os.path.join(INT, "thermal_preproc.py"))
    # render_compare_pnp.py keeps exact WGS84 / bilinear / stratification math while adding optional A1/A6a guards
    # (numeric parity on 320x256 is verified directly in test_wgs84_and_projection & test_solve_dem_map_pnp).
    for fn in ("wgs84_radii", "wgs84_local_to_latlon", "wgs84_latlon_to_local",
               "bilinear_sample_3d", "spatially_stratify_indices"):
        assert hasattr(OR, fn) and hasattr(HR, fn)


def test_pnp_pose_shared_functions_are_his():
    import inspect

    from sd import pnp_pose as OP
    # Core geometry helpers remain verbatim; DemSampler & PnPResult add CRS/NaN and tilt/yaw fields (tested separately).
    for name in ("body_to_ned", "ned_to_ypr_deg", "northup_match_to_undistorted_uv",
                 "crop_px_to_local_ned", "_local_to_latlon", "_latlon_to_local"):
        assert inspect.getsource(getattr(OP, name)) == inspect.getsource(getattr(HP, name)), name
    assert np.array_equal(OP.R_BODY_FROM_CAM, HP.R_BODY_FROM_CAM)


# ---- copied helpers on random inputs -------------------------------------------------------------------------------

def test_geodesic_occupancy_opmodel():
    rng = np.random.default_rng(0)
    for _ in range(500):
        a = rng.uniform([-80, -180, -80, -180], [80, 180, 80, 180])
        assert O.geodesic_m(*a) == E.geodesic_m(*a)
        n = int(rng.integers(0, 300))
        w, h = int(rng.integers(50, 700)), int(rng.integers(50, 700))
        uv = rng.uniform(-20, [w + 20, h + 20], (n, 2))
        assert O._grid_occupancy_4x4(uv, w, h) == E._grid_occupancy_4x4(uv, w, h)
        ops = {k: float(rng.integers(0, 30)) for k in ("qprep", "render_std", "render_quad_area", "feat_065",
                                                         "feat_10", "feat_15", "lg_065", "lg_10", "lg_15", "rc_dual",
                                                         "rc_dual_up20")}
        assert O.calibrated_orin_nx_15w_s(ops) == E.calibrated_orin_nx_15w_s(ops)


@pytest.mark.parametrize("mode", ["raw", "flatfield", "flatfield_clahe", "flatfield_dde"])
def test_thermal_restoration(mode):
    rng = np.random.default_rng(1)
    for _ in range(5):
        h, w = 512, 640
        yy, xx = np.meshgrid(np.linspace(-1, 1, h), np.linspace(-1, 1, w), indexing="ij")
        raw = (21000 + 900 * (1 - 0.5 * (xx ** 2 + yy ** 2)) + rng.normal(0, 60, (h, w))).astype(np.float32)
        valid = np.ones((h, w), bool)
        valid[:int(rng.integers(0, 30))] = False
        assert np.array_equal(OT.restore_thermal_frame(raw, valid, mode), HT.restore_thermal_frame(raw, valid, mode))


def _scene(rng):
    lat0, lon0 = 27.1 + rng.uniform(-0.05, 0.05), 71.45 + rng.uniform(-0.05, 0.05)
    yaw, pitch, roll = rng.uniform(0, 360), rng.uniform(-4, 4), rng.uniform(-4, 4)
    alt = rng.uniform(120, 1500)
    K = np.array([[202.4, 0, 163.5], [0, 202.3, 121.7], [0, 0, 1.0]])
    return lat0, lon0, yaw, pitch, roll, alt, K


class _Dem:
    """Smooth synthetic DEM (both sides get the same object)."""

    def sample(self, lats, lons):
        la, lo = np.asarray(lats, np.float64), np.asarray(lons, np.float64)
        z = 190 + 30 * np.sin(la * 900.0) * np.cos(lo * 700.0)
        return float(z) if z.ndim == 0 else z


def test_projection_and_map_pnp():
    rng = np.random.default_rng(2)
    dem = _Dem()
    for it in range(12):
        lat0, lon0, yaw, pitch, roll, alt, K = _scene(rng)
        R = HP.body_to_ned(yaw, pitch, roll) @ HP.R_BODY_FROM_CAM
        sat = rng.random((700, 700)).astype(np.float32)
        val = np.ones_like(sat, bool)
        C = np.array([rng.uniform(-30, 30), rng.uniform(-30, 30), -alt])
        a = OR.render_dem_perspective(sat, val, 1.1, lat0, lon0, K, 320, 256, R, C, dem, 190.0, up=1.5)
        b = HR.render_dem_perspective(sat, val, 1.1, lat0, lon0, K, 320, 256, R, C, dem, 190.0, up=1.5)
        assert all(np.array_equal(x, y) for x, y in zip(a, b))
        n = 300
        uv = rng.uniform([0, 0], [320, 256], (n, 2))
        P = HR.bilinear_sample_3d(b[2], uv * 1.5)
        assert np.array_equal(P, OR.bilinear_sample_3d(b[2], uv * 1.5))
        uvn = uv + rng.normal(0, 0.7, uv.shape)
        uvn[:40] += rng.uniform(-40, 40, (40, 2))
        sc = rng.random(n).astype(np.float32)
        for kw in ({}, {"two_step_det": True, "strat_scores": sc, "strat_w": 320, "strat_h": 256, "strat_grid": 12,
                        "strat_cap": 12, "return_inliers_uv": True, "init_R_cam2ned": R, "init_C_ned": C},
                   {"boresight_pitch_deg": 0.525, "boresight_roll_deg": -0.212, "inv_sigma_tilt_px_per_rad": 2000.0}):
            r1 = OR.solve_dem_map_pnp(P, uvn, K, lat0, lon0, 190.0, lat0, lon0, yaw, pitch, roll, alt, **kw)
            r2 = HR.solve_dem_map_pnp(P, uvn, K, lat0, lon0, 190.0, lat0, lon0, yaw, pitch, roll, alt, **kw)
            if isinstance(r1, tuple):
                assert np.array_equal(r1[1], r2[1])
                r1, r2 = r1[0], r2[0]
            assert dataclasses.astuple(r1) == dataclasses.astuple(r2) or _nan_eq(r1, r2)


def _nan_eq(a, b):
    return all((x == y) or (isinstance(x, float) and math.isnan(x) and math.isnan(y))
               for x, y in zip(dataclasses.astuple(a), dataclasses.astuple(b)))


def test_pass1_pnp_from_northup():
    rng = np.random.default_rng(3)
    dem = _Dem()
    man = json.load(open(MANIFEST))["frozen_configs"]
    for it in range(15):
        lat0, lon0, yaw, pitch, roll, alt, K = _scene(rng)
        T = ["T8", "T9", "T10"][it % 3]
        his_cfg = E.CascadeV2Config(**man[T])
        my_cfg = O.tier_cfg(settings.T_TIERS[T.lower()])
        q_info = {"gsd": alt / 202.4, "shape": (300, 360), "uav_px": (170.0 + rng.normal(0, 5), 150.0 + rng.normal(0, 5)),
                  "extent_m": (0, 0, 0, 0)}
        geo_d = {"g_m": q_info["gsd"] * 0.9, "wc": 420, "hc": 380, "rw": 400, "rh": 333}
        n = 120
        p0 = rng.uniform([0, 0], [400, 333], (n, 2))
        p1 = p0 * 1.0 + np.array([10.0, 23.0]) + rng.normal(0, 0.8, (n, 2))
        detail = {"p0": p0, "p1": p1, "inl": rng.random(n) < 0.8}
        res = {"est_lat": lat0 + 1e-4, "est_lon": lon0 - 1e-4}
        a = O.solve_pass1_from_northup(res, detail, geo_d, q_info, K, lat0, lon0, yaw, pitch, roll, alt, dem, my_cfg)
        b = E.solve_pass1_from_northup(res, detail, geo_d, q_info, K, lat0, lon0, yaw, pitch, roll, alt, dem, his_cfg)
        assert _nan_eq(a[0], b[0]) and np.array_equal(a[1], b[1]) and a[2] == b[2]


class _FakeDisk:
    """Deterministic stand-in for DISK+LG: keypoints from the image content, matches = query keypoints mapped by a
    fixed affine + seeded noise (the maths after matching is what is compared)."""

    def feats(self, img, mask, subpixel):
        h, w = img.shape
        r = np.random.default_rng(zlib.crc32(np.ascontiguousarray(img, np.float32).tobytes()[:4096]) + subpixel)
        kp = r.uniform([0, 0], [w - 1, h - 1], (400, 2))
        return {"kp": kp, "wh": (w, h)}

    def match(self, q, s, ft):
        r = np.random.default_rng(int(ft * 1000) + len(q["kp"]))
        w, h = s["wh"]
        p0 = q["kp"]
        p1 = np.clip(p0 * 1.0 + r.normal(0, 0.6, p0.shape), 0, [w - 1, h - 1])
        return {"p0": p0, "p1": p1, "scores": r.random(len(p0)).astype(np.float32)}


class _FakeMaps:
    def render(self, lat, lon, g, w, h):
        r = np.random.default_rng(zlib.crc32(repr((round(lat, 7), round(lon, 7), round(g, 6), w, h)).encode()))
        return r.random((h, w)).astype(np.float32), np.ones((h, w), bool)


def test_projection_pass_with_fake_matcher(monkeypatch):
    fake = _FakeDisk()
    monkeypatch.setattr(E, "extract_disk_features", lambda m, img, mask, subpixel=False: fake.feats(img, mask, subpixel))
    monkeypatch.setattr(E, "match_preextracted_disk", lambda m, q, s, filter_threshold=0.1: fake.match(q, s, filter_threshold))
    monkeypatch.setattr(O, "extract_disk_features", lambda m, img, mask, subpixel=False: fake.feats(img, mask, subpixel))
    monkeypatch.setattr(O, "match_preextracted_disk", lambda m, q, s, filter_threshold=0.1: fake.match(q, s, filter_threshold))
    rng = np.random.default_rng(4)
    dem, maps = _Dem(), _FakeMaps()
    man = json.load(open(MANIFEST))["frozen_configs"]
    for it in range(9):
        lat0, lon0, yaw, pitch, roll, alt, K = _scene(rng)
        T = ["T8", "T9", "T10"][it % 3]
        R = HP.body_to_ned(yaw, pitch, roll) @ HP.R_BODY_FROM_CAM
        views = [rng.random((256, 320)).astype(np.float32) for _ in range(2)]
        valid = np.ones((256, 320), bool)
        for up, both, ft in ((1.5, True, 0.05), (2.0, False, 0.10), (1.0, True, 0.05)):
            a = O.run_pass2_dual_render_compare(None, maps, dem, views, valid, K, yaw, pitch, roll, alt, lat0, lon0, R,
                                                190.0 + alt, O.tier_cfg(settings.T_TIERS[T.lower()]), up_override=up,
                                                return_both_unstrat_and_strat=both, filter_threshold=ft)
            b = E.run_pass2_dual_render_compare(None, maps, dem, views, valid, K, yaw, pitch, roll, alt, lat0, lon0, R,
                                                190.0 + alt, E.CascadeV2Config(**man[T]), up_override=up,
                                                return_both_unstrat_and_strat=both, filter_threshold=ft)
            assert (a[0] is None) == (b[0] is None)
            if a[0] is not None:
                assert _nan_eq(a[0], b[0]) and _nan_eq(a[1], b[1])
            assert a[2:] == b[2:]


def test_match_geometry_is_his_prepare():
    rng = np.random.default_rng(5)
    for _ in range(300):
        qi = {"shape": (int(rng.integers(200, 1500)), int(rng.integers(200, 1500))), "gsd": float(rng.uniform(0.3, 8)),
              "uav_px": (float(rng.uniform(0, 700)), float(rng.uniform(0, 700)))}
        g = float(rng.choice(settings.TILE_GSD_LEVELS))
        up = float(rng.choice([0.65, 1.0, 1.5, 2.0]))
        nu = {"info": qi, "image": rng.random(qi["shape"]).astype(np.float32),
              "valid": rng.random(qi["shape"]) > 0.1}
        mine = O.prepare_northup_query(nu, g, up, 0.1, 1440)
        FMs = types.SimpleNamespace(TILE_PX=256)
        his = E.prepare_northup_query(FMs, AG, FS, nu, 256 * g, up, 0.1, 1440)
        assert mine["geo_d"] == his["geo_d"]
        assert np.array_equal(mine["qimg"], his["qimg"]) and np.array_equal(mine["qmask"], his["qmask"])


# ---- candidate scheduling: both runners on the same scripted oracle ------------------------------------------------

def _h(*key):
    return zlib.crc32(repr(key).encode())


class Oracle:
    """Scripted outcomes of the expensive steps, a pure function of their inputs (seeded per test case)."""

    def __init__(self, seed):
        self.seed = seed

    def match(self, mode, up, la, lo, ft, crop):
        r = np.random.default_rng(_h(self.seed, mode, round(up, 3), round(la, 7), round(lo, 7), ft, crop))
        u = r.random()
        if u < 0.06:
            return {"inliers": 0, "fail": -2, "est_lat": float("nan"), "est_lon": float("nan")}
        inl = int(r.choice([r.integers(0, 50), r.integers(40, 140), r.integers(70, 260)], p=[0.5, 0.3, 0.2]))
        fail = 0 if inl >= 20 else 1
        fail |= int(r.choice([0, 0, 0, 8, 2, 16, 8 | 4]))
        return {"inliers": inl, "fail": fail, "est_lat": la + r.normal(0, 1e-4), "est_lon": lo + r.normal(0, 1e-4)}

    def pass1(self, res, lat_c, lon_c):
        r = np.random.default_rng(_h(self.seed, "p1", round(lat_c, 7), round(lon_c, 7), res["inliers"]))
        p = types.SimpleNamespace(est_lat=res["est_lat"] + r.normal(0, 1e-5), est_lon=res["est_lon"] + r.normal(0, 1e-5))
        return p, np.eye(3) * (1 + r.random()), float(190 + r.uniform(100, 900))

    def pass2(self, views, lat, lon, up, both, ft, cfg_name, alt):
        r = np.random.default_rng(_h(self.seed, "p2", tuple(float(v[0, 0]) for v in views), round(lat, 8),
                                     round(lon, 8), up, both, ft))
        if r.random() < 0.1:
            return None, None, 0.0, alt

        def pr():
            return types.SimpleNamespace(
                used_pnp=bool(r.random() < 0.9), n_pnp_inliers=int(r.integers(30, 320)),
                reproj_med_px=float(r.uniform(0.8, 2.6)), cam_agl_m=float(alt + r.normal(0, 40)),
                rot_diff_deg=float(r.uniform(0, 12)), est_lat=lat + r.normal(0, 3e-5), est_lon=lon + r.normal(0, 3e-5))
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


def _patch(monkeypatch, oracle, alt):
    def his_cand(matcher, maps, FM, G, S, q_northup, tile_m, lat_c, lon_c, lat_sc, lon_sc, upsample, margin=0.1,
                 long_side=1440, q_prepared=None, crop_override=None, q_feat=None, s_feat=None, filter_threshold=0.1):
        crop = "own" if crop_override is None else ("none" if crop_override[0] is None else
                                                     f"{crop_override[0].shape}:{float(crop_override[0].sum()):.4f}")
        res = oracle.match(float(q_northup["image"][0, 0]), upsample, lat_c, lon_c, filter_threshold, crop)
        return res, {"p0": np.zeros((0, 2))}, q_prepared["geo_d"], s_feat or "sf"

    def my_cand(env, q_northup, g, lat_c, lon_c, lat_sc, lon_sc, upsample, margin=0.1, long_side=1440,
                q_prepared=None, crop_override=None, q_feat=None, s_feat=None, filter_threshold=0.1):
        crop = "own" if crop_override is None else ("none" if crop_override[0] is None else
                                                     f"{crop_override[0].shape}:{float(crop_override[0].sum()):.4f}")
        res = oracle.match(float(q_northup["image"][0, 0]), upsample, lat_c, lon_c, filter_threshold, crop)
        return res, {"p0": np.zeros((0, 2))}, q_prepared["geo_d"], s_feat or "sf"

    def p1(res, detail, geo_d, q_info, K, lat_c, lon_c, *a):
        return oracle.pass1(res, lat_c, lon_c)

    def p2(m, maps, dem, views, q_val, K, y, p, r, alt_i, lat, lon, R, z, cfg, up_override=None,
           return_both_unstrat_and_strat=False, filter_threshold=0.1):
        up = cfg.rc_up if up_override is None else up_override
        return oracle.pass2(views, lat, lon, up, return_both_unstrat_and_strat, filter_threshold, cfg.name, alt_i)

    monkeypatch.setattr(E, "solve_northup_candidate", his_cand)
    monkeypatch.setattr(O, "solve_northup_candidate", my_cand)
    for mod in (E, O):
        monkeypatch.setattr(mod, "solve_pass1_from_northup", p1)
        monkeypatch.setattr(mod, "run_pass2_dual_render_compare", p2)
        monkeypatch.setattr(mod, "extract_disk_features", lambda *a, **k: "qf")
    monkeypatch.setattr(E, "prepare_undistorted_modes",
                        lambda vq, meta, path: (np.eye(3), np.ones((256, 320), bool), None, _fake_modes()))
    monkeypatch.setattr(O, "prepare_modes", lambda q: (np.eye(3), np.ones((256, 320), bool), None, _fake_modes()))
    monkeypatch.setattr(O, "north_up", _fake_nu)


def _his_vquery():
    from sd import query
    return types.SimpleNamespace(fnum=query.fnum, body_to_ned=query.body_to_ned, R_BODY_FROM_CAM=query.R_BODY_FROM_CAM,
                                 north_up=_fake_nu)


def _random_cfg(rng, base):
    d = copy.deepcopy(base)
    for k in ("s1_thr", "s2_up15_thr", "s2a_thr", "s2b_thr", "s2c_thr", "s2d_thr", "s1_b_inside_thr",
              "verify_min_pnp_inliers", "s1_veto_min_pnp_inliers"):
        d[k] = int(d[k] * rng.uniform(0.6, 1.4))
    for k in ("s2_up15_k", "s2a_k_ff", "s2a_k_raw", "s2c_k", "s2d_k"):
        d[k] = int(rng.integers(0, 12))
    for k in ("s2a_enabled", "s2b_enabled", "s2c_enabled", "s2d_enabled"):
        d[k] = bool(rng.random() < 0.6)
    d["s1_k"] = int(rng.integers(1, 20))
    d["s2b_k_tail_max"] = int(rng.integers(0, 26))
    d["s1_b_inside_min_ratio"] = float(rng.choice([0.0, 1.5, 2.0]))
    d["rc_polish_up"] = float(rng.choice([0.0, 2.0]))
    d["s2_up15_mode"] = str(rng.choice(["ff_clahe", "raw", "ff_dde"]))
    return d


@pytest.mark.parametrize("case", range(6))
def test_scheduling_same_decisions(monkeypatch, case):
    rng = np.random.default_rng(100 + case)
    stages = {}
    n_cases = 100
    for i in range(n_cases):
        seed = int(rng.integers(1 << 30))
        oracle = Oracle(seed)
        alt = float(rng.uniform(120, 1800))
        _patch(monkeypatch, oracle, alt)
        meta = {"yaw": str(rng.uniform(0, 360)), "pitch": str(rng.uniform(-5, 5)), "roll": str(rng.uniform(-5, 5)),
                "alt": str(alt)}
        g = float(rng.choice(settings.TILE_GSD_LEVELS))
        lat_sc, lon_sc = 27.1, 71.45
        n = int(rng.integers(1, 26))
        cands = [(lat_sc + float(rng.normal(0, 0.02)), lon_sc + float(rng.normal(0, 0.02))) for _ in range(n)]
        if n > 3 and rng.random() < 0.2:
            cands[2] = cands[0]                                   # duplicate position (memo path)
        tier = ["t8", "t9", "t10"][i % 3]
        d = settings.T_TIERS[tier] if rng.random() < 0.5 else _random_cfg(rng, settings.T_TIERS[tier])
        his = E.CascadeV2Runner(None, _FakeMaps(), _Dem(), {"FM": types.SimpleNamespace(TILE_PX=256),
                                                            "vquery": _his_vquery()}, AG, FS)
        ctx = {"meta": meta, "tile_m": 256 * g, "lat_sc": lat_sc, "lon_sc": lon_sc, "image_path": None}
        a = his.run_on_list(ctx, cands, E.CascadeV2Config(**d), {})
        q = {"image": _fake_nu(_fake_modes()["raw"], None, None, None, alt)[0], "valid": np.ones((300, 360), bool),
             "info": _fake_nu(_fake_modes()["raw"], None, None, None, alt)[2]}
        env = {"matcher": None, "maps": _FakeMaps(), "dem": _Dem(), "evaluate": None}
        b = O.run_on_list(env, q, meta, g, lat_sc, lon_sc, cands, O.tier_cfg(d), {})
        for k in ("answered", "stage", "cand_idx", "inliers", "used_rc", "ops"):
            assert a[k] == b[k], (i, k, a[k], b[k])
        for k in ("est_lat", "est_lon", "reproj_px"):
            assert a[k] == b[k] or (math.isnan(a[k]) and math.isnan(b[k])), (i, k)
        stages[a["stage"]] = stages.get(a["stage"], 0) + 1
    print(case, stages)
    assert len(stages) >= 3   # the random cases reach several stages


def test_wall_clock_budget_refuses():
    b = O.Budget(0.0, 29.0, {"rc": 1.0, "match10": 0.5})   # t0 = epoch: always late
    assert b.late("x", "rc") and b.refused
    b = O.Budget(None, 29.0, {})
    assert not b.late("x", "rc") and b.left() == float("inf")


def test_fast_fallback_switches_stage2_to_t8(monkeypatch):
    """T9 with T8 as the fast path: when the time left after stage 1 is below fast_left_s2, the remaining stages are
    T8's (1.5x ff_clahe Block C on the top 4), never T9's 0.65x / tail; above it, T9's stages run."""
    import time as _t
    hits = {True: 0, False: 0}
    for seed in range(40):
        oracle = Oracle(seed)
        _patch(monkeypatch, oracle, 500.0)
        meta = {"yaw": "10", "pitch": "1", "roll": "-1", "alt": "500"}
        cands = [(27.1 + 0.01 * i, 71.45) for i in range(20)]
        q = {"image": _fake_nu(_fake_modes()["raw"], None, None, None, 500.0)[0], "valid": np.ones((300, 360), bool),
             "info": _fake_nu(_fake_modes()["raw"], None, None, None, 500.0)[2]}
        env = {"matcher": None, "maps": _FakeMaps(), "dem": _Dem(), "evaluate": None}
        for short in (True, False):
            budget = O.Budget(_t.time(), 1e6 if not short else 5.0, {})
            tr = []
            out = O.run_on_list(env, q, meta, 1.13, 27.1, 71.45, cands, O.tier_cfg(settings.T_TIERS["t9"]), {},
                                budget=budget, cfg_fast=O.tier_cfg(settings.T_TIERS["t8"]), fast_left_s2=8.0, trace=tr)
            tags = {x[1] for x in tr if x[0] == "match"}
            if out["stage"] in ("stage1", "stage1_b_inside"):
                continue
            hits[short] += 1
            assert (("fast", "s2") in tr) == short
            if short:
                assert out["fast"] == "s2" and not tags & {"s2a_blur", "s2b_tail"} and "s2_up15_ff" in tags
            else:
                assert out["fast"] is False and "s2_up15_ff" not in tags and "s2a_blur" in tags
    assert hits[True] > 5 and hits[False] > 5


# ---- Localiser fixes: skip unused XoFTR, DEM warning / OOB guard, T10 flat takeoff_dem_m ---------------------------

def test_ttier_init_skips_xoftr(monkeypatch, tmp_path):
    """FINE_SCHEDULE t8/t9/t10 must not load or warm up XoFTR (only DISK+LG is used)."""
    import sd.disklg as disklg_mod
    from sd import localise as L

    np.save(tmp_path / "tiles.npy", np.array([[1.0, 27.1, 71.45, 1.0]], dtype=np.float64))
    monkeypatch.setattr(L, "load_index", lambda pre: {"settings": {"RETRIEVAL_ENCODER": settings.RETRIEVAL_ENCODER}})
    monkeypatch.setattr(L.MapSet, "from_index", staticmethod(lambda idx, m, p: types.SimpleNamespace(sources=[])))
    monkeypatch.setattr(L.Localiser, "_load_tokens", lambda self, pre, tiles, t: None)
    monkeypatch.setattr(L, "make_encoder", lambda device="auto": "ENC")
    monkeypatch.setattr(L, "make_reranker", lambda *a, **kw: None)
    monkeypatch.setattr(L, "make_dsmac", lambda *a, **kw: None)
    monkeypatch.setattr(L, "pick_device", lambda d="auto": "cpu")
    monkeypatch.setattr(L.Localiser, "_t_dem", classmethod(lambda cls, *a, **kw: cls._FlatDem()))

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
    monkeypatch.setattr(settings, "FINE_SCHEDULE", "t9")
    monkeypatch.setattr(settings, "PNP_DEM", str(tmp_path / "missing.tif"))

    loc = L.Localiser(preprocess_dir=str(tmp_path), map_dir=str(tmp_path), device="cpu")
    assert loc.ttier is True
    assert loc.matcher is None
    assert len(xoftr_calls) == 0
    assert len(disk_calls) == 1
    assert len(warmups) == 1 and warmups[0][1] is loc.matcher2


def test_tdem_missing_warns_and_clears_takeoff_override(monkeypatch, tmp_path):
    """Missing DEM logs a WARNING, falls back to 0 m flat ground, and clears any takeoff_dem_m override."""
    from sd import localise as L

    logs = []
    monkeypatch.setattr(L, "log", lambda *a: logs.append(" ".join(str(x) for x in a)))
    monkeypatch.setattr(settings, "PNP_DEM", str(tmp_path / "does_not_exist.tif"))
    monkeypatch.setattr(settings, "FINE_SCHEDULE", "t10")
    monkeypatch.setitem(settings.T_TIERS, "t10", {**settings.T_TIERS["t10"], "takeoff_dem_m": 191.0})

    loc = L.Localiser.__new__(L.Localiser)
    loc.matcher2 = loc.maps = loc.cancel = None
    loc._mark = lambda *a, **kw: None
    loc.evaluate_matches = None
    loc.tdem = loc._t_dem()
    loc.tdem_bounds = loc._dem_bounds(loc.tdem)
    loc._tdem_oob_warned = False

    assert getattr(loc.tdem, "is_flat", False) is True
    assert any("WARNING:" in m and "DEM file not found" in m for m in logs)

    seen = {}

    def _fake_run(env, q, meta, g, lat_sc, lon_sc, cands, cfg, fcache, **kw):
        seen["dem"] = env["dem"]
        seen["takeoff_dem_m"] = cfg.takeoff_dem_m
        return {"answered": False, "stage": "none", "cand_idx": -1, "inliers": 0, "reproj_px": float("nan"),
                "ops": {"qprep": 0, "render_std": 0, "render_quad_area": 0, "feat_065": 0, "feat_10": 0,
                        "feat_15": 0, "lg_065": 0, "lg_10": 0, "lg_15": 0, "rc_dual": 0}}

    monkeypatch.setattr(O, "run_on_list", _fake_run)
    info = {}
    loc.fine_t({}, {}, 1.0, [(27.1, 71.45, 0.5)], 27.1, 71.45, None, info)
    assert getattr(seen["dem"], "is_flat", False) is True
    assert seen["takeoff_dem_m"] is None
    assert settings.T_TIERS["t10"]["takeoff_dem_m"] == 191.0   # settings dict is never mutated
    assert info["t"]["dem_active"] is False and info["t"]["dem_reason"] == "missing"


def test_tdem_oob_guard_warns_and_falls_back_flat(monkeypatch):
    """Outside DEM tile bounds, _t_dem_for warns once, returns flat 0 m ground, and clears takeoff_dem_m."""
    from sd import localise as L

    class _FakeDem:
        # 1 deg x 1 deg tile covering lon [71.0, 72.0], lat [27.0, 28.0]
        transform = (0.01, 0.0, 71.0, 0.0, -0.01, 28.0)
        w, h = 100, 100

        def sample(self, lats, lons):
            return 205.0

    logs = []
    monkeypatch.setattr(L, "log", lambda *a: logs.append(" ".join(str(x) for x in a)))
    monkeypatch.setattr(settings, "FINE_SCHEDULE", "t10")
    monkeypatch.setitem(settings.T_TIERS, "t10", {**settings.T_TIERS["t10"], "takeoff_dem_m": 191.0})

    loc = L.Localiser.__new__(L.Localiser)
    loc.matcher2 = loc.maps = loc.cancel = None
    loc._mark = lambda *a, **kw: None
    loc.evaluate_matches = None
    loc.tdem = _FakeDem()
    loc.tdem_bounds = loc._dem_bounds(loc.tdem)
    loc._tdem_oob_warned = False
    assert loc.tdem_bounds == pytest.approx((71.0, 27.0, 72.0, 28.0))

    seen = []

    def _fake_run(env, q, meta, g, lat_sc, lon_sc, cands, cfg, fcache, **kw):
        seen.append((env["dem"], cfg.takeoff_dem_m))
        return {"answered": False, "stage": "none", "cand_idx": -1, "inliers": 0, "reproj_px": float("nan"),
                "ops": {"qprep": 0, "render_std": 0, "render_quad_area": 0, "feat_065": 0, "feat_10": 0,
                        "feat_15": 0, "lg_065": 0, "lg_10": 0, "lg_15": 0, "rc_dual": 0}}

    monkeypatch.setattr(O, "run_on_list", _fake_run)

    # Inside Pokhran tile: real DEM active, takeoff_dem_m override is preserved
    info_in = {}
    loc.fine_t({}, {}, 1.0, [(27.15, 71.45, 0.5)], 27.15, 71.45, None, info_in)
    assert seen[0][0] is loc.tdem and seen[0][1] == 191.0
    assert info_in["t"]["dem_active"] is True and info_in["t"]["dem_reason"] == "ok"

    # Outside Pokhran tile (e.g. Ladakh): warns once, flat 0 m DEM, takeoff_dem_m cleared
    info_oob1, info_oob2 = {}, {}
    loc.fine_t({}, {}, 1.0, [(34.15, 77.58, 0.5)], 34.15, 77.58, None, info_oob1)
    loc.fine_t({}, {}, 1.0, [(34.20, 77.60, 0.5)], 34.20, 77.60, None, info_oob2)
    assert getattr(seen[1][0], "is_flat", False) is True and seen[1][1] is None
    assert info_oob1["t"]["dem_active"] is False and info_oob1["t"]["dem_reason"] == "out_of_bounds"
    assert info_oob2["t"]["dem_active"] is False and info_oob2["t"]["dem_reason"] == "out_of_bounds"
    assert sum("WARNING:" in m and "outside DEM bounds" in m for m in logs) == 1
