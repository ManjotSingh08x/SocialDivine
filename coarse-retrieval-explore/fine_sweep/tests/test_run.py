"""Position maths, acceptance checks, STHN geometry, cache format and resume of fine_sweep/run.py (synthetic)."""
import math
import os
import types

import numpy as np
import pytest

import fine_matchers as FM
import run as R
import sthn
from cre.vendor import geo

LAT_C, LON_C = 27.0, 72.0
WC, HC, GM = 640, 480, 2.0
QUAV = (100.0, 80.0)


def H_shift(dx, dy, s=1.0, rot_deg=0.0):
    c, sn = math.cos(math.radians(rot_deg)), math.sin(math.radians(rot_deg))
    return np.array([[s * c, -s * sn, dx], [s * sn, s * c, dy], [0, 0, 1.0]])


def test_position_exact():
    H = H_shift(250.0, 160.0)               # nadir -> (350, 240) in crop px
    lat, lon, ux, uy = FM.nadir_latlon(H, QUAV, GM, WC, HC, LAT_C, LON_C)
    assert (ux, uy) == pytest.approx((350.0, 240.0))
    east, north = (350 + 0.5 - WC / 2) * GM, (HC / 2 - 240 - 0.5) * GM    # 61 m, -1 m
    elat, elon = geo.local_to_latlon(east, north, LAT_C, LON_C)
    assert (lat, lon) == pytest.approx((elat, elon), abs=1e-12)
    # crop centre pixel -> exactly the candidate centre
    H0 = H_shift(WC / 2 - 0.5 - QUAV[0], HC / 2 - 0.5 - QUAV[1])
    lat0, lon0, *_ = FM.nadir_latlon(H0, QUAV, GM, WC, HC, LAT_C, LON_C)
    assert (lat0, lon0) == pytest.approx((LAT_C, LON_C), abs=1e-12)


def test_position_east_north_axes():
    # +x in the crop is east, +y (down) is south
    a = FM.nadir_latlon(H_shift(WC / 2 - 0.5 - QUAV[0] + 50, HC / 2 - 0.5 - QUAV[1]), QUAV, GM, WC, HC, LAT_C, LON_C)
    b = FM.nadir_latlon(H_shift(WC / 2 - 0.5 - QUAV[0], HC / 2 - 0.5 - QUAV[1] + 50), QUAV, GM, WC, HC, LAT_C, LON_C)
    assert a[1] > LON_C and a[0] == pytest.approx(LAT_C, abs=1e-6)
    assert b[0] < LAT_C and b[1] == pytest.approx(LON_C, abs=1e-6)
    assert geo.haversine_m(a[0], a[1], LAT_C, LON_C) == pytest.approx(100.0, abs=0.5)


def test_position_infinity():
    H = np.array([[1, 0, 0], [0, 1, 0], [-1 / QUAV[0], 0, 1.0]])
    assert FM.nadir_latlon(H, (QUAV[0], 0.0), GM, WC, HC, LAT_C, LON_C) is None


@pytest.mark.parametrize("kw,bit", [
    (dict(inliers=39), FM.B_INLIERS), (dict(scale=0.69), FM.B_SCALE), (dict(scale=1.41), FM.B_SCALE),
    (dict(rot_deg=30.1), FM.B_ROT), (dict(rot_deg=-31), FM.B_ROT), (dict(ux=-0.1), FM.B_INSIDE),
    (dict(uy=480.0), FM.B_INSIDE), (dict(dist=5500.1), FM.B_PRIOR)])
def test_accept_each_failure(kw, bit):
    base = dict(inliers=40, scale=1.0, rot_deg=0.0, ux=100.0, uy=100.0, dist=1000.0)
    assert FM.accept_checks(base["inliers"], base["scale"], base["rot_deg"], base["ux"], base["uy"], WC, HC,
                            base["dist"], 40) == 0
    a = {**base, **kw}
    assert FM.accept_checks(a["inliers"], a["scale"], a["rot_deg"], a["ux"], a["uy"], WC, HC, a["dist"], 40) == bit


def test_accept_boundaries_and_combination():
    ok = FM.accept_checks(40, 0.7, 30.0, 0.0, 0.0, WC, HC, 5500.0, 40)
    assert ok == 0
    assert FM.accept_checks(0, 2.0, 90.0, -5, 5, WC, HC, 9e3, 40) == 1 | 2 | 4 | 8 | 16
    assert FM.accept_checks(0, 1.0, 0.0, 5, 5, WC, HC, 10.0, 0) == 0           # sthn: no inlier threshold
    assert FM.accept_checks(10, float("nan"), 0.0, 5, 5, WC, HC, 10.0, 0) & FM.B_SCALE


def test_homography_stats():
    s, r = FM.homography_stats(H_shift(3, 4, s=1.25, rot_deg=20))
    assert s == pytest.approx(1.25) and r == pytest.approx(20.0)


def test_evaluate_pair_synthetic():
    rng = np.random.default_rng(0)
    p0 = rng.uniform(20, 180, (200, 2))
    H = H_shift(250.0, 160.0)
    p1 = p0 + np.array([250.0, 160.0])
    qmask = np.ones((200, 200), bool)
    smask = np.ones((HC, WC), bool)
    res, ms = FM.evaluate_pair(p0, p1, qmask, smask, QUAV, GM, WC, HC, LAT_C, LON_C, LAT_C, LON_C, 40)
    assert res["accepted"] and res["fail"] == 0 and res["inliers"] >= 190 and res["n_matches"] == 200
    assert res["n_raw"] == 200 and res["n_kp0"] == -1 and res["n_kp1"] == -1 and res["lg_layers"] == -1
    assert res["scale"] == pytest.approx(1.0, abs=1e-6)
    elat, elon = geo.local_to_latlon((350.5 - WC / 2) * GM, (HC / 2 - 240.5) * GM, LAT_C, LON_C)
    assert (res["est_lat"], res["est_lon"]) == pytest.approx((elat, elon), abs=1e-9)
    # too few matches -> no homography
    res, _ = FM.evaluate_pair(p0[:5], p1[:5], qmask, smask, QUAV, GM, WC, HC, LAT_C, LON_C, LAT_C, LON_C, 40)
    assert res["fail"] == FM.F_NOFIT and not res["accepted"] and np.isnan(res["est_lat"])
    # matches only in invalid map pixels are dropped by valid_points
    bad = np.zeros_like(smask)
    res, _ = FM.evaluate_pair(p0, p1, qmask, bad, QUAV, GM, WC, HC, LAT_C, LON_C, LAT_C, LON_C, 40)
    assert res["n_matches"] == 0 and res["fail"] == FM.F_NOFIT and res["n_raw"] == 200   # raw = before the mask filter


def test_feature_matcher_keypoint_fields():
    class Inner:
        def match_crops(self, imgs, masks):
            rng = np.random.default_rng(1)
            p0 = rng.uniform(20, 180, (50, 2))
            return [{"p0": p0, "p1": p0 + 5.0, "n_kp0": 700, "n_kp1": 650, "lg_layers": 4,
                     "parts_ms": {"feat": 1.0, "match": 2.0}}]

    m = FM.FeatureFineMatcher("splg2048", Inner(), None)
    m.geo = {"g_m": GM, "quav": QUAV}
    m.qmask = np.ones((200, 200), bool)
    img = np.zeros((HC, WC), np.float32)
    crops = [FM.Crop(LAT_C, LON_C, img, np.ones((HC, WC), bool), 1.0), FM.Crop(LAT_C, LON_C, None, None, 1.0)]
    out = m.match_candidates({"lat_sc": LAT_C, "lon_sc": LON_C}, None, crops)
    assert (out[0]["n_kp0"], out[0]["n_kp1"], out[0]["n_raw"], out[0]["lg_layers"]) == (700, 650, 50, 4)
    assert out[0]["n_matches"] == 50
    assert (out[1]["n_kp0"], out[1]["n_kp1"], out[1]["n_raw"], out[1]["lg_layers"]) == (-1, -1, -1, -1)  # skipped crop


def test_sthn_geometry():
    # identity-style H: thermal square 256 px -> centred third of the 1536 square (scale 2, offset 512)
    H = np.array([[2.0, 0, 512.5], [0, 2.0, 512.5], [0, 0, 1]])
    assert sthn.scale_rot(H) == pytest.approx((1.0, 0.0))
    q = np.zeros((300, 400), np.float32)
    m = np.ones_like(q, bool)
    m[:, :20] = False                       # invalid left strip: the centred square must avoid it
    prep = sthn.prepare_query(q + 0.5, m, gsd=1.5, uav_px=(199.5, 149.5))
    assert prep["s"] <= 300 and prep["g_s"] == pytest.approx(3 * prep["s"] * 1.5 / sthn.DB)
    sx, sy = FM.sthn.nadir_in_sat(H, prep) if hasattr(FM, "sthn") else sthn.nadir_in_sat(H, prep)
    # query centre (199.5, 149.5) = square centre -> thermal px (RW-1)/2 -> 2*127.5+512.5 = 767.5 = centre of 1536 square
    assert (sx, sy) == pytest.approx((767.5, 767.5), abs=1.5)
    corners = np.array([[0, 0], [255, 0], [0, 255], [255, 255]], float) * 2 + 512.5
    assert sthn.homography_from_corners(corners) == pytest.approx(H, abs=1e-6)


# ---- cache + resume with fake matcher / renderer -----------------------------------------------------------------

class FakeMatcher:
    name = "fake"
    calls = 0

    def prepare_query(self, ctx, q):
        self.render_spec = {"gsd": 1.0, "w": 8, "h": 8}
        return 1.5

    def match_candidates(self, ctx, q, crops):
        FakeMatcher.calls += 1
        out = []
        for i, c in enumerate(crops):
            r = FM.empty_result(FM.F_OK, c.render_ms)
            r.update(n_matches=10 + i, inliers=5 + i, accepted=i % 2 == 0, conf=5.0 + i, est_lat=c.lat, est_lon=c.lon,
                     scale=1.0, rot_deg=0.0, t_feat_ms=1.0, t_match_ms=2.0, t_ransac_ms=3.0, t_total_ms=7.0)
            out.append(r)
        return out


class FakeRenderer:
    def __init__(self, *a):
        pass

    def __call__(self, lat, lon, spec):
        return FM.Crop(lat, lon, np.zeros((8, 8), np.float32), np.ones((8, 8), bool), 4.0)


def _args(tmp_path, **kw):
    ns = dict(out=str(tmp_path), split="test", device="cpu", render_threads=2, render_impl="s0", limit=None, frames=None,
              processed_dir="", sat_dir="")
    ns.update(kw)
    return types.SimpleNamespace(**ns)


def _setup(monkeypatch):
    import cre.vendor.query as vq
    monkeypatch.setattr(vq, "prepare", lambda meta, path: {})
    monkeypatch.setattr(R, "Renderer", FakeRenderer)
    monkeypatch.setattr(R.FM, "make_matcher", lambda name, device: FakeMatcher())
    monkeypatch.setattr(R, "machine_name", lambda: "testbox")
    FakeMatcher.calls = 0
    frames = []
    for i in range(3):
        ctx = {"frame_id": f"f{i}", "meta": {}, "image_path": "", "lat_sc": 27.0, "lon_sc": 72.0}
        n = 5 + i
        frames.append((ctx, np.zeros((n, 2)), np.linspace(27, 27.01, n), np.linspace(72, 72.01, n)))
    return frames


def test_cache_format_and_resume(tmp_path, monkeypatch):
    frames = _setup(monkeypatch)
    a = _args(tmp_path)
    R.run_matcher("xoftr", frames, a, "testbox")
    d = tmp_path / "test" / "cache" / "xoftr"
    files = sorted(os.listdir(d))
    assert files == ["f0.npz", "f1.npz", "f2.npz"]                      # no .tmp left behind
    with np.load(d / "f1.npz", allow_pickle=False) as z:
        assert set(z.files) == {k for k, _ in R.ARRAYS + R.KP_ARRAYS} | {"t_query_ms", "matcher", "machine"}
        U = 6
        for k, _ in R.ARRAYS + R.KP_ARRAYS:
            assert z[k].shape == (U,), k
        assert z["n_kp0"].dtype == np.int32 and list(z["n_kp0"]) == [-1] * U and list(z["lg_layers"]) == [-1] * U
        assert z["accepted"].dtype == bool and z["fail"].dtype.kind == "i"
        assert str(z["matcher"]) == "xoftr" and str(z["machine"]) == "testbox" and float(z["t_query_ms"]) == 1.5
        assert list(z["accepted"]) == [i % 2 == 0 for i in range(U)]
    assert (tmp_path / "test" / "logs" / "run_xoftr.done").exists()
    assert (tmp_path / "test" / "logs" / "run_xoftr.log").exists()
    # resume: nothing is recomputed, existing files untouched
    calls = FakeMatcher.calls
    mtime = os.path.getmtime(d / "f0.npz")
    R.run_matcher("xoftr", frames, a, "testbox")
    assert FakeMatcher.calls == calls and os.path.getmtime(d / "f0.npz") == mtime
    # partial: delete one, only that one is redone
    os.remove(d / "f2.npz")
    R.run_matcher("xoftr", frames, a, "testbox")
    assert FakeMatcher.calls == calls + 2   # one warm-up call + one real call
    assert (d / "f2.npz").exists()


def test_no_done_marker_with_limit(tmp_path, monkeypatch):
    frames = _setup(monkeypatch)
    R.run_matcher("splg2048", frames, _args(tmp_path, limit=2), "testbox")
    assert not (tmp_path / "test" / "logs" / "run_splg2048.done").exists()


def test_crop_stream_order_inline_and_pool():
    import concurrent.futures as cf
    lats = np.arange(10.0)
    inline = [c.lat for c in R.crop_stream(FakeRenderer(), lats, lats, {}, None, 2)]
    with cf.ThreadPoolExecutor(3) as pool:
        pooled = [c.lat for c in R.crop_stream(FakeRenderer(), lats, lats, {}, pool, 6)]
    assert inline == pooled == list(lats)


def test_matcher_names_and_min_inliers():
    assert FM.MIN_INLIERS["xoftr"] == 40 and FM.MIN_INLIERS["sthn"] == 0
    assert all(FM.MIN_INLIERS[n] == 30 for n in FM.MATCHERS if n.startswith(("splg", "minima")))
    with pytest.raises(ValueError):
        FM.make_matcher("nope")


@pytest.mark.skipif(not os.path.exists(os.path.join(FM.default_paths()["splg_dir"], "minima_lightglue.pth")),
                    reason="LightGlue weights missing")
def test_splg_loads_cpu():
    m = FM.make_matcher("minimalg2048", "cpu")
    assert m.min_inliers == 30


def test_sthn_corners_zero_displacement():
    import torch
    c = sthn.corners(torch.zeros(1, 2, 2, 2))
    # zero displacement: thermal corners (0,0) and (255,255) map to the pixel-centre-scaled corners
    assert c[0] == pytest.approx((0.5 * 6 - 0.5,) * 2) and c[3] == pytest.approx((255.5 * 6 - 0.5,) * 2)


_STHN_OK = os.path.exists(os.path.join(sthn.default_weights(), "STHN-two-stages", "model.safetensors")) and \
    os.path.exists(os.path.join(sthn.default_repo(), "STHN_demo.py"))


@pytest.mark.skipif(not _STHN_OK, reason="STHN weights/code missing")
def test_sthn_adapter_random_inputs():
    import torch
    net = sthn.STHN(torch.device("cpu"))
    rng = np.random.default_rng(0)
    q = rng.random((300, 300)).astype(np.float32)
    prep = sthn.prepare_query(q, np.ones_like(q, bool), 1.0, (149.5, 149.5))
    th = net.thermal_tensor(prep)
    assert tuple(th.shape) == (1, 3, 256, 256)
    sat = rng.random((sthn.DB, sthn.DB)).astype(np.float32)
    H, unc = net.predict(th, sat, np.ones_like(sat, bool))
    assert unc is None
    assert H.shape == (3, 3) and np.isfinite(H).all()


@pytest.mark.skipif(not _STHN_OK, reason="STHN weights/code missing")
def test_sthn_adapter_leaves_no_trace():
    import sys
    import torch
    path = list(sys.path)
    net = sthn.STHN(torch.device("cpu"))
    rng = np.random.default_rng(0)
    q = rng.random((300, 300)).astype(np.float32)
    prep = sthn.prepare_query(q, np.ones_like(q, bool), 1.0, (149.5, 149.5))
    sat = rng.random((sthn.DB, sthn.DB)).astype(np.float32)
    net.predict(net.thermal_tensor(prep), sat, np.ones_like(sat, bool))
    assert sys.path == path
    tp = os.path.join(sthn.REPO, "refdata", "third_party") + os.sep
    bad = [k for k, m in list(sys.modules.items())
           if (getattr(m, "__file__", None) or "").startswith(tp)]
    assert not bad, bad


_UA_OK = os.path.exists(os.path.join(sthn.default_weights(), "UASTHN", "model.safetensors")) and \
    os.path.exists(os.path.join(sthn.default_repo("uasthn"), "UASTHN_demo.py"))


@pytest.mark.skipif(not _UA_OK, reason="UASTHN weights/code missing")
def test_uasthn_adapter_random_inputs():
    import torch
    net = sthn.STHN(torch.device("cpu"), name="uasthn")
    rng = np.random.default_rng(0)
    q = rng.random((300, 300)).astype(np.float32)
    prep = sthn.prepare_query(q, np.ones_like(q, bool), 1.0, (149.5, 149.5))
    th = net.thermal_tensor(prep)
    sat = rng.random((sthn.DB, sthn.DB)).astype(np.float32)
    H, unc = net.predict(th, sat, np.ones_like(sat, bool))
    assert H.shape == (3, 3) and np.isfinite(H).all()
    assert unc.shape == (8,) and np.isfinite(unc).all() and (unc >= 0).all()
    H2, unc2 = net.predict(th, sat, np.ones_like(sat, bool))     # fixed seed: deterministic
    assert np.allclose(unc, unc2) and np.allclose(H, H2)


def test_uasthn_cache_keys(tmp_path):
    res = []
    for i in range(3):
        r = FM.empty_result(FM.F_OK)
        r.update(unc_px_mean=1.0 + i, unc_px_max=2.0, unc_m_mean=3.0, unc_m_max=4.0)
        res.append(r)
    R.write_cache(str(tmp_path / "a.npz"), res, 1.0, "uasthn", "m")
    R.write_cache(str(tmp_path / "b.npz"), res, 1.0, "sthn", "m")
    with np.load(tmp_path / "a.npz") as z:
        assert {k for k, _ in R.UNC_ARRAYS} <= set(z.files) and {k for k, _ in R.ARRAYS} <= set(z.files)
        assert z["unc_m_mean"].shape == (3,)
    with np.load(tmp_path / "b.npz") as z:
        assert not ({k for k, _ in R.UNC_ARRAYS} & set(z.files))


# ---- clustered crops -----------------------------------------------------------------------------------------------

def test_cluster_grouping():
    W = H = 100.0
    pos = np.array([[0, 0], [20, 10], [500, 0], [510, 5], [3000, 3000]], float)
    lab, cen, size = FM.cluster_candidates(pos, W, H)
    assert list(lab) == [0, 0, 1, 1, 2]
    assert cen[0] == pytest.approx([10, 5]) and size[2] == pytest.approx([W, H])
    # cluster crop covers both members' footprints
    assert size[0] == pytest.approx([2 * 10 + W, 2 * 5 + H])
    # exactly at the 50 % boundary (dx = 50 m, same dy) is NOT grouped; overlap must be > 50 %
    lab, *_ = FM.cluster_candidates(np.array([[0, 0], [50, 0]], float), W, H)
    assert list(lab) == [0, 1]
    lab, *_ = FM.cluster_candidates(np.array([[0, 0], [49, 0]], float), W, H)
    assert list(lab) == [0, 0]


def test_cluster_cap_splits_chain():
    W = H = 100.0
    pos = np.array([[i * 30.0, 0] for i in range(12)])          # a chain, each step overlaps the cluster centre
    lab, cen, size = FM.cluster_candidates(pos, W, H)
    assert lab.max() >= 1 and (size[:, 0] <= 2 * W + 1e-6).all() and (size[:, 1] <= 2 * H + 1e-6).all()
    assert sorted(set(lab)) == list(range(lab.max() + 1)) and len(lab) == 12
    # every member footprint lies inside its cluster crop
    for i, k in enumerate(lab):
        assert abs(pos[i, 0] - cen[k, 0]) + W / 2 <= size[k, 0] / 2 + 1e-6


def test_spread_timing_shares():
    r = FM.empty_result(FM.F_OK, 6.0)
    r.update(t_feat_ms=3.0, t_match_ms=9.0, t_ransac_ms=12.0, t_total_ms=30.0, n_matches=50, inliers=40)
    rows = FM.spread_cluster_result(r, 3)
    assert len(rows) == 3
    for k in ("t_render_ms", "t_feat_ms", "t_match_ms", "t_ransac_ms", "t_total_ms", "t_cluster_ms"):
        assert sum(x[k] for x in rows) == pytest.approx(r["t_total_ms"] if k == "t_cluster_ms" else r[k])
    assert all(x["n_matches"] == 50 and x["inliers"] == 40 for x in rows)


def test_cluster_run_cache_and_propagation(tmp_path, monkeypatch):
    frames = _setup(monkeypatch)
    # real positions: union of 6 -> two near pairs + two singles (spec 8 px x 1 m = 8 m footprints)
    pos = np.array([[0, 0], [2, 1], [100, 0], [101, 0], [500, 500], [0, 300]], float)
    from cre.vendor import geo
    lats, lons = geo.local_to_latlon(pos[:, 0], pos[:, 1], 27.0, 72.0)
    frames = [(frames[1][0], pos, np.atleast_1d(lats), np.atleast_1d(lons))]
    a = _args(tmp_path, render_threads=0, crops="cluster")
    R.run_matcher("minimalg2048", frames, a, "testbox")
    f = tmp_path / "test" / "cache" / "minimalg2048_cl" / "f1.npz"
    assert f.exists() and (tmp_path / "test" / "logs" / "run_minimalg2048_cl.done").exists()
    assert not (tmp_path / "test" / "cache" / "minimalg2048").exists()
    with np.load(f, allow_pickle=False) as z:
        assert set(z.files) == {k for k, _ in R.ARRAYS + R.KP_ARRAYS} | {"t_query_ms", "matcher", "machine", "cluster", "t_cluster_ms"}
        assert str(z["matcher"]) == "minimalg2048_cl"
        assert z["cluster"].dtype.kind == "i" and z["cluster"].shape == (6,) and z["t_cluster_ms"].shape == (6,)
        lab = z["cluster"]
        assert list(lab) == [0, 0, 1, 2, 3, 4] or lab[0] == lab[1]
        assert lab[0] == lab[1] and lab[0] != lab[2] and lab[2] != lab[4]
        # FakeMatcher: one result per cluster; accepted = (cluster id % 2 == 0), copied to all members
        assert list(z["accepted"]) == [int(k) % 2 == 0 for k in lab]
        for k in set(lab):
            rows = lab == k
            n = rows.sum()
            assert z["t_cluster_ms"][rows].sum() == pytest.approx(7.0)    # FakeMatcher t_total per cluster
            assert z["t_render_ms"][rows].sum() == pytest.approx(4.0)
            assert len(set(z["n_matches"][rows])) == 1 and n >= 1
    # single mode unaffected: no cluster arrays
    R.run_matcher("minimalg2048", frames, _args(tmp_path, render_threads=0), "testbox")
    with np.load(tmp_path / "test" / "cache" / "minimalg2048" / "f1.npz") as z:
        assert "cluster" not in z.files


def test_cluster_rejects_sthn(monkeypatch):
    with pytest.raises(SystemExit):
        R.parse_args(["--fine", "sthn", "--crops", "cluster"])
