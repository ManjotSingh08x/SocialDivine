"""cre/render_fast.py: exact strategies equal MapSet.render; the mosaic is MapSet.render at the snapped centre up to
the frame-grid offset; snapping bookkeeping round-trips. Real-map tests skip without refdata/processed_data."""
import json
import math
import os

import numpy as np
import pytest

from cre import config
from cre import render_fast as RF
from cre.vendor import geo, mapsrc


def test_interp_weights_match_interp_grid():
    rng = np.random.default_rng(0)
    g = rng.normal(size=(RF.CTRL, RF.CTRL)) * 1000
    for h, w in ((960, 878), (17, 17), (256, 512)):
        # same maths, different summation order: float32 rounding only
        assert np.abs(RF.interp_grid_fast(g, h, w) - mapsrc._interp_grid(g, h, w)).max() < 1e-3


def test_lut_matches_pyramid_conversion():
    b = np.arange(256, dtype=np.uint8)
    ref = np.where(b > 0, (b.astype(np.float32) - 1) / 254, 0).astype(np.float32)
    assert np.array_equal(RF._LUT[b], ref)


def test_latlon_to_local_round_trip():
    lat0, lon0 = 27.05, 71.51
    for e, n in ((0.0, 0.0), (5432.1, -3210.9), (-7000.0, 6500.0)):
        lat, lon = geo.local_to_latlon(e, n, lat0, lon0)
        e2, n2 = RF.latlon_to_local(lat, lon, lat0, lon0)
        assert math.hypot(e2 - e, n2 - n) < 1e-3


def _maps():
    idx = os.path.join(config.PROCESSED_DIR, "map_index.json")
    if not (os.path.exists(idx) and os.path.isdir(config.SAT_DIR)):
        pytest.skip("needs processed_data/map_index.json and refdata satellite maps")
    with open(idx) as f:
        return mapsrc.MapSet.from_index(json.load(f), config.SAT_DIR, config.PROCESSED_DIR)


def _centre(maps):
    w, s, e, n = maps.sources[0].bounds_wgs84
    return (s + n) / 2, (w + e) / 2


@pytest.mark.parametrize("gsd", [0.45, 1.6, 6.0])  # native, pyramid/4, pyramid/16
def test_exact_strategies_equal_baseline(gsd):
    maps = _maps()
    lat0, lon0 = _centre(maps)
    pts = [geo.local_to_latlon(e, n, lat0, lon0) for e, n in ((0, 0), (300, -200), (-450, 120))]
    for name in ("s1", "s3"):
        r = RF.make_renderer(name, maps)
        r.begin_frame(lat0, lon0, gsd, 960, 900, [p[0] for p in pts], [p[1] for p in pts])
        for lat, lon in pts:
            img, valid, lc, oc = r.render(lat, lon, gsd, 960, 900)
            img0, valid0 = maps.render(lat, lon, gsd, 960, 900)
            assert (lc, oc) == (lat, lon)
            assert np.array_equal(valid, valid0)
            assert np.abs(img - img0).max() <= 1e-5


def test_mosaic_is_baseline_at_snapped_centre():
    maps = _maps()
    lat0, lon0 = _centre(maps)
    gsd, w, h = 3.0, 960, 900
    r = RF.make_renderer("s4_256", maps)
    r.begin_frame(lat0, lon0, gsd, w, h)
    for e, n in ((1234.5, -987.6), (1500.0, -800.0)):  # overlapping crops: the second reuses blocks
        lat, lon = geo.local_to_latlon(e, n, lat0, lon0)
        img, valid, lc, oc = r.render(lat, lon, gsd, w, h)
        assert r.last["snap_m"] <= gsd * math.sqrt(0.5) + 1e-6
        ec, nc = RF.latlon_to_local(lc, oc, lat0, lon0)
        assert abs(ec / gsd - w / 2 - round(ec / gsd - w / 2)) < 1e-3  # snapped onto the frame grid
        img0, valid0 = maps.render(lc, oc, gsd, w, h)
        both = valid & valid0
        assert (valid != valid0).mean() < 1e-3
        assert np.abs(img - img0)[both].mean() < 0.02  # sub-pixel frame-grid offset only
