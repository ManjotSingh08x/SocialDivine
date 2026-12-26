"""Geometry checks (synthetic round-trips + optional real-map shift & pyramid tests).

For optional real-map tests:
    GEOLOC_TEST_MAP=<map dir> GEOLOC_TEST_PRE=<preprocess dir with index.json> \
    PYTHONPATH=src:. python3 -m pytest -q tests/test_geometry.py

1. Local metric <-> WGS84 coordinate conversions and north-up query projection round-trip cleanly.
2. On a real map: a crop centred (dx, dy) metres away equals the first crop shifted by (dx/gsd, dy/gsd) pixels.
3. On a real map: pyramid reads (coarse) and native reads (fine) put the same ground at the same place.
"""
import os

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from thermal_geoloc import geo, query  # noqa: E402

MAP = os.environ.get("GEOLOC_TEST_MAP")
PRE = os.environ.get("GEOLOC_TEST_PRE")
need_map = pytest.mark.skipif(not (MAP and PRE), reason="GEOLOC_TEST_MAP / GEOLOC_TEST_PRE not set")


def shift_of(a, b):
    """Translation (dx, dy) such that b(x) ~ a(x - d), by phase correlation."""
    win = cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F)
    (dx, dy), resp = cv2.phaseCorrelate(a.astype(np.float32), b.astype(np.float32), win)
    return dx, dy, resp


def test_local_latlon_and_query_northup_roundtrip(tmp_path):
    """WGS84 local offset round-trip and synthetic query.prepare north-up geometry invariants."""
    lat0, lon0 = 27.15, 71.45
    e_in = np.array([-450.0, 0.0, 320.0, 1200.0])
    n_in = np.array([210.0, 0.0, -780.0, 640.0])
    lats, lons = geo.local_to_latlon(e_in, n_in, lat0, lon0)
    e_out, n_out = geo.approx_offsets_m(lats, lons, lat0, lon0)
    np.testing.assert_allclose(e_out, e_in, atol=0.5)
    np.testing.assert_allclose(n_out, n_in, atol=0.5)

    # Synthetic nadir frame: north-up GSD matches alt / fx and UAV pixel lands near frame centre
    img = np.linspace(500.0, 2500.0, 128 * 160, dtype=np.float32).reshape(128, 160)
    p = tmp_path / "frame.tif"
    assert cv2.imwrite(str(p), img)
    meta = {
        "cam_fx": "200.0", "cam_fy": "200.0", "cam_cx": "80.0", "cam_cy": "64.0",
        "cam_k1": "0", "cam_k2": "0", "cam_p1": "0", "cam_p2": "0", "cam_k3": "0",
        "yaw": "0.0", "pitch": "0.0", "roll": "0.0", "alt": "400.0",
    }
    q = query.prepare(meta, str(p))
    assert q["info"]["gsd"] == pytest.approx(2.0, rel=1e-2)
    h, w = q["image"].shape
    ux, uy = q["info"]["uav_px"]
    assert abs(ux - w / 2) < 2.0 and abs(uy - h / 2) < 2.0
    assert q["valid"].mean() > 0.95


@pytest.fixture(scope="module")
def maps():
    pytest.importorskip("rasterio")
    from thermal_geoloc.mapsrc import MapSet, load_index

    return MapSet.from_index(load_index(PRE), MAP, PRE)


def centre(maps):
    w, s, e, n = maps.sources[0].bounds_wgs84
    return (s + n) / 2, (w + e) / 2


@need_map
@pytest.mark.parametrize("gsd", [0.5, 1.0, 2.5, 6.0])
def test_offset_crop_is_a_shift(maps, gsd):
    lat0, lon0 = centre(maps)
    dx_m, dy_m = 23.0 * gsd, -17.0 * gsd           # east, north
    lat1, lon1 = geo.local_to_latlon(dx_m, dy_m, lat0, lon0)
    a, ma = maps.render(lat0, lon0, gsd, 384, 320)
    b, mb = maps.render(lat1, lon1, gsd, 384, 320)
    assert ma.mean() > 0.9 and mb.mean() > 0.9
    dx, dy, resp = shift_of(a, b)
    # content moves opposite to the crop centre: east -> left, north -> down
    assert resp > 0.2
    assert abs(dx - (-dx_m / gsd)) < 0.3 and abs(dy - (dy_m / gsd)) < 0.3, (dx, dy)


@need_map
def test_pyramid_matches_native(maps):
    lat0, lon0 = centre(maps)
    fine, _ = maps.render(lat0, lon0, 0.9, 512, 512)     # native, decimated 3
    coarse, _ = maps.render(lat0, lon0, 1.8, 256, 256)   # pyramid factor 4
    down = cv2.resize(fine, (256, 256), interpolation=cv2.INTER_AREA)
    dx, dy, resp = shift_of(down, coarse)
    assert abs(dx) < 0.5 and abs(dy) < 0.5, (dx, dy, resp)
    assert np.corrcoef(down.ravel(), coarse.ravel())[0, 1] > 0.9
