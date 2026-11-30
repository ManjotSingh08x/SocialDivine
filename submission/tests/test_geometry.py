"""Geometry checks on a real map (no GPU, no model weights).

    SD_TEST_MAP=<map dir> SD_TEST_PRE=<preprocess dir with index.json> SD_TEST_DEV=<dataset dir> \
    SD_TEAM_PREPROCESSOR=<pipeline/preprocessor> python -m pytest -q tests/test_geometry.py

1. A crop centred dx, dy metres away equals the first crop shifted by dx/gsd, dy/gsd pixels.
2. Pyramid reads (coarse) and native reads (fine) put the same ground at the same place.
3. sd.query reproduces pipeline/preprocessor/query_image_preprocessor.py exactly.
"""
import os
import sys

import cv2
import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))

MAP = os.environ.get("SD_TEST_MAP")
PRE = os.environ.get("SD_TEST_PRE")
DEV = os.environ.get("SD_TEST_DEV")
TEAM = os.environ.get("SD_TEAM_PREPROCESSOR")
need_map = pytest.mark.skipif(not (MAP and PRE), reason="SD_TEST_MAP / SD_TEST_PRE not set")


def shift_of(a, b):
    """Translation (dx, dy) such that b(x) ~ a(x - d), by phase correlation."""
    win = cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F)
    (dx, dy), resp = cv2.phaseCorrelate(a.astype(np.float32), b.astype(np.float32), win)
    return dx, dy, resp


@pytest.fixture(scope="module")
def maps():
    from sd.mapsrc import MapSet, load_index

    return MapSet.from_index(load_index(PRE), MAP, PRE)


def centre(maps):
    w, s, e, n = maps.sources[0].bounds_wgs84
    return (s + n) / 2, (w + e) / 2


@need_map
@pytest.mark.parametrize("gsd", [0.5, 1.0, 2.5, 6.0])
def test_offset_crop_is_a_shift(maps, gsd):
    from sd import geo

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


@pytest.mark.skipif(not (DEV and TEAM), reason="SD_TEST_DEV / SD_TEAM_PREPROCESSOR not set")
def test_query_matches_team_preprocessor():
    import csv
    from types import SimpleNamespace

    sys.path.insert(0, TEAM)
    import query_image_preprocessor as team
    from sd import query

    meta_path = os.path.join(DEV, "metadata.csv")
    if not os.path.isfile(meta_path):
        meta_path = os.path.join(DEV, "images", "metadata.csv")
    with open(meta_path, newline="") as f:
        rows = list(csv.DictReader(f))[:5]
    for r in rows:
        path = os.path.join(DEV, "images", r["filename"])
        ns = SimpleNamespace(**{k: float(v) if k != "filename" else v for k, v in r.items()})
        ref = team.preprocess(ns, path)
        mine = query.prepare(r, path)
        assert mine["image"].shape == ref["north_up"].shape
        np.testing.assert_allclose(mine["image"], ref["north_up"], atol=1e-4)
        np.testing.assert_array_equal(mine["valid"], ref["north_up_valid"])
        np.testing.assert_allclose(mine["info"]["uav_px"], ref["meta"]["north_up"]["uav_pixel_xy"], atol=1e-6)
