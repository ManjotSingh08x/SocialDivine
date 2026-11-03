"""Checks xoftr_match.py's geometry and bookkeeping with a stand-in for the XoFTR network (no weights needed).

Run from eo_ir_pipeline/:  python -m pytest tests -q
"""
import json
import sys
from argparse import Namespace
from pathlib import Path

import cv2
import numpy as np
from rasterio.warp import transform as warp_transform

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import xoftr_match as xm  # noqa: E402

CRS = "EPSG:32643"  # UTM 43N, the PNEO raster's CRS
LAT, LON = 19.1243, 73.0841
SHIFT = np.array([7.0, -4.0])  # satellite = thermal moved by (+7, -4) px


def test_valid_matches_margin():
    mask = np.ones((50, 60), bool)
    mask[:, 40:] = False
    pts = np.array([[10, 10], [36, 10], [37, 10], [0, 25], [3, 25], [-1, 5], [np.nan, 5]], float)
    assert xm.valid_matches(pts, mask, 3).tolist() == [True, True, False, False, True, False, False]


def test_crop_pixel_to_world_centre_and_corner():
    xs, ys = warp_transform("EPSG:4326", CRS, [LON], [LAT])
    e0, n0 = xs[0], ys[0]
    bounds = [e0 - 100, n0 - 50, e0 + 100, n0 + 50]  # 200 m x 100 m on 100 x 200 px -> 1 m/px
    e, n, lat, lon = xm.crop_pixel_to_world((99.5, 49.5), bounds, (100, 200), CRS)
    assert abs(e - e0) < 1e-9 and abs(n - n0) < 1e-9
    assert abs(lat - LAT) < 1e-9 and abs(lon - LON) < 1e-9
    e, n, _, _ = xm.crop_pixel_to_world((0, 0), bounds, (100, 200), CRS)
    assert abs(e - (e0 - 99.5)) < 1e-9 and abs(n - (n0 + 49.5)) < 1e-9  # first pixel centre


def test_estimate_homography_recovers_translation():
    rng = np.random.default_rng(0)
    pts = rng.uniform(0, 200, (60, 2))
    target = pts + SHIFT
    target[:10] = rng.uniform(0, 200, (10, 2))  # outliers
    H, inliers = xm.estimate_homography(pts, target, 3.0)
    assert H is not None and inliers[10:].all() and not inliers[:10].any()
    assert np.allclose(H / H[2, 2], [[1, 0, SHIFT[0]], [0, 1, SHIFT[1]], [0, 0, 1]], atol=1e-3)
    assert xm.estimate_homography(pts[:3], target[:3], 3.0)[0] is None


class StubMatcher:
    """Returns exact correspondences under SHIFT plus a few outliers, as XoFTR would on a perfect pair."""

    def __call__(self, query, query_valid, satellite, sat_valid):
        rng = np.random.default_rng(1)
        h, w = query.shape
        pts = np.stack(np.meshgrid(np.arange(20, w - 20, 9.0), np.arange(20, h - 20, 9.0)), -1).reshape(-1, 2)
        target = pts + SHIFT
        target[:5] = rng.uniform(20, 80, (5, 2))
        return dict(pts_query=pts, pts_sat=target, conf=np.ones(len(pts)), seconds=0.01,
                    filled_query=query)


def make_frame(tmp_path, position_columns=("lat_gtruth", "lon_gtruth"), ir=False):
    d = tmp_path / "frame0"
    d.mkdir()
    h, w = 120, 160
    rng = np.random.default_rng(2)
    image = cv2.resize(rng.random((h // 8, w // 8)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    image = np.clip(image, 0, 1)
    np.save(d / "north_up.npy", image[None])
    cv2.imwrite(str(d / "north_up_valid.png"), np.full((h, w), 255, np.uint8))
    np.save(d / "sat_crop_gray.npy", image[None])
    if ir:
        np.save(d / "sat_ir_gray.npy", np.stack([image, image]))
    xs, ys = warp_transform("EPSG:4326", CRS, [LON], [LAT])
    e0, n0 = xs[0], ys[0]
    gsd = 0.5
    # UAV pixel at the grid centre, so the crop (bounds = extent around the position) is centred on it.
    info = dict(shape=[h, w], gsd_m_per_px=gsd, uav_pixel_xy=[w / 2 - 0.5, h / 2 - 0.5],
                extent_m=dict(east_min=-w * gsd / 2, east_max=w * gsd / 2,
                              north_min=-h * gsd / 2, north_max=h * gsd / 2))
    (d / "north_up_info.json").write_text(json.dumps(info))
    meta = dict(source_image=str(tmp_path / "img0.png"),
                position=dict(columns=list(position_columns), latitude=LAT, longitude=LON),
                satellite=dict(crs=CRS, empty_fraction=0.0,
                               crop_bounds=[e0 - w * gsd / 2, n0 - h * gsd / 2, e0 + w * gsd / 2, n0 + h * gsd / 2]))
    (d / "metadata.json").write_text(json.dumps(meta))
    return d, e0, n0, gsd


def args(**kw):
    base = dict(sat_source="rgb", ir_sample=0, margin=3, ransac_px=3.0, min_inliers=8, checkpoint="stub",
                checkpoint_sha256=None, long_side=640, coarse_thr=0.3, fine_thr=0.1, plot=False, max_lines=80)
    base.update(kw)
    return Namespace(**base)


def test_localise_frame_end_to_end(tmp_path):
    d, e0, n0, gsd = make_frame(tmp_path)
    r = xm.localise_frame(d, StubMatcher(), args())
    assert r["status"] == "ok" and r["inliers"] >= 8 and "warning" in r
    uav_q = np.array(r["uav_query_pixel_xy"])
    assert np.allclose(r["uav_satellite_pixel_xy"], uav_q + SHIFT, atol=1e-4)
    # +7 px east, -4 px row = +4 px north, at 0.5 m/px.
    assert abs(r["easting"] - (e0 + SHIFT[0] * gsd)) < 1e-3
    assert abs(r["northing"] - (n0 - SHIFT[1] * gsd)) < 1e-3
    assert abs(r["evaluation"]["error_m"] - np.hypot(*SHIFT) * gsd) < 1e-3
    saved = json.loads((d / "xoftr_rgb" / "result.json").read_text())
    assert saved["latitude"] == r["latitude"]
    assert np.load(d / "xoftr_rgb" / "matches.npz")["inliers"].sum() == r["inliers"]


def test_localise_frame_ir_source_and_no_gt(tmp_path):
    d, *_ = make_frame(tmp_path, position_columns=("lat_sc", "lon_sc"), ir=True)
    r = xm.localise_frame(d, StubMatcher(), args(sat_source="ir", ir_sample=1))
    assert r["status"] == "ok" and r["ir_sample"] == 1
    assert "warning" not in r and "evaluation" not in r
    assert (d / "xoftr_ir" / "result.json").is_file()


def test_too_few_inliers_is_no_match(tmp_path):
    d, *_ = make_frame(tmp_path)
    r = xm.localise_frame(d, StubMatcher(), args(min_inliers=10_000))
    assert r["status"] == "no_match" and "latitude" not in r
