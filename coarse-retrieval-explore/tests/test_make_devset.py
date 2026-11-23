"""Dev-set split, apportionment and priors (synthetic metadata, CPU only). Runs scripts/make_devset.py's functions."""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import os
import random

import cv2
import numpy as np

from cre import config

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location("make_devset", os.path.join(ROOT, "scripts", "make_devset.py"))
md = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(md)

BAND_SIZES = [40, 70, 68, 108, 64, 150]


def test_largest_remainder_real_band_sizes():
    got = md.largest_remainder(BAND_SIZES, 100)
    assert got == [8, 14, 14, 21, 13, 30]
    assert sum(got) == 100


def test_largest_remainder_ties_go_to_earlier_band():
    assert md.largest_remainder([1, 1, 1], 1) == [1, 0, 0]
    assert md.largest_remainder([1, 1, 1], 2) == [1, 1, 0]


def _synthetic_rows(n, seed=0):
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        alt = rng.choice([50.0, 200.0, 400.0, 600.0, 1000.0, 1500.0])
        rows.append({"frame_id": f"id{i:04d}", "band": config.band_of(alt), "alt": alt,
                     "lat": 27.0 + rng.uniform(-0.3, 0.3), "lon": 71.5 + rng.uniform(-0.3, 0.3)})
    return rows


def test_split_counts_follow_apportionment_and_are_deterministic():
    rows = _synthetic_rows(300)
    labels = [lab for _, _, lab in config.ALT_BANDS]
    sizes = [sum(1 for r in rows if r["band"] == lab) for lab in labels]
    quota = dict(zip(labels, md.largest_remainder(sizes, 60)))
    a = md.split_frames(rows, 60)
    assert a == md.split_frames(list(reversed(rows)), 60)  # independent of input order
    for lab in labels:
        n_tune = sum(1 for r in rows if r["band"] == lab and a[r["frame_id"]] == "tune")
        assert n_tune == quota[lab]
    assert sum(v == "tune" for v in a.values()) == 60


def test_priors_within_max_distance_of_truth():
    rows = [{"frame_id": f"p{i:05d}", "lat": 27.0 + 0.001 * i, "lon": 71.5} for i in range(3000)]
    priors = md.draw_priors(rows)
    assert len(priors) == len(rows)
    for r in rows:
        lat_sc, lon_sc = priors[r["frame_id"]]
        off = md.prior_offset_m(lat_sc, lon_sc, r["lat"], r["lon"])
        assert off <= config.PRIOR_MAX_M, (r["frame_id"], off)
    # the offsets are spread over the disc, not concentrated at the centre
    offs = [md.prior_offset_m(*priors[r["frame_id"]], r["lat"], r["lon"]) for r in rows]
    assert np.median(offs) > 0.5 * config.PRIOR_MAX_M * 0.5


def test_priors_are_reproducible():
    rows = _synthetic_rows(50, seed=3)
    assert md.draw_priors(rows) == md.draw_priors(list(reversed(rows)))


def test_mark_debug_takes_first_per_band_and_split():
    rows = [{"frame_id": f"d{i:02d}", "split": "tune" if i % 2 else "test", "band": "lt150"} for i in range(10)]
    dbg = md.mark_debug(rows, per_band=2)
    assert sorted(k for k, v in dbg.items() if v) == ["d00", "d01", "d02", "d03"]


def _write_drone_dir(root, n=30):
    """Tiny synthetic drone dataset: grey PNG frames and a metadata.csv with the real column names."""
    frames = os.path.join(root, "frames")
    os.makedirs(frames)
    rng = np.random.default_rng(0)
    alts = [50.0, 120.0, 200.0, 400.0, 600.0, 900.0, 1500.0]
    header = ["filename", "lat_sc", "lon_sc", "lat_gtruth", "lon_gtruth", "alt", "yaw", "pitch", "roll",
              "cam_fx", "cam_fy", "cam_cx", "cam_cy", "cam_k1", "cam_k2", "cam_k3", "cam_p1", "cam_p2"]
    with open(os.path.join(root, "metadata.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=header)
        wr.writeheader()
        for i in range(n):
            name = hashlib.md5(str(i).encode()).hexdigest() + ".png"
            cv2.imwrite(os.path.join(frames, name), rng.integers(0, 255, (128, 128), dtype=np.uint8))
            lat, lon = 27.0 + 0.01 * i, 71.5 - 0.01 * i
            wr.writerow({"filename": name, "lat_sc": lat, "lon_sc": lon, "lat_gtruth": lat, "lon_gtruth": lon,
                         "alt": alts[i % len(alts)], "yaw": 10.0 * i, "pitch": 2.0, "roll": 1.0,
                         "cam_fx": 200.0, "cam_fy": 200.0, "cam_cx": 63.5, "cam_cy": 63.5, "cam_k1": 0,
                         "cam_k2": 0, "cam_k3": 0, "cam_p1": 0, "cam_p2": 0})
    return root


def _tree_bytes(root):
    out = {}
    for dirpath, _, files in os.walk(root):
        for name in files:
            p = os.path.join(dirpath, name)
            rel = os.path.relpath(p, root)
            if os.path.islink(p):
                out[rel] = ("link", os.readlink(p))
            else:
                with open(p, "rb") as f:
                    out[rel] = ("file", f.read())
    return out


def test_build_is_deterministic_and_links_images(tmp_path):
    drone = _write_drone_dir(str(tmp_path / "drone"))
    out_a, out_b = str(tmp_path / "a"), str(tmp_path / "b")
    ma = md.build_devset(out_a, drone, n_tune=10, log=lambda *a: None)
    mb = md.build_devset(out_b, drone, n_tune=10, log=lambda *a: None)
    assert ma == mb
    assert _tree_bytes(os.path.join(out_a, "devset")) == _tree_bytes(os.path.join(out_b, "devset"))

    dev = os.path.join(out_a, "devset")
    assert ma["n_tune"] == 10 and ma["n_test"] == 20
    assert os.path.isdir(os.path.join(dev, "tune10", "images")) and os.path.isdir(os.path.join(dev, "test20"))
    with open(os.path.join(dev, "frames.csv")) as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 30
    assert [r["frame_id"] for r in rows] == sorted(r["frame_id"] for r in rows)
    assert all(float(r["prior_offset_m"]) <= config.PRIOR_MAX_M for r in rows)
    assert sum(int(r["debug"]) for r in rows) <= 2 * len(config.ALT_BANDS) * 2

    # rerun into the same folder: outputs are overwritten and every image symlink still resolves to a frame
    md.build_devset(out_a, drone, n_tune=10, log=lambda *a: None)
    assert _tree_bytes(dev) == _tree_bytes(os.path.join(out_b, "devset"))
    for folder in ("tune10", "test20"):
        for name in os.listdir(os.path.join(dev, folder, "images")):
            assert os.path.isfile(os.path.join(dev, folder, "images", name))
