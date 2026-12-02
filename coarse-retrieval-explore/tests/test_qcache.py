import os

import numpy as np
import pytest

from cre.qcache import has_complete_query, load_frames, load_query, save_query
from cre.types import Query, TokenBundle

LAYERS = (12, 16, 20, 24)


def _bundle(rng, grid=(3, 4), d=8):
    h, w = grid
    return TokenBundle(
        grid=grid,
        cls={l: (lambda v: v / np.linalg.norm(v))(rng.standard_normal(d)).astype(np.float32) for l in LAYERS},
        patches={l: rng.standard_normal((h, w, d)).astype(np.float32) for l in LAYERS},
        patch_valid=rng.random((h, w)) > 0.3,
    )


def test_query_round_trip(tmp_path):
    rng = np.random.default_rng(0)
    d = str(tmp_path)
    q = Query(
        frame_id="f0001", aspect="pad",
        preview=rng.integers(0, 256, (32, 48), dtype=np.uint8),
        preview_valid=rng.random((32, 48)) > 0.2,
        preview_gsd=1.7, level=1.6, centre_offset_m=(12.5, -40.25),
        lat_sc=27.06, lon_sc=71.48,
    )
    b = _bundle(rng)
    path = save_query(d, q, b)
    assert path == os.path.join(d, "queries", "pad", "f0001.npz") and os.path.exists(path)
    assert has_complete_query(d, "pad", "f0001", LAYERS)

    q2, b2 = load_query(d, "pad", "f0001")
    assert q2.frame_id == "f0001" and q2.aspect == "pad"
    np.testing.assert_array_equal(q2.preview, q.preview)
    np.testing.assert_array_equal(q2.preview_valid, q.preview_valid)
    assert q2.preview_gsd == q.preview_gsd and q2.level == q.level
    assert q2.centre_offset_m == q.centre_offset_m
    assert (q2.lat_sc, q2.lon_sc) == (q.lat_sc, q.lon_sc)

    assert b2.grid == (3, 4)
    np.testing.assert_array_equal(b2.patch_valid, b.patch_valid)
    assert sorted(b2.cls) == sorted(LAYERS) == sorted(b2.patches)
    for l in LAYERS:
        assert b2.cls[l].dtype == np.float32 and b2.cls[l].shape == (8,)
        assert b2.patches[l].dtype == np.float32 and b2.patches[l].shape == (3, 4, 8)
        np.testing.assert_allclose(b2.cls[l], b.cls[l], atol=1e-3)
        np.testing.assert_allclose(b2.patches[l], b.patches[l], atol=1e-2)


def test_interrupted_query_write(tmp_path, monkeypatch):
    d = str(tmp_path)
    rng = np.random.default_rng(0)
    q = Query("f0001", "pad", np.zeros((32, 48), np.uint8), np.ones((32, 48), bool),
              1.7, 1.6, (0.0, 0.0), 27.06, 71.48)
    bundle = _bundle(rng)
    path = tmp_path / "queries" / "pad" / "f0001.npz"
    path.parent.mkdir(parents=True)
    path.touch()
    assert not has_complete_query(d, "pad", "f0001", LAYERS)
    save_query(d, q, bundle)
    assert has_complete_query(d, "pad", "f0001", LAYERS)
    original = path.read_bytes()

    def interrupted_save(f, **arrays):
        f.write(b"partial")
        raise OSError("write interrupted")

    monkeypatch.setattr(np, "savez", interrupted_save)
    with pytest.raises(OSError, match="write interrupted"):
        save_query(d, q, bundle)
    assert path.read_bytes() == original
    assert list(path.parent.iterdir()) == [path]


def _write_devset(d):
    os.makedirs(os.path.join(d, "devset", "tune100"))
    os.makedirs(os.path.join(d, "devset", "test400"))
    cols = ["filename", "lat_sc", "lon_sc", "lat_gtruth", "lon_gtruth", "alt", "yaw"]
    tune = [
        ["b.png", "27.1", "71.4", "27.2", "71.5", "100", "10"],
        ["a.png", "27.0", "71.3", "27.0", "71.3", "250", "20"],
    ]
    test = [["c.png", "27.5", "71.9", "27.6", "71.8", "900", "30"]]
    for sub, rows in (("tune100", tune), ("test400", test)):
        with open(os.path.join(d, "devset", sub, "metadata.csv"), "w") as f:
            f.write(",".join(cols) + "\n")
            for r in rows:
                f.write(",".join(r) + "\n")
    fcols = ["frame_id", "filename", "split", "band", "alt", "lat_sc", "lon_sc", "lat_gt", "lon_gt",
             "prior_offset_m", "centre_off_e", "centre_off_n", "debug"]
    frows = [
        ["c", "c.png", "test", "800-1200", "900", "27.5", "71.9", "27.6", "71.8", "1.0", "3.0", "4.0", "0"],
        ["b", "b.png", "tune", "lt150", "100", "27.1", "71.4", "27.2", "71.5", "1.0", "0.5", "-0.5", "1"],
        ["a", "a.png", "tune", "150-300", "250", "27.0", "71.3", "27.0", "71.3", "0.0", "0.0", "0.0", "0"],
    ]
    with open(os.path.join(d, "devset", "frames.csv"), "w") as f:
        f.write(",".join(fcols) + "\n")
        for r in frows:
            f.write(",".join(r) + "\n")


def test_load_frames(tmp_path):
    d = str(tmp_path)
    _write_devset(d)
    frames = load_frames(d)
    assert [f.frame_id for f in frames] == ["a", "b", "c"]
    a, b, c = frames
    assert a.image_path == os.path.join(d, "devset", "tune100", "images", "a.png")
    assert c.image_path == os.path.join(d, "devset", "test400", "images", "c.png")
    assert a.split == "tune" and c.split == "test" and c.band == "800-1200"
    assert (a.lat_gt, a.lon_gt) == (27.0, 71.3) and (c.lat_sc, c.lon_sc) == (27.5, 71.9)
    assert abs(c.alt - 900.0) < 1e-9 and c.centre_off_e == 3.0 and c.centre_off_n == 4.0
    assert b.debug is True and a.debug is False and c.debug is False
    assert "lat_gtruth" not in a.meta and "lon_gtruth" not in a.meta
    assert a.meta == {"filename": "a.png", "lat_sc": "27.0", "lon_sc": "71.3", "alt": "250", "yaw": "20"}
    assert isinstance(b.meta, dict)
