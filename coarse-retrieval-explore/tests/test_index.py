import errno
import importlib
import json
import os
import sys
import types

import numpy as np
import pytest

from cre.index import FeatureStore, StoreWriter, TileIndex, sha1_file


def _m_per_deg(lat_deg):
    a, e2 = 6378137.0, 0.00669437999014
    s = np.sin(np.radians(lat_deg))
    w = 1 - e2 * s * s
    m_lat = np.pi / 180 * a * (1 - e2) / w ** 1.5
    m_lon = np.pi / 180 * a * np.cos(np.radians(lat_deg)) / np.sqrt(w)
    return m_lat, m_lon


def _reference_offsets(lat, lon, lat0, lon0):
    """Independent copy of the WGS84 approx offsets (submission/code/sd/geo.py)."""
    m_lat, m_lon = _m_per_deg(lat0)
    return (np.asarray(lon) - lon0) * m_lon, (np.asarray(lat) - lat0) * m_lat


@pytest.fixture
def geo(monkeypatch):
    """Use the real cre.vendor.geo if it exists; otherwise a stand-in with the same formula."""
    try:
        return importlib.import_module("cre.vendor.geo")
    except ImportError:
        mod = types.ModuleType("cre.vendor.geo")
        mod.approx_offsets_m = _reference_offsets
        monkeypatch.setitem(sys.modules, "cre.vendor.geo", mod)
        return mod


def _make_tiles(d, rng):
    levels = [0.57, 0.8, 1.13]
    rows = []
    for g in levels:
        for _ in range(300):
            lat = 27.0 + rng.uniform(-0.06, 0.06)
            lon = 71.5 + rng.uniform(-0.06, 0.06)
            rows.append([g, lat, lon, 1.0, 0.0])
    tiles = np.array(rows, dtype=np.float64)
    rng.shuffle(tiles)  # mix the levels so level rows are not contiguous
    np.save(os.path.join(d, "tiles.npy"), tiles)
    with open(os.path.join(d, "map_index.json"), "w") as f:
        json.dump({"version": 1, "maps": [], "levels": levels, "tiles_sha1": "T1", "priors_sha1": "P1"}, f)
    return tiles


def test_disc_matches_brute_force(tmp_path, geo):
    rng = np.random.default_rng(0)
    d = str(tmp_path)
    tiles = _make_tiles(d, rng)
    idx = TileIndex(d)
    assert idx.levels == sorted(set(tiles[:, 0].tolist()))
    lat0, lon0, r = 27.0, 71.5, 4000.0
    for g in idx.levels:
        # brute force: table order, same formula, same threshold
        sel = [i for i in range(len(tiles)) if np.isclose(tiles[i, 0], g)]
        e, n = _reference_offsets(tiles[sel, 1], tiles[sel, 2], lat0, lon0)
        keep = [j for j in range(len(sel)) if e[j] ** 2 + n[j] ** 2 <= r * r]
        exp_rows = np.array([sel[j] for j in keep], dtype=np.int64)

        rows, de, dn = idx.disc(g, lat0, lon0, r)
        assert rows.dtype == np.int64
        np.testing.assert_array_equal(rows, exp_rows)
        np.testing.assert_allclose(de, e[keep], rtol=1e-12, atol=1e-9)
        np.testing.assert_allclose(dn, n[keep], rtol=1e-12, atol=1e-9)
        assert np.all(np.diff(rows) > 0)  # table order
        np.testing.assert_array_equal(idx.level_rows(g), np.array(sel, dtype=np.int64))


def test_store_write_resume_close_and_rows(tmp_path):
    d = str(tmp_path)
    man = {"name": "cls_L24", "kind": "cls", "tiles_sha1": "T1", "priors_sha1": "P1", "dim": 4}
    data = np.arange(40, dtype=np.float32).reshape(10, 4) / 7.0
    w = FeatureStore.create(d, "cls_L24", (10, 4), man)
    assert isinstance(w, StoreWriter) and w.rows_done == 0
    w.write(0, data[:4])
    with open(os.path.join(d, "stores", "cls_L24", "progress.json")) as f:
        assert json.load(f)["rows_done"] == 4
    with open(os.path.join(d, "stores", "cls_L24", "manifest.json")) as f:
        assert json.load(f)["complete"] is False
    # simulate a crash: drop the writer, resume from progress.json
    del w
    w2 = FeatureStore.create(d, "cls_L24", (10, 4), man)
    assert w2.rows_done == 4
    w2.write(4, data[4:7])
    w2.write(7, data[7:])
    assert w2.rows_done == 10
    w2.close()
    store_dir = os.path.join(d, "stores", "cls_L24")
    assert not os.path.exists(os.path.join(store_dir, "progress.json"))
    with open(os.path.join(store_dir, "manifest.json")) as f:
        m = json.load(f)
    assert m["complete"] is True and m["rows"] == 10 and m["dtype"] == "float16"

    s = FeatureStore(d, "cls_L24")
    assert s.shape == (10, 4)
    s.check("T1", "P1")
    idx = np.array([7, 2, 9, 2, 0])
    got = s.rows(idx)
    assert got.dtype == np.float32 and got.shape == (5, 4)
    np.testing.assert_allclose(got, data[idx], rtol=2e-3, atol=0)  # float16 precision
    assert s.rows(np.array([], dtype=np.int64)).shape == (0, 4)


def test_store_check_mismatch_raises(tmp_path):
    d = str(tmp_path)
    w = FeatureStore.create(d, "gem_L24", (3, 2), {"tiles_sha1": "T1", "priors_sha1": "P1"})
    w.write(0, np.ones((3, 2)))
    w.close()
    s = FeatureStore(d, "gem_L24")
    with pytest.raises(ValueError):
        s.check("T2", "P1")
    with pytest.raises(ValueError):
        s.check("T1", "P2")
    s.check("T1", "P1")


def test_disk_full_leaves_saved_progress_unchanged(tmp_path, monkeypatch):
    writer = FeatureStore.create(str(tmp_path), "x", (3, 2), {})
    writer.write(0, np.ones((1, 2)))

    def disk_full(_):
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(os, "fsync", disk_full)
    with pytest.raises(OSError, match=r"writing feature rows \[1, 2\)") as failure:
        writer.write(1, np.ones((1, 2)))
    assert failure.value.errno == errno.ENOSPC
    progress = tmp_path / "stores" / "x" / "progress.json"
    assert json.loads(progress.read_text())["rows_done"] == writer.rows_done == 1


def test_incomplete_store_check_raises(tmp_path):
    d = str(tmp_path)
    w = FeatureStore.create(d, "gem_L24", (3, 2), {"tiles_sha1": "T1", "priors_sha1": "P1"})
    w.write(0, np.ones((1, 2)))
    s = FeatureStore(d, "gem_L24")
    with pytest.raises(ValueError):
        s.check("T1", "P1")


def test_write_gap_and_early_close_raise(tmp_path):
    d = str(tmp_path)
    w = FeatureStore.create(d, "x", (4, 2), {"tiles_sha1": "T1", "priors_sha1": "P1"})
    with pytest.raises(ValueError):
        w.write(2, np.ones((1, 2)))
    w.write(0, np.ones((2, 2)))
    with pytest.raises(ValueError):
        w.close()


def test_sha1_file(tmp_path):
    p = tmp_path / "a.bin"
    p.write_bytes(b"abc")
    assert sha1_file(str(p)) == "a9993e364706816aba3e25717850c26c9cd0d89d"
