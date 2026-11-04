"""compress_bench / decode_bench: grid, skip rule, codecs, stores and an end-to-end run.
Run: pytest tile-compression/tests"""
import csv
import gzip
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "bench"))
import compress_bench as cb  # noqa: E402
import decode_bench as db  # noqa: E402
from tilecodecs import CODECS  # noqa: E402


def test_tile_px_and_grid():
    assert [cb.tile_px_for(m, 0.3) for m in cb.TILE_M] == [3333, 1667, 1333, 1000, 667, 333, 167, 33]
    assert cb.grid(13840, 22096, 3333) == (5, 7)
    assert cb.grid(100, 100, 50) == (2, 2)


def test_zero_fractions_pad_edges_as_zero():
    frac = cb.zero_fractions(np.zeros((5, 7), dtype=bool), 4)   # all valid; 2 x 2 tiles, edges padded
    assert frac.shape == (2, 2)
    assert frac[0, 0] == 0
    assert frac[0, 1] == pytest.approx(1 - 12 / 16)
    assert frac[1, 0] == pytest.approx(1 - 4 / 16)
    assert frac[1, 1] == pytest.approx(1 - 3 / 16)


def test_read_tile_pads_with_zeros():
    strip = np.arange(2 * 3 * 5, dtype=np.uint16).reshape(2, 3, 5) + 1
    t = cb.read_tile(strip, 1, 4)                # columns 4..7 of a 3-row strip
    assert t.shape == (2, 4, 4) and t.flags.c_contiguous
    assert (t[:, :3, :1] == strip[:, :, 4:5]).all()
    assert (t[:, 3:] == 0).all() and (t[:, :, 1:] == 0).all()


def test_ship_count():
    assert cb.ship_count(1000, 2_000, 300, 48, 3) == 300          # tile cap
    assert cb.ship_count(1000, 1_000_000, 300, 48, 3) == 48       # byte cap
    assert cb.ship_count(1000, 100_000_000, 300, 48, 3) == 3      # minimum
    assert cb.ship_count(2, 100_000_000, 300, 48, 3) == 2         # never more than kept


@pytest.mark.parametrize("codec", list(CODECS))
def test_codec_round_trip(codec):
    enc, dec = CODECS[codec]()
    x = np.random.default_rng(0).integers(0, 2048, size=(6, 33, 33), dtype=np.uint16)  # 11-bit
    assert dec(enc(x.data)) == x.tobytes()


def compress(tmp_path, arr, *extra, gsd=1.0):
    np.save(tmp_path / "in.npy", arr)
    (tmp_path / "meta.json").write_text(json.dumps({"gsd": gsd, "sha256": "x"}))
    out, stores = tmp_path / "comp_run", tmp_path / "stores"
    cb.main(["--input", str(tmp_path / "in.npy"), "--out", str(out), "--stores", str(stores), "--warmup", "1", *extra])
    with open(out / "compress_summary.csv") as f:
        return list(csv.DictReader(f)), out, stores


def test_skip_boundary(tmp_path):
    # 10 x 20 px, two 10 x 10 tiles: left exactly 10 % zeros (kept), right 11 % (skipped).
    arr = np.full((1, 10, 20), 7, dtype=np.uint16)
    arr[0, :, :10].flat[:10] = 0
    arr[0, :, 10:].flat[:11] = 0
    (r,), out, _ = compress(tmp_path, arr, "--variants", "b1", "--tile-m", "10", "--codecs", "zstd-3")
    assert (int(r["n_tiles"]), int(r["n_kept"]), int(r["n_skipped"])) == (2, 1, 1)
    assert float(r["ratio_valid"]) == pytest.approx(90 * 2 / int(r["map_comp_bytes"]))


def test_padding_counts(tmp_path):
    # 25 x 25 px of valid data, 10 px tiles: 3 x 3 grid; the last row/column has 50 % padding,
    # the corner 75 %; with the 10 % rule only the 4 interior tiles are kept.
    arr = np.full((1, 25, 25), 5, dtype=np.uint16)
    pad = cb.padding_fractions(25, 25, 10)
    assert pad[0, 0] == 0 and pad[0, 2] == pytest.approx(0.5) and pad[2, 2] == pytest.approx(0.75)
    _, out, _ = compress(tmp_path, arr, "--variants", "b1", "--tile-m", "10", "--codecs", "lz4")
    with open(out / "tile_counts.csv") as f:
        (c,) = list(csv.DictReader(f))
    assert (int(c["n_tiles"]), int(c["n_edge"]), int(c["n_skipped"]), int(c["n_skipped_padding"]),
            int(c["n_kept"]), int(c["n_kept_full_valid"])) == (9, 5, 5, 5, 4, 4)
    assert float(c["coverage_pct"]) == pytest.approx(100 * 400 / 625)


def test_end_to_end(tmp_path):
    rng = np.random.default_rng(1)
    arr = rng.integers(1, 4096, size=(6, 45, 70), dtype=np.uint16)
    arr[:, :, 50:] = 0                                   # nodata on the right
    rows, out, stores = compress(tmp_path, arr, "--tile-m", "20", "10", "--codecs", "zstd-3", "lz4", "--skip-zero-frac", "0.85",
                                 "--ship-max-tiles", "4", "--ship-min-tiles", "2")
    assert len(rows) == 2 * 2 * 2                        # variants x sizes x codecs
    assert set(rows[0]) == set(cb.SUMMARY_FIELDS)
    for r in rows:
        n_kept = int(r["n_kept"])
        assert int(r["lossless_ok"]) == n_kept > 0
        bands = 1 if r["variant"] == "b1" else 6
        tp = int(r["tile_px"])
        assert int(r["tile_raw_bytes"]) == bands * tp * tp * 2
        assert float(r["tile_dec_bytes_mean"]) == int(r["tile_raw_bytes"]) and float(r["tile_dec_bytes_std"]) == 0
        assert int(r["map_raw_bytes"]) == bands * 45 * 70 * 2
        assert int(r["kept_raw_bytes"]) == int(r["map_dec_bytes"]) == n_kept * int(r["tile_raw_bytes"])
        assert int(r["n_ship"]) == 4
    by = {(r["variant"], r["tile_m"], r["codec"]): r for r in rows}
    assert (int(by["b1", "10.0", "lz4"]["n_tiles"]), int(by["b1", "10.0", "lz4"]["n_kept"])) == (35, 25)
    with gzip.open(out / "tiles_all6.csv.gz", "rt") as f:
        assert sum(1 for _ in f) - 1 == sum(int(r["n_kept"]) for r in rows if r["variant"] == "all6")

    manifest = json.loads((stores / "manifest.json").read_text())
    assert len(manifest["stores"]) == 8
    s0 = manifest["stores"][0]
    assert os.path.getsize(stores / s0["file"]) == sum(e[3] for e in s0["entries"])
    # same sample of tiles for every codec of a (variant, size)
    same = [s for s in manifest["stores"] if (s["variant"], s["tile_m"]) == (s0["variant"], s0["tile_m"])]
    assert len({tuple((e[0], e[1]) for e in s["entries"]) for s in same}) == 1

    dout = tmp_path / "dec_run"
    db.main(["--stores", str(stores), "--out", str(dout), "--warmup", "1"])
    with open(dout / "decode_summary.csv") as f:
        drows = list(csv.DictReader(f))
    assert len(drows) == 8 and set(drows[0]) == set(db.SUMMARY_FIELDS)
    for d in drows:
        assert int(d["lossless_ok"]) == int(d["n_sample"]) == 4
        assert float(d["tile_dec_bytes_mean"]) == int(d["tile_raw_bytes"])
        assert float(d["map_total_s_est"]) > 0
    with gzip.open(dout / "decode_tiles.csv.gz", "rt") as f:
        assert sum(1 for _ in f) - 1 == 8 * 4 * len(db.PASSES)
    assert json.loads((dout / "bench_meta.json").read_text())["compress_run"] == "comp_run"

    # filters, and a corrupted tile is caught by the hash check (zstd frames carry no checksum by default)
    assert s0["codec"] == "zstd-3"
    p = stores / s0["file"]
    data = bytearray(p.read_bytes())
    e = s0["entries"][0]
    data[e[2] + e[3] // 2] ^= 0xFF
    p.write_bytes(bytes(data))
    db.main(["--stores", str(stores), "--out", str(tmp_path / "bad"), "--variants", s0["variant"],
             "--tile-m", str(s0["tile_m"]), "--codecs", s0["codec"]])
    with open(tmp_path / "bad" / "decode_summary.csv") as f:
        (bad,) = list(csv.DictReader(f))
    assert int(bad["lossless_ok"]) == 3


def test_truncated_store_refused(tmp_path):
    arr = np.random.default_rng(2).integers(1, 4096, size=(1, 20, 20), dtype=np.uint16)
    _, _, stores = compress(tmp_path, arr, "--variants", "b1", "--tile-m", "10", "--codecs", "zstd-3")
    s = json.loads((stores / "manifest.json").read_text())["stores"][0]
    with open(stores / s["file"], "r+b") as f:
        f.truncate(5)
    with pytest.raises(SystemExit):
        db.main(["--stores", str(stores), "--out", str(tmp_path / "d")])


def test_evict_runs_without_root(tmp_path):
    p = tmp_path / "f.bin"
    p.write_bytes(b"x" * 10000)
    db.evict(str(p))   # must not raise for an ordinary user


def test_power_mode_guard(tmp_path, monkeypatch):
    monkeypatch.setenv("POWER_MODE", "MAXN")
    with pytest.raises(SystemExit):
        db.main(["--stores", str(tmp_path), "--out", str(tmp_path / "o"), "--require-power-mode", "15W"])
