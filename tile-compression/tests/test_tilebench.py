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
from tilecodecs import CODECS, LOSSY, as_array  # noqa: E402


def test_tile_px_and_grid():
    assert [cb.tile_px_for(m, 0.3) for m in (1000, 500, 400, 300, 200, 100, 50, 10)] == [3333, 1667, 1333, 1000, 667, 333, 167, 33]
    assert len(cb.TILE_M) == 16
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


def smooth_tile(bands=2, n=64, seed=0):
    """11-bit image-like data (smooth + noise), so image codecs behave as on real tiles."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:n, 0:n]
    base = 800 + 600 * np.sin(xx / 7.0) * np.cos(yy / 11.0)
    return np.stack([np.clip(base + 40 * b + rng.normal(0, 15, (n, n)), 1, 2047) for b in range(bands)]).astype(np.uint16)


@pytest.mark.parametrize("codec", list(CODECS))
def test_codec_round_trip(codec):
    enc, dec = CODECS[codec](bits=11)
    for x in (smooth_tile(6, 33), smooth_tile(1, 64)):
        y = as_array(dec(enc(x), x.shape), x.shape)
        err = np.abs(y.astype(np.int64) - x).max()
        if codec not in LOSSY:
            assert np.array_equal(y, x)
        elif LOSSY[codec] is not None:
            assert err <= LOSSY[codec]                      # JPEG-LS NEAR guarantee
        else:
            assert err < 400                                 # JPEG-XL lossy: close, no guarantee


def test_ssim_matches_skimage():
    from skimage.metrics import structural_similarity
    x = smooth_tile(1, 80)[0]
    y = np.clip(x.astype(np.int64) + np.random.default_rng(3).integers(-30, 31, x.shape), 0, 2047).astype(np.uint16)
    ref = structural_similarity(x, y, data_range=2047)
    pad = (cb.SSIM_WIN - 1) // 2
    assert cb.ssim_map(x, y, 2047)[pad:-pad, pad:-pad].mean() == pytest.approx(ref, abs=1e-4)


def test_lossy_quality_columns_and_jetson_check(tmp_path):
    arr = np.concatenate([smooth_tile(6, 40, 1), np.zeros((6, 40, 40), dtype=np.uint16)], axis=2)  # right half nodata
    rows, _, stores = compress(tmp_path, arr, "--tile-m", "20", "--codecs", "lz4", "jpegls-near2", "jxl-d1",
                               "--codecs-for", "all6=lz4", "--skip-zero-frac", "0.5")
    by = {(r["variant"], r["codec"]): r for r in rows}
    assert set(by) == {("b1", "lz4"), ("b1", "jpegls-near2"), ("b1", "jxl-d1"), ("all6", "lz4")}
    lz, near, jxl = by["b1", "lz4"], by["b1", "jpegls-near2"], by["b1", "jxl-d1"]
    assert lz["lossy"] == "0" and float(lz["map_max_err"]) == 0 and float(lz["map_ssim"]) == 1
    assert near["lossy"] == "1" and int(near["map_max_err"]) <= 2 and int(near["bound_ok"]) == int(near["n_kept"]) == 4
    assert 0 < float(near["map_psnr_db"]) < 200 and 0.9 < float(near["map_ssim"]) <= 1
    assert float(jxl["map_psnr_db"]) > 20 and float(jxl["psnr_peak"]) < 2048
    db.main(["--stores", str(stores), "--out", str(tmp_path / "dec"), "--warmup", "1"])
    with open(tmp_path / "dec" / "decode_summary.csv") as f:
        drows = list(csv.DictReader(f))
    assert all(int(d["lossless_ok"]) == int(d["n_sample"]) for d in drows)   # Jetson-side decode == laptop decode
    assert {d["lossy"] for d in drows} == {"0", "1"}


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


def test_append_adds_only_missing_jobs(tmp_path):
    arr = np.concatenate([smooth_tile(6, 40, 4), np.zeros((6, 40, 20), dtype=np.uint16)], axis=2)
    rows, out, stores = compress(tmp_path, arr, "--tile-m", "20", "10", "--codecs", "lz4", "--skip-zero-frac", "0.5")
    first = json.loads((stores / "manifest.json").read_text())
    ship0 = {(s["variant"], s["tile_m"]): {(e[0], e[1]) for e in s["entries"]} for s in first["stores"]}
    lz4_pack = (stores / "b1_20m_lz4.pack").read_bytes()

    # add a codec and a tile size; lz4 at 20/10 m must not run again
    cb.main(["--input", str(tmp_path / "in.npy"), "--out", str(out), "--stores", str(stores), "--warmup", "1",
             "--tile-m", "20", "10", "5", "--codecs", "lz4", "jpegls", "--skip-zero-frac", "0.5", "--append"])
    with open(out / "compress_summary.csv") as f:
        rows2 = list(csv.DictReader(f))
    keys = [(r["variant"], float(r["tile_m"]), r["codec"]) for r in rows2]
    assert len(keys) == len(set(keys)) == 2 * 3 * 2                      # no duplicates, every job once
    assert rows2[:len(rows)] == rows                                     # old rows untouched
    with open(out / "tile_counts.csv") as f:
        assert sorted((r["variant"], float(r["tile_m"])) for r in csv.DictReader(f)) == sorted(
            (v, t) for v in ("b1", "all6") for t in (20.0, 10.0, 5.0))
    m = json.loads((stores / "manifest.json").read_text())
    assert m["run"] == first["run"] and len(m["stores"]) == 12
    for s in m["stores"]:
        if (s["variant"], s["tile_m"]) in ship0:                         # new codec shipped on the same tiles
            assert {(e[0], e[1]) for e in s["entries"]} == ship0[s["variant"], s["tile_m"]]
    assert (stores / "b1_20m_lz4.pack").read_bytes() == lz4_pack       # old packs not rewritten
    with gzip.open(out / "tiles_b1.csv.gz", "rt") as f:                 # appended gzip member reads as one file
        lines = f.read().splitlines()
    assert lines[0].startswith("tile_m,") and sum(l.startswith("tile_m,") for l in lines) == 1
    meta = json.loads((out / "bench_meta.json").read_text())
    assert len(meta["appends"]) == 1 and len(meta["appends"][0]["jobs"]) == 8   # per variant: jpegls x 2 sizes + both codecs at 5 m
    assert meta["variant_codecs"]["b1"] == ["lz4", "jpegls"]
    db.main(["--stores", str(stores), "--out", str(tmp_path / "dec"), "--warmup", "1"])   # Jetson side reads the merged manifest
    with open(tmp_path / "dec" / "decode_summary.csv") as f:
        assert all(int(d["lossless_ok"]) == int(d["n_sample"]) for d in csv.DictReader(f))

    # nothing left: a second append runs no job
    cb.main(["--input", str(tmp_path / "in.npy"), "--out", str(out), "--stores", str(stores), "--warmup", "1",
             "--tile-m", "20", "10", "5", "--codecs", "lz4", "jpegls", "--skip-zero-frac", "0.5", "--append"])
    with open(out / "compress_summary.csv") as f:
        assert len(list(csv.DictReader(f))) == 12


def test_append_refuses_changed_settings_and_redoes_interrupted_job(tmp_path):
    arr = smooth_tile(1, 40, 5)
    _, out, stores = compress(tmp_path, arr, "--variants", "b1", "--tile-m", "20", "--codecs", "lz4")
    with pytest.raises(SystemExit):
        cb.main(["--input", str(tmp_path / "in.npy"), "--out", str(out), "--stores", str(stores), "--variants", "b1",
                 "--tile-m", "20", "--codecs", "lz4", "--skip-zero-frac", "0.5", "--append"])
    # simulate an interrupted job: its store is in the manifest but its summary row never got written
    m = json.loads((stores / "manifest.json").read_text())
    ghost = dict(m["stores"][0], codec="jpegls", file="b1_20m_jpegls.pack")
    m["stores"].append(ghost)
    (stores / "manifest.json").write_text(json.dumps(m))
    cb.main(["--input", str(tmp_path / "in.npy"), "--out", str(out), "--stores", str(stores), "--variants", "b1",
             "--tile-m", "20", "--codecs", "lz4", "jpegls", "--append", "--warmup", "1"])
    m = json.loads((stores / "manifest.json").read_text())
    assert [s["codec"] for s in m["stores"]] == ["lz4", "jpegls"]       # ghost dropped, job redone once


def test_append_without_run_refused(tmp_path):
    np.save(tmp_path / "in.npy", smooth_tile(1, 20))
    (tmp_path / "meta.json").write_text(json.dumps({"gsd": 1.0, "sha256": "x"}))
    with pytest.raises(SystemExit):
        cb.main(["--input", str(tmp_path / "in.npy"), "--out", str(tmp_path / "o"), "--stores", str(tmp_path / "s"), "--append"])
