"""Laptop side: lossless compression of the whole map vs tile size, and the sampled tile stores for the Jetson.

Cuts the satellite array into square tiles of each size in --tile-m and skips tiles whose zero
fraction is above --skip-zero-frac (default 10 %). Zero means edge-tile padding (past the scene
border) or nodata (0 in every band of the variant), so no tile that is mostly padding or nodata
enters the results. tile_counts.csv lists, per size, the possible (grid) tiles, how many were
skipped (and how many of those for padding alone) and how many were kept. Every kept tile is encoded once per codec (timed), then decoded in memory (timed, warm)
and compared with the source: lossless codecs must give back the exact tile, and for lossy ones
the max error, PSNR and SSIM are measured over the valid pixels only (padding and nodata
excluded; PSNR/SSIM peak = the 99.9th percentile of the valid values, not the max, which sits
far above typical values here). Only the codec calls are timed, not reading the
source, the comparison or the quality metrics.

For the Jetson, which only decodes, a uniform random sample of the kept tiles (the same tiles for
every codec) is written per (variant, size, codec) to --stores as one pack file of concatenated
compressed tiles. --stores/manifest.json lists each tile's offset, length and the blake2b hash of
the laptop's decoded tile (the raw tile, for a lossless codec), so decode_bench.py can check the
Jetson decodes exactly the same without the source array. The sample is
at most --ship-max-tiles tiles and --ship-max-raw-mb of raw data, and at least --ship-min-tiles.

Input: a (bands, H, W) uint16 .npy from extract_bands.py (memmapped) with meta.json next to it.
Variants: b1 = band 1 (stand-in for the 1-band panchromatic product), all6 = all bands,
band-planar (C, h, w) per tile.

Writes to --out: compress_summary.csv (one row per variant/size/codec), tile_counts.csv (one row
per variant/size), tiles_<variant>.csv.gz (one row per tile and codec) and bench_meta.json.

--append adds to the run already in --out instead: (variant, size, codec) jobs that have a row in
its compress_summary.csv are skipped, new codecs are shipped on the tiles that run already sampled,
and rows, packs and manifest entries are appended to the same files (bench_meta.json records each
append). It refuses if a setting in APPEND_SAME or the input differs from the run's. The manifest
is rewritten after every job and a job's summary row is written last, so --append also resumes an
interrupted run.
"""
import argparse
import csv
import glob
import gzip
import hashlib
import json
import os
import socket
import sys
import time
from datetime import datetime, timezone

import numpy as np

from tilecodecs import CODECS, LOSSY, as_array, cpu_model, nbytes, versions

REGION_M = 100_000.0       # side of the final reference map, for the extrapolated columns
INDEX_BYTES_PER_TILE = 24  # (offset, length, tile id) per stored tile, 8 B each
VARIANTS = {"b1": slice(0, 1), "all6": slice(None)}
TILE_M = (1000, 900, 800, 700, 600, 500, 450, 400, 350, 300, 250, 200, 150, 100, 50, 10)
SSIM_WIN = 7  # window side, as skimage.metrics.structural_similarity's default

SUMMARY_FIELDS = [
    "variant", "bands", "tile_m", "tile_px", "tile_m_actual", "codec",
    "n_tiles", "n_kept", "n_skipped", "valid_km2_kept",
    "map_raw_bytes", "kept_raw_bytes", "map_comp_bytes", "ratio", "ratio_valid", "comp_B_per_valid_px",
    "tile_raw_bytes", "tile_comp_bytes_mean", "tile_comp_bytes_std",
    "tile_enc_ms_mean", "tile_enc_ms_std", "map_enc_s", "map_enc_wall_s",
    "tile_dec_ms_mean", "tile_dec_ms_std", "map_dec_s",
    "tile_dec_bytes_mean", "tile_dec_bytes_std", "map_dec_bytes", "lossless_ok",
    # quality on the valid pixels (padding and nodata excluded); PSNR/SSIM peak = 99.9th percentile of
    # the variant's valid values; map_max_err_pct = max error as % of that peak
    "lossy", "max_err_bound", "bound_ok", "psnr_peak", "map_max_err", "map_max_err_pct", "map_psnr_db", "map_ssim",
    "tile_max_err_mean", "tile_max_err_std", "tile_psnr_db_mean", "tile_psnr_db_std", "tile_ssim_mean", "tile_ssim_std",
    "enc_MBps", "dec_MBps",
    "n_ship", "ship_bytes", "ship_dec_ms_mean",
    "ext100_n_tiles", "ext100_comp_bytes", "ext100_index_bytes", "ext100_enc_s",
]
COUNT_FIELDS = [
    "variant", "tile_m", "tile_px", "tile_m_actual", "n_tiles", "n_edge", "n_skipped", "n_skipped_padding",
    "n_kept", "n_kept_full_valid", "kept_km2", "valid_km2_kept", "scene_valid_km2", "coverage_pct",
]
TILE_FIELDS = ["tile_m", "codec", "row", "col", "zero_frac", "shipped", "comp_bytes", "enc_ns", "dec_ns",
               "max_err", "psnr_db", "ssim"]


def tile_px_for(tile_m, gsd):
    return max(1, round(tile_m / gsd))


def grid(h, w, tp):
    """Tile rows and columns covering an h x w raster from the top-left; edge tiles are padded."""
    return -(-h // tp), -(-w // tp)


def zero_mask(src, bands, rows_per_chunk=512):
    """True where every band of the variant is 0, built in row chunks so the memmap is never loaded whole."""
    _, h, w = src.shape
    mask = np.empty((h, w), dtype=bool)
    for y in range(0, h, rows_per_chunk):
        mask[y:y + rows_per_chunk] = (src[bands, y:y + rows_per_chunk] == 0).all(axis=0)
    return mask


def zero_fractions(mask, tp):
    """Zero fraction of every tile of side tp, counting the padding of edge tiles as zero."""
    h, w = mask.shape
    nr, nc = grid(h, w, tp)
    frac = np.empty((nr, nc))
    for r in range(nr):
        strip = np.ones((tp, nc * tp), dtype=bool)
        part = mask[r * tp:(r + 1) * tp]
        strip[:part.shape[0], :w] = part
        frac[r] = strip.reshape(tp, nc, tp).sum(axis=(0, 2)) / (tp * tp)
    return frac


def padding_fractions(h, w, tp):
    """Fraction of every tile of side tp that lies past the raster border (zero padding)."""
    nr, nc = grid(h, w, tp)
    rows = np.minimum(tp, h - np.arange(nr) * tp)[:, None]
    cols = np.minimum(tp, w - np.arange(nc) * tp)[None, :]
    return 1 - rows * cols / (tp * tp)


def tile_counts(variant, tile_m, tp, gsd, frac, pad, skip, scene_valid_px):
    """Possible vs kept tiles at one size. frac/pad: per-tile zero and padding fractions.

    n_skipped_padding counts skipped tiles whose edge padding alone is above the threshold."""
    keep = frac <= skip
    side = tp * gsd
    valid_m2 = float(np.sum(1 - frac[keep])) * side * side
    return {
        "variant": variant, "tile_m": tile_m, "tile_px": tp, "tile_m_actual": round(side, 3),
        "n_tiles": int(frac.size), "n_edge": int((pad > 0).sum()), "n_skipped": int((~keep).sum()),
        "n_skipped_padding": int((pad > skip).sum()),
        "n_kept": int(keep.sum()), "n_kept_full_valid": int((keep & (frac == 0)).sum()),
        "kept_km2": float(keep.sum()) * side * side / 1e6, "valid_km2_kept": valid_m2 / 1e6,
        "scene_valid_km2": scene_valid_px * gsd * gsd / 1e6,
        "coverage_pct": 100 * valid_m2 / (scene_valid_px * gsd * gsd) if scene_valid_px else float("nan"),
    }


def read_tile(strip, c, tp):
    """Tile c of a source strip (bands, <=tp, W), zero-padded to (bands, tp, tp), C-contiguous."""
    part = strip[:, :, c * tp:(c + 1) * tp]
    if part.shape[1:] == (tp, tp):
        return np.ascontiguousarray(part)
    tile = np.zeros((strip.shape[0], tp, tp), dtype=strip.dtype)
    tile[:, :part.shape[1], :part.shape[2]] = part
    return tile


def ssim_map(x, y, peak, win=SSIM_WIN):
    """SSIM map of two 2-D images, the same formula as skimage.metrics.structural_similarity's default
    (uniform win x win window, sample covariance, K1 0.01, K2 0.03, data_range = peak) but in float32.
    Values are shifted by x's mean before the second moments, so float32 keeps the precision."""
    from scipy.ndimage import uniform_filter
    m = float(x.mean())
    xs, ys = x.astype(np.float32) - m, y.astype(np.float32) - m
    ux, uy = uniform_filter(xs, win), uniform_filter(ys, win)
    n = win * win
    cov = n / (n - 1)
    vx = cov * (uniform_filter(xs * xs, win) - ux * ux)
    vy = cov * (uniform_filter(ys * ys, win) - uy * uy)
    vxy = cov * (uniform_filter(xs * ys, win) - ux * uy)
    ux, uy = ux + m, uy + m
    c1, c2 = (0.01 * peak) ** 2, (0.03 * peak) ** 2
    return ((2 * ux * uy + c1) * (2 * vxy + c2)) / ((ux * ux + uy * uy + c1) * (vx + vy + c2))


def tile_quality(tile, out, peak):
    """(max abs error, sum of squared errors, n valid values, SSIM sum, n SSIM px) over the tile's valid pixels.

    Valid = not 0 in every band (so padding and nodata are excluded). SSIM is averaged per band over
    the valid pixels away from the 3 px border, as skimage crops it."""
    valid = (tile != 0).any(axis=0)
    nv = int(valid.sum())
    if not nv:
        return 0, 0.0, 0, 0.0, 0
    err = out.astype(np.int64) - tile
    e = err[:, valid]
    max_err, sse = int(np.abs(e).max()), float((e * e).sum())
    pad = (SSIM_WIN - 1) // 2
    inner = valid[pad:-pad, pad:-pad] if min(valid.shape) > 2 * pad else np.zeros((0, 0), dtype=bool)
    s_sum, s_n = 0.0, 0
    if inner.any():
        for b in range(tile.shape[0]):
            smap = ssim_map(tile[b], out[b], peak)[pad:-pad, pad:-pad]
            s_sum += float(smap[inner].sum())
            s_n += int(inner.sum())
    return max_err, sse, nv * tile.shape[0], s_sum, s_n


def psnr_db(sse, n, peak):
    return float("inf") if sse == 0 else 10 * np.log10(peak * peak / (sse / n))


def ship_count(n_kept, tile_raw, max_tiles, max_raw_mb, min_tiles):
    n = min(max_tiles, int(max_raw_mb * 1e6 // tile_raw))
    return min(n_kept, max(min_tiles, n))


def tile_hash(buf):
    return hashlib.blake2b(buf, digest_size=16).hexdigest()


def stats(x):
    x = np.asarray(x, dtype=np.float64)
    return (float(x.mean()), float(x.std())) if x.size else (float("nan"), float("nan"))


def bench_codec(src, bands, tp, kept, ship, codec, pack_path, warmup, peak, bits):
    """Encode and decode every kept tile with one codec; write the shipped ones to pack_path.

    kept: list of (row, col); ship: set of indices into kept. Returns per-tile arrays, the encode
    loop wall time (source reads and checks excluded), the manifest entries of the pack and the
    per-tile quality. A manifest entry's hash is of the laptop's decoded tile: the raw tile for a
    lossless codec, so the Jetson can check it decodes exactly the same."""
    lossy = codec in LOSSY
    encode, decode = CODECS[codec](bits=bits)
    n = len(kept)
    comp, enc_ns, dec_ns, dec_bytes = (np.zeros(n, dtype=np.int64) for _ in range(4))
    ok = np.zeros(n, dtype=bool)
    q = {"max_err": np.zeros(n, dtype=np.int64), "sse": np.zeros(n), "nv": np.zeros(n, dtype=np.int64),
         "s_sum": np.zeros(n), "s_n": np.zeros(n, dtype=np.int64)}
    by_row = {}
    for i, (r, c) in enumerate(kept):
        by_row.setdefault(r, []).append((i, c))
    if n:  # untimed warm-up on the first kept tile
        r0, c0 = kept[0]
        t = read_tile(src[bands, r0 * tp:(r0 + 1) * tp], c0, tp)
        for _ in range(warmup):
            decode(encode(t), t.shape)

    enc_wall, entries, off = 0, [], 0
    with open(pack_path, "wb") as f:
        for r, items in by_row.items():
            strip = np.asarray(src[bands, r * tp:(r + 1) * tp])
            tiles = [read_tile(strip, c, tp) for _, c in items]
            blobs = []
            t_loop = time.perf_counter_ns()
            for (i, _), tile in zip(items, tiles):
                t0 = time.perf_counter_ns()
                blob = encode(tile)
                enc_ns[i] = time.perf_counter_ns() - t0
                blobs.append(blob)
            enc_wall += time.perf_counter_ns() - t_loop
            for (i, c), tile, blob in zip(items, tiles, blobs):
                t0 = time.perf_counter_ns()
                out = decode(blob, tile.shape)
                dec_ns[i] = time.perf_counter_ns() - t0
                comp[i], dec_bytes[i] = len(blob), nbytes(out)
                arr = as_array(out, tile.shape)
                ok[i] = np.array_equal(arr, tile)
                if lossy:
                    (q["max_err"][i], q["sse"][i], q["nv"][i], q["s_sum"][i], q["s_n"][i]) = tile_quality(tile, arr, peak)
                if i in ship:
                    f.write(blob)
                    entries.append([r, c, off, len(blob), tile_hash(np.ascontiguousarray(arr).data)])
                    off += len(blob)
    return comp, enc_ns, dec_ns, dec_bytes, ok, enc_wall, entries, q


def quality_columns(codec, q, ok, peak):
    """Map-level and per-tile max error, PSNR and SSIM; lossless codecs get 0 / inf / 1."""
    n = len(ok)
    bound = LOSSY.get(codec)
    out = {"lossy": int(codec in LOSSY), "max_err_bound": "" if bound is None else bound, "psnr_peak": peak}
    if codec not in LOSSY:
        out.update({"bound_ok": int(ok.sum()), "map_max_err": 0, "map_max_err_pct": 0.0, "map_psnr_db": float("inf"), "map_ssim": 1.0,
                    "tile_max_err_mean": 0.0, "tile_max_err_std": 0.0, "tile_psnr_db_mean": float("inf"),
                    "tile_psnr_db_std": 0.0, "tile_ssim_mean": 1.0, "tile_ssim_std": 0.0})
        return out, np.zeros(n), np.full(n, np.inf), np.ones(n)
    tile_psnr = np.array([psnr_db(q["sse"][i], q["nv"][i], peak) if q["nv"][i] else np.nan for i in range(n)])
    tile_ssim = np.where(q["s_n"] > 0, q["s_sum"] / np.maximum(q["s_n"], 1), np.nan)
    finite = tile_psnr[np.isfinite(tile_psnr)]
    out.update({
        "bound_ok": int((q["max_err"] <= bound).sum()) if bound is not None else "",
        "map_max_err": int(q["max_err"].max()) if n else 0,
        "map_max_err_pct": 100 * int(q["max_err"].max()) / peak if n else 0.0,
        "map_psnr_db": psnr_db(q["sse"].sum(), q["nv"].sum(), peak) if q["nv"].sum() else float("nan"),
        "map_ssim": float(q["s_sum"].sum() / q["s_n"].sum()) if q["s_n"].sum() else float("nan"),
        "tile_max_err_mean": float(q["max_err"].mean()) if n else float("nan"),
        "tile_max_err_std": float(q["max_err"].std()) if n else float("nan"),
        "tile_psnr_db_mean": float(finite.mean()) if finite.size else float("inf"),
        "tile_psnr_db_std": float(finite.std()) if finite.size else 0.0,
        "tile_ssim_mean": float(np.nanmean(tile_ssim)) if np.isfinite(tile_ssim).any() else float("nan"),
        "tile_ssim_std": float(np.nanstd(tile_ssim)) if np.isfinite(tile_ssim).any() else float("nan"),
    })
    return out, q["max_err"], tile_psnr, tile_ssim


def summarise(variant, n_bands, tile_m, tp, gsd, codec, n_tiles, kept_frac, map_raw, ship, res, quality):
    comp, enc_ns, dec_ns, dec_bytes, ok, enc_wall, entries, _ = res
    n_kept = len(comp)
    tile_raw = n_bands * tp * tp * 2
    side = tp * gsd
    kept_raw = n_kept * tile_raw
    valid_m2 = float(np.sum(1 - kept_frac)) * side * side  # nonzero pixel area inside the kept tiles
    map_comp = int(comp.sum())
    enc_s, dec_s = enc_ns.sum() / 1e9, dec_ns.sum() / 1e9
    scale = (REGION_M ** 2) / valid_m2 if valid_m2 else float("nan")  # a fully valid 100 km map like this scene
    ext_tiles = int(np.ceil(REGION_M / side)) ** 2
    ship_idx = sorted(ship)
    cm, cs = stats(comp)
    em, es = stats(enc_ns / 1e6)
    dm, ds = stats(dec_ns / 1e6)
    bm, bs = stats(dec_bytes)
    return {
        "variant": variant, "bands": n_bands, "tile_m": tile_m, "tile_px": tp, "tile_m_actual": round(side, 3),
        "codec": codec, "n_tiles": n_tiles, "n_kept": n_kept, "n_skipped": n_tiles - n_kept,
        "valid_km2_kept": valid_m2 / 1e6,
        "map_raw_bytes": map_raw, "kept_raw_bytes": kept_raw, "map_comp_bytes": map_comp,
        "ratio": kept_raw / map_comp if map_comp else float("nan"),
        # raw bytes of the valid pixels only over compressed bytes: the zeros left in kept tiles don't help it
        "ratio_valid": (valid_m2 / (gsd * gsd)) * n_bands * 2 / map_comp if map_comp else float("nan"),
        # compressed bytes per nonzero pixel of the kept tiles: content only, without padding and nodata
        "comp_B_per_valid_px": map_comp / (valid_m2 / (gsd * gsd)) if valid_m2 else float("nan"),
        "tile_raw_bytes": tile_raw, "tile_comp_bytes_mean": cm, "tile_comp_bytes_std": cs,
        "tile_enc_ms_mean": em, "tile_enc_ms_std": es, "map_enc_s": enc_s, "map_enc_wall_s": enc_wall / 1e9,
        "tile_dec_ms_mean": dm, "tile_dec_ms_std": ds, "map_dec_s": dec_s,
        "tile_dec_bytes_mean": bm, "tile_dec_bytes_std": bs, "map_dec_bytes": int(dec_bytes.sum()),
        "lossless_ok": int(ok.sum()),
        **quality,
        "enc_MBps": kept_raw / 1e6 / enc_s if enc_s else float("nan"),
        "dec_MBps": kept_raw / 1e6 / dec_s if dec_s else float("nan"),
        "n_ship": len(ship_idx), "ship_bytes": int(comp[ship_idx].sum()),
        # laptop decode mean on the shipped sample only: compare with tile_dec_ms_mean for sampling error
        "ship_dec_ms_mean": stats(dec_ns[ship_idx] / 1e6)[0],
        "ext100_n_tiles": ext_tiles, "ext100_comp_bytes": map_comp * scale,
        "ext100_index_bytes": ext_tiles * INDEX_BYTES_PER_TILE, "ext100_enc_s": enc_s * scale,
    }


# settings that must match for --append: results under different values would not be comparable
APPEND_SAME = ("skip_zero_frac", "ship_max_tiles", "ship_max_raw_mb", "ship_min_tiles", "seed", "crop", "gsd")


def write_json(path, obj, **kw):
    """Write via a temp file and rename, so an interrupted run never leaves half a file."""
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, **kw)
    os.replace(tmp, path)


def ship_sample(kept, n_bands, tp, a, previous, variant_index, tile_m):
    """Indices into kept of the tiles shipped at this (variant, size): the run's earlier sample if it
    has one (so every codec is shipped on the same tiles), else a fresh one, seeded per (variant, size)."""
    if previous:
        where = {rc: i for i, rc in enumerate(kept)}
        missing = [rc for rc in previous if rc not in where]
        if missing:
            sys.exit(f"--append: {len(missing)} previously shipped tiles at {tile_m:g} m are no longer kept")
        return {where[rc] for rc in previous}
    n = ship_count(len(kept), n_bands * tp * tp * 2, a.ship_max_tiles, a.ship_max_raw_mb, a.ship_min_tiles)
    rng = np.random.default_rng([a.seed, variant_index, int(round(tile_m * 1000))])
    return set(rng.choice(len(kept), size=n, replace=False).tolist()) if n else set()


def load_for_append(a, meta, summary_path, counts_path, meta_out, manifest_path, log):
    """The run being appended to: jobs already done, sizes already counted, shipped samples, manifest, bench_meta."""
    for p in (summary_path, counts_path, meta_out, manifest_path):
        if not os.path.exists(p):
            sys.exit(f"--append: {p} is missing; nothing to append to (run without --append)")
    bench_meta = json.load(open(meta_out))
    old = bench_meta["args"]
    for key in APPEND_SAME:
        if old.get(key) != getattr(a, key) and not (key == "gsd" and old.get(key) is None):
            sys.exit(f"--append: {key} was {old.get(key)!r} in {bench_meta['run']}, now {getattr(a, key)!r}; "
                     "results would not be comparable (start a new run instead)")
    if bench_meta.get("input_sha256") != meta.get("sha256", ""):
        sys.exit("--append: the input .npy differs from the run's (sha256)")
    with open(summary_path, newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != SUMMARY_FIELDS:
            sys.exit("--append: the run's compress_summary.csv has an older column layout; start a new run (--clear)")
        done = {(r["variant"], float(r["tile_m"]), r["codec"]) for r in reader}
    with open(counts_path, newline="") as f:
        have_counts = {(r["variant"], float(r["tile_m"])) for r in csv.DictReader(f)}
    manifest = json.load(open(manifest_path))
    if manifest.get("run") != bench_meta["run"]:
        sys.exit(f"--append: {manifest_path} belongs to run {manifest.get('run')}, not {bench_meta['run']}")
    # a store without its summary row comes from an interrupted job: drop it, the job runs again
    manifest["stores"] = [s for s in manifest["stores"] if (s["variant"], float(s["tile_m"]), s["codec"]) in done]
    samples = {}
    for s in manifest["stores"]:
        samples.setdefault((s["variant"], float(s["tile_m"])), {(e[0], e[1]) for e in s["entries"]})
    if manifest.get("versions") != versions():
        log(f"note: library versions differ from the run's ({manifest.get('versions')}); new rows use {versions()}")
    return done, have_counts, samples, manifest, bench_meta


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--input", required=True, help="(bands, H, W) uint16 .npy from extract_bands.py")
    ap.add_argument("--out", required=True, help="results folder for this run")
    ap.add_argument("--stores", required=True, help="folder for the packs + manifest.json to ship (replaced unless --append)")
    ap.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(VARIANTS))
    ap.add_argument("--tile-m", nargs="+", type=float, default=list(TILE_M))
    ap.add_argument("--codecs", nargs="+", default=list(CODECS), choices=list(CODECS))
    ap.add_argument("--skip-zero-frac", type=float, default=0.10,
                    help="skip tiles with more than this fraction of zero pixels (edge padding + nodata)")
    ap.add_argument("--ship-max-tiles", type=int, default=300)
    ap.add_argument("--ship-max-raw-mb", type=float, default=48)
    ap.add_argument("--ship-min-tiles", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gsd", type=float, help="m/px (default: from meta.json next to --input)")
    ap.add_argument("--crop", nargs=4, type=int, metavar=("Y", "X", "H", "W"), help="benchmark only this window (smoke runs)")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--codecs-for", nargs="*", default=[], metavar="VARIANT=C1,C2",
                    help="per-variant codec list overriding --codecs, e.g. all6=lz4,jpegls,jxl")
    ap.add_argument("--append", action="store_true",
                    help="add to the run in --out instead of starting one: skip (variant, size, codec) jobs already in its "
                         "compress_summary.csv, ship new codecs on its existing samples, append to its files and manifest")
    a = ap.parse_args(argv)
    variant_codecs = {v: list(a.codecs) for v in a.variants}
    for spec in a.codecs_for:
        v, _, names = spec.partition("=")
        bad = [c for c in names.split(",") if c not in CODECS]
        if v not in VARIANTS or bad:
            sys.exit(f"bad --codecs-for {spec!r}")
        variant_codecs[v] = names.split(",")

    meta_path = os.path.join(os.path.dirname(os.path.abspath(a.input)), "meta.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    gsd = a.gsd or meta.get("gsd")
    if not gsd:
        sys.exit("no --gsd and no gsd in meta.json next to --input")
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.stores, exist_ok=True)
    summary_path = os.path.join(a.out, "compress_summary.csv")
    counts_path = os.path.join(a.out, "tile_counts.csv")
    meta_out = os.path.join(a.out, "bench_meta.json")
    manifest_path = os.path.join(a.stores, "manifest.json")

    src = np.load(a.input, mmap_mode="r")
    if src.ndim == 2:
        src = src[None]
    if src.dtype != np.uint16:
        sys.exit(f"expected uint16, got {src.dtype}")
    if a.crop:
        y, x, h, w = a.crop
        src = src[:, y:y + h, x:x + w]
    _, H, W = src.shape

    t_start = time.time()
    log = lambda m: print(f"[{datetime.now():%H:%M:%S}] {m}", flush=True)  # noqa: E731
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    if a.append:
        done, have_counts, samples, manifest, bench_meta = load_for_append(a, meta, summary_path, counts_path, meta_out,
                                                                           manifest_path, log)
        bench_meta.setdefault("appends", []).append({"started_utc": now, "git_sha": os.environ.get("GIT_SHA", ""),
                                                     "versions": versions(), "jobs": []})
        for v, cs in variant_codecs.items():  # union of codec lists, original order first
            old = bench_meta["variant_codecs"].setdefault(v, [])
            old += [c for c in cs if c not in old]
        bench_meta["args"]["tile_m"] = sorted(set(bench_meta["args"]["tile_m"]) | set(a.tile_m), reverse=True)
    else:
        done, have_counts, samples = set(), set(), {}
        for old in glob.glob(os.path.join(a.stores, "*.pack")) + [manifest_path]:
            if os.path.exists(old):
                os.remove(old)
        bench_meta = {
            "run": os.path.basename(os.path.normpath(a.out)), "role": "compress", "started_utc": now,
            "hostname": socket.gethostname(), "cpu": cpu_model(), "cpus": os.cpu_count(),
            "git_sha": os.environ.get("GIT_SHA", ""),
            "input": os.path.abspath(a.input), "input_sha256": meta.get("sha256", ""), "source_tif": meta.get("source", ""),
            "shape": [int(s) for s in src.shape], "gsd": gsd, "crop": a.crop, "versions": versions(),
            "args": dict(vars(a)), "variant_codecs": variant_codecs,
        }
        manifest = {k: bench_meta[k] for k in ("run", "started_utc", "hostname", "input_sha256", "shape", "gsd", "crop", "versions")}
        manifest["stores"] = []
    write_json(meta_out, bench_meta, indent=2)
    write_json(manifest_path, manifest)
    log(f"input {a.input} {src.shape} gsd {gsd} m; versions {versions()}")

    todo = {v: {t: [c for c in variant_codecs[v] if (v, float(t), c) not in done] for t in a.tile_m} for v in a.variants}
    n_jobs = sum(len(cs) for v in todo for cs in todo[v].values())
    if a.append:
        log(f"--append to {bench_meta['run']}: {len(done)} jobs already done, {n_jobs} to run")
    k = 0
    with open(summary_path, "a" if a.append else "w", newline="") as sf, \
            open(counts_path, "a" if a.append else "w", newline="") as cf:
        sw = csv.DictWriter(sf, fieldnames=SUMMARY_FIELDS)
        cw = csv.DictWriter(cf, fieldnames=COUNT_FIELDS)
        if not a.append:
            sw.writeheader()
            cw.writeheader()
        for vi, variant in enumerate(a.variants):
            new_sizes = [t for t in a.tile_m if (variant, float(t)) not in have_counts]
            if not any(todo[variant].values()) and not new_sizes:
                log(f"== variant {variant}: nothing new")
                continue
            bands = VARIANTS[variant]
            n_bands = len(range(src.shape[0])[bands])
            map_raw = n_bands * H * W * 2
            log(f"== variant {variant}: {n_bands} band(s), {map_raw / 1e9:.2f} GB raw; building zero mask")
            mask = zero_mask(src, bands)
            scene_valid_px = int((~mask).sum())
            # JPEG-XL bit depth from the true max (nothing may clip). The PSNR/SSIM peak is the 99.9th
            # percentile of the valid values instead: the max (~25 000 here) sits far above the typical
            # values (~600-5000) and would make lossy codecs look far better than they are.
            band_max = meta.get("band_max")
            true_max = max(band_max[bands]) if band_max and not a.crop else max(int(src[b].max()) for b in range(src.shape[0])[bands])
            bits = max(1, int(true_max).bit_length())
            sample = np.asarray(src[bands, ::16, ::16]).ravel()
            sample = sample[sample > 0]
            peak = float(np.percentile(sample, 99.9)) if sample.size else float(true_max)
            log(f"   bit depth {bits} (max {true_max}); PSNR/SSIM peak = 99.9th percentile of valid values = {peak:.0f}")
            log(f"   valid area {float((~mask).sum()) * gsd * gsd / 1e6:.2f} km2 of {H * W * gsd * gsd / 1e6:.2f} km2")
            tiles_path = os.path.join(a.out, f"tiles_{variant}.csv.gz")
            appending = a.append and os.path.exists(tiles_path)
            # appending to a .gz adds a gzip member; readers (gzip, pandas) read the members as one file
            with gzip.open(tiles_path, "at" if appending else "wt", newline="") as tf:
                tw = csv.writer(tf)
                if not appending:
                    tw.writerow(TILE_FIELDS)
                for tile_m in a.tile_m:
                    if not todo[variant][tile_m] and tile_m not in new_sizes:
                        continue
                    tp = tile_px_for(tile_m, gsd)
                    frac = zero_fractions(mask, tp)
                    keep = frac <= a.skip_zero_frac
                    counts = tile_counts(variant, tile_m, tp, gsd, frac, padding_fractions(H, W, tp), a.skip_zero_frac, scene_valid_px)
                    if tile_m in new_sizes:
                        cw.writerow(counts)
                        cf.flush()
                    kept = [(int(r), int(c)) for r, c in zip(*np.nonzero(keep))]
                    kept_frac = np.array([frac[r, c] for r, c in kept])
                    ship = ship_sample(kept, n_bands, tp, a, samples.get((variant, float(tile_m))), vi, tile_m)
                    log(f"   {tile_m:g} m = {tp} px: {frac.size} possible tiles, {len(kept)} kept "
                        f"({counts['n_kept_full_valid']} fully valid), {counts['n_skipped']} skipped "
                        f"({counts['n_skipped_padding']} at the scene edge), covering {counts['coverage_pct']:.1f} % "
                        f"of the valid area; {len(ship)} shipped")
                    for codec in todo[variant][tile_m]:
                        k += 1
                        log(f"[{k}/{n_jobs}] {variant} {tile_m:g}m {codec} | elapsed {time.time() - t_start:.0f} s")
                        fname = f"{variant}_{tile_m:g}m_{codec}.pack"
                        res = bench_codec(src, bands, tp, kept, ship, codec, os.path.join(a.stores, fname), a.warmup, peak, bits)
                        quality, t_err, t_psnr, t_ssim = quality_columns(codec, res[7], res[4], peak)
                        row = summarise(variant, n_bands, tile_m, tp, gsd, codec, frac.size, kept_frac, map_raw, ship, res, quality)
                        comp, enc_ns, dec_ns = res[:3]
                        for i, (r, c) in enumerate(kept):
                            tw.writerow([tile_m, codec, r, c, round(float(kept_frac[i]), 4), int(i in ship),
                                         int(comp[i]), int(enc_ns[i]), int(dec_ns[i]), int(t_err[i]),
                                         round(float(t_psnr[i]), 3), round(float(t_ssim[i]), 6)])
                        tf.flush()
                        manifest["stores"].append({
                            "variant": variant, "bands": n_bands, "tile_m": tile_m, "tile_px": tp,
                            "tile_shape": [n_bands, tp, tp], "codec": codec, "file": fname,
                            "n_tiles": int(frac.size), "n_kept": len(kept), "map_comp_bytes": row["map_comp_bytes"],
                            "lossy": codec in LOSSY,
                            # [row, col, offset, length, blake2b-128 of the laptop's decoded tile (= raw if lossless)]
                            "entries": res[6],
                        })
                        write_json(manifest_path, manifest)
                        # the summary row goes last: it marks the job done for a later --append
                        sw.writerow(row)
                        sf.flush()
                        if a.append:
                            bench_meta["appends"][-1]["jobs"].append([variant, tile_m, codec])
                            write_json(meta_out, bench_meta, indent=2)
                        if codec not in LOSSY and row["lossless_ok"] != row["n_kept"]:
                            log(f"   WARNING: {row['n_kept'] - row['lossless_ok']} tiles did not decode to the source")
                        if LOSSY.get(codec) is not None and row["bound_ok"] != row["n_kept"]:
                            log(f"   WARNING: {row['n_kept'] - row['bound_ok']} tiles exceed the {LOSSY[codec]} DN bound")
                        check = (f"lossless {row['lossless_ok']}/{row['n_kept']}" if codec not in LOSSY else
                                 f"max err {row['map_max_err']} DN, PSNR {row['map_psnr_db']:.2f} dB, SSIM {row['map_ssim']:.5f}")
                        log(f"   result: ratio (valid) {row['ratio_valid']:.3f}, map {row['map_comp_bytes'] / 1e6:.1f} MB, "
                            f"enc {row['tile_enc_ms_mean']:.3f}±{row['tile_enc_ms_std']:.3f} ms/tile ({row['map_enc_s']:.1f} s), "
                            f"dec {row['tile_dec_ms_mean']:.3f} ms/tile, {check}, "
                            f"shipped {row['n_ship']} tiles {row['ship_bytes'] / 1e6:.1f} MB")
            del mask
    ship_total = sum(e[3] for s in manifest["stores"] for e in s["entries"])
    elapsed = round(time.time() - t_start, 1)
    if a.append:
        bench_meta["appends"][-1].update({"finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                          "elapsed_s": elapsed})
    else:
        bench_meta.update({"finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "elapsed_s": elapsed})
    bench_meta["ship_bytes_total"] = ship_total
    write_json(meta_out, bench_meta, indent=2)
    log(f"done in {elapsed} s -> {a.out}; stores to ship: {a.stores} ({ship_total / 1e9:.2f} GB)")


if __name__ == "__main__":
    main()
