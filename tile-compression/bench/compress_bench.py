"""Laptop side: lossless compression of the whole map vs tile size, and the sampled tile stores for the Jetson.

Cuts the satellite array into square tiles of each size in --tile-m and skips tiles whose zero
fraction is above --skip-zero-frac (default 10 %). Zero means edge-tile padding (past the scene
border) or nodata (0 in every band of the variant), so no tile that is mostly padding or nodata
enters the results. tile_counts.csv lists, per size, the possible (grid) tiles, how many were
skipped (and how many of those for padding alone) and how many were kept. Every kept tile is encoded once per codec (timed), then decoded in memory (timed, warm)
and compared with the source, so each row also proves the codec is lossless on this data. Only
the codec calls are timed, not reading the source or the comparison.

For the Jetson, which only decodes, a uniform random sample of the kept tiles (the same tiles for
every codec) is written per (variant, size, codec) to --stores as one pack file of concatenated
compressed tiles. --stores/manifest.json lists each tile's offset, length and the blake2b hash of
its raw bytes, so decode_bench.py can check the result without the source array. The sample is
at most --ship-max-tiles tiles and --ship-max-raw-mb of raw data, and at least --ship-min-tiles.

Input: a (bands, H, W) uint16 .npy from extract_bands.py (memmapped) with meta.json next to it.
Variants: b1 = band 1 (stand-in for the 1-band panchromatic product), all6 = all bands,
band-planar (C, h, w) per tile.

Writes to --out: compress_summary.csv (one row per variant/size/codec), tile_counts.csv (one row
per variant/size), tiles_<variant>.csv.gz (one row per tile and codec) and bench_meta.json.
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

from tilecodecs import CODECS, cpu_model, versions

REGION_M = 100_000.0       # side of the final reference map, for the extrapolated columns
INDEX_BYTES_PER_TILE = 24  # (offset, length, tile id) per stored tile, 8 B each
VARIANTS = {"b1": slice(0, 1), "all6": slice(None)}
TILE_M = (1000, 500, 400, 300, 200, 100, 50, 10)

SUMMARY_FIELDS = [
    "variant", "bands", "tile_m", "tile_px", "tile_m_actual", "codec",
    "n_tiles", "n_kept", "n_skipped", "valid_km2_kept",
    "map_raw_bytes", "kept_raw_bytes", "map_comp_bytes", "ratio", "ratio_valid", "comp_B_per_valid_px",
    "tile_raw_bytes", "tile_comp_bytes_mean", "tile_comp_bytes_std",
    "tile_enc_ms_mean", "tile_enc_ms_std", "map_enc_s", "map_enc_wall_s",
    "tile_dec_ms_mean", "tile_dec_ms_std", "map_dec_s",
    "tile_dec_bytes_mean", "tile_dec_bytes_std", "map_dec_bytes", "lossless_ok",
    "enc_MBps", "dec_MBps",
    "n_ship", "ship_bytes", "ship_dec_ms_mean",
    "ext100_n_tiles", "ext100_comp_bytes", "ext100_index_bytes", "ext100_enc_s",
]
COUNT_FIELDS = [
    "variant", "tile_m", "tile_px", "tile_m_actual", "n_tiles", "n_edge", "n_skipped", "n_skipped_padding",
    "n_kept", "n_kept_full_valid", "kept_km2", "valid_km2_kept", "scene_valid_km2", "coverage_pct",
]
TILE_FIELDS = ["tile_m", "codec", "row", "col", "zero_frac", "shipped", "comp_bytes", "enc_ns", "dec_ns"]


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


def ship_count(n_kept, tile_raw, max_tiles, max_raw_mb, min_tiles):
    n = min(max_tiles, int(max_raw_mb * 1e6 // tile_raw))
    return min(n_kept, max(min_tiles, n))


def tile_hash(buf):
    return hashlib.blake2b(buf, digest_size=16).hexdigest()


def stats(x):
    x = np.asarray(x, dtype=np.float64)
    return (float(x.mean()), float(x.std())) if x.size else (float("nan"), float("nan"))


def bench_codec(src, bands, tp, kept, ship, codec, pack_path, warmup):
    """Encode and decode every kept tile with one codec; write the shipped ones to pack_path.

    kept: list of (row, col); ship: set of indices into kept. Returns per-tile arrays, the encode
    loop wall time (source reads and checks excluded) and the manifest entries of the pack."""
    encode, decode = CODECS[codec]()
    n = len(kept)
    comp, enc_ns, dec_ns, dec_bytes = (np.zeros(n, dtype=np.int64) for _ in range(4))
    ok = np.zeros(n, dtype=bool)
    by_row = {}
    for i, (r, c) in enumerate(kept):
        by_row.setdefault(r, []).append((i, c))
    if n:  # untimed warm-up on the first kept tile
        r0, c0 = kept[0]
        t = read_tile(src[bands, r0 * tp:(r0 + 1) * tp], c0, tp)
        for _ in range(warmup):
            decode(encode(t.data))

    enc_wall, entries, off = 0, [], 0
    with open(pack_path, "wb") as f:
        for r, items in by_row.items():
            strip = np.asarray(src[bands, r * tp:(r + 1) * tp])
            tiles = [read_tile(strip, c, tp) for _, c in items]
            blobs = []
            t_loop = time.perf_counter_ns()
            for (i, _), tile in zip(items, tiles):
                t0 = time.perf_counter_ns()
                blob = encode(tile.data)
                enc_ns[i] = time.perf_counter_ns() - t0
                blobs.append(blob)
            enc_wall += time.perf_counter_ns() - t_loop
            for (i, c), tile, blob in zip(items, tiles, blobs):
                t0 = time.perf_counter_ns()
                out = decode(blob)
                dec_ns[i] = time.perf_counter_ns() - t0
                comp[i], dec_bytes[i] = len(blob), len(out)
                ok[i] = out == tile.tobytes()
                if i in ship:
                    f.write(blob)
                    entries.append([r, c, off, len(blob), tile_hash(tile.data)])
                    off += len(blob)
    return comp, enc_ns, dec_ns, dec_bytes, ok, enc_wall, entries


def summarise(variant, n_bands, tile_m, tp, gsd, codec, n_tiles, kept_frac, map_raw, ship, res):
    comp, enc_ns, dec_ns, dec_bytes, ok, enc_wall, entries = res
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
        "enc_MBps": kept_raw / 1e6 / enc_s if enc_s else float("nan"),
        "dec_MBps": kept_raw / 1e6 / dec_s if dec_s else float("nan"),
        "n_ship": len(ship_idx), "ship_bytes": int(comp[ship_idx].sum()),
        # laptop decode mean on the shipped sample only: compare with tile_dec_ms_mean for sampling error
        "ship_dec_ms_mean": stats(dec_ns[ship_idx] / 1e6)[0],
        "ext100_n_tiles": ext_tiles, "ext100_comp_bytes": map_comp * scale,
        "ext100_index_bytes": ext_tiles * INDEX_BYTES_PER_TILE, "ext100_enc_s": enc_s * scale,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--input", required=True, help="(bands, H, W) uint16 .npy from extract_bands.py")
    ap.add_argument("--out", required=True, help="results folder for this run")
    ap.add_argument("--stores", required=True, help="folder for the packs + manifest.json to ship (replaced)")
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
    a = ap.parse_args(argv)

    meta_path = os.path.join(os.path.dirname(os.path.abspath(a.input)), "meta.json")
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    gsd = a.gsd or meta.get("gsd")
    if not gsd:
        sys.exit("no --gsd and no gsd in meta.json next to --input")
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.stores, exist_ok=True)
    for old in glob.glob(os.path.join(a.stores, "*.pack")) + glob.glob(os.path.join(a.stores, "manifest.json")):
        os.remove(old)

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
    run_id = os.path.basename(os.path.normpath(a.out))
    bench_meta = {
        "run": run_id, "role": "compress",
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "hostname": socket.gethostname(), "cpu": cpu_model(), "cpus": os.cpu_count(),
        "git_sha": os.environ.get("GIT_SHA", ""),
        "input": os.path.abspath(a.input), "input_sha256": meta.get("sha256", ""), "source_tif": meta.get("source", ""),
        "shape": [int(s) for s in src.shape], "gsd": gsd, "crop": a.crop, "versions": versions(),
        "args": dict(vars(a)),
    }
    json.dump(bench_meta, open(os.path.join(a.out, "bench_meta.json"), "w"), indent=2)
    manifest = {k: bench_meta[k] for k in ("run", "started_utc", "hostname", "input_sha256", "shape", "gsd", "crop", "versions")}
    manifest["stores"] = []
    log(f"input {a.input} {src.shape} gsd {gsd} m; versions {bench_meta['versions']}")

    n_jobs = len(a.variants) * len(a.tile_m) * len(a.codecs)
    rng = np.random.default_rng(a.seed)
    with open(os.path.join(a.out, "compress_summary.csv"), "w", newline="") as sf, \
            open(os.path.join(a.out, "tile_counts.csv"), "w", newline="") as cf:
        sw = csv.DictWriter(sf, fieldnames=SUMMARY_FIELDS)
        sw.writeheader()
        cw = csv.DictWriter(cf, fieldnames=COUNT_FIELDS)
        cw.writeheader()
        k = 0
        for variant in a.variants:
            bands = VARIANTS[variant]
            n_bands = len(range(src.shape[0])[bands])
            map_raw = n_bands * H * W * 2
            log(f"== variant {variant}: {n_bands} band(s), {map_raw / 1e9:.2f} GB raw; building zero mask")
            mask = zero_mask(src, bands)
            scene_valid_px = int((~mask).sum())
            log(f"   valid area {float((~mask).sum()) * gsd * gsd / 1e6:.2f} km2 of {H * W * gsd * gsd / 1e6:.2f} km2")
            with gzip.open(os.path.join(a.out, f"tiles_{variant}.csv.gz"), "wt", newline="") as tf:
                tw = csv.writer(tf)
                tw.writerow(TILE_FIELDS)
                for tile_m in a.tile_m:
                    tp = tile_px_for(tile_m, gsd)
                    frac = zero_fractions(mask, tp)
                    keep = frac <= a.skip_zero_frac
                    counts = tile_counts(variant, tile_m, tp, gsd, frac, padding_fractions(H, W, tp), a.skip_zero_frac, scene_valid_px)
                    cw.writerow(counts)
                    cf.flush()
                    kept = [(int(r), int(c)) for r, c in zip(*np.nonzero(keep))]
                    kept_frac = np.array([frac[r, c] for r, c in kept])
                    n_ship = ship_count(len(kept), n_bands * tp * tp * 2, a.ship_max_tiles, a.ship_max_raw_mb, a.ship_min_tiles)
                    ship = set(rng.choice(len(kept), size=n_ship, replace=False).tolist()) if n_ship else set()
                    log(f"   {tile_m:g} m = {tp} px: {frac.size} possible tiles, {len(kept)} kept "
                        f"({counts['n_kept_full_valid']} fully valid), {counts['n_skipped']} skipped "
                        f"({counts['n_skipped_padding']} at the scene edge), covering {counts['coverage_pct']:.1f} % "
                        f"of the valid area; {n_ship} shipped")
                    for codec in a.codecs:
                        k += 1
                        log(f"[{k}/{n_jobs}] {variant} {tile_m:g}m {codec} | elapsed {time.time() - t_start:.0f} s")
                        fname = f"{variant}_{tile_m:g}m_{codec}.pack"
                        res = bench_codec(src, bands, tp, kept, ship, codec, os.path.join(a.stores, fname), a.warmup)
                        row = summarise(variant, n_bands, tile_m, tp, gsd, codec, frac.size, kept_frac, map_raw, ship, res)
                        sw.writerow(row)
                        sf.flush()
                        comp, enc_ns, dec_ns = res[:3]
                        for i, (r, c) in enumerate(kept):
                            tw.writerow([tile_m, codec, r, c, round(float(kept_frac[i]), 4), int(i in ship),
                                         int(comp[i]), int(enc_ns[i]), int(dec_ns[i])])
                        manifest["stores"].append({
                            "variant": variant, "bands": n_bands, "tile_m": tile_m, "tile_px": tp,
                            "tile_shape": [n_bands, tp, tp], "codec": codec, "file": fname,
                            "n_tiles": int(frac.size), "n_kept": len(kept), "map_comp_bytes": row["map_comp_bytes"],
                            "entries": res[6],  # [row, col, offset, length, blake2b-128 of the raw tile]
                        })
                        if row["lossless_ok"] != row["n_kept"]:
                            log(f"   WARNING: {row['n_kept'] - row['lossless_ok']} tiles did not decode to the source")
                        log(f"   result: ratio {row['ratio']:.3f}, map {row['map_comp_bytes'] / 1e6:.1f} MB, "
                            f"enc {row['tile_enc_ms_mean']:.3f}±{row['tile_enc_ms_std']:.3f} ms/tile ({row['map_enc_s']:.1f} s), "
                            f"dec {row['tile_dec_ms_mean']:.3f} ms/tile, lossless {row['lossless_ok']}/{row['n_kept']}, "
                            f"shipped {row['n_ship']} tiles {row['ship_bytes'] / 1e6:.1f} MB")
            del mask
    with open(os.path.join(a.stores, "manifest.json"), "w") as f:
        json.dump(manifest, f)
    ship_total = sum(e[3] for s in manifest["stores"] for e in s["entries"])
    bench_meta["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    bench_meta["elapsed_s"] = round(time.time() - t_start, 1)
    bench_meta["ship_bytes_total"] = ship_total
    json.dump(bench_meta, open(os.path.join(a.out, "bench_meta.json"), "w"), indent=2)
    log(f"done in {bench_meta['elapsed_s']} s -> {a.out}; stores to ship: {a.stores} ({ship_total / 1e9:.2f} GB)")


if __name__ == "__main__":
    main()
