"""Jetson side: read compressed tiles from disk and decode them (no compression happens here).

Reads the tile stores written by compress_bench.py on the laptop (--stores: *.pack files and
manifest.json). For every store (variant, tile size, codec), single-threaded:

1. cold random pass: readahead off (FADV_RANDOM), tiles in random order, and before each tile
   the whole file is evicted from the page cache (posix_fadvise DONTNEED, untimed, no root needed),
   so a small tile never finds its page already cached by a neighbour in the sample. Each tile is
   read with pread and decoded; read and decode are timed separately. This is the per-tile cost
   of an in-flight lookup.
2. cold sequential pass: evicted again, readahead on (FADV_SEQUENTIAL), file order. This is the
   cost of streaming the whole map; whole-map times are its per-tile means x the map's kept-tile
   count, since only a sample of the tiles is shipped.
3. warm pass: random order again without eviction. The page cache now holds the file, so this
   shows how much of the cold read time is the disk; if cold ~= warm, the eviction did not work.

Every decoded tile is checked (untimed) against the length and blake2b hash in the manifest: the
raw tile for a lossless codec, the laptop's decoded tile for a lossy one (lossless_ok then counts
tiles that decode bit-identically to the laptop; quality vs the source is measured on the laptop). Writes decode_summary.csv (one row per store), decode_tiles.csv.gz (one row per
tile and pass) and bench_meta.json to --out.
"""
import argparse
import csv
import gzip
import hashlib
import json
import os
import socket
import sys
import time
from datetime import datetime, timezone

import numpy as np

from tilecodecs import CODECS, as_array, cpu_model, nbytes, versions

PASSES = ("cold_random", "cold_seq", "warm_random")
SUMMARY_FIELDS = [
    "variant", "bands", "tile_m", "tile_px", "codec", "lossy", "n_tiles", "n_kept", "n_sample",
    "tile_raw_bytes", "sample_comp_bytes_mean", "sample_comp_bytes_std", "map_comp_bytes",
]
for _p in PASSES:
    SUMMARY_FIELDS += [f"{_p}_read_ms_mean", f"{_p}_read_ms_std", f"{_p}_dec_ms_mean", f"{_p}_dec_ms_std",
                       f"{_p}_total_ms_mean", f"{_p}_total_ms_std", f"{_p}_wall_s"]
SUMMARY_FIELDS += [
    "tile_dec_bytes_mean", "tile_dec_bytes_std", "lossless_ok",
    "read_MBps_cold_seq", "dec_MBps",
    # whole map = per-tile means of the cold sequential pass x n_kept (extrapolated from the sample)
    "map_read_s_est", "map_dec_s_est", "map_total_s_est", "map_dec_bytes",
    # the same from the cold random pass (whole map fetched tile by tile in random order)
    "map_total_random_s_est",
]
TILE_FIELDS = ["variant", "tile_m", "codec", "pass", "row", "col", "comp_bytes", "read_ns", "dec_ns"]


def evict(path):
    """Drop the file's pages from the page cache. Works without root for clean pages of files we can open."""
    fd = os.open(path, os.O_RDONLY)
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def run_pass(path, entries, order, decode, shape, advice, evict_each=False):
    """Read and decode entries[order] from path. Returns read_ns, dec_ns, decoded outputs (in order) and wall ns.

    evict_each: drop the file from the page cache before every tile; the wall time then includes
    those untimed fadvise calls, so use the per-tile sums for that pass."""
    n = len(order)
    read_ns, dec_ns = np.zeros(n, dtype=np.int64), np.zeros(n, dtype=np.int64)
    outs = [None] * n
    fd = os.open(path, os.O_RDONLY)
    try:
        os.posix_fadvise(fd, 0, 0, advice)
        t_wall = time.perf_counter_ns()
        for k, i in enumerate(order):
            _, _, off, length, _ = entries[i]
            if evict_each:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            t0 = time.perf_counter_ns()
            blob = os.pread(fd, length, off)
            t1 = time.perf_counter_ns()
            out = decode(blob, shape)
            t2 = time.perf_counter_ns()
            read_ns[k], dec_ns[k], outs[k] = t1 - t0, t2 - t1, out
        wall = time.perf_counter_ns() - t_wall
    finally:
        os.close(fd)
    return read_ns, dec_ns, outs, wall


def stats(x):
    x = np.asarray(x, dtype=np.float64)
    return (float(x.mean()), float(x.std())) if x.size else (float("nan"), float("nan"))


def bench_store(stores_dir, s, warmup, rng):
    path = os.path.join(stores_dir, s["file"])
    entries = s["entries"]
    n = len(entries)
    decode = CODECS[s["codec"]]()[1]
    shape = tuple(s["tile_shape"])
    tile_raw = int(np.prod(shape)) * 2
    if n:  # untimed warm-up of the decoder on the first tile; the eviction below drops what it cached
        with open(path, "rb") as f:
            f.seek(entries[0][2])
            blob = f.read(entries[0][3])
        for _ in range(warmup):
            decode(blob, shape)

    results, ok, dec_bytes = {}, np.ones(n, dtype=bool), np.zeros(n, dtype=np.int64)
    rand_order = rng.permutation(n)
    for p in PASSES:
        if p.startswith("cold"):
            evict(path)
        order = np.arange(n) if p == "cold_seq" else rand_order
        advice = os.POSIX_FADV_SEQUENTIAL if p == "cold_seq" else os.POSIX_FADV_RANDOM
        read_ns, dec_ns, outs, wall = run_pass(path, entries, order, decode, shape, advice, evict_each=p == "cold_random")
        for k, i in enumerate(order):  # untimed check against the manifest
            out = np.ascontiguousarray(as_array(outs[k], shape))
            dec_bytes[i] = nbytes(outs[k])
            ok[i] &= out.nbytes == tile_raw and hashlib.blake2b(out.data, digest_size=16).hexdigest() == entries[i][4]
        del outs
        results[p] = (order, read_ns, dec_ns, wall)

    comp = np.array([e[3] for e in entries], dtype=np.int64)
    row = {
        "variant": s["variant"], "bands": s["bands"], "tile_m": s["tile_m"], "tile_px": s["tile_px"],
        "codec": s["codec"], "lossy": int(s.get("lossy", False)), "n_tiles": s["n_tiles"], "n_kept": s["n_kept"], "n_sample": n,
        "tile_raw_bytes": tile_raw, "map_comp_bytes": s["map_comp_bytes"],
    }
    row["sample_comp_bytes_mean"], row["sample_comp_bytes_std"] = stats(comp)
    for p, (_, read_ns, dec_ns, wall) in results.items():
        row[f"{p}_read_ms_mean"], row[f"{p}_read_ms_std"] = stats(read_ns / 1e6)
        row[f"{p}_dec_ms_mean"], row[f"{p}_dec_ms_std"] = stats(dec_ns / 1e6)
        row[f"{p}_total_ms_mean"], row[f"{p}_total_ms_std"] = stats((read_ns + dec_ns) / 1e6)
        row[f"{p}_wall_s"] = wall / 1e9
    row["tile_dec_bytes_mean"], row["tile_dec_bytes_std"] = stats(dec_bytes)
    row["lossless_ok"] = int(ok.sum())
    _, seq_read, seq_dec, _ = results["cold_seq"]
    row["read_MBps_cold_seq"] = comp.sum() / 1e6 / (seq_read.sum() / 1e9) if seq_read.sum() else float("nan")
    row["dec_MBps"] = n * tile_raw / 1e6 / (seq_dec.sum() / 1e9) if seq_dec.sum() else float("nan")
    nk = s["n_kept"]
    row["map_read_s_est"] = row["cold_seq_read_ms_mean"] * nk / 1e3
    row["map_dec_s_est"] = row["cold_seq_dec_ms_mean"] * nk / 1e3
    row["map_total_s_est"] = row["map_read_s_est"] + row["map_dec_s_est"]
    row["map_dec_bytes"] = nk * tile_raw
    row["map_total_random_s_est"] = row["cold_random_total_ms_mean"] * nk / 1e3
    return row, results, comp


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--stores", required=True, help="folder with manifest.json and the .pack files from compress_bench.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--variants", nargs="+", help="only these variants (default: all in the manifest)")
    ap.add_argument("--tile-m", nargs="+", type=float, help="only these tile sizes")
    ap.add_argument("--codecs", nargs="+", choices=list(CODECS), help="only these codecs")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cooldown-s", type=float, default=0.0, help="sleep before each store")
    ap.add_argument("--require-power-mode", help="refuse to run unless $POWER_MODE equals this (set by run.sh)")
    a = ap.parse_args(argv)

    if a.require_power_mode and os.environ.get("POWER_MODE") != a.require_power_mode:
        sys.exit(f"POWER_MODE is '{os.environ.get('POWER_MODE', '')}', expected {a.require_power_mode}")
    manifest = json.load(open(os.path.join(a.stores, "manifest.json")))
    stores = [s for s in manifest["stores"]
              if (not a.variants or s["variant"] in a.variants)
              and (not a.tile_m or s["tile_m"] in a.tile_m)
              and (not a.codecs or s["codec"] in a.codecs)]
    if not stores:
        sys.exit("no stores match the filters")
    for s in stores:
        path = os.path.join(a.stores, s["file"])
        need = sum(e[3] for e in s["entries"])
        if not os.path.exists(path) or os.path.getsize(path) != need:
            sys.exit(f"{path}: missing or not {need} bytes (incomplete copy?)")
    os.makedirs(a.out, exist_ok=True)

    t_start = time.time()
    log = lambda m: print(f"[{datetime.now():%H:%M:%S}] {m}", flush=True)  # noqa: E731
    bench_meta = {
        "run": os.path.basename(os.path.normpath(a.out)), "role": "decode",
        "started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "hostname": os.environ.get("HOST_HOSTNAME") or socket.gethostname(), "cpu": cpu_model(), "cpus": os.cpu_count(),
        "power_mode": os.environ.get("POWER_MODE", ""), "git_sha": os.environ.get("GIT_SHA", ""),
        "stores": os.path.abspath(a.stores), "compress_run": manifest["run"], "input_sha256": manifest["input_sha256"],
        "compress_versions": manifest["versions"], "versions": versions(), "args": dict(vars(a)),
    }
    if bench_meta["versions"] != manifest["versions"]:
        log(f"note: library versions differ from the compress run: {manifest['versions']}")
    json.dump(bench_meta, open(os.path.join(a.out, "bench_meta.json"), "w"), indent=2)
    log(f"{len(stores)} stores from compress run {manifest['run']}; versions {bench_meta['versions']}")

    rng = np.random.default_rng(a.seed)
    with open(os.path.join(a.out, "decode_summary.csv"), "w", newline="") as sf, \
            gzip.open(os.path.join(a.out, "decode_tiles.csv.gz"), "wt", newline="") as tf:
        sw = csv.DictWriter(sf, fieldnames=SUMMARY_FIELDS)
        sw.writeheader()
        tw = csv.writer(tf)
        tw.writerow(TILE_FIELDS)
        for k, s in enumerate(stores, 1):
            if a.cooldown_s:
                time.sleep(a.cooldown_s)
            log(f"[{k}/{len(stores)}] {s['variant']} {s['tile_m']:g}m {s['codec']}: {len(s['entries'])} tiles "
                f"| elapsed {time.time() - t_start:.0f} s")
            row, results, comp = bench_store(a.stores, s, a.warmup, rng)
            sw.writerow(row)
            sf.flush()
            for p, (order, read_ns, dec_ns, _) in results.items():
                for j, i in enumerate(order):
                    e = s["entries"][i]
                    tw.writerow([s["variant"], s["tile_m"], s["codec"], p, e[0], e[1], int(comp[i]), int(read_ns[j]), int(dec_ns[j])])
            if row["lossless_ok"] != row["n_sample"]:
                what = "the laptop's decode" if row["lossy"] else "the raw tile"
                log(f"   WARNING: {row['n_sample'] - row['lossless_ok']} tiles did not decode to {what} (manifest hash)")
            log(f"   cold random: read {row['cold_random_read_ms_mean']:.3f}±{row['cold_random_read_ms_std']:.3f} ms, "
                f"decode {row['cold_random_dec_ms_mean']:.3f}±{row['cold_random_dec_ms_std']:.3f} ms per tile; "
                f"warm read {row['warm_random_read_ms_mean']:.3f} ms; whole map (est.) {row['map_total_s_est']:.2f} s; "
                f"{'same as laptop' if row['lossy'] else 'lossless'} {row['lossless_ok']}/{row['n_sample']}")
    bench_meta["finished_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    bench_meta["elapsed_s"] = round(time.time() - t_start, 1)
    json.dump(bench_meta, open(os.path.join(a.out, "bench_meta.json"), "w"), indent=2)
    log(f"done in {bench_meta['elapsed_s']} s -> {a.out}")


if __name__ == "__main__":
    main()
