#!/usr/bin/env python3
"""Build the satellite map set and the tile table (CONTRACTS.md section 2).

    python scripts/build_tiles.py [--processed-dir DIR] [--sat-dir DIR] [--workers N]
                                  [--levels G [G ...]] [--max-tiles-per-level N]

1. Requires devset/frames.csv and devset/manifest.json (priors_sha1).
2. Lists the maps (vendor.build.find_maps), dates them from scenes_index.csv or the _YYYYMMDD_ part of the name,
   and orders them newest first (ties by path).
3. Per map: stretch (vendor.build.sampled_stretch) and pyramid (vendor.build.build_pyramid) into
   processed/pyramid/m{i}_d*.npy. A map whose pyramid files and m{i}.done marker exist is not rebuilt.
4. Writes map_index.json.
5. Per level: tile centres (vendor.build.tile_centres), kept when inside a frame's search disc, rendered in a
   process pool, kept when valid_frac >= TILE_MIN_VALID. Parts go to processed/tiles_parts/L{g}.npy and
   L{g}_u8.npy; a level whose parts exist is skipped (resumable).
6. Concatenates the parts into tiles.npy (N, 5) float64 and tiles_u8.npy (N, 256, 256) uint8, adds the SHA-1s to
   map_index.json and removes tiles_parts/.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import math
import multiprocessing as mp
import os
import re
import shutil
import struct
import sys
import time

import numpy as np
import rasterio

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from cre import config  # noqa: E402
from cre.index import sha1_file  # noqa: E402
from cre.vendor import build as vbuild  # noqa: E402
from cre.vendor import geo  # noqa: E402
from cre.vendor.mapsrc import MapSet, grey_bands  # noqa: E402

DATE_RE = re.compile(r"_(\d{8})_")
CHUNK = 64                # centres per pool task
PROGRESS_EVERY = 2000     # tiles between progress lines
FRAME_CHUNK = 32          # frames per vectorised disc test
PARTS_SUBDIR = "tiles_parts"


def log(msg: str) -> None:
    print(msg, flush=True)


# ---------------------------------------------------------------- maps and dates
def read_scene_dates(sat_dir: str) -> dict:
    """folder -> "YYYY-MM-DD" from scenes_index.csv (date_of_pass like "16-Mar-2024"); {} if missing."""
    path = os.path.join(sat_dir, "scenes_index.csv")
    out = {}
    if not os.path.isfile(path):
        return out
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            try:
                dt = datetime.datetime.strptime(r["date_of_pass"].strip(), "%d-%b-%Y")
            except (KeyError, ValueError):
                continue
            out[r["folder"].strip()] = dt.date().isoformat()
    return out


def date_from_name(name: str):
    """"YYYY-MM-DD" from the _YYYYMMDD_ part of a name, or None."""
    m = DATE_RE.search(name)
    if not m:
        return None
    s = m.group(1)
    try:
        return datetime.date(int(s[:4]), int(s[4:6]), int(s[6:])).isoformat()
    except ValueError:
        return None


def map_date(rel: str, scene_dates: dict) -> str:
    """Date of a map given its path relative to SAT_DIR: folder name in scenes_index, else file stem, else name."""
    parts = rel.replace("\\", "/").split("/")
    folder = parts[0] if len(parts) > 1 else os.path.splitext(parts[0])[0]
    if folder in scene_dates:
        return scene_dates[folder]
    stem = os.path.splitext(os.path.basename(rel))[0]
    if stem in scene_dates:
        return scene_dates[stem]
    d = date_from_name(rel)
    if d is None:
        raise ValueError(f"no acquisition date for {rel}")
    return d


def order_maps(entries):
    """entries: [(rel, "YYYY-MM-DD")] -> newest date first, ties by path ascending."""
    return sorted(entries, key=lambda e: (-datetime.date.fromisoformat(e[1]).toordinal(), e[0]))


# ---------------------------------------------------------------- search discs
def read_frame_arrays(frames_csv: str):
    """(lat_sc, lon_sc, centre_off_e, centre_off_n) float64 arrays of every frame in frames.csv."""
    cols = {"lat_sc": [], "lon_sc": [], "centre_off_e": [], "centre_off_n": []}
    with open(frames_csv, newline="") as f:
        for r in csv.DictReader(f):
            for k in cols:
                cols[k].append(float(r[k]))
    return tuple(np.asarray(cols[k], dtype=np.float64) for k in ("lat_sc", "lon_sc", "centre_off_e", "centre_off_n"))


def frame_radii(centre_off_e, centre_off_n, g: float) -> np.ndarray:
    """Per-frame disc radius of level g (CONTRACTS.md section 2)."""
    return (config.SEARCH_RADIUS_M + config.SEARCH_MARGIN_M + np.hypot(centre_off_e, centre_off_n)
            + config.TILE_PX * g / 2.0)


def in_any_disc(lat, lon, f_lat, f_lon, radii) -> np.ndarray:
    """Bool (N,): centre inside at least one frame's disc. Frames are processed in chunks, centres vectorised.
    Offsets are vendor.geo.approx_offsets_m(lat, lon, lat_sc, lon_sc)."""
    lat = np.asarray(lat, dtype=np.float64)
    lon = np.asarray(lon, dtype=np.float64)
    keep = np.zeros(lat.shape, dtype=bool)
    if lat.size == 0:
        return keep
    for s in range(0, len(f_lat), FRAME_CHUNK):
        sl = slice(s, s + FRAME_CHUNK)
        m = np.array([geo.m_per_deg(x) for x in f_lat[sl]], dtype=np.float64)  # (F, 2): m_lat, m_lon
        e = (lon[None, :] - f_lon[sl, None]) * m[:, 1:2]
        n = (lat[None, :] - f_lat[sl, None]) * m[:, 0:1]
        keep |= (np.hypot(e, n) <= radii[sl, None]).any(axis=0)
    return keep


# ---------------------------------------------------------------- npy helpers
class NpyStreamWriter:
    """Writes a C-order .npy of shape (N, *row_shape) block by block. N is only known at close(): the header
    holds N in a fixed 12-character field and is rewritten in place at close()."""

    def __init__(self, path: str, row_shape, dtype):
        self.path = path
        self.row_shape = tuple(int(s) for s in row_shape)
        self.dtype = np.dtype(dtype)
        self.n = 0
        self.f = open(path, "wb")
        self.f.write(self._header())

    def _header(self) -> bytes:
        dims = "".join(f", {d}" for d in self.row_shape)
        text = "{'descr': '%s', 'fortran_order': False, 'shape': (%12d%s), }" % (
            np.lib.format.dtype_to_descr(self.dtype), self.n, dims)
        body = text.encode("latin1")
        pad = (-(10 + len(body) + 1)) % 64           # total header (magic + len + body + \n) multiple of 64
        body = body + b" " * pad + b"\n"
        return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(body)) + body

    def append(self, block: np.ndarray) -> None:
        block = np.ascontiguousarray(block, dtype=self.dtype)
        if block.shape[1:] != self.row_shape:
            raise ValueError(f"block rows {block.shape[1:]} != {self.row_shape}")
        self.f.write(block.tobytes())
        self.n += int(block.shape[0])

    def close(self) -> None:
        self.f.flush()
        self.f.seek(0)
        self.f.write(self._header())
        self.f.close()


def concat_parts(rows_paths, u8_paths, out_rows: str, out_u8: str, tile_px: int = config.TILE_PX) -> int:
    """Concatenate tile-table parts (rows (k, 5) float64) and tile parts (k, P, P) uint8 in the given order.
    The u8 output is written through open_memmap, one part at a time. Returns N."""
    rows = [np.load(p) for p in rows_paths]
    all_rows = np.concatenate(rows, axis=0).astype(np.float64) if rows else np.zeros((0, 5), np.float64)
    n = int(all_rows.shape[0])
    tmp_rows = out_rows + ".tmp.npy"
    np.save(tmp_rows, all_rows)
    os.replace(tmp_rows, out_rows)
    tmp_u8 = out_u8 + ".tmp.npy"
    if n == 0:
        np.save(tmp_u8, np.zeros((0, tile_px, tile_px), np.uint8))
    else:
        mm = np.lib.format.open_memmap(tmp_u8, mode="w+", dtype=np.uint8, shape=(n, tile_px, tile_px))
        r = 0
        for p in u8_paths:
            a = np.load(p, mmap_mode="r")
            k = int(a.shape[0])
            if k:
                mm[r:r + k] = a
            r += k
            del a
        if r != n:
            raise ValueError(f"u8 parts hold {r} tiles, rows hold {n}")
        mm.flush()
        del mm
    os.replace(tmp_u8, out_u8)
    return n


def _write_json(path: str, obj) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


# ---------------------------------------------------------------- pyramids
def build_or_load_pyramid(i: int, rel: str, sat_dir: str, processed_dir: str) -> dict:
    """-> {"file", "stretch", "pyramid"} for map i. Skips the build when the marker and all pyramid files exist."""
    pyr_dir = os.path.join(processed_dir, config.PYRAMID_SUBDIR)
    marker = os.path.join(pyr_dir, f"m{i}.done")
    if os.path.isfile(marker):
        with open(marker) as f:
            info = json.load(f)
        if info.get("file") == rel and all(os.path.isfile(os.path.join(processed_dir, p))
                                           for p in info["pyramid"].values()):
            log(f"map {i} {rel}: pyramid already built, skipped")
            return info
    t0 = time.time()
    with rasterio.open(os.path.join(sat_dir, rel)) as ds:
        bands = grey_bands(ds)
        nodata = ds.nodata
        stretch = vbuild.sampled_stretch(ds, bands, nodata)
        log(f"map {i} {rel}: {ds.width}x{ds.height} px, stretch {stretch[0]:.1f}..{stretch[1]:.1f}")
        files = vbuild.build_pyramid(ds, bands, nodata, stretch, os.path.join(pyr_dir, f"m{i}"), log)
    info = {"file": rel, "stretch": [float(stretch[0]), float(stretch[1])],
            "pyramid": {k: f"{config.PYRAMID_SUBDIR}/{v}" for k, v in files.items()}}
    _write_json(marker, info)
    log(f"map {i} {rel}: pyramid built in {time.time() - t0:.1f} s")
    return info


# ---------------------------------------------------------------- render pool
_MAPSET = None


def _init_worker(sat_dir: str, processed_dir: str) -> None:
    global _MAPSET
    with open(os.path.join(processed_dir, "map_index.json")) as f:
        index = json.load(f)
    _MAPSET = MapSet.from_index(index, sat_dir, processed_dir)


def _render_chunk(task):
    """task = (gsd, lat array, lon array) -> (valid fractions float64, uint8 tiles (k, 256, 256))."""
    g, lat, lon = task
    k = len(lat)
    vf = np.zeros(k, dtype=np.float64)
    tiles = np.zeros((k, config.TILE_PX, config.TILE_PX), dtype=np.uint8)
    for i in range(k):
        img, valid = _MAPSET.render(float(lat[i]), float(lon[i]), g, config.TILE_PX, config.TILE_PX)
        vf[i] = float(valid.mean())
        tiles[i] = np.rint(img * 255).astype(np.uint8)
    return vf, tiles


# ---------------------------------------------------------------- one level
def build_level(g: float, maps: MapSet, frames, pool, parts_dir: str, max_tiles) -> dict:
    name = f"L{g}"
    rows_path = os.path.join(parts_dir, name + ".npy")
    u8_path = os.path.join(parts_dir, name + "_u8.npy")
    t0 = time.time()
    centres = vbuild.tile_centres(maps.sources, g)
    n_cand = len(centres)
    if n_cand:
        c = np.asarray(centres, dtype=np.float64)
        lat, lon = c[:, 0].copy(), c[:, 1].copy()
    else:
        lat = lon = np.zeros(0, dtype=np.float64)
    f_lat, f_lon, f_coe, f_con = frames
    disc = in_any_disc(lat, lon, f_lat, f_lon, frame_radii(f_coe, f_con, g))
    sel = np.flatnonzero(disc)
    n_disc = int(sel.size)
    if max_tiles:
        sel = sel[:max_tiles]
    bounds = np.array([s.bounds_wgs84 for s in maps.sources], dtype=np.float64)  # (M, 4) w, s, e, n
    tasks = [(g, lat[sel[i:i + CHUNK]], lon[sel[i:i + CHUNK]]) for i in range(0, sel.size, CHUNK)]

    writer = NpyStreamWriter(u8_path + ".tmp.npy", (config.TILE_PX, config.TILE_PX), np.uint8)
    rows = []
    rendered = 0
    next_log = PROGRESS_EVERY
    t_render = time.time()
    for (vf, tiles), task in zip(pool.imap(_render_chunk, tasks), tasks):
        keep = vf >= config.TILE_MIN_VALID
        if keep.any():
            clat, clon = task[1][keep], task[2][keep]
            inside = ((clon[None, :] >= bounds[:, 0:1]) & (clon[None, :] <= bounds[:, 2:3])
                      & (clat[None, :] >= bounds[:, 1:2]) & (clat[None, :] <= bounds[:, 3:4]))
            if not inside.any(axis=0).all():
                raise ValueError(f"level {g}: a centre lies outside every map")
            scene = np.argmax(inside, axis=0)  # first map in index order containing the centre
            rows.append(np.column_stack([np.full(clat.size, g), clat, clon, vf[keep],
                                         scene.astype(np.float64)]))
            writer.append(tiles[keep])
        rendered += len(task[1])
        if rendered >= next_log:
            rate = rendered / max(time.time() - t_render, 1e-9)
            log(f"  {name}: {rendered} tiles rendered, {rate:.1f} tiles/s")
            while next_log <= rendered:
                next_log += PROGRESS_EVERY
    writer.close()
    kept_rows = np.concatenate(rows, axis=0) if rows else np.zeros((0, 5), dtype=np.float64)
    tmp_rows = rows_path + ".tmp.npy"
    np.save(tmp_rows, kept_rows)
    os.replace(writer.path, u8_path)
    os.replace(tmp_rows, rows_path)
    return {"level": g, "candidates": n_cand, "in_discs": n_disc, "kept": int(kept_rows.shape[0]),
            "seconds": time.time() - t0, "rendered": int(rendered)}


def level_done_stats(g: float, parts_dir: str) -> dict:
    name = f"L{g}"
    k = int(np.load(os.path.join(parts_dir, name + ".npy")).shape[0])
    return {"level": g, "candidates": None, "in_discs": None, "kept": k, "seconds": 0.0, "rendered": 0}


# ---------------------------------------------------------------- main
def select_levels(requested):
    if not requested:
        return list(config.TILE_GSD_LEVELS)
    out = []
    for r in requested:
        hit = [g for g in config.TILE_GSD_LEVELS if math.isclose(g, float(r), rel_tol=1e-9)]
        if not hit:
            raise SystemExit(f"--levels {r} is not in config.TILE_GSD_LEVELS {config.TILE_GSD_LEVELS}")
        out.append(hit[0])
    return sorted(set(out))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--processed-dir", default=config.PROCESSED_DIR)
    ap.add_argument("--sat-dir", default=config.SAT_DIR)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--levels", type=float, nargs="+", default=None, help="subset of TILE_GSD_LEVELS (smoke tests)")
    ap.add_argument("--max-tiles-per-level", type=int, default=0,
                    help="render at most this many in-disc centres per level (smoke tests)")
    args = ap.parse_args(argv)
    processed, sat = args.processed_dir, args.sat_dir

    devset = os.path.join(processed, config.DEVSET_SUBDIR)
    frames_csv = os.path.join(devset, "frames.csv")
    manifest_path = os.path.join(devset, "manifest.json")
    for p in (frames_csv, manifest_path):
        if not os.path.isfile(p):
            raise SystemExit(f"missing {p}: run scripts/make_devset.py first")
    with open(manifest_path) as f:
        priors_sha1 = json.load(f)["priors_sha1"]
    frames = read_frame_arrays(frames_csv)
    log(f"{len(frames[0])} frames, priors_sha1 {priors_sha1[:12]}")

    # 1-2. maps, dates, order
    rels = vbuild.find_maps(sat)
    if not rels:
        raise SystemExit(f"no maps under {sat}")
    scene_dates = read_scene_dates(sat)
    ordered = order_maps([(rel, map_date(rel, scene_dates)) for rel in rels])
    log(f"{len(ordered)} maps, newest first: " + ", ".join(f"{d} {r}" for r, d in ordered))

    # 3. pyramids
    os.makedirs(os.path.join(processed, config.PYRAMID_SUBDIR), exist_ok=True)
    map_entries = []
    for i, (rel, date) in enumerate(ordered):
        info = build_or_load_pyramid(i, rel, sat, processed)
        map_entries.append({"file": rel, "date": date, "stretch": info["stretch"], "pyramid": info["pyramid"]})

    # 4. map_index.json (levels written once tiles are known)
    levels = select_levels(args.levels)
    index = {"version": 1, "maps": map_entries, "levels": levels, "tile_px": config.TILE_PX,
             "stride_fraction": config.TILE_STRIDE_FRACTION, "scene_order": config.SCENE_ORDER,
             "priors_sha1": priors_sha1}
    map_index_path = os.path.join(processed, "map_index.json")
    _write_json(map_index_path, index)

    # 5. levels
    parts_dir = os.path.join(processed, PARTS_SUBDIR)
    os.makedirs(parts_dir, exist_ok=True)
    maps = MapSet.from_index(index, sat, processed)
    pending = [g for g in levels if not (os.path.isfile(os.path.join(parts_dir, f"L{g}.npy"))
                                         and os.path.isfile(os.path.join(parts_dir, f"L{g}_u8.npy")))]
    stats = {}
    pool = None
    try:
        if pending:
            ctx = mp.get_context("spawn")
            pool = ctx.Pool(args.workers, initializer=_init_worker, initargs=(sat, processed))
        for g in levels:
            if g in pending:
                stats[g] = build_level(g, maps, frames, pool, parts_dir, args.max_tiles_per_level)
            else:
                stats[g] = level_done_stats(g, parts_dir)
                log(f"L{g}: parts exist, skipped")
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    # 6. concatenate, hashes, cleanup
    t0 = time.time()
    tiles_path = os.path.join(processed, "tiles.npy")
    u8_path = os.path.join(processed, "tiles_u8.npy")
    n = concat_parts([os.path.join(parts_dir, f"L{g}.npy") for g in levels],
                     [os.path.join(parts_dir, f"L{g}_u8.npy") for g in levels], tiles_path, u8_path)
    shutil.rmtree(parts_dir)
    index["tiles_sha1"] = sha1_file(tiles_path)
    _write_json(map_index_path, index)
    log(f"concatenated {n} tiles in {time.time() - t0:.1f} s; tiles_sha1 {index['tiles_sha1'][:12]}")

    print(f"\n{'level':>7} {'candidates':>11} {'in_discs':>9} {'kept':>9} {'seconds':>9}")
    for g in levels:
        s = stats[g]
        cand = "-" if s["candidates"] is None else str(s["candidates"])
        disc = "-" if s["in_discs"] is None else str(s["in_discs"])
        print(f"{g:>7} {cand:>11} {disc:>9} {s['kept']:>9} {s['seconds']:>9.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
