#!/usr/bin/env python3
"""Frame subset and the tiles_u8 rows the Jetson bench needs.

    python fusion_sweep/jetson_pack.py select [--n 45] [--seed 0] [--out fusion_sweep/jetson45.txt]
        seeded random quarter of the tune split, stratified by altitude band (round(n_band * n / N), at least 1)
    python fusion_sweep/jetson_pack.py pack --frames-file fusion_sweep/jetson45.txt --out DIR
        rows of tiles.npy inside each frame's search disc at its c2 (cover) and mx (nearest) levels, and their
        pixels: DIR/tiles_rows.npy (int64), DIR/tiles_px.npy (uint8 [k, 256, 256]), DIR/tiles_shape.json
    python fusion_sweep/jetson_pack.py unpack --dir DIR --processed-dir PD
        writes PD/tiles_u8.npy with the full shape as a SPARSE file: only the packed rows take disk space, so mode A
        reads the same row indices as on kratos.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CRE_ROOT = os.path.dirname(HERE)
for _p in (CRE_ROOT, os.path.join(CRE_ROOT, "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def cmd_select(a):
    from cre.qcache import load_frames
    frames = [f for f in load_frames(a.processed_dir) if f.split == "tune"]
    rng = np.random.default_rng(a.seed)
    by = {}
    for f in frames:
        by.setdefault(f.band, []).append(f.frame_id)
    bands = sorted(by)
    quota = {b: len(by[b]) * a.n / len(frames) for b in bands}
    k = {b: max(1, int(quota[b])) for b in bands}
    for b in sorted(bands, key=lambda b: -(quota[b] - int(quota[b]))):   # largest remainder: exactly n in total
        if sum(k.values()) >= a.n:
            break
        k[b] += 1
    pick = []
    for band in bands:
        ids = sorted(by[band])
        pick += list(rng.choice(ids, size=min(k[band], len(ids)), replace=False))
    pick = sorted(pick)
    with open(a.out, "w") as f:
        f.write(f"# {len(pick)} of {len(frames)} tune frames, seed {a.seed}, stratified by band: "
                + ", ".join(f"{b} {sum(1 for p in pick if p in set(by[b]))}/{len(by[b])}" for b in sorted(by)) + "\n")
        f.write("\n".join(pick) + "\n")
    print(open(a.out).readline().strip())


def cmd_pack(a):
    from cre import config
    from cre.index import TileIndex
    from cre.levels import make_policy
    from cre.qcache import load_frames
    from cre.querying import make_query, prepare_frame
    from fusion_sweep.online_bench import select_frames
    frames = select_frames([f for f in load_frames(a.processed_dir) if f.split == "tune"], a.frames_file, 0)
    index = TileIndex(a.processed_dir)
    rows = set()
    for fr in frames:
        prep = prepare_frame(fr)
        for aspect, pol in (("native", "cover"), ("squash", "nearest")):
            q = make_query(prep, fr, aspect, make_policy(pol, index.levels))
            g = float(q.level)
            tile_m = config.TILE_PX * g
            r = config.SEARCH_RADIUS_M + config.SEARCH_MARGIN_M + math.hypot(*q.centre_offset_m) + tile_m / 2
            rr, _, _ = index.disc(g, q.lat_sc, q.lon_sc, r)
            rows.update(int(x) for x in rr)
    rows = np.array(sorted(rows), np.int64)
    src = np.load(os.path.join(a.processed_dir, "tiles_u8.npy"), mmap_mode="r")
    os.makedirs(a.out, exist_ok=True)
    np.save(os.path.join(a.out, "tiles_rows.npy"), rows)
    px = np.lib.format.open_memmap(os.path.join(a.out, "tiles_px.npy"), "w+", np.uint8, (len(rows),) + src.shape[1:])
    for s in range(0, len(rows), 4096):
        px[s:s + 4096] = src[rows[s:s + 4096]]
    px.flush()
    with open(os.path.join(a.out, "tiles_shape.json"), "w") as f:
        json.dump({"shape": list(src.shape)}, f)
    print(f"{len(rows)} rows of {src.shape[0]} ({len(rows) * np.prod(src.shape[1:]) / 2 ** 30:.2f} GiB)")


def cmd_unpack(a):
    shape = tuple(json.load(open(os.path.join(a.dir, "tiles_shape.json")))["shape"])
    rows = np.load(os.path.join(a.dir, "tiles_rows.npy"))
    px = np.load(os.path.join(a.dir, "tiles_px.npy"), mmap_mode="r")
    dst = np.lib.format.open_memmap(os.path.join(a.processed_dir, "tiles_u8.npy"), "w+", np.uint8, shape)
    for s in range(0, len(rows), 4096):
        dst[rows[s:s + 4096]] = px[s:s + 4096]
    dst.flush()
    print(f"sparse tiles_u8.npy {shape}: {len(rows)} rows written")


def main(argv=None):
    from cre import config
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select")
    s.add_argument("--n", type=int, default=45)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--out", default=os.path.join(HERE, "jetson45.txt"))
    p = sub.add_parser("pack")
    p.add_argument("--frames-file", required=True)
    p.add_argument("--out", required=True)
    u = sub.add_parser("unpack")
    u.add_argument("--dir", required=True)
    for x in (s, p, u):
        x.add_argument("--processed-dir", default=config.PROCESSED_DIR)
    a = ap.parse_args(argv)
    {"select": cmd_select, "pack": cmd_pack, "unpack": cmd_unpack}[a.cmd](a)


if __name__ == "__main__":
    main()
