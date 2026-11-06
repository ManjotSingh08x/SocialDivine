#!/usr/bin/env python3
"""Make an evaluation-like copy of a dev set: shift (lat_sc, lon_sc) away from the ground truth.

In the development set lat_sc/lon_sc equal the ground truth, so a run on it
hides retrieval errors. The evaluation only promises that the truth is within
5 km of the search centre. This writes <out>/metadata.csv with the search
centre moved by a random distance (uniform in area, up to --max-m) and
symlinks the images, optionally only those inside a map (--map).

    python3 perturb_sc.py DEV_DIR OUT_DIR [--max-m 5000] [--seed 0] [--map map.tif] [--limit N]

DEV_DIR holds images/ and metadata.csv (metadata.csv may also be in images/).
"""
import argparse
import csv
import math
import os
import random


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dev")
    ap.add_argument("out")
    ap.add_argument("--max-m", type=float, default=5000.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--map", help="keep only frames whose ground truth is inside this raster")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()

    img_dir = os.path.join(a.dev, "images")
    meta = os.path.join(a.dev, "metadata.csv")
    if not os.path.isfile(meta):
        meta = os.path.join(img_dir, "metadata.csv")
    with open(meta, newline="") as f:
        rows = list(csv.DictReader(f))
    header = list(rows[0])

    if a.map:
        import rasterio
        from rasterio.warp import transform_bounds
        with rasterio.open(a.map) as ds:
            w, s, e, n = transform_bounds(ds.crs, "EPSG:4326", *ds.bounds)
        rows = [r for r in rows if w <= float(r["lon_gtruth"]) <= e and s <= float(r["lat_gtruth"]) <= n]
    rng = random.Random(a.seed)
    rng.shuffle(rows)
    if a.limit:
        rows = rows[:a.limit]

    os.makedirs(os.path.join(a.out, "images"), exist_ok=True)
    for r in rows:
        lat, lon = float(r["lat_gtruth"]), float(r["lon_gtruth"])
        d = a.max_m * math.sqrt(rng.random())
        th = rng.uniform(0, 2 * math.pi)
        r["lat_sc"] = f"{lat + d * math.cos(th) / 111320.0:.6f}"
        r["lon_sc"] = f"{lon + d * math.sin(th) / (111320.0 * math.cos(math.radians(lat))):.6f}"
        dst = os.path.join(a.out, "images", r["filename"])
        if not os.path.lexists(dst):
            os.symlink(os.path.abspath(os.path.join(img_dir, r["filename"])), dst)
    with open(os.path.join(a.out, "metadata.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=header)
        wr.writeheader()
        wr.writerows(rows)
    print(f"{len(rows)} frames -> {a.out} (search centre up to {a.max_m:.0f} m from the truth)")


if __name__ == "__main__":
    main()
