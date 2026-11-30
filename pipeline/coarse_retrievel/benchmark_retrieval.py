#!/usr/bin/env python3
"""Benchmark the coarse retrieval on frames with known UAV GPS ground truth.

For every frame listed in <images>/metadata.csv:
  1. run the query preprocessor (separate process) -> north_up_preview.png + metadata.json
  2. pick the tile GSD closest to the preview's m/px and embed the preview with DINOv3
  3. rank the tile tokens of that GSD; only tiles whose centre is within --radius-km of the approximate
     position (lat_sc, lon_sc) are candidates (the problem statement: truth is always within 5 km of it)
  4. predicted UAV position = centre of the top-1 tile, shifted by the offset between the centre of the
     north-up image and the UAV nadir pixel
  5. compare with lat_gtruth / lon_gtruth (the UAV's GPS position). The ground truth is only used here.

Reported per frame: geodesic error (haversine, within ~0.5% of WGS84), the rank of the first tile that contains
the true position, and the competition points: error vs sigma = sqrt(8^2 + (3*GSD)^2), GSD = max(alt, 100) / cam_fx
(<=1 sigma +10, <=2 sigma +6, <=4 sigma +3, <=8 sigma 0, more -20). A coarse tile centre will usually be much
less accurate than sigma; the hit@K numbers are the fairer measure of the coarse stage.

Put this file next to inference.py.

  python benchmark_retrieval.py --limit 20
"""
import argparse
import csv
import json
import math
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from rasterio.warp import transform

from inference import DinoV3CLSExtractor

TOKEN_RE = re.compile(r"^gsd_(?P<gsd>[0-9.]+)_tile_r(?P<r>\d+)_c(?P<c>\d+)$")
M_PER_DEG_LAT = 111320.0  # same constant as the preprocessor


def pick_level(by_gsd, need, rule="nearest"):
    """Tile GSD label for a query of `need` m/px: "nearest" in log ratio, or "cover" = finest level >= need
    (the sqrt(2) ladder's rule, see offline_grid_setup/gsd_ladder.py)."""
    if rule == "cover":
        ok = [k for k in by_gsd if float(k) >= need * (1 - 1e-4)]
        return min(ok, key=float) if ok else max(by_gsd, key=float)
    return min(by_gsd, key=lambda k: abs(math.log(need / float(k))))
COLUMNS = ["filename", "status", "alt_m", "sigma_m", "tile_gsd", "preview_m_per_px", "top1_tile", "top1_score",
           "pred_lat", "pred_lon", "gt_lat", "gt_lon", "error_m", "tile_centre_error_m", "true_rank", "points"]


def haversine_m(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6371008.8 * np.arcsin(np.sqrt(a))


def points(err, sigma):
    for k, p in ((1, 10), (2, 6), (4, 3), (8, 0)):
        if err <= k * sigma:
            return p
    return -20


class TileSet:
    """Tokens, bounds and centre coordinates of all tiles at one GSD."""

    def __init__(self, files, geo, default_crs):
        self.stems = [p.stem for p in files]
        missing = [s for s in self.stems if s not in geo]
        if missing:
            sys.exit(f"{len(missing)} tokens have no row in tiles.csv (e.g. {missing[0]})")
        M = np.stack([np.load(p) for p in files]).astype(np.float32)
        self.M = M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-12)
        rows = [geo[s] for s in self.stems]
        self.crs = rows[0].get("crs") or default_crs
        self.bounds = np.array([[float(r[k]) for k in ("left", "bottom", "right", "top")] for r in rows])
        cx, cy = (self.bounds[:, 0] + self.bounds[:, 2]) / 2, (self.bounds[:, 1] + self.bounds[:, 3]) / 2
        lon, lat = transform(self.crs, "EPSG:4326", cx.tolist(), cy.tolist())
        self.lat, self.lon = np.array(lat), np.array(lon)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", type=Path, default=Path("/home/box/dataset/images"))
    ap.add_argument("--metadata", type=Path, default=None, help="Default: <images>/metadata.csv")
    ap.add_argument("--tokens", type=Path, default=Path("/home/box/dataset/post_processed_grid"))
    ap.add_argument("--tiles-csv", type=Path, default=Path("/home/box/dataset/pre_processed_grid/tiles.csv"))
    ap.add_argument("--tile-crs", default="EPSG:32643", help="CRS of the tile bounds if tiles.csv has no crs column")
    ap.add_argument("--preprocessor", type=Path,
                    default=Path("/home/box/SocialDivine/pipeline/preprocessor/query_image_preprocessor.py"))
    ap.add_argument("--radius-km", type=float, default=5.0,
                    help="Only rank tiles within this distance of (lat_sc, lon_sc); 0 = all tiles")
    ap.add_argument("--limit", type=int, default=None, help="Only the first N frames")
    ap.add_argument("--out", type=Path, default=Path("/home/box/dataset/benchmark"))
    ap.add_argument("--level-rule", choices=["nearest", "cover"], default="nearest",
                    help="Tile GSD choice: nearest in log ratio, or cover = finest level >= query m/px (sqrt(2) ladder)")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    meta_csv = args.metadata or args.images / "metadata.csv"
    df = pd.read_csv(meta_csv)
    need = ["filename", "alt", "cam_fx", "lat_sc", "lon_sc", "lat_gtruth", "lon_gtruth"]
    miss = [c for c in need if c not in df.columns]
    if miss:
        ap.error(f"{meta_csv} lacks columns: {', '.join(miss)}")
    if args.limit:
        df = df.iloc[:args.limit]

    by_gsd = {}
    for p in sorted(args.tokens.glob("*.npy")):
        m = TOKEN_RE.match(p.stem)
        if m:
            by_gsd.setdefault(m["gsd"], []).append(p)
    if not by_gsd:
        ap.error(f"No tokens named gsd_<value>_tile_rRRRR_cCCCC.npy in {args.tokens}")
    with open(args.tiles_csv, newline="") as f:
        geo = {Path(r["file"]).stem: r for r in csv.DictReader(f)}

    extractor = DinoV3CLSExtractor(device=args.device)
    tilesets = {}
    args.out.mkdir(parents=True, exist_ok=True)
    out_csv = args.out / "benchmark_results.csv"
    results = []
    with open(out_csv, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        writer.writeheader()
        for n, row in enumerate(df.itertuples(index=False), 1):
            r = {c: "" for c in COLUMNS}
            r.update(filename=row.filename, gt_lat=row.lat_gtruth, gt_lon=row.lon_gtruth)
            alt = max(float(row.alt), 100.0)
            r["alt_m"] = alt
            r["sigma_m"] = sigma = math.sqrt(8 ** 2 + (3 * alt / float(row.cam_fx)) ** 2)
            try:
                with tempfile.TemporaryDirectory() as tmp:
                    proc = subprocess.run([sys.executable, str(args.preprocessor), str(args.images / row.filename),
                                           "--metadata", str(meta_csv), "--out", tmp],
                                          capture_output=True, text=True)
                    if proc.returncode != 0:
                        raise RuntimeError("preprocessor failed: " + proc.stderr.strip().splitlines()[-1])
                    meta = json.loads((Path(tmp) / "metadata.json").read_text())
                    q = extractor(Path(tmp) / "north_up_preview.png").numpy().astype(np.float32)

                # scale choice, same rule as query_retrievel.py (--level-rule)
                pm = meta["north_up_preview"]["gsd_m_per_px"]
                label = pick_level(by_gsd, pm, args.level_rule)
                if label not in tilesets:
                    tilesets[label] = TileSet(by_gsd[label], geo, args.tile_crs)
                ts = tilesets[label]
                r.update(tile_gsd=label, preview_m_per_px=round(pm, 4))

                # candidates and ranking
                scores = ts.M @ (q / max(float(np.linalg.norm(q)), 1e-12))
                if args.radius_km > 0:
                    cand = haversine_m(row.lat_sc, row.lon_sc, ts.lat, ts.lon) <= args.radius_km * 1000
                else:
                    cand = np.ones(len(scores), bool)
                if not cand.any():
                    r["status"] = "no match (no tiles within radius)"
                    r["points"] = 0
                else:
                    scores = np.where(cand, scores, -np.inf)
                    order = np.argsort(-scores)
                    top = int(order[0])
                    # predicted UAV position: top-1 tile centre + (nadir - image centre) offset
                    nu = meta["north_up"]
                    ho, wo = nu["shape"]
                    g = nu["gsd_m_per_px"]
                    ux, uy = nu["uav_pixel_xy"]
                    east, north = (ux - (wo - 1) / 2) * g, ((ho - 1) / 2 - uy) * g
                    lat_p = ts.lat[top] + north / M_PER_DEG_LAT
                    lon_p = ts.lon[top] + east / (M_PER_DEG_LAT * math.cos(math.radians(ts.lat[top])))
                    err = float(haversine_m(lat_p, lon_p, row.lat_gtruth, row.lon_gtruth))
                    # first tile (in rank order) whose bounds contain the true position
                    gx, gy = transform("EPSG:4326", ts.crs, [row.lon_gtruth], [row.lat_gtruth])
                    b = ts.bounds
                    contains = (b[:, 0] <= gx[0]) & (gx[0] <= b[:, 2]) & (b[:, 1] <= gy[0]) & (gy[0] <= b[:, 3])
                    pos = np.empty(len(order), int)
                    pos[order] = np.arange(1, len(order) + 1)
                    ok = contains & cand
                    r.update(status="ok", top1_tile=ts.stems[top] + ".png", top1_score=round(float(scores[top]), 5),
                             pred_lat=lat_p, pred_lon=lon_p, error_m=round(err, 2),
                             tile_centre_error_m=round(float(haversine_m(
                                 ts.lat[top], ts.lon[top], row.lat_gtruth, row.lon_gtruth)), 2),
                             true_rank=int(pos[ok].min()) if ok.any() else "", points=points(err, sigma))
            except Exception as e:  # keep going; the frame counts as "no match"
                r["status"] = f"failed: {e}"
                r["points"] = 0
            writer.writerow(r)
            fh.flush()
            results.append(r)
            print(f"[{n}/{len(df)}] {row.filename}: {r['status']}"
                  + (f", error {r['error_m']} m, true rank {r['true_rank'] or '-'}, sigma {sigma:.1f} m"
                     if r["status"] == "ok" else ""), flush=True)

    # ---- summary
    d = pd.DataFrame(results)
    ok = d[d.status == "ok"].copy()
    ok["error_m"] = ok.error_m.astype(float)
    ranks = pd.to_numeric(ok.true_rank, errors="coerce")
    N = len(d)
    print(f"\nFrames: {N}   answered: {len(ok)}   no match/failed: {N - len(ok)}")
    if len(ok):
        print(f"Error of predicted UAV position (m): median {ok.error_m.median():.1f}, mean {ok.error_m.mean():.1f}, "
              f"90th percentile {ok.error_m.quantile(0.9):.1f}")
        print(f"True position inside a tile at all: {ranks.notna().mean() * 100:.0f}%   "
              + "   ".join(f"hit@{k}: {(ranks <= k).mean() * 100:.0f}%" for k in (1, 5, 10)))
        print("By tile GSD:")
        for lab, grp in ok.groupby("tile_gsd"):
            rk = pd.to_numeric(grp.true_rank, errors="coerce")
            print(f"  {lab:>4} m/px: {len(grp)} frames, median error {grp.error_m.median():.1f} m, "
                  f"hit@1 {(rk <= 1).mean() * 100:.0f}%, hit@10 {(rk <= 10).mean() * 100:.0f}%")
    total = pd.to_numeric(d.points, errors="coerce").fillna(0).sum()
    print(f"Competition accuracy score (always answering, tile-level): {total / (10 * N):.3f}")
    print(f"\nPer-frame results -> {out_csv}")


if __name__ == "__main__":
    main()