"""End-to-end coarse localisation of one LWIR frame: preprocessing -> north-up square -> DINOv3 CLS -> Qdrant top-K.

Steps:
  1. Look up the frame's row in metadata.csv (by file name) for pose, camera and approximate position.
  2. Preprocess it with query_image_preprocessor.py (undistort, normalise, DEM-based AGL, north-up warp)
     and save every output to <out>/preprocessed/.
  3. Load the saved north_up.npy + north_up_valid.png back, take the largest fully valid north-up square
     (satellite_grid.inscribed_square) and choose the finest level of levels.json whose GSD fits it into one
     tile (satellite_grid.choose_level).
  4. Resample the square to that level's GSD, stretch it 2-98 % to 8-bit grey x 3 channels (as in
     tools/dinov3/option_b.py query) and encode it with DINOv3 -> L2-normalised CLS token.
  5. Coarse retrieval: cosine search in the Qdrant tile collection (vector_db.py), filtered to that level
     (and to tiles within --radius-m of (lat_sc, lon_sc) if given); keep the top K (default 3).

Needs:
  levels.json                    GSD ladder ("gsd_m") and tile size ("tile_px" or "size") used for the tiles
  a Qdrant collection            filled by tools/dinov3/option_b.py build --qdrant-url/--qdrant-path, or by
                                 vector_db.py ingest from an existing build folder. Same DINOv3 model as here.

Output (<out>/):
  preprocessed/                  query_image_preprocessor outputs (north_up.npy, north_up_valid.png, ...)
  query_square.png               the exact image given to DINOv3
  candidates.csv, result.json    top-K tiles: rank, level, scale (gsd_m, tile_px, tile_side_m), top-left
                                 (north-west) corner lat/lon, cosine score, grid row/col, centre lat/lon, the
                                 implied UAV position, and the Qdrant point id.

Ground truth (lat_gtruth, lon_gtruth) is read only to report errors when --report-error is given.

Example:
  python tools/option_b/infer.py data-reference/d1/images/9053fd836a714cdc880ff0267d0607ed.png \
      --levels artifacts/option-b-index/levels.json --qdrant-url http://localhost:6333 \
      --model artifacts/dinov3/model-sat
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from pyproj import Transformer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent / "dinov3"))

import query_image_preprocessor as qip  # noqa: E402
import satellite_grid as sg  # noqa: E402
import option_b as ob  # noqa: E402  (tools/dinov3/option_b.py: Encoder, to_rgb)
import vector_db as vdb  # noqa: E402  (Qdrant tile collection)


# ---------------------------------------------------------------- levels

def load_levels(path):
    """Level GSDs and tile size from levels.json (path to the file or to the folder holding it)."""
    path = Path(path)
    path = path / "levels.json" if path.is_dir() else path
    cfg = json.loads(path.read_text(encoding="utf-8"))
    size = int(cfg.get("size", cfg.get("tile_px", 0)))
    if size <= 0:
        raise ValueError(f"{path} has neither 'size' nor 'tile_px'")
    return np.asarray(cfg["gsd_m"], float), size


# ---------------------------------------------------------------- query

def load_north_up(pre_dir):
    """Reload the saved north-up image (0..1), its validity mask and the preprocessing metadata."""
    image = np.load(pre_dir / "north_up.npy")[0].astype(np.float32)
    valid = cv2.imread(str(pre_dir / "north_up_valid.png"), cv2.IMREAD_GRAYSCALE)
    if valid is None:
        raise ValueError(f"Cannot read {pre_dir / 'north_up_valid.png'}")
    meta = json.loads((pre_dir / "metadata.json").read_text(encoding="utf-8"))
    return image, valid > 0, meta


def query_square(image, valid, nu_info, levels, size, patch):
    """Largest valid north-up square, its level, and the square resampled to that level's GSD.

    Returns (view float32 px x px, info dict). Offsets are metres from the UAV nadir (north up, east right).
    """
    gsd_nu, ext = nu_info["gsd_m_per_px"], nu_info["extent_m"]
    cx, cy, side_px = sg.inscribed_square(valid)
    side_m = side_px * gsd_nu
    k = int(sg.choose_level(levels, side_m / size))
    g = float(levels[k])
    if side_m > size * g:  # square needs a coarser GSD than the coarsest level: keep its central part
        side_px = max(1, int(np.floor(size * g / gsd_nu)))
        side_m = side_px * gsd_nu
    x0, y0 = int(round(cx - (side_px - 1) / 2)), int(round(cy - (side_px - 1) / 2))
    crop = image[y0:y0 + side_px, x0:x0 + side_px]
    if not valid[y0:y0 + side_px, x0:x0 + side_px].all():
        raise RuntimeError("query square contains invalid pixels; this is a bug")
    px = max(patch, min(size, int(side_m / g) // patch * patch))  # model input: multiple of the patch size
    interp = cv2.INTER_AREA if px < side_px else cv2.INTER_LINEAR
    view = cv2.resize(crop, (px, px), interpolation=interp)
    info = {"level": k, "level_gsd_m": g, "north_up_gsd_m": gsd_nu, "square_side_px": int(side_px),
            "square_side_m": float(side_m), "query_px": int(px), "fill": float(side_m / (size * g)),
            "square_x0_px": x0, "square_y0_px": y0,
            "square_centre_E_m": ext["east_min"] + (x0 + side_px / 2) * gsd_nu,
            "square_centre_N_m": ext["north_max"] - (y0 + side_px / 2) * gsd_nu}
    return view, info


def candidates_table(hits, sq):
    """Candidate table from Qdrant hits [(score, payload, id)].

    top_left_lat/lon is the tile's north-west corner in WGS84. uav_* = tile centre minus the query square's
    offset from the nadir (computed in the map CRS, then converted). Also returns the metric geometry
    (map CRS) used for error reporting, the CRS and the raw payload table.
    """
    P = pd.DataFrame([h[1] for h in hits])
    crs = P.crs.iat[0]
    uav_E = P.centre_E.to_numpy(float) - sq["square_centre_E_m"]
    uav_N = P.centre_N.to_numpy(float) - sq["square_centre_N_m"]
    uav_lon, uav_lat = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(uav_E, uav_N)
    out = pd.DataFrame({"rank": np.arange(1, len(hits) + 1), "level": P.level, "gsd_m": P.gsd_m,
                        "tile_px": P.tile_px, "tile_side_m": P.tile_side_m,
                        "top_left_lat": P.top_left_lat, "top_left_lon": P.top_left_lon,
                        "cos": [h[0] for h in hits], "tile_row": P.tile_row, "tile_col": P.tile_col,
                        "centre_lat": P.centre_lat, "centre_lon": P.centre_lon,
                        "uav_lat": uav_lat, "uav_lon": uav_lon,
                        "valid_fraction": P.valid_fraction, "map_id": P.map_id, "point_id": [h[2] for h in hits]})
    metres = pd.DataFrame({"uav_E": uav_E, "uav_N": uav_N, "left": P.top_left_E, "top": P.top_left_N,
                           "right": P.top_left_E + P.tile_side_m, "bottom": P.top_left_N - P.tile_side_m})
    return out, metres, crs, P


# ---------------------------------------------------------------- main

def run(args, encoder=None, client=None):
    image_path = Path(args.image)
    metadata = Path(args.metadata) if args.metadata else image_path.parent / "metadata.csv"
    out = Path(args.out) if args.out else Path("artifacts/inference") / image_path.stem
    pre_dir = out / "preprocessed"

    # 1-2. metadata row and preprocessing (saved to disk)
    row = qip.metadata_row(metadata, image_path.name)
    dem = None if args.dem is None or str(args.dem).lower() == "none" or not Path(args.dem).exists() else args.dem
    res = qip.preprocess(row, image_path, dem, args.agl_m, tuple(args.percentiles))
    qip.save(res, pre_dir)
    m = res["meta"]
    print(f"Preprocessed {image_path.name}: AGL {m['agl_m']:.1f} m ({m.get('agl_source', '?')}), north-up "
          f"{m['north_up']['shape']} at {m['north_up']['gsd_m_per_px']:.3f} m/px -> {pre_dir}", flush=True)

    # 3. reload the saved north-up image and cut the query square
    levels, size = load_levels(args.levels)
    enc = encoder or ob.Encoder(args.model, args.device, args.precision, args.local_files_only)
    image, valid, meta = load_north_up(pre_dir)
    view, sq = query_square(image, valid, meta["north_up"], levels, size, enc.patch)
    rgb = ob.to_rgb(view, args.percentiles)
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "query_square.png"), rgb)

    # 4. DINOv3 CLS token of the query square
    k, g = sq["level"], sq["level_gsd_m"]
    q = enc([rgb])[0]

    # 5. coarse retrieval in Qdrant at the chosen level
    client = client or vdb.connect(args.qdrant_url, args.qdrant_path)
    if not client.collection_exists(args.collection):
        raise SystemExit(f"Qdrant has no collection {args.collection!r}; build or ingest the tiles first")
    hits, n_pool = vdb.search(client, args.collection, q, k, args.top_k,
                              near_latlon=(row.lat_sc, row.lon_sc) if args.radius_m else None,
                              radius_m=args.radius_m, map_id=args.map_id, exact=args.exact)

    result = {"image": str(image_path), "metadata": str(metadata), "levels": str(args.levels),
              "qdrant": args.qdrant_url or str(args.qdrant_path), "collection": args.collection,
              "model": args.model, "agl_m": m["agl_m"], "agl_source": m.get("agl_source"),
              "query": sq, "n_tiles_at_level": vdb.count(client, args.collection, k), "n_candidates": n_pool,
              "coordinates": "top_left_lat/lon = north-west corner of the tile (WGS84); the tile is a square of "
                             "tile_side_m metres (tile_px pixels at gsd_m m/px), axis-aligned in the map CRS "
                             "(crs). tile_row 0 = north, tile_col 0 = west. uav_lat/lon = tile centre minus "
                             "the query square's offset from the nadir"}
    if not hits:
        result["status"] = "no_candidates"
        cands = pd.DataFrame()
        print(f"No candidate tiles at level {k}" + (f" within {args.radius_m:g} m" if args.radius_m else ""))
    else:
        result["status"] = "ok"
        cands, metres, crs, P = candidates_table(hits, sq)
        result["crs"] = crs
        if not np.allclose(P.gsd_m.to_numpy(float), g, rtol=1e-6):
            raise RuntimeError(f"level {k} in Qdrant has gsd {P.gsd_m.iat[0]:.4f} m/px but levels.json says "
                               f"{g:.4f}; the collection was built from a different levels.json")
        if args.model and P.model.notna().any() and Path(str(P.model.iat[0])).name != Path(args.model).name:
            print(f"WARNING: tiles encoded with model {P.model.iat[0]!r}, querying with {args.model!r}", flush=True)
        if args.report_error and hasattr(row, "lat_gtruth"):  # evaluation only, after the prediction
            to_map = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
            gE, gN = to_map.transform(row.lon_gtruth, row.lat_gtruth)
            cands["err_m"] = np.hypot(metres.uav_E - gE, metres.uav_N - gN)
            cands["gt_inside_tile"] = ((metres.left <= gE) & (gE <= metres.right)
                                       & (metres.bottom <= gN) & (gN <= metres.top))
    result["candidates"] = cands.to_dict(orient="records")
    cands.to_csv(out / "candidates.csv", index=False)
    (out / "result.json").write_text(json.dumps(result, indent=2, default=float), encoding="utf-8")

    print(f"Query square {sq['square_side_m']:.0f} m -> level L{k} ({g:.3f} m/px), {sq['query_px']} px, "
          f"fill {sq['fill']:.2f}; {n_pool} candidate tiles")
    if len(cands):
        cols = ["rank", "level", "gsd_m", "tile_side_m", "top_left_lat", "top_left_lon", "cos"]
        cols += [c for c in ("err_m",) if c in cands]
        with pd.option_context("display.width", 200, "display.float_format", "{:.6f}".format):
            print(cands[cols].to_string(index=False))
    print(f"Wrote {out / 'candidates.csv'}, {out / 'result.json'}, {out / 'query_square.png'} and {pre_dir}")
    return result


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("image", type=Path, help="LWIR frame (16-bit PNG)")
    p.add_argument("--metadata", type=Path, help="metadata.csv with this frame's row (default: next to the image)")
    p.add_argument("--levels", type=Path, required=True,
                   help="levels.json the tiles were built with (or the folder holding it)")
    vdb.add_connection_args(p)
    p.add_argument("--map-id", help="Only tiles of this map (default: any map in the collection)")
    p.add_argument("--exact", action="store_true", help="Exact search instead of HNSW (slower; for evaluation)")
    p.add_argument("--out", type=Path, help="Output directory (default: artifacts/inference/<image stem>)")
    p.add_argument("--dem", type=Path, default=Path("data-reference/small_sat_area/dem_copernicus_glo30.tif"),
                   help="DEM GeoTIFF for the AGL estimate; 'none' uses alt as AGL")
    p.add_argument("--agl-m", type=float, help="Fixed AGL instead of the DEM estimate")
    p.add_argument("--percentiles", type=float, nargs=2, default=[2., 98.])
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--radius-m", type=float, help="Only tiles within this distance of (lat_sc, lon_sc)")
    p.add_argument("--report-error", action="store_true", help="Add err_m from lat_gtruth/lon_gtruth (evaluation)")
    p.add_argument("--model", default="artifacts/dinov3/model-sat",
                   help="Local dir or HF id; must match the model used to build the index")
    p.add_argument("--local-files-only", action="store_true")
    p.add_argument("--device", default="cuda")
    p.add_argument("--precision", choices=["auto", "fp32", "fp16", "bf16"], default="auto")
    return p.parse_args(argv)


if __name__ == "__main__":
    run(parse_args())
