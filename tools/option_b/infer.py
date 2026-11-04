"""End-to-end coarse localisation of one LWIR frame: preprocessing -> north-up square -> DINOv3 -> top-K tiles.

Steps:
  1. Look up the frame's row in metadata.csv (by file name) for pose, camera and approximate position.
  2. Preprocess it with query_image_preprocessor.py (undistort, normalise, DEM-based AGL, north-up warp)
     and save every output to <out>/preprocessed/.
  3. Load the saved north_up.npy + north_up_valid.png back, take the largest fully valid north-up square
     (satellite_grid.inscribed_square) and choose the finest level of the index whose GSD fits it into one
     tile (satellite_grid.choose_level).
  4. Resample the square to that level's GSD, stretch it 2-98 % to 8-bit grey x 3 channels (as in
     tools/dinov3/option_b.py query) and encode it with DINOv3 (tools/dinov3/option_b.Encoder).
  5. Cosine similarity against that level's stored tile descriptors; keep the top K (default 3).

Needs a tile index built beforehand by tools/dinov3/option_b.py build:
  <index>/levels.json            GSD ladder ("gsd_m") and tile size ("size" or "tile_px")
  <index>/build.json             map CRS, GeoTIFF path, model used for the tiles
  <index>/L{k}_desc.npy          L2-normalised CLS descriptors, one per stored tile
  <index>/L{k}_tiles.csv         row, col, centre_E, centre_N, valid_fraction of each stored tile (same order)
Use the same DINOv3 model here as for the build.

Output (<out>/):
  preprocessed/                  query_image_preprocessor outputs (north_up.npy, north_up_valid.png, ...)
  query_square.png               the exact image given to DINOv3
  candidates.csv, result.json    top-K tiles: level, tile row/col, tile centre x/y (map CRS easting/northing),
                                 tile centre pixel x/y in the GeoTIFF, tile bounds, cosine score, and the
                                 implied UAV position (tile centre minus the square's offset from the nadir).

Ground truth (lat_gtruth, lon_gtruth) is read only to report errors when --report-error is given.

Example:
  python tools/option_b/infer.py data-reference/d1/images/9053fd836a714cdc880ff0267d0607ed.png \
      --index artifacts/option-b-index --model artifacts/dinov3/model-sat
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


# ---------------------------------------------------------------- index

def load_index(index_dir):
    """Level GSDs, tile size, build info, and per level the descriptors and tile table."""
    index_dir = Path(index_dir)
    cfg = json.loads((index_dir / "levels.json").read_text(encoding="utf-8"))
    build = json.loads((index_dir / "build.json").read_text(encoding="utf-8"))
    levels = np.asarray(cfg["gsd_m"], float)
    size = int(cfg.get("size", cfg.get("tile_px", 0)))
    if size <= 0:
        raise ValueError(f"{index_dir / 'levels.json'} has neither 'size' nor 'tile_px'")
    descs, tiles = [], []
    for k in range(len(levels)):
        d = np.load(index_dir / f"L{k}_desc.npy").astype(np.float32)
        t = pd.read_csv(index_dir / f"L{k}_tiles.csv")
        if len(d) != len(t):
            raise ValueError(f"L{k}: {len(d)} descriptors but {len(t)} tiles; the index is inconsistent")
        descs.append(d)
        tiles.append(t)
    return levels, size, build, descs, tiles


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


def rank_tiles(desc, tiles, q, top_k, keep=None):
    """Indices into `tiles` of the top-K cosine scores (restricted to `keep` if given), and all scores."""
    sim = desc @ q
    pool = np.arange(len(tiles)) if keep is None else np.flatnonzero(keep)
    return pool[np.argsort(-sim[pool])[:top_k]], sim


def describe_candidates(idx, sim, tiles, k, g, size, sq, build):
    """Candidate table: tile id in the index, grid row/col, centre x/y in map metres and GeoTIFF pixels."""
    side = size * g
    t = tiles.iloc[idx]
    E, N = t.centre_E.to_numpy(float), t.centre_N.to_numpy(float)
    out = pd.DataFrame({"rank": np.arange(1, len(idx) + 1), "level": k, "level_gsd_m": g, "desc_index": idx,
                        "tile_row": t["row"].to_numpy(), "tile_col": t["col"].to_numpy(),
                        "tile_centre_x": E, "tile_centre_y": N,
                        "tile_left": E - side / 2, "tile_right": E + side / 2,
                        "tile_bottom": N - side / 2, "tile_top": N + side / 2, "tile_side_m": side,
                        "cos": sim[idx],
                        "uav_x": E - sq["square_centre_E_m"], "uav_y": N - sq["square_centre_N_m"]})
    if "valid_fraction" in t:
        out["tile_valid_fraction"] = t.valid_fraction.to_numpy()
    tif = Path(build.get("tif", ""))
    if tif.is_file():  # pixel position of the tile centre in the satellite GeoTIFF (x = column, y = row)
        import rasterio
        with rasterio.open(tif) as src:
            inv = ~src.transform
            px = [inv * (e, n) for e, n in zip(E, N)]
        out["tile_centre_px_x"] = [p[0] for p in px]
        out["tile_centre_px_y"] = [p[1] for p in px]
    to_wgs = Transformer.from_crs(build["crs"], "EPSG:4326", always_xy=True)
    lon, lat = to_wgs.transform(out.uav_x.to_numpy(), out.uav_y.to_numpy())
    out["uav_lat"], out["uav_lon"] = lat, lon
    return out


# ---------------------------------------------------------------- main

def run(args, encoder=None):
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
    levels, size, build, descs, tiles = load_index(args.index)
    enc = encoder or ob.Encoder(args.model, args.device, args.precision, args.local_files_only)
    if build.get("model") and args.model and Path(build["model"]).name != Path(args.model).name:
        print(f"WARNING: index built with model {build['model']!r}, querying with {args.model!r}", flush=True)
    image, valid, meta = load_north_up(pre_dir)
    view, sq = query_square(image, valid, meta["north_up"], levels, size, enc.patch)
    rgb = ob.to_rgb(view, args.percentiles)
    out.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out / "query_square.png"), rgb)

    # 4-5. DINOv3 embedding and cosine ranking at the chosen level
    k, g = sq["level"], sq["level_gsd_m"]
    q = enc([rgb])[0]
    keep = None
    if args.radius_m:
        to_map = Transformer.from_crs("EPSG:4326", build["crs"], always_xy=True)
        e0, n0 = to_map.transform(row.lon_sc, row.lat_sc)
        keep = np.hypot(tiles[k].centre_E - e0, tiles[k].centre_N - n0).to_numpy() <= args.radius_m
    idx, sim = rank_tiles(descs[k], tiles[k], q, args.top_k, keep)

    result = {"image": str(image_path), "metadata": str(metadata), "index": str(args.index),
              "model": args.model, "crs": build["crs"], "agl_m": m["agl_m"], "agl_source": m.get("agl_source"),
              "query": sq, "n_tiles_at_level": len(tiles[k]),
              "n_candidates": int(len(tiles[k]) if keep is None else keep.sum()),
              "coordinates": "x = easting, y = northing in the map CRS (metres); tile_centre_px_x/y = column/row "
                             "in the satellite GeoTIFF; tile_row 0 = north, tile_col 0 = west; uav_x/y = tile "
                             "centre minus the query square's offset from the nadir"}
    if len(idx) == 0:
        result["status"] = "no_candidates"
        cands = pd.DataFrame()
        print(f"No candidate tiles at level {k}" + (f" within {args.radius_m:g} m" if args.radius_m else ""))
    else:
        result["status"] = "ok"
        cands = describe_candidates(idx, sim, tiles[k], k, g, size, sq, build)
        if args.report_error and hasattr(row, "lat_gtruth"):  # evaluation only, after the prediction
            to_map = Transformer.from_crs("EPSG:4326", build["crs"], always_xy=True)
            gE, gN = to_map.transform(row.lon_gtruth, row.lat_gtruth)
            cands["err_m"] = np.hypot(cands.uav_x - gE, cands.uav_y - gN)
            cands["gt_inside_tile"] = ((cands.tile_left <= gE) & (gE <= cands.tile_right)
                                       & (cands.tile_bottom <= gN) & (gN <= cands.tile_top))
    result["candidates"] = cands.to_dict(orient="records")
    cands.to_csv(out / "candidates.csv", index=False)
    (out / "result.json").write_text(json.dumps(result, indent=2, default=float), encoding="utf-8")

    print(f"Query square {sq['square_side_m']:.0f} m -> level L{k} ({g:.3f} m/px), {sq['query_px']} px, "
          f"fill {sq['fill']:.2f}")
    if len(cands):
        cols = ["rank", "level", "tile_row", "tile_col", "tile_centre_x", "tile_centre_y", "cos"]
        cols += [c for c in ("tile_centre_px_x", "tile_centre_px_y", "err_m") if c in cands]
        with pd.option_context("display.width", 200, "display.float_format", "{:.3f}".format):
            print(cands[cols].to_string(index=False))
    print(f"Wrote {out / 'candidates.csv'}, {out / 'result.json'}, {out / 'query_square.png'} and {pre_dir}")
    return result


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("image", type=Path, help="LWIR frame (16-bit PNG)")
    p.add_argument("--metadata", type=Path, help="metadata.csv with this frame's row (default: next to the image)")
    p.add_argument("--index", type=Path, required=True, help="Tile index directory from tools/dinov3/option_b.py build")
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
