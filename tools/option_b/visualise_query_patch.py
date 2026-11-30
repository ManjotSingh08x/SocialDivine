"""Original query, preprocessed query and the coarse satellite tile (Option B grid) that contains it.

For each picked frame, one PNG with five panels:
  1. original 16-bit frame (2-98 % stretch, display only);
  2. preprocessed: undistorted and normalised (query_image_preprocessor.py), camera orientation;
  3. preprocessed north-up image; invalid area dimmed, Option B query square (cyan), UAV nadir (red);
  4. the grid tile of the query's level that covers most of the query square, with the square (cyan) and the
     UAV nadir (red) drawn on it, plus level, GSD, tile id and the share of the square inside the tile;
  5. context crop at the same GSD showing the whole tile (magenta) and the whole query square (cyan), because with
     50 % overlap a tile cannot always contain the full square.

The query is placed on the map at the ground-truth position by default (--position gtruth): this is a visual
check of preprocessing and grid geometry, not localisation. Use --position sc for the supplied approximate position.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from pyproj import Transformer

import query_image_preprocessor as qip
import satellite_grid as sg

PANEL = 400  # panel height in pixels
CYAN, RED, WHITE = (255, 255, 0), (0, 0, 255), (255, 255, 255)


def to_gray8(img, valid=None, percentiles=(2, 98)):
    v = img[valid] if valid is not None else img[np.isfinite(img)]
    lo, hi = np.percentile(v, percentiles)
    out = np.clip((np.nan_to_num(img, nan=lo) - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)


def fit(img, height=PANEL):
    scale = height / img.shape[0]
    return cv2.resize(img, (max(1, round(img.shape[1] * scale)), height),
                      interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_NEAREST), scale


def label(img, lines):
    for i, text in enumerate(lines):
        y = 18 + 18 * i
        cv2.putText(img, text, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, text, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, WHITE, 1, cv2.LINE_AA)
    return img


def square_px(cx, cy, side, scale):
    h = side / 2
    p0 = (int(round((cx - h + 0.5) * scale)), int(round((cy - h + 0.5) * scale)))
    p1 = (int(round((cx + h + 0.5) * scale)), int(round((cy + h + 0.5) * scale)))
    return p0, p1


def figure(row, res, sq, grid, k, to_map, position):
    meta = res["meta"]
    nu_info = meta["north_up"]

    p1, _ = fit(to_gray8(res["raw"]))
    label(p1, [f"original {row.filename[:8]}  {res['raw'].shape[1]}x{res['raw'].shape[0]}",
               f"alt {row.alt:.0f} m  yaw {row.yaw:.0f}  pitch {float(np.mod(row.pitch + 180, 360) - 180):.1f}"
               f"  roll {float(np.mod(row.roll + 180, 360) - 180):.1f}"])

    p2, _ = fit(cv2.cvtColor(np.rint(res["normalised"] * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR))
    label(p2, ["preprocessed: undistorted + normalised",
               f"valid {meta['valid_fraction']:.0%}, AGL {meta['agl_m']:.0f} m"])

    nu = cv2.cvtColor(np.rint(res["north_up"] * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    nu[~res["north_up_valid"]] = (40, 40, 40)
    p3, s3 = fit(nu)
    a, b = square_px(sq["x_px"], sq["y_px"], sq["side_px"], s3)
    cv2.rectangle(p3, a, b, CYAN, 2, cv2.LINE_AA)
    ux, uy = nu_info["uav_pixel_xy"]
    cv2.circle(p3, (int((ux + 0.5) * s3), int((uy + 0.5) * s3)), 4, RED, -1, cv2.LINE_AA)
    cv2.arrowedLine(p3, (p3.shape[1] - 20, 50), (p3.shape[1] - 20, 18), WHITE, 2, tipLength=0.3)
    label(p3, ["preprocessed north-up", f"{nu_info['gsd_m_per_px']:.2f} m/px, square {sq['side_m']:.0f} m (cyan)"])

    lat, lon = (row.lat_gtruth, row.lon_gtruth) if position == "gtruth" else (row.lat_sc, row.lon_sc)
    E0, N0 = to_map.transform(lon, lat)
    h = sq["side_m"] / 2
    sqE, sqN = E0 + sq["centre_E_m"], N0 + sq["centre_N_m"]
    tile, covered = grid.best_tile(k, sqE - h, sqN - h, sqE + h, sqN + h)
    rgb, valid = grid.read_tile(k, tile)
    p4 = np.ascontiguousarray(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    g = grid.levels[k]

    def to_tile(E, N):
        return int(round((E - tile.left) / g)), int(round((tile.top - N) / g))

    cv2.rectangle(p4, to_tile(sqE - h, sqN + h), to_tile(sqE + h, sqN - h), CYAN, 2, cv2.LINE_AA)
    cv2.circle(p4, to_tile(E0, N0), 4, RED, -1, cv2.LINE_AA)
    p4, _ = fit(p4)
    label(p4, [f"satellite tile L{k} {g:.2f} m/px, {grid.tile_side_m(k):.0f} m",
               f"tile {int(tile.tile_id)} (row {int(tile.row)}, col {int(tile.col)}), square {covered:.0%} inside",
               f"map data {valid:.0%}, position = {position}"])

    # context: tile (magenta) and query square (cyan) on a crop covering both, same level GSD
    left, right = min(tile.left, sqE - h), max(tile.right, sqE + h)
    bottom, top = min(tile.bottom, sqN - h), max(tile.top, sqN + h)
    side = 1.3 * max(right - left, top - bottom)
    cE, cN = (left + right) / 2, (bottom + top) / 2
    px = int(round(side / g))
    ctx, _ = grid.read(cE, cN, side, px)
    p5 = np.ascontiguousarray(cv2.cvtColor(ctx, cv2.COLOR_RGB2BGR))

    def to_ctx(E, N):
        return int(round((E - (cE - side / 2)) / g)), int(round(((cN + side / 2) - N) / g))

    cv2.rectangle(p5, to_ctx(tile.left, tile.top), to_ctx(tile.right, tile.bottom), (255, 0, 255), 2, cv2.LINE_AA)
    cv2.rectangle(p5, to_ctx(sqE - h, sqN + h), to_ctx(sqE + h, sqN - h), CYAN, 2, cv2.LINE_AA)
    cv2.circle(p5, to_ctx(E0, N0), 4, RED, -1, cv2.LINE_AA)
    p5, _ = fit(p5)
    label(p5, ["context: tile (magenta), query square (cyan)", f"{side:.0f} m wide, north up"])

    sep = np.full((PANEL, 6, 3), 255, np.uint8)
    info = {"filename": row.filename, "alt": row.alt, "agl_m": meta["agl_m"], "agl_source": meta["agl_source"],
            "north_up_gsd_m": nu_info["gsd_m_per_px"], "square_side_m": sq["side_m"],
            "square_centre_N_m": sq["centre_N_m"], "square_centre_E_m": sq["centre_E_m"], "level": k,
            "level_gsd_m": float(g), "tile_id": int(tile.tile_id), "tile_row": int(tile.row),
            "tile_col": int(tile.col), "square_inside_tile": covered, "tile_map_data": valid}
    return np.hstack([p1, sep, p2, sep, p3, sep, p4, sep, p5]), info


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--images", type=Path, default=Path("data-reference/d1/images"))
    parser.add_argument("--metadata", type=Path, help="Default: <images>/metadata.csv")
    parser.add_argument("--tif", type=Path, default=Path("data-reference/small_sat_area/PNEO3_acq20260114_dela3b31007.tif"))
    parser.add_argument("--dem", type=Path, default=Path("data-reference/small_sat_area/dem_copernicus_glo30.tif"),
                        help="DEM for the AGL estimate; 'none' uses alt as AGL.")
    parser.add_argument("--levels", type=Path, default=Path("artifacts/option-b/levels.json"),
                        help="From `satellite_grid.py levels`; required.")
    parser.add_argument("--overlap", type=float, default=0.5)
    parser.add_argument("--n", type=int, default=5, help="Number of random frames.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--frames", nargs="+", help="Use these filenames instead of random ones.")
    parser.add_argument("--position", choices=["gtruth", "sc"], default="gtruth",
                        help="Where to place the query on the map (visual check only).")
    parser.add_argument("--out", type=Path, default=Path("artifacts/option-b/query-patch-views"))
    args = parser.parse_args()

    if not args.levels.exists():
        parser.error(f"{args.levels} not found: run `python tools/option_b/satellite_grid.py levels` first.")
    cfg = json.loads(args.levels.read_text(encoding="utf-8"))
    meta = pd.read_csv(args.metadata or args.images / "metadata.csv")
    picked = meta[meta.filename.isin(args.frames)] if args.frames else meta.sample(args.n, random_state=args.seed)
    dem = None if str(args.dem).lower() == "none" or not args.dem.exists() else args.dem
    grid = sg.SatelliteGrid(args.tif, cfg["gsd_m"], cfg["tile_px"], args.overlap)
    to_map = Transformer.from_crs("EPSG:4326", grid.src.crs, always_xy=True)
    levels = np.array(cfg["gsd_m"])
    args.out.mkdir(parents=True, exist_ok=True)

    infos = []
    for row in picked.sort_values("alt").itertuples(index=False):
        res = qip.preprocess(row, args.images / row.filename, dem, cfg.get("agl_m"))
        sq = sg.query_square(res)
        k = int(sg.choose_level(levels, sq["side_m"] / cfg["tile_px"]))
        fig, info = figure(row, res, sq, grid, k, to_map, args.position)
        cv2.imwrite(str(args.out / f"{Path(row.filename).stem}_query_patch.png"), fig)
        infos.append(info)
        print(f"{row.filename}: alt {row.alt:.0f} m, AGL {info['agl_m']:.0f} m, square {info['square_side_m']:.0f} m "
              f"-> L{k} ({info['level_gsd_m']:.2f} m/px), tile {info['tile_id']}, "
              f"{info['square_inside_tile']:.0%} of the square inside", flush=True)
    pd.DataFrame(infos).to_csv(args.out / "query_patches.csv", index=False)
    print(f"Wrote {len(infos)} figures to {args.out}")


if __name__ == "__main__":
    main()
