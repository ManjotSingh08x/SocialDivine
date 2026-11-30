"""Option B satellite grids: multi-scale north-up tiles sized for the valid square of each query.

Option B in short:
  * the query is the largest north-up square fully inside the preprocessed (north-up) thermal frame, so it has
    no invalid (black) pixels;
  * that square must fit into --tile-px pixels, so the GSD it needs is side_m / tile_px;
  * the map is tiled at a ladder of GSD levels (default sqrt(2) apart); a query uses the finest level whose GSD
    is >= its need, so the query fills 71-100 % of a tile's width;
  * at every level, tiles are tile_px x tile_px, north-up, with 50 % overlap.

Sub-commands:
  levels  Preprocess every frame (query_image_preprocessor.py), find its square, build the GSD ladder.
          Writes levels.json and frames.csv.
  grid    Lay out the tile grid of every level over the satellite GeoTIFF (no encoding).
          Writes grid_L{k}.csv and grid.json.

Ground truth is not used.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import from_bounds

import query_image_preprocessor as qip


# ---------------------------------------------------------------- query square

def inscribed_square(mask):
    """Largest axis-aligned square of True pixels. Returns (centre_x, centre_y, side) in pixels."""
    m = mask.astype(np.uint8)

    def fits(k):
        return cv2.erode(m, np.ones((k, k), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0)

    lo, hi = 0, min(m.shape)
    while lo < hi:  # largest k for which some k x k block is fully valid
        k = (lo + hi + 1) // 2
        lo, hi = (k, hi) if fits(k).any() else (lo, k - 1)
    if lo == 0:
        raise ValueError("No valid pixels in the north-up mask.")
    cells = np.argwhere(fits(lo))
    r, c = cells[np.argmin(((cells - cells.mean(0)) ** 2).sum(1))]  # most central admissible position
    return c - lo // 2 + (lo - 1) / 2, r - lo // 2 + (lo - 1) / 2, lo  # cv2 kernel anchor = k // 2


def query_square(result):
    """Square of the preprocessed frame in pixels of the north-up image and in metres from the UAV nadir."""
    info = result["meta"]["north_up"]
    gsd, ext = info["gsd_m_per_px"], info["extent_m"]
    cx, cy, side = inscribed_square(result["north_up_valid"])
    return {"x_px": cx, "y_px": cy, "side_px": int(side),
            "centre_E_m": ext["east_min"] + (cx + 0.5) * gsd,
            "centre_N_m": ext["north_max"] - (cy + 0.5) * gsd,
            "side_m": side * gsd}


def level_ladder(gsd_needed, step):
    """GSDs from the coarsest need downwards by `step`, until the finest need is within one step."""
    g_lo, g_hi = float(np.min(gsd_needed)), float(np.max(gsd_needed))
    n = int(np.floor(np.log(g_hi / g_lo) / np.log(step))) + 1
    return g_hi / step ** np.arange(n)[::-1]


def choose_level(levels, gsd_needed):
    """Index of the finest level with GSD >= gsd_needed (the coarsest level if none is coarse enough)."""
    return np.minimum(np.searchsorted(levels, np.asarray(gsd_needed) * (1 - 1e-9)), len(levels) - 1)


# ---------------------------------------------------------------- satellite grid

def tile_centres(lo, hi, side, stride):
    """Centres of tiles of `side` metres stepping by `stride` from lo, plus one tile flush with hi."""
    if hi - lo <= side:
        return np.array([(lo + hi) / 2])
    starts = np.arange(lo, hi - side, stride)
    if hi - side - starts[-1] > 1e-6:
        starts = np.append(starts, hi - side)
    return starts + side / 2


class SatelliteGrid:
    def __init__(self, tif, levels, tile_px=256, overlap=0.5, rgb_bands=None, percentiles=(2, 98)):
        self.src = rasterio.open(tif)
        self.levels = np.asarray(levels, float)
        self.tile_px, self.overlap, self.percentiles = tile_px, overlap, percentiles
        interp = [ci.name for ci in self.src.colorinterp]
        self.bands = list(rgb_bands) if rgb_bands else [interp.index(c) + 1 for c in ("red", "green", "blue")]
        self._stretch = None

    def tile_side_m(self, k):
        return self.tile_px * self.levels[k]

    def tiles(self, k):
        """Tile table of level k: id, row (0 = north), col (0 = west), centre and bounds in map metres."""
        side = self.tile_side_m(k)
        b = self.src.bounds
        Es = tile_centres(b.left, b.right, side, side * (1 - self.overlap))
        Ns = tile_centres(b.bottom, b.top, side, side * (1 - self.overlap))[::-1]
        r, c = np.meshgrid(np.arange(len(Ns)), np.arange(len(Es)), indexing="ij")
        E, N = Es[c.ravel()], Ns[r.ravel()]
        return pd.DataFrame({"tile_id": np.arange(E.size), "row": r.ravel(), "col": c.ravel(),
                             "centre_E": E, "centre_N": N, "left": E - side / 2, "right": E + side / 2,
                             "bottom": N - side / 2, "top": N + side / 2})

    def best_tile(self, k, left, bottom, right, top, tiles=None):
        """Tile of level k that covers the most of the box; returns (tile row, covered fraction of the box)."""
        t = self.tiles(k) if tiles is None else tiles
        w = np.clip(np.minimum(t.right, right) - np.maximum(t.left, left), 0, None)
        h = np.clip(np.minimum(t.top, top) - np.maximum(t.bottom, bottom), 0, None)
        frac = (w * h) / ((right - left) * (top - bottom))
        i = int(np.argmax(frac.values))
        return t.iloc[i], float(frac.iloc[i])

    def stretch(self, sample_step=32):
        """Scene-wide per-band 2nd/98th percentile (sampled at 1/sample_step resolution), shared by all tiles."""
        if self._stretch is None:
            s = self.src.read(self.bands, out_shape=(3, self.src.height // sample_step, self.src.width // sample_step),
                              resampling=Resampling.average)
            valid = np.any(s != 0, axis=0)
            self._stretch = ([float(np.percentile(b[valid], self.percentiles[0])) for b in s],
                             [float(np.percentile(b[valid], self.percentiles[1])) for b in s])
        return self._stretch

    def read(self, centre_E, centre_N, side_m, px):
        """North-up RGB uint8 image px x px covering side_m metres around a centre (area-averaged)."""
        low, high = self.stretch()
        win = from_bounds(centre_E - side_m / 2, centre_N - side_m / 2, centre_E + side_m / 2,
                          centre_N + side_m / 2, self.src.transform)
        raw = self.src.read(self.bands, window=win, out_shape=(3, px, px), resampling=Resampling.average,
                            boundless=True, fill_value=0).astype(np.float32)
        valid = np.any(raw != 0, axis=0)
        rgb = np.stack([np.clip((raw[i] - low[i]) / (high[i] - low[i]) * 255, 0, 255) for i in range(3)], axis=2)
        rgb = rgb.astype(np.uint8)
        rgb[~valid] = 0
        return rgb, float(valid.mean())

    def read_tile(self, k, tile):
        return self.read(tile.centre_E, tile.centre_N, self.tile_side_m(k), self.tile_px)


# ---------------------------------------------------------------- sub-commands

def cmd_levels(args):
    meta = pd.read_csv(args.metadata or args.images / "metadata.csv")
    dem = None if str(args.dem).lower() == "none" or not args.dem.exists() else args.dem
    recs = []
    for row in meta.itertuples(index=False):
        res = qip.preprocess(row, args.images / row.filename, dem, args.agl_m)
        sq = query_square(res)
        recs.append({"filename": row.filename, "alt": row.alt, "agl_m": res["meta"]["agl_m"],
                     "north_up_gsd_m": res["meta"]["north_up"]["gsd_m_per_px"],
                     "square_centre_N_m": sq["centre_N_m"], "square_centre_E_m": sq["centre_E_m"],
                     "square_side_m": sq["side_m"], "gsd_needed": sq["side_m"] / args.tile_px})
        print(f"{row.filename}: square {sq['side_m']:.0f} m, needs {recs[-1]['gsd_needed']:.3f} m/px", flush=True)
    frames = pd.DataFrame(recs)
    levels = np.sort(np.array(args.gsd, float)) if args.gsd else level_ladder(frames.gsd_needed, args.step)
    frames["level"] = choose_level(levels, frames.gsd_needed)
    frames["level_gsd_m"] = levels[frames.level]
    frames["fill"] = frames.gsd_needed / frames.level_gsd_m  # query square width / tile width
    args.out.mkdir(parents=True, exist_ok=True)
    cfg = {"gsd_m": [float(g) for g in levels], "tile_px": args.tile_px, "step": args.step,
           "metadata": str(args.metadata or args.images / "metadata.csv"), "dem": str(dem),
           "agl_m": args.agl_m}
    (args.out / "levels.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    frames.to_csv(args.out / "frames.csv", index=False)
    for k, g in enumerate(levels):
        f = frames[frames.level == k]
        print(f"L{k}: {g:6.3f} m/px  tile {args.tile_px * g:7.1f} m  frames {len(f):4d}"
              + (f"  alt {f.alt.min():.0f}-{f.alt.max():.0f} m  fill {f.fill.min():.2f}-{f.fill.max():.2f}"
                 if len(f) else ""))
    print(f"Wrote {args.out / 'levels.json'} and {args.out / 'frames.csv'}")


def cmd_grid(args):
    cfg = json.loads((args.out / "levels.json").read_text(encoding="utf-8"))
    grid = SatelliteGrid(args.tif, cfg["gsd_m"], cfg["tile_px"], args.overlap, args.rgb_bands)
    summary = []
    for k, g in enumerate(grid.levels):
        t = grid.tiles(k)
        if args.valid_fraction:
            t["valid_fraction"] = [grid.read(r.centre_E, r.centre_N, grid.tile_side_m(k), 32)[1]
                                   for r in t.itertuples()]
        t.to_csv(args.out / f"grid_L{k}.csv", index=False)
        side = grid.tile_side_m(k)
        summary.append({"level": k, "gsd_m": float(g), "tile_side_m": side, "stride_m": side * (1 - args.overlap),
                        "rows": int(t.row.max() + 1), "cols": int(t.col.max() + 1), "tiles": len(t)})
        print(f"L{k}: {g:.3f} m/px  tile {side:.0f} m  stride {side * (1 - args.overlap):.0f} m  "
              f"{summary[-1]['rows']} x {summary[-1]['cols']} = {len(t)} tiles", flush=True)
    info = {"tif": str(args.tif), "crs": grid.src.crs.to_string(), "bounds": list(grid.src.bounds),
            "bands": grid.bands, "overlap": args.overlap, "levels": summary}
    (args.out / "grid.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"Wrote {len(summary)} grids to {args.out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("levels", help="Per-frame query square and the GSD ladder.")
    p.add_argument("--images", type=Path, default=Path("data-reference/d1/images"))
    p.add_argument("--metadata", type=Path, help="Default: <images>/metadata.csv")
    p.add_argument("--dem", type=Path, default=Path("data-reference/small_sat_area/dem_copernicus_glo30.tif"),
                   help="DEM for the AGL estimate; 'none' uses alt as AGL.")
    p.add_argument("--agl-m", type=float, help="Fixed AGL for every frame (testing only).")
    p.add_argument("--tile-px", type=int, default=256)
    p.add_argument("--step", type=float, default=2 ** 0.5, help="Ratio between neighbouring level GSDs.")
    p.add_argument("--gsd", type=float, nargs="+", help="Explicit level GSDs (m/px) instead of the ladder.")
    p.add_argument("--out", type=Path, default=Path("artifacts/option-b"))
    p.set_defaults(func=cmd_levels)

    p = sub.add_parser("grid", help="Tile layout of every level over the satellite map.")
    p.add_argument("--tif", type=Path, default=Path("data-reference/small_sat_area/PNEO3_acq20260114_dela3b31007.tif"))
    p.add_argument("--rgb-bands", type=int, nargs=3, metavar=("R", "G", "B"))
    p.add_argument("--overlap", type=float, default=0.5)
    p.add_argument("--valid-fraction", action="store_true", help="Also record each tile's share of map data (slower).")
    p.add_argument("--out", type=Path, default=Path("artifacts/option-b"))
    p.set_defaults(func=cmd_grid)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
