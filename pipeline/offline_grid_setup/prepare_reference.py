#!/usr/bin/env python3
"""
Tile a satellite GeoTIFF into 256x256 RGB PNGs, at one or several GSDs.

Output (all in one folder):
  gsd_<value>_tile_rRRRR_cCCCC.png   e.g. gsd_0.6_tile_r0001_c0073.png
  tiles.csv                          one row per tile, with metadata
  run_info.json                      source info, bands used, stretch ranges, counts

Install:  pip install rasterio numpy pillow

Examples:
  python prepare_reference.py scene.tif out/ --gsd 0.3 0.6 1.2 1.5 --min-valid 0.95
  python prepare_reference.py scene.tif out/                         # native GSD only
  python prepare_reference.py scene.tif out/ --bands 3 2 1 --gsd 0.6
  python prepare_reference.py scene.tif out/ --levels levels.json   # sqrt(2) ladder from gsd_ladder.py
"""
import argparse
import csv
import json
import math
import os
import sys

import numpy as np
import rasterio
from rasterio.enums import ColorInterp, Resampling
from rasterio.warp import transform as warp_transform
from rasterio.windows import Window, bounds as win_bounds
from PIL import Image


def pick_bands(src, user_bands):
    """Return 1-based [R, G, B] band indexes."""
    if user_bands:
        return list(user_bands)

    ci = {c: i + 1 for i, c in enumerate(src.colorinterp)}
    if all(c in ci for c in (ColorInterp.red, ColorInterp.green, ColorInterp.blue)):
        return [ci[ColorInterp.red], ci[ColorInterp.green], ci[ColorInterp.blue]]

    names = [(d or "").lower() for d in src.descriptions]

    def find(*keys):
        for i, n in enumerate(names):
            if any(k == n or k in n for k in keys):
                return i + 1
        return None

    r, g, b = find("red", "b04"), find("green", "b03"), find("blue", "b02")
    if r and g and b:
        return [r, g, b]

    if src.count >= 3:
        print("WARNING: no RGB metadata found, assuming bands 1,2,3 = R,G,B. "
              "Check a tile; if colours look wrong pass --bands (e.g. --bands 3 2 1).")
        return [1, 2, 3]
    if src.count == 1:
        print("Single-band image -> replicating to grey RGB.")
        return [1, 1, 1]
    sys.exit(f"Cannot infer RGB from a {src.count}-band file; use --bands.")


def valid_mask(arr, nodata, alpha=None):
    """arr: (3,H,W). True where the pixel holds data."""
    if alpha is not None:
        return alpha > 0
    if nodata is not None and not np.isnan(nodata):
        return np.any(arr != nodata, axis=0)
    if nodata is not None and np.isnan(nodata):
        return ~np.any(np.isnan(arr), axis=0)
    return np.any(arr != 0, axis=0)


def compute_stretch(src, bands, nodata, mode, pmin, pmax):
    """Global per-band (lo, hi), computed once and reused for every GSD."""
    if mode == "none":
        return None
    scale = min(1.0, 4096 / max(src.width, src.height))
    out_h, out_w = max(1, int(src.height * scale)), max(1, int(src.width * scale))
    small = src.read(bands, out_shape=(3, out_h, out_w),
                     resampling=Resampling.nearest).astype("float64")
    m = valid_mask(small, nodata)
    if not m.any():
        sys.exit("No valid pixels found in the raster.")
    lohi = []
    for c in range(3):
        v = small[c][m]
        v = v[np.isfinite(v)]
        if mode == "minmax":
            lo, hi = v.min(), v.max()
        else:
            lo, hi = np.percentile(v, [pmin, pmax])
        if hi <= lo:
            hi = lo + 1
        lohi.append((float(lo), float(hi)))
    return lohi


def to_uint8(arr, lohi):
    if lohi is None:
        return np.clip(arr, 0, 255).astype("uint8")
    out = np.empty(arr.shape, dtype="uint8")
    for c, (lo, hi) in enumerate(lohi):
        x = (arr[c].astype("float32") - lo) / (hi - lo)
        out[c] = (np.clip(x, 0, 1) * 255 + 0.5).astype("uint8")
    return out


CSV_COLUMNS = [
    "file", "gsd", "row", "col",
    "src_col_off", "src_row_off", "src_w_px", "src_h_px",
    "left", "bottom", "right", "top",
    "center_x", "center_y", "center_lon", "center_lat",
    "tile_px", "tile_ground_w", "tile_ground_h",
    "valid_fraction", "resampling", "crs", "source_file",
]


def tile_at_gsd(src, a, bands, nodata, alpha_idx, lohi, gsd, label, resamp, writer):
    T = a.tile
    step = T - a.overlap
    res_x, res_y = src.res

    # how many source pixels one tile spans along each axis
    src_tw, src_th = T * gsd / res_x, T * gsd / res_y
    step_w, step_h = step * src_tw / T, step * src_th / T
    n_cols = max(1, math.ceil((src.width - 1e-6) / step_w))
    n_rows = max(1, math.ceil((src.height - 1e-6) / step_h))
    print(f"\n[GSD {label}] one tile = {src_tw:.1f} x {src_th:.1f} source px "
          f"= {T * gsd:.2f} x {T * gsd:.2f} ground units; grid {n_cols} x {n_rows}")

    crs_str = src.crs.to_string() if src.crs else ""
    saved = skipped = 0
    for r in range(n_rows):
        row_off = r * step_h
        for c in range(n_cols):
            col_off = c * step_w
            x0, y0 = col_off, row_off
            x1, y1 = min(col_off + src_tw, src.width), min(row_off + src_th, src.height)
            w_src, h_src = x1 - x0, y1 - y0
            out_w = max(1, int(round(w_src / src_tw * T)))
            out_h = max(1, int(round(h_src / src_th * T)))
            win = Window(x0, y0, w_src, h_src)

            data = src.read(bands, window=win, out_shape=(3, out_h, out_w),
                            resampling=resamp).astype("float32")
            alpha = None
            if alpha_idx:
                alpha = src.read(alpha_idx, window=win, out_shape=(out_h, out_w),
                                 resampling=Resampling.nearest)

            m = valid_mask(data, nodata, alpha)
            frac = m.sum() / (T * T)  # relative to a full tile
            if m.sum() == 0 or frac <= a.min_valid:
                skipped += 1
                continue

            img = to_uint8(data, lohi)
            img[:, ~m] = 0
            canvas = np.zeros((3, T, T), dtype="uint8")
            canvas[:, :out_h, :out_w] = img
            name = f"gsd_{label}_{a.prefix}_r{r:04d}_c{c:04d}.png"
            Image.fromarray(np.transpose(canvas, (1, 2, 0)), "RGB").save(os.path.join(a.outdir, name))
            mask_column = {}
            if a.write_valid_masks:
                mask = np.zeros((T, T), dtype=np.uint8)
                mask[:out_h, :out_w] = m.astype(np.uint8) * 255
                mask_file = f"valid_masks/{name}"
                Image.fromarray(mask).save(os.path.join(a.outdir, mask_file))
                mask_column["mask_file"] = mask_file

            left, bottom, right, top = win_bounds(Window(col_off, row_off, src_tw, src_th), src.transform)
            cx, cy = (left + right) / 2, (bottom + top) / 2
            lon = lat = ""
            if src.crs:
                try:
                    xs, ys = warp_transform(src.crs, "EPSG:4326", [cx], [cy])
                    lon, lat = round(xs[0], 8), round(ys[0], 8)
                except Exception:
                    pass
            writer.writerow({
                "file": name, "gsd": label, "row": r, "col": c,
                "src_col_off": int(round(col_off)), "src_row_off": int(round(row_off)),
                "src_w_px": round(src_tw, 3), "src_h_px": round(src_th, 3),
                "left": round(left, 6), "bottom": round(bottom, 6),
                "right": round(right, 6), "top": round(top, 6),
                "center_x": round(cx, 6), "center_y": round(cy, 6),
                "center_lon": lon, "center_lat": lat,
                "tile_px": T, "tile_ground_w": round(T * gsd, 4), "tile_ground_h": round(T * gsd, 4),
                "valid_fraction": round(float(frac), 4),
                "resampling": a.resampling, "crs": crs_str,
                "source_file": os.path.basename(a.input),
                **mask_column,
            })
            saved += 1
        if (r + 1) % 10 == 0:
            print(f"  [GSD {label}] row {r + 1}/{n_rows} done, {saved} tiles saved")
    print(f"[GSD {label}] saved {saved}, skipped {skipped}")
    return {"gsd": label, "grid_cols": n_cols, "grid_rows": n_rows, "saved": saved, "skipped": skipped}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="path to the .tif file (not a folder)")
    ap.add_argument("outdir")
    ap.add_argument("--tile", type=int, default=256, help="tile size in output pixels (default 256)")
    ap.add_argument("--overlap", type=int, default=0, help="overlap in output pixels (default 0)")
    ap.add_argument("--bands", type=int, nargs=3, metavar=("R", "G", "B"),
                    help="1-based band indexes for R G B (default: auto-detect)")
    ap.add_argument("--gsd", type=float, nargs="+", default=None,
                    help="one or more target GSDs in CRS units/pixel (metres for UTM), e.g. --gsd 0.3 0.6 1.2 1.5. "
                         "Default: native resolution only")
    ap.add_argument("--levels", default=None,
                    help="levels.json from gsd_ladder.py (sqrt(2) ladder); its gsd_m list replaces --gsd")
    ap.add_argument("--stretch", choices=["percentile", "minmax", "none"], default=None,
                    help="8-bit scaling. Default: none for uint8 input, percentile otherwise")
    ap.add_argument("--pmin", type=float, default=2.0)
    ap.add_argument("--pmax", type=float, default=98.0)
    ap.add_argument("--min-valid", type=float, default=0.0,
                    help="keep only tiles whose valid-pixel fraction is > this (e.g. 0.95). Default 0 = drop only empty tiles")
    ap.add_argument("--resampling", choices=["nearest", "bilinear", "cubic", "average"], default="average")
    ap.add_argument("--prefix", default="tile")
    ap.add_argument("--write-valid-masks", action="store_true",
                    help="Save aligned validity masks and include mask_file in tiles.csv")
    a = ap.parse_args()

    if a.levels:
        if a.gsd:
            sys.exit("Pass either --gsd or --levels, not both.")
        with open(a.levels) as f:
            a.gsd = sorted(float(g) for g in json.load(f)["gsd_m"])
        print(f"Levels from {a.levels}: {', '.join(f'{g:g}' for g in a.gsd)}")
    if os.path.isdir(a.input):
        sys.exit(f"{a.input} is a folder. Pass the path of the .tif file itself.")
    if a.overlap >= a.tile:
        sys.exit("--overlap must be smaller than --tile")
    os.makedirs(a.outdir, exist_ok=True)
    if a.write_valid_masks:
        os.makedirs(os.path.join(a.outdir, "valid_masks"), exist_ok=True)
    resamp = getattr(Resampling, a.resampling)

    with rasterio.open(a.input) as src:
        bands = pick_bands(src, a.bands)
        res_x, res_y = src.res
        nodata = src.nodata
        alpha_idx = next((i + 1 for i, c in enumerate(src.colorinterp) if c == ColorInterp.alpha), None)

        print(f"Size: {src.width}x{src.height}px, {src.count} bands, dtype {src.dtypes[0]}")
        print(f"CRS: {src.crs}  native pixel size: {res_x:.6g} x {res_y:.6g}")
        print(f"Using bands R,G,B = {bands}   nodata = {nodata}")

        if src.crs is not None and src.crs.is_geographic and a.gsd:
            print("NOTE: CRS is geographic (degrees), so --gsd values are in DEGREES per pixel. "
                  "For metre GSDs, reproject to UTM first (gdalwarp -t_srs EPSG:326xx).")

        mode = a.stretch or ("none" if src.dtypes[0] == "uint8" else "percentile")
        lohi = compute_stretch(src, bands, nodata, mode, a.pmin, a.pmax)
        print(f"Scaling: {mode}" + (f"  per-band ranges {[(round(x, 1), round(y, 1)) for x, y in lohi]}" if lohi else ""))

        if a.gsd:
            jobs = [(g, f"{g:g}") for g in a.gsd]
            if min(a.gsd) < min(res_x, res_y) - 1e-9:
                print(f"NOTE: a requested GSD is finer than the native {min(res_x, res_y):g}; "
                      "those tiles are upsampled and contain no extra detail.")
        else:
            jobs = [(res_x, f"{res_x:g}")]

        summary = []
        with open(os.path.join(a.outdir, "tiles.csv"), "w", newline="") as f:
            fields = [*CSV_COLUMNS, "mask_file"] if a.write_valid_masks else CSV_COLUMNS
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for gsd, label in jobs:
                summary.append(tile_at_gsd(src, a, bands, nodata, alpha_idx, lohi, gsd, label, resamp, writer))

        info = {
            "source_file": os.path.basename(a.input),
            "source_size_px": [src.width, src.height],
            "source_band_count": src.count, "source_dtype": src.dtypes[0],
            "crs": src.crs.to_string() if src.crs else None,
            "native_pixel_size": [res_x, res_y],
            "rgb_bands_used": bands, "nodata": nodata,
            "stretch_mode": mode,
            "stretch_ranges_per_band_RGB": lohi,
            "tile_px": a.tile, "overlap_px": a.overlap,
            "min_valid_fraction": a.min_valid, "resampling": a.resampling,
            "per_gsd": summary,
        }
        with open(os.path.join(a.outdir, "run_info.json"), "w") as f:
            json.dump(info, f, indent=2)

    print(f"\nDone -> {a.outdir}  (tiles.csv, run_info.json)")


if __name__ == "__main__":
    main()
