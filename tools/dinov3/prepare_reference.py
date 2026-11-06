"""Prepare non-overlapping RGB patches from satellite rasters in data-reference.

Preparation only; never loads an encoder. Defaults: 256x256 native pixels,
strictly >95% non-black, finite, unmasked pixels, full windows only.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
import rasterio
from rasterio.enums import ColorInterp, Resampling
from rasterio.windows import Window


RASTER_SUFFIXES = {".tif", ".tiff", ".geotiff", ".jp2", ".img", ".ntf", ".nitf"}


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def valid_pixels(raw, masks):
    # A pixel is black only when ALL chosen RGB channels are zero.
    return np.any(raw != 0, axis=0) & np.all(np.isfinite(raw), axis=0) & np.all(masks > 0, axis=0)


def choose_bands(src, explicit):
    if explicit:
        if max(explicit) > src.count or len(set(explicit)) != 3 or min(explicit) < 1:
            raise ValueError(f"Invalid --rgb-bands for {src.name}: {explicit}")
        return explicit
    colours = list(src.colorinterp)
    if all(colour in colours for colour in (ColorInterp.red, ColorInterp.green, ColorInterp.blue)):
        return [colours.index(colour) + 1 for colour in (ColorInterp.red, ColorInterp.green, ColorInterp.blue)]
    raise ValueError(f"No tagged RGB order in {src.name}. Supply --rgb-bands R G B explicitly.")


def scene_stretch(src, bands, sample_side, percentiles):
    # Bounded, deterministic scene-wide sample; never independently stretch each patch.
    ratio = min(1, sample_side / max(src.width, src.height))
    shape = (3, max(1, round(src.height * ratio)), max(1, round(src.width * ratio)))
    sample = src.read(bands, out_shape=shape, resampling=Resampling.nearest)
    masks = src.read_masks(bands, out_shape=shape, resampling=Resampling.nearest)
    valid = valid_pixels(sample, masks)
    if not valid.any():
        raise ValueError(f"No valid RGB pixels in stretch sample for {src.name}.")
    if all(src.dtypes[band - 1] == "uint8" for band in bands):
        return np.zeros(3), np.full(3, 255.0), "uint8 identity"
    limits = np.percentile(sample[:, valid].astype(np.float32), percentiles, axis=1)
    low, high = limits
    if np.any(high <= low):
        raise ValueError(f"Degenerate scene stretch in {src.name}; choose different --percentiles.")
    return low, high, "scene-wide sampled percentile linear stretch to uint8"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data-reference"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/dinov3/reference-patches"))
    parser.add_argument("--patch-size", type=int, default=256)
    parser.add_argument("--min-valid-fraction", type=float, default=0.95, help="Strictly greater than this value.")
    parser.add_argument("--rgb-bands", type=int, nargs=3, metavar=("R", "G", "B"))
    parser.add_argument("--sample-side", type=int, default=2048)
    parser.add_argument("--percentiles", type=float, nargs=2, default=[2, 98])
    args = parser.parse_args()
    if args.patch_size <= 0 or not 0 <= args.min_valid_fraction < 1 or args.sample_side < 1:
        parser.error("Require positive patch/sample sizes and 0 <= min-valid-fraction < 1.")
    if not 0 <= args.percentiles[0] < args.percentiles[1] <= 100:
        parser.error("Require 0 <= lower percentile < upper percentile <= 100.")
    if not args.input.exists():
        parser.error(f"Missing input: {args.input}")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Choose a new empty output directory; partial runs must not be reused.")
    candidates = ([args.input] if args.input.is_file() else
                  sorted(path for path in args.input.rglob("*") if path.suffix.lower() in RASTER_SUFFIXES))
    # Exactly one satellite map is expected; rasters with < 3 bands (DEM/mono) are ignored.
    rgb_rasters = []
    for path in candidates:
        with rasterio.open(path) as probe:
            if probe.count >= 3:
                rgb_rasters.append(path)
            else:
                print(f"Ignoring {path}: fewer than 3 bands (DEM/mono).", flush=True)
    if len(rgb_rasters) != 1:
        parser.error(f"Expected exactly one satellite map (>= 3 bands) in input, found {len(rgb_rasters)}: "
                     f"{[str(p) for p in rgb_rasters]}. Point --input at the single map file.")
    source_path = rgb_rasters[0]
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "patches").mkdir()
    (args.output / "masks").mkdir()
    start = time.perf_counter()
    size = args.patch_size
    tiles = []
    kept = rejected = 0
    # Bound GDAL caching; read each full-width row strip once, not once per tile.
    with rasterio.Env(GDAL_CACHEMAX=512 * 1024**2), rasterio.open(source_path) as src, \
            (args.output / "patch_filter.csv").open("w", newline="", encoding="utf-8") as stream:
        if src.crs is None or src.transform.is_identity:
            raise ValueError(f"Missing usable affine georeferencing in {source_path}.")
        bands = choose_bands(src, args.rgb_bands)
        low, high, stretch = scene_stretch(src, bands, args.sample_side, args.percentiles)
        crs_wkt = src.crs.to_wkt()
        rows, cols = src.height // size, src.width // size
        # Kept because anything that later reads pixels from the GeoTIFF must reuse this exact uint8 conversion.
        source = {
            "file": str(source_path.resolve()), "crs_wkt": crs_wkt, "rgb_bands": bands,
            "stretch": stretch, "stretch_low": low.tolist(), "stretch_high": high.tolist(),
            "percentiles": args.percentiles, "sample_side": args.sample_side,
        }
        print(f"Source: {source_path}; RGB={bands}; full windows={rows * cols}", flush=True)
        writer = csv.DictWriter(stream, fieldnames=["row_off", "col_off", "valid_pixels",
                                                   "total_pixels", "valid_fraction", "accepted", "file"])
        writer.writeheader()
        for row in range(rows):
            row_off = row * size
            strip_window = Window(0, row_off, cols * size, size)
            strip = src.read(bands, window=strip_window)
            masks = src.read_masks(bands, window=strip_window)
            for col in range(cols):
                col_off = col * size
                raw = strip[:, :, col_off:col_off + size]
                valid = valid_pixels(raw, masks[:, :, col_off:col_off + size])
                count = int(valid.sum())
                fraction = count / (size * size)
                accepted = fraction > args.min_valid_fraction
                filename = f"patches/r{row:05d}_c{col:05d}.png" if accepted else ""
                writer.writerow({"row_off": row_off, "col_off": col_off, "valid_pixels": count,
                                 "total_pixels": size * size, "valid_fraction": fraction,
                                 "accepted": accepted, "file": filename})
                if not accepted:
                    rejected += 1
                    continue
                safe = np.where(valid[None], raw, 0).astype(np.float32)
                scaled = np.clip((safe - low[:, None, None]) /
                                 (high - low)[:, None, None], 0, 1)
                rgb = np.rint(scaled * 255).astype(np.uint8)
                rgb[:, ~valid] = 0
                Image.fromarray(rgb.transpose(1, 2, 0)).save(args.output / filename)
                mask_file = "masks/" + Path(filename).name
                Image.fromarray(valid.astype(np.uint8) * 255).save(args.output / mask_file)
                transform = src.window_transform(Window(col_off, row_off, size, size))
                kept += 1
                tiles.append({
                    "file": filename, "sha256": sha256(args.output / filename),
                    "source_window": {"col_off": col_off, "row_off": row_off, "width": size, "height": size},
                    "width": size, "height": size, "valid_pixels": count,
                    "valid_fraction": fraction, "valid_mask": mask_file,
                    "valid_mask_sha256": sha256(args.output / mask_file),
                    "crs_wkt": crs_wkt, "pixel_to_map_corner": list(transform)[:6],
                })
            print(f"  strip {row + 1}/{rows}: kept={kept}, rejected={rejected}", flush=True)
    manifest = {
        "kind": "local_reference_patches", "source": source,
        "patch_size": args.patch_size, "stride": args.patch_size,
        "min_valid_fraction_exclusive": args.min_valid_fraction,
        "validity_rule": "raw RGB: any channel nonzero, all channels finite, all RGB GDAL masks valid",
        "validity_before_uint8_conversion": True, "edge_policy": "discard incomplete right/bottom windows",
        "tiles": tiles,
        "preparation_script_sha256": sha256(Path(__file__)),
    }
    manifest["preparation_seconds"] = time.perf_counter() - start
    manifest["summary"] = {"full_windows": rows * cols, "kept": kept, "rejected": rejected}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (args.output / "preparation_summary.json").write_text(
        json.dumps({**manifest["summary"], "preparation_seconds": manifest["preparation_seconds"]}, indent=2), encoding="utf-8")
    if not manifest["tiles"]:
        raise RuntimeError("No patches passed the strict valid-pixel threshold.")
    (args.output / "COMPLETE").write_text("Preparation finished.\n", encoding="utf-8")
    print(f"Finished: {manifest['summary']}; output={args.output}")


if __name__ == "__main__":
    main()
