"""Prepare non-overlapping RGB patches from satellite rasters in data-reference.

Preparation only; never loads an encoder. Defaults: 256x256 native pixels,
strictly >95% non-black, finite, unmasked pixels, full windows only.
"""

import argparse
import csv
from datetime import datetime, timezone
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
    if not candidates:
        parser.error("No satellite raster files found in input.")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "patches").mkdir()
    (args.output / "masks").mkdir()
    manifest = {
        "kind": "local_reference_patches", "source_root": str(args.input.resolve()),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "patch_size": args.patch_size, "stride": args.patch_size,
        "min_valid_fraction_exclusive": args.min_valid_fraction,
        "validity_rule": "raw RGB: any channel nonzero, all channels finite, all RGB GDAL masks valid",
        "validity_before_uint8_conversion": True, "edge_policy": "discard incomplete right/bottom windows",
        "licence": "User-supplied reference imagery; retain supplier terms. Not declared public domain.",
        "sources": [], "skipped_sources": [], "tiles": [],
        "preparation_script_sha256": sha256(Path(__file__)),
    }
    start = time.perf_counter()
    size = args.patch_size
    with (args.output / "patch_filter.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["source", "row_off", "col_off", "valid_pixels",
                                                   "total_pixels", "valid_fraction", "accepted", "file"])
        writer.writeheader()
        # Bound GDAL caching; read each full-width row strip once, not once per tile.
        with rasterio.Env(GDAL_CACHEMAX=512 * 1024**2):
            for source_path in candidates:
                with rasterio.open(source_path) as src:
                    if src.count < 3:
                        manifest["skipped_sources"].append({"file": str(source_path), "reason": "fewer than 3 bands (DEM/mono)"})
                        continue
                    if src.crs is None or src.transform.is_identity:
                        raise ValueError(f"Missing usable affine georeferencing in {source_path}.")
                    bands = choose_bands(src, args.rgb_bands)
                    low, high, stretch = scene_stretch(src, bands, args.sample_side, args.percentiles)
                    source_index = len(manifest["sources"])
                    rows, cols = src.height // size, src.width // size
                    source_info = {
                        "file": str(source_path.resolve()), "file_size_bytes": source_path.stat().st_size,
                        "file_mtime_ns": source_path.stat().st_mtime_ns,
                        "width": src.width, "height": src.height, "band_count": src.count,
                        "rgb_bands": bands, "rgb_dtypes": [src.dtypes[b - 1] for b in bands],
                        "colorinterp": [colour.name for colour in src.colorinterp],
                        "nodata": [str(src.nodatavals[b - 1]) for b in bands],
                        "crs_wkt": src.crs.to_wkt(), "transform": list(src.transform)[:6],
                        "stretch": stretch, "stretch_low": low.tolist(), "stretch_high": high.tolist(),
                        "sample_side": args.sample_side, "percentiles": args.percentiles,
                        "full_windows": rows * cols, "kept": 0, "rejected": 0,
                        "discarded_right_pixels": src.width % size,
                        "discarded_bottom_pixels": src.height % size,
                    }
                    manifest["sources"].append(source_info)
                    print(f"Source: {source_path}; RGB={bands}; full windows={rows * cols}", flush=True)
                    if not rows or not cols:
                        continue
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
                            filename = f"patches/s{source_index:03d}_r{row:05d}_c{col:05d}.png" if accepted else ""
                            writer.writerow({"source": str(source_path), "row_off": row_off,
                                             "col_off": col_off, "valid_pixels": count,
                                             "total_pixels": size * size, "valid_fraction": fraction,
                                             "accepted": accepted, "file": filename})
                            if not accepted:
                                source_info["rejected"] += 1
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
                            source_info["kept"] += 1
                            manifest["tiles"].append({
                                "file": filename, "sha256": sha256(args.output / filename),
                                "area": source_path.stem, "source_index": source_index,
                                "source_window": {"col_off": col_off, "row_off": row_off, "width": size, "height": size},
                                "width": size, "height": size, "valid_pixels": count,
                                "valid_fraction": fraction, "valid_mask": mask_file,
                                "valid_mask_sha256": sha256(args.output / mask_file),
                                "crs_wkt": src.crs.to_wkt(), "pixel_to_map_corner": list(transform)[:6],
                            })
                        print(f"  strip {row + 1}/{rows}: kept={source_info['kept']}, rejected={source_info['rejected']}", flush=True)
                    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    manifest["preparation_seconds"] = time.perf_counter() - start
    manifest["summary"] = {
        "full_windows": sum(src["full_windows"] for src in manifest["sources"]),
        "kept": len(manifest["tiles"]),
        "rejected": sum(src["rejected"] for src in manifest["sources"]),
        "skipped_sources": len(manifest["skipped_sources"]),
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (args.output / "preparation_summary.json").write_text(
        json.dumps({**manifest["summary"], "preparation_seconds": manifest["preparation_seconds"]}, indent=2), encoding="utf-8")
    if not manifest["tiles"]:
        raise RuntimeError("No patches passed the strict valid-pixel threshold.")
    (args.output / "COMPLETE").write_text("Preparation finished.\n", encoding="utf-8")
    print(f"Finished: {manifest['summary']}; output={args.output}")


if __name__ == "__main__":
    main()
