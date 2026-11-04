"""Convert the satellite GeoTIFF into the (bands, H, W) uint16 .npy that tilebench.py reads (laptop only).

Reads the GeoTIFF in row windows and writes straight into a memmapped .npy, so the raw array is
never held in RAM. Writes meta.json next to it: GSD, transform, CRS, valid area, per-band max,
whether the bands' zero masks coincide, and the .npy's sha256 (to check the copy on the Jetson).

Usage (from the repo root):
  .venv/bin/python -I tile-compression/bench/extract_bands.py \
      ../jetorin/refdata/reference/dahiser/small_sat_area/PNEO3_acq20260114_dela3b31007.tif \
      tile-compression/data
"""
import argparse
import hashlib
import json
import os

import numpy as np


def sha256(path, chunk=64 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("tif")
    ap.add_argument("out_dir")
    ap.add_argument("--name", default="pneo_6band.npy")
    ap.add_argument("--rows", type=int, default=512, help="rows per read window")
    a = ap.parse_args()

    import rasterio
    from rasterio.windows import Window

    os.makedirs(a.out_dir, exist_ok=True)
    out = os.path.join(a.out_dir, a.name)
    # EMPTY_DIR: don't probe sidecar files (the scene ships an ArcGIS .pyrx that GDAL can't read).
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"), rasterio.open(a.tif) as ds:
        if any(d != "uint16" for d in ds.dtypes):
            raise SystemExit(f"expected uint16 bands, got {ds.dtypes}")
        c, h, w = ds.count, ds.height, ds.width
        arr = np.lib.format.open_memmap(out, mode="w+", dtype=np.uint16, shape=(c, h, w))
        all_zero = some_zero = 0
        band_max = np.zeros(c, dtype=np.int64)
        for y in range(0, h, a.rows):
            n = min(a.rows, h - y)
            block = ds.read(window=Window(0, y, w, n))
            arr[:, y:y + n] = block
            z = block == 0
            all_zero += int(z.all(0).sum())
            some_zero += int(z.any(0).sum())
            band_max = np.maximum(band_max, block.reshape(c, -1).max(1))
            print(f"\r{y + n}/{h} rows", end="", flush=True)
        print()
        arr.flush()
        del arr
        gsd_x, gsd_y = ds.res
        if abs(gsd_x - gsd_y) > 1e-9:
            raise SystemExit(f"non-square pixels {ds.res}")
        meta = {
            "source": os.path.abspath(a.tif), "file": a.name, "shape": [c, h, w], "dtype": "uint16",
            "gsd": gsd_x, "crs": str(ds.crs), "transform": list(ds.transform)[:6],
            "nodata": 0,  # declared in the scene's .aux sidecar, which EMPTY_DIR skips; tilebench treats 0 as nodata
            "valid_px": h * w - all_zero, "valid_km2": (h * w - all_zero) * gsd_x * gsd_x / 1e6,
            "bbox_km2": h * w * gsd_x * gsd_x / 1e6,
            # pixels where some but not all bands are 0; 0 means one nodata mask serves every band
            "partial_zero_px": some_zero - all_zero,
            "band_max": band_max.tolist(),
        }
    meta["npy_bytes"] = os.path.getsize(out)
    print("sha256 ...", flush=True)
    meta["sha256"] = sha256(out)
    with open(os.path.join(a.out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
