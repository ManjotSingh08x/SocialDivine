"""Restore missing shortlist PNGs from the original maps and saved tile indices."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

import ref2_patch_retrieval as base


def restore_tiles(source, candidates, data_root, output):
    pool = pd.read_csv(candidates)
    tiles = pd.read_csv(source / "tiles.csv")
    selected = tiles.loc[pool.tile_index.drop_duplicates().astype(int)]
    if not np.array_equal(tiles.loc[pool.tile_index.astype(int), "file"].to_numpy(), pool.file.to_numpy()):
        raise ValueError("Shortlist tile indices do not match the saved tile table")
    selected = selected[[not (source / "tiles" / name).is_file() and not (output / name).is_file()
                         for name in selected.file]]
    if selected.empty:
        return

    import rasterio
    from PIL import Image
    from rasterio.enums import ColorInterp, Resampling
    from rasterio.windows import Window, bounds

    script = Path(__file__).resolve().parents[2] / "pipeline/offline_grid_setup/prepare_reference.py"
    spec = importlib.util.spec_from_file_location("ref2_tile_render", script)
    tiler = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tiler)
    origin = source
    info = source / "reference_source.json"
    if info.exists():
        provenance = json.loads(info.read_text(encoding="utf-8"))
        origin, overlap = Path(provenance["source"]), int(provenance["overlap"])
    else:
        overlap = int(json.loads((origin / "experiment.json").read_text(encoding="utf-8"))["overlap"])
    maps = {product: (path, member) for product, path, member in base.discover_maps(data_root)}
    for product, group in selected.groupby(selected["product"].astype(str)):
        path, member = maps[product]
        raster = base.materialize_map(product, path, member, origin / "maps")
        print(f"Restoring {len(group)} shortlisted tiles from PAN {product}", flush=True)
        with rasterio.open(raster) as src:
            bands = tiler.pick_bands(src, None)
            alpha_idx = next((i + 1 for i, c in enumerate(src.colorinterp) if c == ColorInterp.alpha), None)
            mode = "none" if src.dtypes[0] == "uint8" else "percentile"
            stamp = origin / "tiles" / product / "run_info.json"
            if stamp.is_file():
                settings = json.loads(stamp.read_text(encoding="utf-8"))
                stretch = settings["stretch_ranges_per_band_RGB"]
            else:
                stretch = tiler.compute_stretch(src, bands, src.nodata, mode, 2, 98)
            res_x, res_y = src.res
            for row in group.sort_values(["row", "col"]).itertuples(index=False):
                side = int(row.tile_px)
                tw, th = side * row.gsd / res_x, side * row.gsd / res_y
                x = row.col * ((side - overlap) * tw / side)
                y = row.row * ((side - overlap) * th / side)
                full = Window(x, y, tw, th)
                if str(src.crs) != row.crs or not np.allclose(
                        bounds(full, src.transform), [row.left, row.bottom, row.right, row.top],
                        atol=1e-5, rtol=0):
                    raise ValueError(f"Map or overlap differs from the original grid for {row.file}")
                w, h = min(x + tw, src.width) - x, min(y + th, src.height) - y
                out_w, out_h = max(1, round(w / tw * side)), max(1, round(h / th * side))
                win = Window(x, y, w, h)
                data = src.read(bands, window=win, out_shape=(3, out_h, out_w),
                                resampling=Resampling[row.resampling]).astype(np.float32)
                alpha = src.read(alpha_idx, window=win, out_shape=(out_h, out_w),
                                 resampling=Resampling.nearest) if alpha_idx else None
                valid = tiler.valid_mask(data, src.nodata, alpha)
                if abs(valid.sum() / side**2 - row.valid_fraction) > 5.1e-5:
                    raise ValueError(f"Rendered valid fraction differs from the saved grid for {row.file}")
                image = tiler.to_uint8(data, stretch)
                image[:, ~valid] = 0
                canvas = np.zeros((side, side, 3), dtype=np.uint8)
                canvas[:out_h, :out_w] = image.transpose(1, 2, 0)
                destination = output / row.file
                destination.parent.mkdir(parents=True, exist_ok=True)
                temp = destination.with_suffix(".png.tmp")
                Image.fromarray(canvas).save(temp, format="PNG")
                temp.replace(destination)
