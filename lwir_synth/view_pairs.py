"""Show co-registered EO (NAIP) / synthetic LWIR patches from the translated maps.

Memory-safe for a laptop: every read is a georeferenced window decimated to at most --max-px
on a side (GDAL serves it from the overviews), and the GDAL cache is capped by the config.
Peak memory is a few tens of MB regardless of AOI size.

    python -m lwir_synth.view_pairs --config lwir_synth/configs/naip_thermalgen.yaml \
        --aoi ca_temecula --n 6 --size-m 512 --save pairs.png
    python -m lwir_synth.view_pairs --config ... --aoi ca_temecula --overview   # whole AOI
"""

import argparse
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import from_bounds

from .common import eo_path, ir_dir, load_config, select_aois


def read_box(src, box, bands, max_px):
    """Read a (W, S, E, N) box at <= max_px per side; pixels outside the raster are 0."""
    w, s, e, n = box
    px = max(1, min(max_px, int(round((e - w) / src.res[0]))))
    win = from_bounds(w, s, e, n, src.transform)
    return src.read(bands, window=win, out_shape=(len(bands), px, px), boundless=True,
                    fill_value=0, resampling=Resampling.average)


def stretch(a, valid):
    if not valid.any():
        return np.zeros(a.shape, np.float32)
    lo, hi = np.percentile(a[valid], [1, 99])
    return np.clip((a.astype(np.float32) - lo) / max(hi - lo, 1e-6), 0, 1) * valid


def ir_sources(cfg, model_id, aoi_id, styles):
    out = {}
    for st in styles:
        p = ir_dir(cfg, model_id, st, aoi_id) / "lwir.tif"
        if not p.exists():
            p = p.with_name("lwir_bench.tif")
        if p.exists():
            out[st] = p
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--aoi", required=True)
    p.add_argument("--model", help="override thermalgen.hf_model (use 'stub' for stub runs)")
    p.add_argument("--style", nargs="*", help="styles to show (default: all found)")
    p.add_argument("--n", type=int, default=6, help="number of random patches")
    p.add_argument("--size-m", type=float, default=512, help="patch side in metres")
    p.add_argument("--centre", type=float, nargs=2, metavar=("E", "N"), action="append",
                   help="patch centre in the AOI's UTM metres (repeatable); overrides random")
    p.add_argument("--overview", action="store_true", help="show the whole AOI instead of patches")
    p.add_argument("--max-px", type=int, default=512, help="max pixels per side per panel")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save", help="write a PNG instead of opening a window")
    a = p.parse_args(argv)

    cfg = load_config(a.config)
    aoi = select_aois(cfg, [a.aoi])[0]
    model_id = a.model or cfg["thermalgen"]["hf_model"]
    irs = ir_sources(cfg, model_id, aoi["id"], a.style or list(cfg["thermalgen"]["styles"]))
    if not irs:
        raise SystemExit(f"no translated maps found for {aoi['id']} / {model_id}")
    if a.max_px > 2048:
        raise SystemExit("--max-px above 2048 is not needed for viewing; refusing to read that much")

    import matplotlib
    if a.save:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with rasterio.Env(GDAL_CACHEMAX=cfg["gdal_cache_mb"]):
        eo = rasterio.open(eo_path(cfg, aoi["id"]))
        ir = {k: rasterio.open(v) for k, v in irs.items()}
        # Translated maps can be partial (benchmark runs): sample inside their common extent.
        ws, ss, es, ns = zip(*[s.bounds for s in ir.values()])
        ext = (max(ws), max(ss), min(es), min(ns))
        if a.overview:
            side = min(ext[2] - ext[0], ext[3] - ext[1])
            boxes = [(ext[0], ext[3] - side, ext[0] + side, ext[3])]
        elif a.centre:
            h = a.size_m / 2
            boxes = [(E - h, N - h, E + h, N + h) for E, N in a.centre]
        else:
            rng, h, boxes = np.random.default_rng(a.seed), a.size_m / 2, []
            for _ in range(50 * a.n):
                if len(boxes) == a.n:
                    break
                E = rng.uniform(ext[0] + h, ext[2] - h)
                N = rng.uniform(ext[1] + h, ext[3] - h)
                box = (E - h, N - h, E + h, N + h)
                probe = read_box(next(iter(ir.values())), box, [1], 64)
                if (probe > 0).mean() > 0.95:
                    boxes.append(box)
            if not boxes:
                raise SystemExit("could not find valid patches (is the patch larger than the map?)")

        cols = 1 + len(ir)
        fig, axes = plt.subplots(len(boxes), cols, figsize=(3.2 * cols, 3.2 * len(boxes)), squeeze=False)
        for r, box in enumerate(boxes):
            rgb = read_box(eo, box, [1, 2, 3], a.max_px)
            valid = rgb.any(0)
            axes[r, 0].imshow(np.dstack([stretch(b, valid) for b in rgb]))
            axes[r, 0].set_title(f"EO  E{box[0] + (box[2] - box[0]) / 2:.0f} N{box[1] + (box[3] - box[1]) / 2:.0f}",
                                 fontsize=8)
            for c, (st, src) in enumerate(ir.items(), start=1):
                t = read_box(src, box, [1], a.max_px)[0]
                axes[r, c].imshow(stretch(t, t > 0), cmap="gray", vmin=0, vmax=1)
                axes[r, c].set_title(f"LWIR {st}", fontsize=8)
            for ax in axes[r]:
                ax.set_xticks([])
                ax.set_yticks([])
        meta = next(iter(irs.values())).with_suffix(".json")
        info = json.loads(meta.read_text()) if meta.exists() else {}
        fig.suptitle(f"{aoi['id']}  {model_id}  EPSG:{info.get('epsg', '?')}  "
                     f"{'overview' if a.overview else f'{a.size_m:.0f} m patches'}", fontsize=9)
        fig.tight_layout()
        eo.close()
        for s in ir.values():
            s.close()
    if a.save:
        Path(a.save).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(a.save, dpi=110)
        print("wrote", a.save)
    else:
        plt.show()


if __name__ == "__main__":
    main()
