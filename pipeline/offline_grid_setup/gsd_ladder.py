#!/usr/bin/env python3
"""sqrt(2) GSD ladder for the tile grid (the Option B scale method, tools/option_b/satellite_grid.py).

Each query frame needs a tile GSD: the m/px of its north_up_preview.png (the whole north-up frame stretched to
256 x 256, block "north_up_preview" of the preprocessor's metadata.json). The ladder starts at the coarsest need
and steps down by --step (default sqrt 2) until the finest need is within one step:

    levels = g_max / step**k,  k = n-1 .. 0,   n = floor(log(g_max / g_min) / log(step)) + 1

so every frame has a level within a factor `step` above its need, and (rule "nearest") one within sqrt(step)
in log distance. Two level rules:
  nearest  level closest to the need in log ratio (what query_retrievel.py / benchmark_retrieval.py did)
  cover    finest level with GSD >= need, i.e. the tile footprint covers the query (Option B's rule)

Levels are rounded to 4 decimals so the tiler's file labels (f"{g:g}") and tiles.csv match levels.json exactly.

With --tif (or --anchor) the ladder is anchored on the map's native GSD instead: 0.3, 0.3*sqrt2, 0.6, ... and only
the rungs the queries use are kept (see level_ladder).

  python gsd_ladder.py --images data-reference/d1/images --tif scene.tif --out levels.json
  python gsd_ladder.py --queries artifacts/ir-eo-tile-retrieval/queries --tif scene.tif --out levels.json
Then:  python prepare_reference.py scene.tif out/ --levels levels.json
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

SQRT2 = 2 ** 0.5


def level_ladder(gsd_needed, step=SQRT2, anchor=None, decimals=4):
    """Ascending level GSDs for the queries' needs (m/px).

    anchor given (normally the map's native GSD): levels = anchor * step**k, k >= 0 (never finer than the map),
      from the level nearest the finest need (log ratio) up to the first level >= the coarsest need, so both
      level rules ("nearest" and "cover") have a level for every query and no level is unused by both.
    anchor None: Option B's ladder, from the coarsest need downwards by `step` until the finest need is within
      one step (levels then depend on the frame set, not on the map).
    """
    g_lo, g_hi = float(np.min(gsd_needed)), float(np.max(gsd_needed))
    if not (g_lo > 0 and math.isfinite(g_hi)) or step <= 1:
        raise ValueError(f"needs must be positive and finite and step > 1 (got {g_lo}..{g_hi}, step {step})")
    if anchor is not None:
        e = lambda g: math.log(g / anchor) / math.log(step)  # noqa: E731  (level index of a GSD, fractional)
        k_lo = max(0, int(np.round(e(g_lo))))
        k_hi = max(k_lo, int(np.ceil(e(g_hi) - 1e-9)))
        return np.round(anchor * step ** np.arange(k_lo, k_hi + 1), decimals)
    n = int(np.floor(np.log(g_hi / g_lo) / np.log(step) + 1e-9)) + 1
    return np.round(g_hi / step ** np.arange(n)[::-1], decimals)


def choose_level(levels, gsd_needed, rule="nearest"):
    """Index into ascending `levels` for each need. rule: "nearest" (log ratio) or "cover" (finest level >= need)."""
    levels, need = np.asarray(levels, float), np.asarray(gsd_needed, float)
    if rule == "nearest":
        return np.abs(np.log(need[..., None] / levels)).argmin(-1)
    if rule == "cover":  # 1e-4 relative slack: levels are rounded to 4 decimals
        return np.minimum(np.searchsorted(levels, need * (1 - 1e-4)), len(levels) - 1)
    raise ValueError(f"unknown level rule {rule!r}")


def native_gsd(tif):
    """Native pixel size of a projected raster (metres/px, the finer axis)."""
    import rasterio
    with rasterio.open(tif) as src:
        if src.crs is not None and src.crs.is_geographic:
            raise ValueError(f"{tif} is in degrees; reproject to UTM first")
        return float(min(abs(src.res[0]), abs(src.res[1])))


def read_levels(path):
    """Ascending level GSDs from a levels.json written by this script (key "gsd_m")."""
    return sorted(float(g) for g in json.loads(Path(path).read_text(encoding="utf-8"))["gsd_m"])


def preview_needs(images=None, metadata=None, queries=None, dem=None):
    """[(filename, preview m/px)] from cached query folders (<queries>/<stem>/metadata.json) or by preprocessing."""
    if queries:
        out = []
        for p in sorted(Path(queries).glob("*/metadata.json")):
            m = json.loads(p.read_text(encoding="utf-8"))
            out.append((p.parent.name, float(m["north_up_preview"]["gsd_m_per_px"])))
        return out
    import tempfile
    import pandas as pd
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "preprocessor"))
    import query_image_preprocessor as qip
    rows = pd.read_csv(metadata or Path(images) / "metadata.csv")
    out = []
    for i, row in enumerate(rows.itertuples(index=False), 1):
        res = qip.preprocess(row, Path(images) / row.filename, dem, None)
        with tempfile.TemporaryDirectory() as tmp:
            qip.save(res, tmp)  # fills meta["north_up_preview"]
        out.append((row.filename, float(res["meta"]["north_up_preview"]["gsd_m_per_px"])))
        if i % 50 == 0:
            print(f"  preprocessed {i}/{len(rows)}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--images", type=Path, help="Frames folder (with metadata.csv); runs the preprocessor")
    src.add_argument("--queries", type=Path, help="Folder of cached <stem>/metadata.json from the preprocessor")
    ap.add_argument("--metadata", type=Path, default=None)
    ap.add_argument("--dem", type=Path, default=None)
    ap.add_argument("--step", type=float, default=SQRT2, help="Ratio between neighbouring levels (default sqrt 2)")
    anc = ap.add_mutually_exclusive_group()
    anc.add_argument("--tif", type=Path, help="Satellite map; its native GSD anchors the ladder (0.3 -> 0.3*sqrt2^k)")
    anc.add_argument("--anchor", type=float, help="Anchor GSD (m/px) instead of --tif")
    ap.add_argument("--out", type=Path, default=Path("levels.json"))
    a = ap.parse_args()

    needs = preview_needs(a.images, a.metadata, a.queries, a.dem)
    if not needs:
        sys.exit("No query previews found.")
    g = np.array([n for _, n in needs])
    anchor = a.anchor or (native_gsd(a.tif) if a.tif else None)
    levels = level_ladder(g, a.step, anchor)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"gsd_m": levels.tolist(), "step": a.step, "anchor_m_per_px": anchor,
                                 "tile_px": 256, "n_frames": len(g),
                                 "need_range_m_per_px": [float(g.min()), float(g.max())],
                                 "need": "north_up_preview.gsd_m_per_px"}, indent=2), encoding="utf-8")
    print(f"{len(g)} frames, preview m/px {g.min():.3f}-{g.max():.3f}; {len(levels)} levels (step {a.step:.4f}):")
    for rule in ("nearest", "cover"):
        k = choose_level(levels, g, rule)
        print(f"  {rule:8s}" + "  ".join(f"{lv:g}: {int((k == i).sum())}" for i, lv in enumerate(levels)))
    print(f"Wrote {a.out}")


if __name__ == "__main__":
    main()
