#!/usr/bin/env python3
"""Equivalence fixture: an sd-format preprocess folder on the REFERENCE tile grid, holding the reference stores.

    python tools/hheld_refstore.py REF_PROCESSED_DIR OUT_DIR [--variants heldout,all]

OUT_DIR: tiles.npy = reference tiles.npy[:, :4] (level, lat, lon, valid fraction), index.json = reference map_index.json
(same map files, stretches, pyramid), pyramid -> REF/pyramid, tokens_hh_<v>_<part>.npy -> REF/stores/ext_<name>/data.npy
(symlinks), hh_<v>_means.npz from those rows, hh_manifest.json. With it, sd/hh runs on exactly the reference index,
so its retrieval lists, DSMAC pools, rerank signals and final orders can be compared to online_bench's candidates.csv.
Map files: SD_MAP (or --map-dir at run time) must hold the reference names (cartosat3_pan_*/<name>.tif).
"""
import argparse
import json
import os

import numpy as np

from hheld_common import REF_EXT
from sd.hh.build import finish
from sd.hh.pipeline import token_file


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ref")
    ap.add_argument("out")
    ap.add_argument("--variants", default="heldout,all")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tiles = np.load(os.path.join(a.ref, "tiles.npy"))[:, :4].astype(np.float64)
    np.save(os.path.join(a.out, "tiles.npy"), tiles)
    mi = json.load(open(os.path.join(a.ref, "map_index.json")))
    index = {"version": 1, "settings": {"note": "reference map_index.json"}, "maps": mi["maps"],
             "levels": mi["levels"], "tile_px": mi["tile_px"], "stride_fraction": mi["stride_fraction"]}
    json.dump(index, open(os.path.join(a.out, "index.json"), "w"), indent=1)
    if not os.path.lexists(os.path.join(a.out, "pyramid")):
        os.symlink(os.path.realpath(os.path.join(a.ref, "pyramid")), os.path.join(a.out, "pyramid"))
    for v in a.variants.split(","):
        for p, name in REF_EXT[v].items():
            dst = token_file(a.out, v, p)
            if not os.path.lexists(dst):
                os.symlink(os.path.realpath(os.path.join(a.ref, "stores", f"ext_{name}", "data.npy")), dst)
            if np.load(dst, mmap_mode="r").shape != (len(tiles), 1024):
                raise ValueError(f"{dst}: shape differs from tiles.npy")
        finish(a.out, v, tiles, f"reference stores {REF_EXT[v]}", 0.0)
        print(v, "->", a.out)


if __name__ == "__main__":
    main()
