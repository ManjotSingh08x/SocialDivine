#!/usr/bin/env python3
"""Write processed/sd_preprocess/ in the submission's preprocess format (for an unmodified diagnose_stages.py run).

    python scripts/write_sd_preprocess.py [--processed-dir DIR] [--sat-dir DIR]

Writes index.json (map_index maps, pyramid paths relative to sd_preprocess, plus levels, tile_px, stride_fraction),
pyramid -> ../pyramid (symlink), tiles.npy (first 4 columns), tokens.npy (symlink to ../stores/cls_L24/data.npy,
which must be complete), sat_means.npz, thermal_mean.json (mean of the tune squash queries' cls_L24) and
overrides.json, then prints the diagnose_stages command.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from cre import config  # noqa: E402
from cre.index import FeatureStore, sha1_file  # noqa: E402
from cre.vendor.centring import write_sat_means  # noqa: E402

STORE = "cls_L24"


def _write_json(path: str, obj) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def _link(target: str, link: str) -> None:
    if os.path.lexists(link):
        os.remove(link)
    os.symlink(target, link)


def thermal_mean(processed: str) -> np.ndarray:
    """float32 mean of the tune-split squash queries' cls_L24 (L2-normalised, from the query cache)."""
    with open(os.path.join(processed, config.DEVSET_SUBDIR, "frames.csv"), newline="") as f:
        ids = [r["frame_id"] for r in csv.DictReader(f) if r["split"] == "tune"]
    if not ids:
        raise SystemExit("no tune frames in frames.csv")
    rows = []
    for fid in ids:
        path = os.path.join(processed, config.QUERIES_SUBDIR, "squash", fid + ".npz")
        if not os.path.isfile(path):
            raise SystemExit(f"missing query cache {path}: run scripts/build_query_features.py --aspects squash")
        with np.load(path) as z:
            rows.append(np.asarray(z[f"cls_L24"], dtype=np.float32))
    return np.stack(rows).mean(axis=0, dtype=np.float32)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--processed-dir", default=config.PROCESSED_DIR)
    ap.add_argument("--sat-dir", default=config.SAT_DIR)
    args = ap.parse_args(argv)
    processed = os.path.abspath(args.processed_dir)
    sat = os.path.abspath(args.sat_dir)

    with open(os.path.join(processed, "map_index.json")) as f:
        mi = json.load(f)
    for key in ("tiles_sha1", "priors_sha1"):
        if not mi.get(key):
            raise SystemExit(f"map_index.json has no {key}: run scripts/build_tiles.py first")

    out = os.path.join(processed, config.SD_PREPROCESS_SUBDIR)
    os.makedirs(out, exist_ok=True)

    # the store must be complete and match the tile table
    store = FeatureStore(processed, STORE)
    store.check(mi["tiles_sha1"], mi["priors_sha1"])

    # index.json: map_index paths are relative to processed/, and sd_preprocess/pyramid is a symlink to ../pyramid,
    # so "pyramid/m{i}_d{f}.npy" resolves identically from both directories
    maps = [{"file": m["file"], "date": m["date"], "stretch": m["stretch"], "pyramid": dict(m["pyramid"])}
            for m in mi["maps"]]
    index = {"version": mi["version"], "maps": maps, "levels": mi["levels"], "tile_px": mi["tile_px"],
             "stride_fraction": mi["stride_fraction"], "scene_order": mi["scene_order"],
             "priors_sha1": mi["priors_sha1"], "tiles_sha1": mi["tiles_sha1"]}
    _write_json(os.path.join(out, "index.json"), index)
    _link(os.path.join("..", config.PYRAMID_SUBDIR), os.path.join(out, config.PYRAMID_SUBDIR))

    tiles = np.load(os.path.join(processed, "tiles.npy"), mmap_mode="r")
    np.save(os.path.join(out, "tiles.npy"), np.ascontiguousarray(tiles[:, :4]))
    _link(os.path.join("..", "stores", STORE, "data.npy"), os.path.join(out, "tokens.npy"))

    tokens = store.data
    write_sat_means(out, np.asarray(tiles), tokens)

    mean = thermal_mean(processed)
    thermal_path = os.path.join(out, "thermal_mean.json")
    _write_json(thermal_path, {"mean": [float(v) for v in mean]})
    overrides_path = os.path.join(out, "overrides.json")
    _write_json(overrides_path, {"THERMAL_MEAN": os.path.abspath(thermal_path)})

    devset = os.path.join(processed, config.DEVSET_SUBDIR)
    diag_out = os.path.join(processed, "diag_sd_tune100")
    print(f"wrote {out}")
    print("run:")
    print(f"SD_MAP={sat} SD_MODELS={config.REPO}/submission/models SD_PREPROCESS={out} "
          f"SD_OVERRIDES={overrides_path} python3 submission/scripts/diagnose_stages.py "
          f"{os.path.join(devset, 'tune100')} {diag_out} --limit 100 --viz 0")
    return 0


if __name__ == "__main__":
    sys.exit(main())
