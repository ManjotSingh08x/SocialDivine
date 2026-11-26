"""Shared paths, official scoring and map loading for the fine-matching bench.

Scoring copies harness/score.py of the team kit (draft v2):
sigma = sqrt(8^2 + (3 * GSD)^2) m, GSD = max(alt, 100) / cam_fx; +10/+6/+3/0 within 1/2/4/8 sigma, else -20.
"""
import hashlib
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SD_CODE = os.path.join(HERE, "..", "submission", "code")
if SD_CODE not in sys.path:
    sys.path.insert(0, SD_CODE)

FM_ROOT = os.environ.get("FM_ROOT", os.path.expanduser("~/work/sd_fm"))
THIRD_PARTY = os.path.join(FM_ROOT, "third_party")
WEIGHTS = os.path.join(FM_ROOT, "weights")

BANDS = [(1, 10), (2, 6), (4, 3), (8, 0)]
FAR_POINTS = -20


def sigma_m(alt, fx):
    return math.hypot(8.0, 3.0 * max(alt, 100.0) / fx)


def points(err, sigma):
    for k, pts in BANDS:
        if err <= k * sigma:
            return pts
    return FAR_POINTS


def frame_rng(name, seed):
    """Per-frame RNG: the same candidates for every method and map variant."""
    return np.random.default_rng(int(hashlib.sha256(f"{seed}:{name}".encode()).hexdigest()[:16], 16))


def load_map(tif, cache_dir):
    """MapSource with the stretch and uint8 pyramid that code/preprocess would write (sd/build.py), cached."""
    import rasterio

    from sd.build import build_pyramid, sampled_stretch
    from sd.mapsrc import MapSource, grey_bands

    os.makedirs(cache_dir, exist_ok=True)
    meta_path = os.path.join(cache_dir, "map.json")
    key = {"tif": os.path.abspath(tif), "size": os.path.getsize(tif), "mtime": os.path.getmtime(tif)}
    if os.path.isfile(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
        if meta["key"] == key:
            return MapSource(tif, tuple(meta["stretch"]), {int(k): v for k, v in meta["pyramid"].items()})
    with rasterio.open(tif) as ds:
        bands = grey_bands(ds)
        stretch = sampled_stretch(ds, bands, ds.nodata)
        pyr = build_pyramid(ds, bands, ds.nodata, stretch, os.path.join(cache_dir, "m0"),
                            lambda *a: print(*a, file=sys.stderr, flush=True))
    pyr = {int(f): (p if os.path.isabs(p) else os.path.join(cache_dir, os.path.basename(p))) for f, p in pyr.items()}
    with open(meta_path, "w") as f:
        json.dump({"key": key, "stretch": stretch, "bands": bands, "pyramid": pyr}, f, indent=1)
    return MapSource(tif, tuple(stretch), pyr)


def fill_invalid(img, mask):
    """Invalid pixels -> mean of the valid ones (as XoFTRMatcher._tensor does), so masks add no fake edges."""
    out = np.array(img, np.float32, copy=True)
    ok = mask & np.isfinite(out)
    out[~ok] = float(out[ok].mean()) if ok.any() else 0.0
    return out
