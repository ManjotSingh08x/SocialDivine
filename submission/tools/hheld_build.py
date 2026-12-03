#!/usr/bin/env python3
"""Add the coarse-mode h_heldout stores to a copy of an existing preprocess folder (tiles re-rendered from its
tiles.npy; the source folder is never written).

    python tools/hheld_build.py SRC_PRE OUT_DIR [--variants heldout,all] [--map-dir DIR] [--workers 8]
        [--batch 256] [--device cuda] [--limit N]

OUT_DIR gets symlinks to SRC_PRE's index.json, tiles.npy, pyramid/ (and tokens.npy / sat_means.npz if present, so
the default coarse mode still runs there) plus tokens_hh_<variant>_{caevl,cvlad}.npy, hh_<variant>_means.npz and
hh_manifest.json. Models from settings (SD_MODELS): models/caevl/caevl_<variant>_vicregl.pt + its _conv3_c64 folder.
"""
import argparse
import os
import time

from hheld_common import HERE  # noqa: F401  (sys.path)
from sd.hh.build import encode_rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--variants", default="heldout")
    ap.add_argument("--map-dir", default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    src, out = os.path.abspath(a.src), os.path.abspath(a.out)
    if src == out:
        raise SystemExit("OUT_DIR must differ from SRC_PRE")
    os.makedirs(out, exist_ok=True)
    for name in ("index.json", "tiles.npy", "pyramid", "tokens.npy", "sat_means.npz"):
        s, d = os.path.join(src, name), os.path.join(out, name)
        if os.path.exists(s) and not os.path.lexists(d):
            os.symlink(os.path.realpath(s), d)
    log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)  # noqa: E731
    encode_rows(src, out, [v for v in a.variants.split(",") if v], a.map_dir, a.device, a.workers, a.batch, log,
                a.limit)


if __name__ == "__main__":
    main()
