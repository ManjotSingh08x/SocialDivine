#!/usr/bin/env python3
"""Colab side. Rebuilds the map pyramid from the GeoTIFFs with our own cre/vendor/build.py (same stretch as
map_index.json) and checks every derived file against the laptop's sha256 in manifest.json.

  python3 rebuild_derived.py [--check-only]

processed_data/pyramid/m<i>_d<f>.npy   rebuilt per map in map_index.json order (skipped if the sha256 already matches)
processed_data/models/splg/*.pth      fetched by fine_match_candidates/setup_weights.sh --minima (bootstrap), checked here
processed_data/map_index.json         shipped in coarse.tar, checked here
"""
import argparse
import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
CRE = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, CRE)


def sha256(path, buf=64 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(buf)
            if not b:
                return h.hexdigest()
            h.update(b)


def check(proc, want, prefix=""):
    bad = []
    for rel, h in want.items():
        if not rel.startswith(prefix):
            continue
        p = os.path.join(proc, rel)
        if not os.path.exists(p) or sha256(p) != h:
            bad.append(rel)
    return bad


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--only", help="comma-separated map indices to rebuild/check (default all; for testing)")
    a = ap.parse_args(argv)
    from cre import config
    proc, sat = config.PROCESSED_DIR, config.SAT_DIR
    want = json.load(open(os.path.join(HERE, "manifest.json")))["sha256"]
    if a.only:
        keep = tuple(f"pyramid/m{i}_" for i in a.only.split(","))
        want = {k: v for k, v in want.items() if not k.startswith("pyramid/") or k.startswith(keep)}
    index = json.load(open(os.path.join(proc, "map_index.json")))
    bad = check(proc, want, "pyramid/")
    if bad and not a.check_only:
        import rasterio
        from cre.vendor import build, mapsrc
        os.makedirs(os.path.join(proc, "pyramid"), exist_ok=True)
        for i, m in enumerate(index["maps"]):
            if not any(b.startswith(f"pyramid/m{i}_") for b in bad):
                continue
            t = time.time()
            with rasterio.open(os.path.join(sat, m["file"])) as ds:
                bands = mapsrc.grey_bands(ds)
                build.build_pyramid(ds, bands, ds.nodata, tuple(m["stretch"]), os.path.join(proc, "pyramid", f"m{i}"),
                                    lambda *x: print(*x, flush=True))
            with open(os.path.join(proc, "pyramid", f"m{i}.done"), "w") as f:     # same marker as scripts/build_tiles.py
                json.dump({"file": m["file"], "stretch": m["stretch"], "pyramid": m["pyramid"]}, f)
            print(f"pyramid m{i} ({os.path.basename(m['file'])}) built in {time.time() - t:.0f} s", flush=True)
        bad = check(proc, want, "pyramid/")
    bad += check(proc, want, "models/") + check(proc, want, "map_index.json")
    if bad:
        raise SystemExit(f"sha256 differs from the laptop for: {bad}")
    print(f"derived files match the laptop ({len(want)} sha256)")


if __name__ == "__main__":
    main()
