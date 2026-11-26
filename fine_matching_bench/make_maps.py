#!/usr/bin/env python3
"""Single-band map variants from the multispectral dev map, to stand in for the Cartosat-3 PAN map.

    python make_maps.py PNEO.tif OUT_DIR [--bands R=1,G=2,B=3,NIR=4,RE=5,DB=6]

Writes OUT_DIR/<variant>.tif (uint16, same georeference, nodata 0):
  rgbmean  mean of R, G, B: what the mid-term submission matched against (sd/mapsrc.py grey_bands)
  pan      Cartosat-3 PAN proxy: B, G, R, RE, NIR weighted by their bandwidth inside 450-900 nm
  nir      NIR alone: the extreme of the vegetation-brightness shift, brackets the PAN proxy

Band roles come from the band descriptions / colour interpretation when present, else from --bands.
shortcut: flat PAN spectral response weighted by nominal bandwidth, no sensor-specific RSR; replace with
the Cartosat-3 relative spectral response (or a real Cartosat tile) when one is available.
"""
import argparse
import os

import numpy as np
import rasterio
from rasterio.enums import ColorInterp
from rasterio.windows import Window

# Pleiades Neo nominal band edges (nm), clipped to the Cartosat-3 PAN range 450-900 nm
EDGES = {"B": (450, 520), "G": (530, 590), "R": (620, 690), "RE": (700, 750), "NIR": (770, 880)}
PAN_RANGE = (450, 900)
ALIASES = {"red": "R", "green": "G", "blue": "B", "nir": "NIR", "near-infrared": "NIR", "nearinfrared": "NIR",
           "rededge": "RE", "red-edge": "RE", "red edge": "RE", "re": "RE", "deepblue": "DB", "deep blue": "DB",
           "coastal": "DB", "db": "DB", "r": "R", "g": "G", "b": "B"}


def pan_weights():
    lo, hi = PAN_RANGE
    w = {k: max(0, min(b, hi) - max(a, lo)) for k, (a, b) in EDGES.items()}
    s = sum(w.values())
    return {k: v / s for k, v in w.items()}


def band_roles(ds, override):
    if override:
        return {k: int(v) for k, v in (p.split("=") for p in override.split(","))}
    roles = {}
    for i, (desc, ci) in enumerate(zip(ds.descriptions, ds.colorinterp), 1):
        for key in filter(None, [(desc or "").strip().lower(), ci.name.lower()]):
            if key in ALIASES and ALIASES[key] not in roles:
                roles[ALIASES[key]] = i
                break
    missing = {"R", "G", "B", "NIR", "RE"} - roles.keys()
    if missing:
        raise SystemExit(f"cannot tell bands {sorted(missing)} from {ds.descriptions} / "
                         f"{[c.name for c in ds.colorinterp]}: pass --bands")
    return roles


def variants(roles):
    pw = pan_weights()
    return {"rgbmean": {roles[k]: 1 / 3 for k in ("R", "G", "B")},
            "pan": {roles[k]: w for k, w in pw.items() if w > 0},
            "nir": {roles["NIR"]: 1.0}}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tif")
    ap.add_argument("out")
    ap.add_argument("--bands", help="explicit roles, e.g. R=1,G=2,B=3,NIR=4,RE=5,DB=6")
    ap.add_argument("--strip", type=int, default=2048)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    with rasterio.open(a.tif) as ds:
        roles = band_roles(ds, a.bands)
        var = variants(roles)
        print(f"{ds.count} bands, roles {roles}, dtype {ds.dtypes[0]}, nodata {ds.nodata}")
        for name, w in var.items():
            print(f"  {name}: " + ", ".join(f"band {b} x {v:.3f}" for b, v in w.items()))
        prof = {**ds.profile, "count": 1, "dtype": "uint16", "nodata": 0, "photometric": "minisblack",
                             "compress": "deflate", "tiled": True, "blockxsize": 512, "blockysize": 512,
                             "BIGTIFF": "IF_SAFER"}
        prof.pop("interleave", None)
        outs = {n: rasterio.open(os.path.join(a.out, f"{n}.tif"), "w", **prof) for n in var}
        used = sorted({b for w in var.values() for b in w})
        nod = ds.nodata if ds.nodata is not None else 0
        for r0 in range(0, ds.height, a.strip):
            win = Window(0, r0, ds.width, min(a.strip, ds.height - r0))
            d = dict(zip(used, ds.read(used, window=win).astype(np.float32)))
            valid = np.all([d[b] != nod for b in used], axis=0)  # all bands share one nodata mask
            for n, w in var.items():
                v = sum(d[b] * x for b, x in w.items())
                outs[n].write(np.where(valid, np.clip(np.rint(v), 1, 65535), 0).astype(np.uint16), 1, window=win)
        for o in outs.values():
            o.close()


if __name__ == "__main__":
    main()
