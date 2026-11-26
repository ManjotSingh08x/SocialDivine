#!/usr/bin/env python3
"""Convention check for one method through the real bench path (no dev data needed).

    python smoke.py METHOD

A large photo is georeferenced at 0.5 m/px around (28 N, 77 E) and served by FakeMaps (same render contract as
sd.mapsrc.MapSet). The query is the same photo rendered at 1 m/px around a known truth, the candidate sits 30 m E /
20 m S of the true footprint centre. Same modality, so any working adapter must land within a few metres: a larger
error means a coordinate-convention bug (axes, padding, scale), not a weak matcher. Exits 1 on failure.
"""
import math
import os
import sys
import time

import cv2
import numpy as np

import bench
from common import THIRD_PARTY
from sd import geo

LAT0, LON0, G0 = 28.0, 77.0, 0.5
PHOTO = os.path.join(THIRD_PARTY, "XoFTR", "assets", "METU_VisTIR_samples", "sunny", "scene_1", "visible", "images")


class FakeMaps:
    """MapSet.render contract: north-up grid of w x h pixels at g m/px centred on (lat, lon) -> (img [0,1], valid)."""

    def __init__(self, img):
        self.img = img
        self.h, self.w = img.shape

    def render(self, lat, lon, g, w, h):
        e, n = geo.approx_offsets_m(lat, lon, LAT0, LON0)
        cx, cy = self.w / 2 - 0.5 + e / G0, self.h / 2 - 0.5 - n / G0  # map pixel of the requested centre
        s = g / G0
        A = np.array([[s, 0, cx - s * (w / 2 - 0.5)], [0, s, cy - s * (h / 2 - 0.5)]], np.float32)
        flags = cv2.INTER_AREA if s > 1 else cv2.INTER_LINEAR
        out = cv2.warpAffine(self.img, A, (w, h), flags=flags | cv2.WARP_INVERSE_MAP, borderValue=0)
        ok = cv2.warpAffine(np.ones_like(self.img), A, (w, h), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP) > 0
        return out, ok


def main():
    method = sys.argv[1]
    f = sorted(os.listdir(PHOTO))[0]
    img = cv2.imread(os.path.join(PHOTO, f), cv2.IMREAD_GRAYSCALE).astype(np.float32) / 255
    maps = FakeMaps(img)
    lat_t, lon_t = geo.local_to_latlon(-60.0, 40.0, LAT0, LON0)
    qimg, qmask = maps.render(lat_t, lon_t, 1.0, 320, 256)
    q = {"image": qimg, "valid": qmask, "info": {"gsd": 1.0, "shape": (256, 320), "uav_px": (159.5, 127.5)},
         "preview_gsd": 1.13, "centre_offset_m": (0.0, 0.0)}
    cand = ("pos",) + geo.local_to_latlon(30.0, -20.0, lat_t, lon_t) + (36.1,)
    if method in ("sthn", "uasthn"):
        from sthn import STHN
        model = STHN(method)
        run = lambda: bench.run_sthn(model, q, maps, cand)
    else:
        from matchers import build
        model = build(method)
        run = lambda: bench.run_point(model, q, maps, cand, lat_t, lon_t)
    run()  # warm-up (cudnn autotune, lazy init)
    t = time.time()
    r = run()
    dt = time.time() - t
    err = geo.haversine_m(r["lat"], r["lon"], lat_t, lon_t) if r and "lat" in r else math.inf
    # point matchers refine to sub-pixel; STHN regresses corners on a 256 px grid of the 3T-wide satellite
    # (3 m/px here), so allow 2 of its pixels. A convention bug (sign, axis, half-square) costs tens of metres.
    tol = 6.0 if method in ("sthn", "uasthn") else 3.0
    ok = err < tol and r["geo_ok"]
    print(f"SMOKE {method}: err {err:.2f} m, inliers {r.get('inliers') if r else None}, scale "
          f"{r.get('scale', float('nan')) if r else float('nan'):.3f}, rot {r.get('rot', float('nan')) if r else float('nan'):.2f}, "
          f"geo_ok {r and r['geo_ok']}, {dt:.3f} s -> {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
