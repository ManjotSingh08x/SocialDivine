#!/usr/bin/env python3
"""Diagnostic: fine matching with the satellite crop centred on the TRUE position (dev set only).

Separates fine-matching failures from retrieval failures, and checks the query geometry conventions:
the query is also matched mirrored / rotated; if a transformed version wins clearly, a sign convention is wrong.

    SD_MODELS=... SD_PREPROCESS=... SD_MAP=... python3 oracle_fine.py DATASET_DIR OUT_DIR [--n 20] [--margin-m 60]

Writes OUT_DIR/oracle.csv and, per frame, <name>_pair.png (query | satellite crop, same GSD, north up).
"""
import argparse
import csv
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
from sd import geo, settings  # noqa: E402
from sd.localise import homography, valid_points  # noqa: E402
from sd.mapsrc import MapSet, load_index  # noqa: E402
from sd.models import XoFTRMatcher  # noqa: E402
from sd.query import prepare  # noqa: E402

VARIANTS = {
    "as_is": lambda a: a,
    "flip_lr": lambda a: a[:, ::-1],
    "flip_ud": lambda a: a[::-1, :],
    "rot180": lambda a: a[::-1, ::-1],
    "rot90": lambda a: np.rot90(a, 1),
    "rot270": lambda a: np.rot90(a, 3),
}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset")
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--margin-m", type=float, default=60.0)
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--upsample", type=float, default=1.0, help="match at GSD / upsample (more pixels per metre)")
    ap.add_argument("--long-side", type=int, default=settings.MATCH_LONG_SIDE)
    ap.add_argument("--ckpt", help="XoFTR checkpoint (default: settings.XOFTR_CKPT)")
    ap.add_argument("--coarse-thr", type=float, default=settings.XOFTR_COARSE_THR)
    ap.add_argument("--fine-thr", type=float, default=settings.XOFTR_FINE_THR)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    meta_path = os.path.join(a.dataset, "metadata.csv")
    if not os.path.isfile(meta_path):
        meta_path = os.path.join(a.dataset, "images", "metadata.csv")
    with open(meta_path, newline="") as f:
        rows = list(csv.DictReader(f))
    rows = rows[:: max(1, len(rows) // a.n)][: a.n]  # spread over the set, deterministic
    maps = MapSet.from_index(load_index())
    settings.XOFTR_COARSE_THR, settings.XOFTR_FINE_THR = a.coarse_thr, a.fine_thr
    matcher = XoFTRMatcher(checkpoint=a.ckpt)
    out = []
    for r in rows:
        path = os.path.join(a.dataset, "images", r["filename"])
        q = prepare(r, path)
        qi = q["info"]
        ho, wo = qi["shape"]
        g = qi["gsd"]
        lat_t, lon_t = float(r["lat_gtruth"]), float(r["lon_gtruth"])
        ce, cn = q["centre_offset_m"]
        lat_c, lon_c = geo.local_to_latlon(ce, cn, lat_t, lon_t)  # true footprint centre
        wc_m, hc_m = wo * g + 2 * a.margin_m, ho * g + 2 * a.margin_m
        g_m = max(g / a.upsample, max(wc_m, hc_m) / a.long_side)
        wc, hc = int(round(wc_m / g_m)), int(round(hc_m / g_m))
        rw, rh = max(16, int(round(wo * g / g_m))), max(16, int(round(ho * g / g_m)))
        qimg = cv2.resize(q["image"], (rw, rh), interpolation=cv2.INTER_AREA if rw <= wo else cv2.INTER_LINEAR)
        qmask = cv2.resize(q["valid"].astype(np.uint8), (rw, rh), interpolation=cv2.INTER_NEAREST) > 0
        sat, smask = maps.render(lat_c, lon_c, g_m, wc, hc)
        quav = ((qi["uav_px"][0] + 0.5) * rw / wo - 0.5, (qi["uav_px"][1] + 0.5) * rh / ho - 0.5)
        res = {"filename": r["filename"], "alt": r["alt"], "yaw": r["yaw"], "pitch": r["pitch"], "roll": r["roll"],
               "gsd_q": round(g, 3), "gsd_m": round(g_m, 3), "sat_valid": round(float(smask.mean()), 3)}
        for name in a.variants.split(","):
            f = VARIANTS[name]
            qi_v, qm_v = np.ascontiguousarray(f(qimg)), np.ascontiguousarray(f(qmask))
            p0, p1, _ = matcher(qi_v, qm_v, sat, smask)
            keep = valid_points(p0, qm_v, 3) & valid_points(p1, smask, 3)
            H, inl = homography(p0[keep], p1[keep])
            res[f"{name}_matches"] = int(keep.sum())
            res[f"{name}_inliers"] = int(inl.sum())
            if name == "as_is" and H is not None:
                A = H[:2, :2]
                res["scale"] = round(float(np.sqrt(abs(np.linalg.det(A)))), 3)
                res["rot"] = round(float(np.degrees(np.arctan2(A[1, 0], A[0, 0]))), 1)
                u = H @ np.array([quav[0], quav[1], 1.0])
                ux, uy = u[0] / u[2], u[1] / u[2]
                lat, lon = geo.local_to_latlon((ux + 0.5 - wc / 2) * g_m, (hc / 2 - uy - 0.5) * g_m, lat_c, lon_c)
                res["err_m"] = round(float(geo.haversine_m(lat, lon, lat_t, lon_t)), 1)
        out.append(res)
        # side-by-side picture for eyeballing
        qv = np.zeros((hc, rw), np.float32)
        qv[: min(rh, hc), :] = qimg[: min(rh, hc)]
        pair = np.hstack([qv, np.ones((hc, 8), np.float32), sat])
        cv2.imwrite(os.path.join(a.out, r["filename"].replace(".png", "_pair.png")), np.rint(pair * 255).astype(np.uint8))
        print({k: v for k, v in res.items() if k != "filename"}, flush=True)
    with open(os.path.join(a.out, "oracle.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sorted({k for r in out for k in r}, key=lambda k: (k != "filename", k)))
        w.writeheader()
        w.writerows(out)


if __name__ == "__main__":
    main()
