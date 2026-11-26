#!/usr/bin/env python3
"""Fine-matching bench: one method x one map variant over dev frames, retrieval replaced by known candidates.

    python bench.py METHOD DATASET_DIR MAP_TIF OUT_DIR [--n 440] [--neg 7] [--frames names.txt] [--seed 0]

Per frame, the candidate set is the true footprint centre moved by a random offset inside one cell of the 50 %
overlap tile grid (what a correct retrieval hit looks like), plus --neg decoy centres 1 tile .. 5 km away. Every
method and map variant sees exactly the same candidates (seeded by filename). Point matchers run the submission's
crop geometry (sd/localise.py: GSD / MATCH_UPSAMPLE, query extent + CROP_MARGIN_TILES, MATCH_LONG_SIDE) and its own
homography + checks (Localiser.evaluate_matches); STHN/UASTHN use their trained geometry (sthn.py).

Writes OUT_DIR/cands.csv (one row per frame x candidate, resumable) and OUT_DIR/viz/*.png for the first frames.
"""
import argparse
import csv
import math
import os
import sys
import time

import cv2
import numpy as np
import torch

from common import frame_rng, load_map, points, sigma_m
from sd import geo, settings
from sd.localise import Localiser
from sd.query import prepare

FIELDS = ["method", "map", "filename", "alt", "sigma_m", "cand", "cand_dist_m", "matches", "inliers", "scale",
          "rot", "inside", "geo_ok", "unc_m", "lat", "lon", "err_m", "pts", "t_s"]


def level_of(preview_gsd):
    return min(settings.TILE_GSD_LEVELS, key=lambda L: abs(math.log(preview_gsd / L)))


def candidates(name, q, lat_t, lon_t, maps, n_neg, seed):
    """[(label, lat, lon, distance from the true footprint centre)]: 1 true-ish + n_neg decoys on the map."""
    rng = frame_rng(name, seed)
    ce, cn = q["centre_offset_m"]
    tile_m = settings.TILE_PX * level_of(q["preview_gsd"])
    stride = settings.TILE_STRIDE_FRACTION * tile_m
    de, dn = rng.uniform(-stride / 2, stride / 2, 2)  # nearest grid tile centre is within half a stride
    out = [("pos",) + geo.local_to_latlon(ce + de, cn + dn, lat_t, lon_t) + (math.hypot(de, dn),)]
    ho, wo = q["info"]["shape"]
    d_min = max(tile_m, math.hypot(ho, wo) * q["info"]["gsd"])
    tries = 0
    while len(out) < 1 + n_neg and tries < 50 * (n_neg + 1):
        tries += 1
        d, b = rng.uniform(d_min, settings.SEARCH_RADIUS_M), rng.uniform(0, 2 * math.pi)
        lat, lon = geo.local_to_latlon(ce + d * math.sin(b), cn + d * math.cos(b), lat_t, lon_t)
        _, m = maps.render(lat, lon, 4.0, 64, 64)  # cheap coverage probe
        if m is not None and m.mean() >= 0.5:
            out.append((f"neg{len(out)}", lat, lon, d))
    return out


def point_geometry(q):
    """sd/localise.py lines for the common matching resolution (same values for every candidate of a frame)."""
    qi = q["info"]
    ho, wo = qi["shape"]
    g = level_of(q["preview_gsd"])
    margin_m = settings.CROP_MARGIN_TILES * settings.TILE_PX * g
    wc_m, hc_m = wo * qi["gsd"] + 2 * margin_m, ho * qi["gsd"] + 2 * margin_m
    g_m = max(qi["gsd"] / settings.MATCH_UPSAMPLE, max(wc_m, hc_m) / settings.MATCH_LONG_SIDE)
    wc, hc = int(round(wc_m / g_m)), int(round(hc_m / g_m))
    rw, rh = max(16, int(round(wo * qi["gsd"] / g_m))), max(16, int(round(ho * qi["gsd"] / g_m)))
    qimg = cv2.resize(q["image"], (rw, rh), interpolation=cv2.INTER_AREA if rw <= wo else cv2.INTER_LINEAR)
    qmask = cv2.resize(q["valid"].astype(np.uint8), (rw, rh), interpolation=cv2.INTER_NEAREST) > 0
    quav = ((qi["uav_px"][0] + 0.5) * rw / wo - 0.5, (qi["uav_px"][1] + 0.5) * rh / ho - 0.5)
    return qimg, qmask, quav, g_m, wc, hc


def run_point(matcher, q, maps, cand, lat_t, lon_t, viz=None):
    qimg, qmask, quav, g_m, wc, hc = point_geometry(q)
    _, lat_c, lon_c, _ = cand
    sat, smask = maps.render(lat_c, lon_c, g_m, wc, hc)
    if sat is None or smask.mean() < 0.2:
        return None
    if viz:
        pair = np.zeros((max(hc, qimg.shape[0]), qimg.shape[1] + 8 + wc), np.float32)
        pair[:qimg.shape[0], :qimg.shape[1]] = qimg
        pair[:hc, qimg.shape[1] + 8:] = sat
        cv2.imwrite(viz, np.rint(pair * 255).astype(np.uint8))
    sync()
    t = time.time()
    p0, p1, _ = matcher(qimg, qmask, sat, smask)
    sync()
    dt = time.time() - t
    r = Localiser.evaluate_matches(None, p0, p1, qmask, smask, quav, g_m, lat_c, lon_c, wc, hc, lat_t, lon_t)
    r["t_s"] = dt
    r["geo_ok"] = "lat" in r and not (set(r.get("fail", [])) - {"inliers", "ratio"})
    r["inside"] = "inside" not in r.get("fail", ["inside"])
    return r


def run_sthn(model, q, maps, cand):
    _, lat_c, lon_c, _ = cand
    qd = {"image": q["image"], "valid": q["valid"], "gsd": q["info"]["gsd"], "uav_px": q["info"]["uav_px"]}
    sync()
    t = time.time()
    r = model.localise(qd, maps, lat_c, lon_c)
    sync()
    if r is None:
        return None
    r["t_s"] = time.time() - t
    lo, hi = settings.SCALE_RANGE
    r["geo_ok"] = lo <= r["scale"] <= hi and abs(r["rot"]) <= settings.MAX_ROTATION_DEG and r["inside"]
    return r


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("method")
    ap.add_argument("dataset")
    ap.add_argument("map_tif")
    ap.add_argument("out")
    ap.add_argument("--map-name", help="label of the map variant (default: tif basename)")
    ap.add_argument("--n", type=int, default=0, help="frames, spread over the set (0 = all)")
    ap.add_argument("--frames", help="file with one filename per line (e.g. the 440 held-out split)")
    ap.add_argument("--neg", type=int, default=7)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--viz", type=int, default=12, help="save query|crop pictures for the first N frames")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    map_name = a.map_name or os.path.splitext(os.path.basename(a.map_tif))[0]
    os.makedirs(os.path.join(a.out, "viz"), exist_ok=True)

    meta = os.path.join(a.dataset, "metadata.csv")
    if not os.path.isfile(meta):
        meta = os.path.join(a.dataset, "images", "metadata.csv")
    with open(meta, newline="") as f:
        rows = list(csv.DictReader(f))
    if a.frames:
        keep = {l.strip() for l in open(a.frames) if l.strip()}
        rows = [r for r in rows if r["filename"] in keep]
    if a.n:
        rows = rows[:: max(1, len(rows) // a.n)][: a.n]

    maps = load_map(a.map_tif, os.path.join(a.out, "..", "_mapcache", map_name))
    if a.method in ("sthn", "uasthn"):
        from sthn import STHN
        model, kind = STHN(a.method), "sthn"
    else:
        from matchers import build
        model, kind = build(a.method), "point"

    out_csv = os.path.join(a.out, "cands.csv")
    done = set()
    if os.path.isfile(out_csv):
        with open(out_csv, newline="") as f:
            done = {r["filename"] for r in csv.DictReader(f)}
    new = not os.path.isfile(out_csv)
    with open(out_csv, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for i, row in enumerate(rows):
            name = row["filename"]
            if name in done:
                continue
            q = prepare(row, os.path.join(a.dataset, "images", name))
            lat_t, lon_t = float(row["lat_gtruth"]), float(row["lon_gtruth"])
            alt, sig = float(row["alt"]), sigma_m(float(row["alt"]), float(row["cam_fx"]))
            out = []
            for c in candidates(name, q, lat_t, lon_t, maps, a.neg, a.seed):
                viz = os.path.join(a.out, "viz", f"{os.path.splitext(name)[0]}_{c[0]}.png") \
                    if (i < a.viz and c[0] in ("pos", "neg1") and kind == "point") else None
                r = run_point(model, q, maps, c, lat_t, lon_t, viz) if kind == "point" else run_sthn(model, q, maps, c)
                if r is None:
                    continue
                err = geo.haversine_m(r["lat"], r["lon"], lat_t, lon_t) if "lat" in r else float("nan")
                out.append({"method": a.method, "map": map_name, "filename": name, "alt": alt,
                            "sigma_m": round(sig, 2), "cand": c[0], "cand_dist_m": round(c[3], 1),
                            "matches": r.get("matches", 0), "inliers": r.get("inliers", 0),
                            "scale": round(r.get("scale", float("nan")), 4), "rot": round(r.get("rot", float("nan")), 2),
                            "inside": r.get("inside", False), "geo_ok": r["geo_ok"],
                            "unc_m": round(r.get("unc_m", float("nan")), 3),
                            "lat": r.get("lat", ""), "lon": r.get("lon", ""),
                            "err_m": round(err, 2), "pts": points(err, sig) if math.isfinite(err) else "",
                            "t_s": round(r["t_s"], 4)})
            w.writerows(out)  # whole frame at once: a resumed run never sees half a frame
            f.flush()
            pos = next((o for o in out if o["cand"] == "pos"), None)
            print(f"[{i + 1}/{len(rows)}] {name} alt {alt:.0f} pos: "
                  + (f"inl {pos['inliers']} err {pos['err_m']} m geo {pos['geo_ok']} t {pos['t_s']} s" if pos else "-")
                  + f" | max neg inl {max([o['inliers'] for o in out if o['cand'] != 'pos'], default=0)}",
                  file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
