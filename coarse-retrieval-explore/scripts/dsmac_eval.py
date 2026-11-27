"""DSMAC-style coarse retrieval: correlate the north-up thermal preview over the whole search disc (no tiles).

usage: dsmac_eval.py [--split test] [--variants raw,grad,orient] [--min-gsd 1.6] [--limit N]

Classic Digital Scene Matching Area Correlation: scale and heading are known, so the sensed image is slid over
the reference map and the correlation peaks are the candidate positions. Per frame:
  1. query = queries/native@cover/<id>.npz preview (north-up, GSD = its tile level, centred on the footprint centre)
  2. map   = MapSet.render of the square around the prior (lat_sc, lon_sc) covering the harness search radius,
             at gsd_c = max(level, --min-gsd) (the query is resampled to gsd_c too)
  3. score maps by FFT correlation (GPU), one per variant:
       raw     masked zero-mean NCC of intensities
       grad    masked NCC of the gradient magnitude (Gaussian sigma 1 px, Sobel)
       orient  gradient-orientation correlation with doubled angles, exp(2i theta) weighted by magnitude: invariant
               to contrast polarity (thermal vs optical), normalised by the window / template energies
  4. peaks: local maxima, greedy NMS at 0.5 tile (= the harness), up to 200, positions with < 60 % valid map dropped
  5. hit = peak within tile/2 of the true footprint centre (= scripts/evaluate.py)
Writes results/<split>/dsmac/frames.csv (first hit rank per variant) and candidates_<variant>.npz, and prints
hit@1/8/16/32/64 per variant and per altitude band.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F

CRE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if CRE_ROOT not in sys.path:
    sys.path.insert(0, CRE_ROOT)

from cre import config  # noqa: E402
from cre.vendor import geo  # noqa: E402
from cre.vendor.mapsrc import MapSet  # noqa: E402
from cre.dsmac import MAX_PEAKS, correlate_disc, peaks, score_maps  # noqa: E402,F401

KS = (1, 8, 16, 32, 64)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test", choices=["tune", "test"])
    ap.add_argument("--variants", default="raw,grad,orient")
    ap.add_argument("--min-gsd", type=float, default=1.6)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--processed-dir", default=config.PROCESSED_DIR)
    a = ap.parse_args(argv)
    pd_ = a.processed_dir
    variants = a.variants.split(",")
    torch.set_num_threads(os.cpu_count() or 8)  # CPU fallback when the shared GPU is full
    dev = torch.device("cuda")
    with open(os.path.join(pd_, "map_index.json")) as f:
        maps = MapSet.from_index(json.load(f), config.SAT_DIR, pd_)
    with open(os.path.join(pd_, "devset", "frames.csv")) as f:
        frames = [r for r in csv.DictReader(f) if r["split"] == a.split]
    if a.limit:
        frames = frames[: a.limit]
    out_dir = os.path.join(CRE_ROOT, "results", a.split, "dsmac")
    os.makedirs(out_dir, exist_ok=True)
    rows, t0 = [], time.time()
    for i, fr in enumerate(frames, 1):
        fid = fr["frame_id"]
        z = np.load(os.path.join(pd_, "queries", "native@cover", fid + ".npz"))
        level = float(z["level"])
        lat_sc, lon_sc = float(fr["lat_sc"]), float(fr["lon_sc"])
        ds = correlate_disc(maps, z["preview"], z["preview_valid"].astype(bool), level, lat_sc, lon_sc,
                            float(fr["centre_off_e"]), float(fr["centre_off_n"]), variants, a.min_gsd, "cuda")
        smap, east, north, ok, gsd_c, tile_m = ds.scores, ds.east, ds.north, ds.ok, ds.gsd_c, ds.tile_m
        fp_lat, fp_lon = geo.local_to_latlon(float(fr["centre_off_e"]), float(fr["centre_off_n"]),
                                             float(fr["lat_gt"]), float(fr["lon_gt"]))
        te, tn = geo.approx_offsets_m(np.array([fp_lat]), np.array([fp_lon]), lat_sc, lon_sc)
        te, tn = float(np.asarray(te)[0]), float(np.asarray(tn)[0])
        row = {"frame_id": fid, "band": fr["band"], "alt": fr["alt"], "level": level, "gsd_c": gsd_c}
        nms_px = 0.5 * tile_m / gsd_c
        for v in variants:
            pk = peaks(smap[v], ok, nms_px)
            pe = np.array([float(east[0, x]) for _, x in pk])
            pn = np.array([float(north[y, 0]) for y, _ in pk])
            d = np.hypot(pe - te, pn - tn) if len(pk) else np.array([])
            hits = np.flatnonzero(d <= tile_m / 2)
            row[f"first_hit_{v}"] = int(hits[0] + 1) if hits.size else -1
            np.savez(os.path.join(out_dir, f"cand_{v}_{fid}.npz"), east=pe, north=pn,
                     score=np.array([float(smap[v][y, x]) for y, x in pk]), dist=d)
        rows.append(row)
        del smap, ds
        torch.cuda.empty_cache()
        if i % 20 == 0:
            el = time.time() - t0
            print(f"{i}/{len(frames)} frames, {el / i:.1f} s/frame", flush=True)
    with open(os.path.join(out_dir, "frames.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nDSMAC [{a.split}] n={len(rows)} (gsd_c = max(level, {a.min_gsd}))")
    for v in variants:
        r = np.array([row[f"first_hit_{v}"] for row in rows])
        hk = "  ".join(f"hit@{k}={((r >= 1) & (r <= k)).mean():.3f}" for k in KS)
        print(f"  {v:7s} {hk}")
    bands = [b[2] for b in config.ALT_BANDS]
    print("  hit@32 by band:", "  ".join(
        f"{b}: " + "/".join(f"{((np.array([row[f'first_hit_{v}'] for row in rows if row['band'] == b]) >= 1) & (np.array([row[f'first_hit_{v}'] for row in rows if row['band'] == b]) <= 32)).mean():.2f}"
                            for v in variants) for b in bands if any(row['band'] == b for row in rows)))


if __name__ == "__main__":
    main()
