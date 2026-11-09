#!/usr/bin/env python3
"""How far can XoFTR candidates be batched? Speed, GPU memory and result equality per batch size.

    SD_MAP=... SD_MODELS=... SD_PREPROCESS=... python3 4-2_table_6_batch_check.py DATASET_DIR [--frames 8] [--k 8]
            [--batches 1,2,4,8] [--backends torch,autocast_bf16] [--no-share]

For each frame: the solution's query at matching resolution and its top-K retrieval crops (all the same size),
processed in chunks of B with XoFTRMatcher.match_batch (B = 1: the one-at-a-time __call__ the solution uses).
Every candidate's matches go through the solution's own post-processing (Localiser.evaluate_matches).
Reported per backend and B: ms per pair, speed-up vs B = 1, peak GPU memory, and against B = 1: same accept
decision, inlier difference, position difference. An out-of-memory B is reported as such.
"""
import argparse
import csv
import math
import os
import statistics
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.environ.get("SD_CODE") or os.path.join(HERE, "..", "..", "code")))
from sd import geo, settings  # noqa: E402
from sd.localise import Localiser  # noqa: E402
from sd.query import prepare  # noqa: E402


def frame_inputs(loc, r, ds, k):
    import cv2

    meta = {kk: v for kk, v in r.items() if "gtruth" not in kk}
    q = prepare(meta, os.path.join(ds, "images", r["filename"]))
    lat_sc, lon_sc = float(r["lat_sc"]), float(r["lon_sc"])
    settings.TOP_K = k
    g, cands = loc.candidates(q, lat_sc, lon_sc)
    qi = q["info"]; ho, wo = qi["shape"]
    margin_m = settings.CROP_MARGIN_TILES * settings.TILE_PX * g
    wc_m, hc_m = wo * qi["gsd"] + 2 * margin_m, ho * qi["gsd"] + 2 * margin_m
    g_m = max(qi["gsd"] / settings.MATCH_UPSAMPLE, max(wc_m, hc_m) / settings.MATCH_LONG_SIDE)
    wc, hc = int(round(wc_m / g_m)), int(round(hc_m / g_m))
    rw, rh = max(16, int(round(wo * qi["gsd"] / g_m))), max(16, int(round(ho * qi["gsd"] / g_m)))
    qimg = cv2.resize(q["image"], (rw, rh), interpolation=cv2.INTER_AREA if rw <= wo else cv2.INTER_LINEAR)
    qmask = cv2.resize(q["valid"].astype(np.uint8), (rw, rh), interpolation=cv2.INTER_NEAREST) > 0
    sx, sy = rw / wo, rh / ho
    quav = ((qi["uav_px"][0] + 0.5) * sx - 0.5, (qi["uav_px"][1] + 0.5) * sy - 0.5)
    crops = []
    for lat_t, lon_t, _ in cands:
        sat, smask = loc.maps.render(lat_t, lon_t, g_m, wc, hc)
        if smask.mean() >= 0.2:
            crops.append((lat_t, lon_t, sat, smask))
    return dict(name=r["filename"][:8], qimg=qimg, qmask=qmask, quav=quav, g_m=g_m, wc=wc, hc=hc,
                lat_sc=lat_sc, lon_sc=lon_sc, crops=crops)


def run(loc, f, B):
    m = loc.matcher
    outs = []
    for i in range(0, len(f["crops"]), B):
        ch = f["crops"][i:i + B]
        if B == 1:
            outs.append(m(f["qimg"], f["qmask"], ch[0][2], ch[0][3]))
        else:
            outs += m.match_batch(f["qimg"], f["qmask"], [c[2] for c in ch], [c[3] for c in ch])
    return [loc.evaluate_matches(p0, p1, f["qmask"], c[3], f["quav"], f["g_m"], c[0], c[1], f["wc"], f["hc"],
                                 f["lat_sc"], f["lon_sc"]) for (p0, p1, _), c in zip(outs, f["crops"])]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset")
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--batches", default="1,2,4,8")
    ap.add_argument("--backends", default="torch,autocast_bf16")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--no-share", action="store_true", help="repeat the query's backbone per crop")
    ap.add_argument("--out", default="batch_check.csv")
    a = ap.parse_args()
    settings.XOFTR_BATCH_SHARE_QUERY = not a.no_share
    mp = os.path.join(a.dataset, "metadata.csv")
    rows = list(csv.DictReader(open(mp if os.path.isfile(mp) else os.path.join(a.dataset, "images", "metadata.csv"))))
    rows = rows[:: max(1, len(rows) // a.frames)][: a.frames]
    settings.XOFTR_BACKEND = "torch"
    loc = Localiser()
    frames = [frame_inputs(loc, r, a.dataset, a.k) for r in rows]
    sizes = sorted({(f["hc"], f["wc"]) for f in frames})
    print(f"{len(frames)} frames x {a.k} candidates | crop sizes {sizes[:3]}... | share query {not a.no_share} | "
          f"{torch.cuda.get_device_name(0)}", flush=True)
    table = []
    for backend in a.backends.split(","):
        loc.matcher.set_backend(backend)
        ref = None
        for B in [int(b) for b in a.batches.split(",")]:
            times, npairs, res_all, oom = [], 0, [], False
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            try:
                for f in frames:
                    run(loc, f, B)  # warm-up per size
                    for _ in range(a.reps):
                        torch.cuda.synchronize(); t = time.perf_counter()
                        res = run(loc, f, B)
                        torch.cuda.synchronize(); times.append(time.perf_counter() - t)
                    npairs += len(f["crops"])
                    res_all.append(res)
            except torch.cuda.OutOfMemoryError:
                oom = True
            peak = torch.cuda.max_memory_allocated() / 2 ** 20
            if oom:
                table.append({"backend": backend, "B": B, "oom": True, "peak_mb": round(peak)})
                print(f"{backend:14s} B={B}: OUT OF MEMORY (peak {peak:.0f} MB)", flush=True)
                torch.cuda.empty_cache()
                continue
            ms = 1000 * sum(times) / (a.reps * npairs)
            if B == 1:
                ref = res_all
            same = dino = 0; dpos, dinl = [], []
            for rf, rb in zip(ref, res_all):
                for x, y in zip(rf, rb):
                    same += (x["ok"] == y["ok"]); dino += 1
                    dinl.append(abs(x["inliers"] - y["inliers"]))
                    if "lat" in x and "lat" in y:
                        dpos.append(float(geo.haversine_m(x["lat"], x["lon"], y["lat"], y["lon"])))
            accepted = sum(y["ok"] for rb in res_all for y in rb)
            row = {"backend": backend, "B": B, "oom": False, "ms_per_pair": round(ms, 1), "peak_mb": round(peak),
                   "same_accept": f"{same}/{dino}", "accepted": accepted,
                   "inlier_diff_median": statistics.median(dinl) if dinl else 0, "inlier_diff_max": max(dinl or [0]),
                   "dpos_median_m": round(statistics.median(dpos), 3) if dpos else "",
                   "dpos_max_m": round(max(dpos), 3) if dpos else ""}
            table.append(row)
            b1 = next(r["ms_per_pair"] for r in table if r["backend"] == backend and r["B"] == 1 and not r["oom"])
            print(f"{backend:14s} B={B}: {ms:7.0f} ms/pair ({b1 / ms:4.2f}x vs B=1) | peak GPU {peak:6.0f} MB | "
                  f"same accept {same}/{dino} | accepted {accepted} | inliers diff med/max {row['inlier_diff_median']}/"
                  f"{row['inlier_diff_max']} | position diff med/max {row['dpos_median_m']}/{row['dpos_max_m']} m", flush=True)
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=sorted({k for r in table for k in r}))
        w.writeheader()
        w.writerows(table)
    print(f"-> {a.out}")


if __name__ == "__main__":
    main()
