#!/usr/bin/env python3
"""Retrieval study on held-out frames, ranked exactly like the solution (centring + NMS), per descriptor.

    SD_MODELS=... python3 retrieval_study.py MAP_DIR HELDOUT_DIR TUNE_DIR WORK_DIR [--n 440] [--levels ...]

HELDOUT_DIR: images/ + metadata.csv with the moved prior (lat_sc/lon_sc) and the truth (lat_gtruth/lon_gtruth).
TUNE_DIR:    the 60 tuning frames; their mean query descriptor is the thermal mean of each descriptor.
WORK_DIR:    tile renders and features cached by descriptor_eval.py (tiles_<g>.npz / feat_<g>.npz) are reused.

For each query and descriptor: centred cosine ranking (query - thermal mean, tile - level mean, L2), NMS at
0.5 tile like sd/localise.py, at 1 or 2 levels; "good" = a candidate within half a tile of the true footprint
centre (its crop then holds the footprint). Reports recall@{1,4,8,16,32,48} and writes per-query ranks.
"""
import argparse
import csv
import math
import os
import sys

import numpy as np

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
sys.path.insert(0, os.path.join(here, "..", "code"))
import descriptor_eval as de  # noqa: E402
from sd import geo, settings  # noqa: E402
from sd.query import prepare  # noqa: E402


def load_rows(d):
    p = os.path.join(d, "metadata.csv")
    return list(csv.DictReader(open(p, newline="")))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("map_dir")
    ap.add_argument("heldout")
    ap.add_argument("tune")
    ap.add_argument("work")
    ap.add_argument("--n", type=int, default=440)
    ap.add_argument("--levels", type=float, nargs="+", default=None)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    T = settings.TILE_PX
    rows = load_rows(a.heldout)
    rows = rows[:: max(1, len(rows) // a.n)][: a.n]
    queries = []
    for r in rows:
        q = prepare(r, os.path.join(a.heldout, "images", r["filename"]))
        ce, cn = q["centre_offset_m"]
        queries.append((r, q, geo.local_to_latlon(ce, cn, float(r["lat_gtruth"]), float(r["lon_gtruth"]))))
    tune = [prepare(r, os.path.join(a.tune, "images", r["filename"])) for r in load_rows(a.tune)]
    levels_all = list(settings.TILE_GSD_LEVELS)

    def near(g, k):
        return sorted(levels_all, key=lambda L: abs(math.log(g / L)))[:k]

    levels = a.levels or sorted({L for _, q, _ in queries for L in near(q["preview_gsd"], 2)})
    print("levels", levels, flush=True)
    missing = [g for g in levels if not os.path.isfile(os.path.join(a.work, f"feat_{g}.npz"))
               and not os.path.isfile(os.path.join(a.work, f"tiles_{g}.npz"))]
    if missing:
        sys.exit(f"render the tiles first: descriptor_eval.py MAP DATASET {a.work} --levels {' '.join(map(str, missing))} --render-only")

    enc = de.DinoEncoder()
    qf = [de.features(enc, q["preview"][None]) for _, q, _ in queries]
    tf = [de.features(enc, q["preview"][None]) for q in tune]
    D = list(de.DESCRIPTORS)
    tmean = {d: np.mean([f[d][0] for f in tf], 0) for d in D}
    tiles = {}
    for g in levels:
        path = os.path.join(a.work, f"feat_{g}.npz")
        if not os.path.isfile(path):
            z = np.load(os.path.join(a.work, f"tiles_{g}.npz"))
            feats = {k: [] for k in D}
            for b in range(0, len(z["u8"]), a.batch):
                f = de.features(enc, z["u8"][b:b + a.batch])
                for k in D:
                    feats[k].append(f[k].astype(np.float16))
            np.savez(path, ll=z["ll"], **{k.replace("+", "_"): np.concatenate(v) for k, v in feats.items()})
            print(f"level {g}: embedded {len(z['ll'])} tiles", flush=True)
        z = np.load(path)
        ll = z["ll"]
        cen = {}
        for d in D:
            f = z[d.replace("+", "_")].astype(np.float32)
            cen[d] = de.l2(f - f.mean(0))
        tiles[g] = (ll, cen)

    table, per_q = [], []
    for d in D:
        qc = [de.l2(f[d][0] - tmean[d]) for f in qf]
        for k_lv in (1, 2):
            ranks = []
            for qi, (r, q, (flat, flon)) in enumerate(queries):
                g0 = near(q["preview_gsd"], 1)[0]
                tile_m = T * g0
                ce, cn = q["centre_offset_m"]
                pool = []
                for g in near(q["preview_gsd"], k_lv):
                    ll, cen = tiles[g]
                    e, n = geo.approx_offsets_m(ll[:, 0], ll[:, 1], float(r["lat_sc"]), float(r["lon_sc"]))
                    rad = settings.SEARCH_RADIUS_M + settings.SEARCH_MARGIN_M + math.hypot(ce, cn) + T * g / 2
                    sel = np.flatnonzero(e * e + n * n <= rad * rad)
                    sc = cen[d][sel] @ qc[qi]
                    top = sel[np.argsort(-sc)][:3000]
                    s_of = dict(zip(sel.tolist(), sc.tolist()))
                    pool += [(s_of[int(i)], float(e[i]), float(n[i]), float(ll[i, 0]), float(ll[i, 1])) for i in top]
                pool.sort(key=lambda t: -t[0])
                picked, nms = [], settings.NMS_RADIUS_TILES * tile_m
                rank = None
                for c in pool:
                    if all((c[1] - p[1]) ** 2 + (c[2] - p[2]) ** 2 > nms * nms for p in picked):
                        picked.append(c)
                        te, tn = geo.approx_offsets_m(np.array([c[3]]), np.array([c[4]]), flat, flon)
                        if math.hypot(float(te[0]), float(tn[0])) <= tile_m / 2:
                            rank = len(picked)
                            break
                        if len(picked) >= 64:
                            break
                ranks.append(rank)
                per_q.append((r["filename"], d, k_lv, rank if rank else ""))
            row = {"descriptor": d, "levels": k_lv, "queries": len(ranks),
                   **{f"r@{k}": round(sum(1 for x in ranks if x and x <= k) / len(ranks), 3) for k in (1, 4, 8, 16, 32, 48)}}
            table.append(row)
            print(row, flush=True)
    out = a.out or os.path.join(a.work, "retrieval_study.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    with open(out.replace(".csv", "_ranks.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filename", "descriptor", "levels", "rank"])
        w.writerows(per_q)
    print("wrote", out)


if __name__ == "__main__":
    main()
