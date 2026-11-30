#!/usr/bin/env python3
"""Reranker headroom: how often is a right tile anywhere in the top-N coarse candidates (DEV set only)?

A reranker between coarse retrieval and XoFTR can only promote a right tile that is already in the pool it
reranks. This measures recall@N of the frozen coarse stage (code/sd, Localiser.candidates maths: level choice,
search disc around lat_sc/lon_sc, centred DINOv3 CLS, greedy NMS) for N up to --max-n, with no fine matching.

  right tile   a tile within half a tile size of the TRUE footprint centre (as diagnose_stages.py
               coarse_rank_topk); its rank is counted in the NMS list, i.e. in what would be passed on.
  rank_all     rank of the single nearest tile among ALL tiles in the disc, before NMS (diagnose_stages.py).
  reachable    the map has a tile within half a tile size of the truth at the chosen level at all.

Ground truth is used only to label hits. The prior must NOT be the truth: run on a tools/perturb_sc.py copy.

    SD_MAP=... SD_MODELS=... SD_PREPROCESS=... python3 scripts/rerank_headroom.py DATASET_DIR OUT_DIR \
        [--frames validation_frames.csv] [--max-n 128] [--limit N]

OUT_DIR: summary.txt, frames.csv (per frame), candidates.csv (top --max-n per frame, with tile index into the
level's token array, score and distance to the truth) and queries.npz (query descriptors as ranked), so rerankers
that need only descriptors (CSLS, neighbour smoothing, learned score fusion) can be replayed offline without a GPU.
"""
import argparse
import csv
import math
import os
import statistics
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
from sd import geo, settings  # noqa: E402
import sd.localise as sl  # noqa: E402
from sd.query import prepare  # noqa: E402

KS = (1, 2, 4, 8, 16, 32, 64, 128)
ALT_BANDS = [(0, 300), (300, 1000), (1000, 2000), (2000, math.inf)]  # as evidence/dev_eval.py


def coarse_localiser():
    """The frozen Localiser without XoFTR (not needed here; saves its load and warm-up)."""
    real = sl.XoFTRMatcher, sl.warmup
    sl.XoFTRMatcher, sl.warmup = (lambda *a, **k: None), (lambda *a, **k: None)
    try:
        return sl.Localiser()
    finally:
        sl.XoFTRMatcher, sl.warmup = real


def nms_order(order, e, n, radius_m, max_n):
    """Greedy NMS in score order, exactly as Localiser.candidates, but up to max_n picks."""
    picked, pe, pn = [], [], []
    r2 = radius_m * radius_m
    for i in order:
        if pe:
            de, dn = np.asarray(pe) - e[i], np.asarray(pn) - n[i]
            if (de * de + dn * dn <= r2).any():
                continue
        picked.append(int(i))
        pe.append(e[i])
        pn.append(n[i])
        if len(picked) >= max_n:
            break
    return picked


def recall_line(name, ranks, n, ks):
    return f"{name:<34} n={n:4d} | " + "  ".join(f"@{k} {sum(r is not None and r <= k for r in ranks) / n:5.1%}"
                                              for k in ks)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset")
    ap.add_argument("out")
    ap.add_argument("--frames", help="CSV with a filename column: evaluate only these frames (e.g. a held-out split)")
    ap.add_argument("--max-n", type=int, default=max(KS))
    ap.add_argument("--limit", type=int)
    ap.add_argument("--allow-unperturbed", action="store_true",
                    help="run even if lat_sc/lon_sc equal the truth (recall is then inflated)")
    a = ap.parse_args()

    meta_path = os.path.join(a.dataset, "metadata.csv")
    if not os.path.isfile(meta_path):
        meta_path = os.path.join(a.dataset, "images", "metadata.csv")
    with open(meta_path, newline="") as f:
        rows = list(csv.DictReader(f))
    if a.frames:
        with open(a.frames, newline="") as f:
            keep = {r["filename"] for r in csv.DictReader(f)}
        rows = [r for r in rows if r["filename"] in keep]
    rows = rows[: a.limit] if a.limit else rows
    if not rows:
        sys.exit("no frames selected")
    same = sum(abs(float(r["lat_sc"]) - float(r["lat_gtruth"])) < 1e-7
               and abs(float(r["lon_sc"]) - float(r["lon_gtruth"])) < 1e-7 for r in rows)
    if same > len(rows) // 2 and not a.allow_unperturbed:
        sys.exit(f"{same}/{len(rows)} frames have lat_sc == truth: run on a tools/perturb_sc.py copy "
                 "(or pass --allow-unperturbed)")
    os.makedirs(a.out, exist_ok=True)

    loc = coarse_localiser()
    recs, cand_rows, qdesc = [], [], {}
    t_all = time.time()
    for i, r in enumerate(rows):
        name = r["filename"]
        meta = {k: v for k, v in r.items() if "gtruth" not in k}  # what serve sees
        lat_sc, lon_sc = float(r["lat_sc"]), float(r["lon_sc"])
        lat_gt, lon_gt = float(r["lat_gtruth"]), float(r["lon_gtruth"])
        t0 = time.time()
        q = prepare(meta, os.path.join(a.dataset, "images", name))
        ce, cn = q["centre_offset_m"]
        fc_lat, fc_lon = geo.local_to_latlon(ce, cn, lat_gt, lon_gt)  # true footprint centre (label only)

        # ---- same maths as Localiser.candidates, without the TOP_K cut
        g = min(loc.levels, key=lambda L: abs(math.log(q["preview_gsd"] / L)))
        lats, lons, toks = loc.by_level[g]
        tile_m = settings.TILE_PX * g
        e, n = geo.approx_offsets_m(lats, lons, lat_sc, lon_sc)
        radius = settings.SEARCH_RADIUS_M + settings.SEARCH_MARGIN_M + math.hypot(ce, cn) + tile_m / 2
        near = np.flatnonzero(e * e + n * n <= radius * radius)
        rec = {"filename": name, "alt": float(r["alt"]), "level": g, "tile_m": round(tile_m, 1),
               "prior_offset_m": round(float(geo.haversine_m(lat_sc, lon_sc, lat_gt, lon_gt))),
               "tiles_in_disc": int(near.size)}
        if near.size == 0:
            rec.update(reachable=False, rank_all=None, rank_nms=None, seconds=round(time.time() - t0, 2))
            recs.append(rec)
            continue
        qt = loc.query_descriptor(q["preview"])
        qdesc[name] = qt.astype(np.float32)
        scores = toks[near].astype(np.float32) @ qt
        order = near[np.argsort(-scores)]
        picked = nms_order(order, e, n, settings.NMS_RADIUS_TILES * tile_m, a.max_n)

        # ---- labels from the truth
        de, dn = geo.approx_offsets_m(lats[near], lons[near], fc_lat, fc_lon)
        d_near = np.hypot(de, dn)
        tgt = int(np.argmin(d_near))
        score_of = dict(zip(near.tolist(), scores.tolist()))
        pe, pn = geo.approx_offsets_m(lats[picked], lons[picked], fc_lat, fc_lon)
        d_pick = np.hypot(pe, pn)
        hits = np.flatnonzero(d_pick <= tile_m / 2)
        rec.update(reachable=bool(d_near[tgt] <= tile_m / 2), right_tile_dist_m=round(float(d_near[tgt]), 1),
                   right_tile_score=round(float(scores[tgt]), 4), best_score=round(float(scores.max()), 4),
                   rank_all=int((scores > scores[tgt]).sum()) + 1,
                   rank_nms=int(hits[0]) + 1 if hits.size else None, n_picked=len(picked),
                   seconds=round(time.time() - t0, 2))
        recs.append(rec)
        for k, (j, d) in enumerate(zip(picked, d_pick), 1):
            cand_rows.append({"filename": name, "level": g, "nms_rank": k, "tile_index": j,
                              "score": round(score_of[j], 5), "dist_truth_m": round(float(d), 1),
                              "hit": int(d <= tile_m / 2)})
        print(f"{i + 1}/{len(rows)} {name[:8]} alt {rec['alt']:5.0f} L{g} | disc {near.size} | rank_all "
              f"{rec['rank_all']} | rank_nms {rec['rank_nms']} | {rec['seconds']} s", flush=True)

    # ---- outputs
    fields = list(dict.fromkeys(k for x in recs for k in x))
    with open(os.path.join(a.out, "frames.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(recs)
    if cand_rows:
        with open(os.path.join(a.out, "candidates.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(cand_rows[0]))
            w.writeheader()
            w.writerows(cand_rows)
    np.savez_compressed(os.path.join(a.out, "queries.npz"), **qdesc)

    N = len(recs)
    ks = tuple(k for k in KS if k <= a.max_n)
    reach = [x for x in recs if x.get("reachable")]
    lines = [
        f"{a.dataset} | {N} frames{' (' + a.frames + ')' if a.frames else ''} | TOP_K {settings.TOP_K} | "
        f"centring {'on' if settings.CENTRE_DESCRIPTORS else 'off'} | NMS {settings.NMS_RADIUS_TILES} tiles | "
        f"prior offset median {statistics.median(x['prior_offset_m'] for x in recs):.0f} m | "
        f"{time.time() - t_all:.0f} s",
        f"reachable (a right tile exists at the chosen level): {len(reach)}/{N}",
        "",
        "recall@N of a right tile in the NMS list (what a reranker over the top N could see):",
        recall_line("all frames", [x.get("rank_nms") for x in recs], N, ks),
        recall_line("reachable frames", [x.get("rank_nms") for x in reach], max(1, len(reach)), ks),
    ]
    for lo, hi in ALT_BANDS:
        band = [x for x in recs if lo <= x["alt"] < hi]
        if band:
            lines.append(recall_line(f"alt {lo}-{hi if math.isfinite(hi) else 'inf'} m",
                                     [x.get("rank_nms") for x in band], len(band), ks))
    found = [x["rank_all"] for x in recs if x.get("rank_all")]
    if found:
        lines += ["", f"rank_all (nearest tile, before NMS): median {statistics.median(found):g}, "
                      f"mean {statistics.mean(found):.1f}, worst {max(found)}"]
    k0 = settings.TOP_K
    now = sum(x.get("rank_nms") is not None and x["rank_nms"] <= k0 for x in recs) / N
    lines += ["", f"HEADROOM: today XoFTR sees a right tile in {now:.1%} of frames (top {k0}). A perfect reranker over "
                  f"the top N would give recall@N above; the gap is the most a reranker can add at the same K."]
    text = "\n".join(lines)
    with open(os.path.join(a.out, "summary.txt"), "w") as f:
        f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
