#!/usr/bin/env python3
"""Equivalence report: tools/hheld_eval.py output vs the reference online_bench run (coarse-retrieval-explore).

    python tools/hheld_compare.py OUT_DIR REF_PROCESSED_DIR --base REF_CSV --dsmac REF_CSV [--variant heldout]
        [--weights 0.4,0.3,0.3] [--json report.json]

--base: online_bench candidates.csv holding pool c2:base@B (results_online/kratos/test); --dsmac: the one holding
c2:dsmac@B at the same DSMAC GSD (results_online/kratos_g32/test, min_gsd 3.2). Positions are matched at 1 cm (both
sides round to 2 decimals). Prints and optionally writes JSON with:
  query descriptors   cosine of ours vs ext_queries/<name>/native@cover.npz (float16-stored reference)
  base list           per rank: same position as c2:base@B; frames with the whole list identical
  DSMAC pool          the same vs c2:dsmac@B
  signals             on (frame, position) pairs present in both pools: |CFOG peak| diff, RIFT inlier diffs
  final               R@k of zw(pipe, cfog, rift) for ours and the reference; frames with the same first-hit rank
"""
import argparse
import csv
import json
import os
from collections import defaultdict

import numpy as np

from hheld_common import REF_EXT
from sd.hh.pipeline import fuse_order

KS = (1, 4, 8, 16, 32, 128)


def read(path, pool=None, fids=None):
    out = defaultdict(list)
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if (pool is None or r["pool"] == pool) and (fids is None or r["frame_id"] in fids):
                out[r["frame_id"]].append(r)
    for k in out:
        out[k].sort(key=lambda r: int(r.get("pool_rank") or r.get("rank")))
    return out


def fl(x):
    return float(x) if x not in ("", None) else float("nan")


def pos(rows):
    return [(round(fl(r["e"]), 2), round(fl(r["n"]), 2)) for r in rows]


def same(a, b, tol=0.011):
    return abs(a[0] - b[0]) <= tol and abs(a[1] - b[1]) <= tol


def list_cmp(ours, ref):
    """{frame: list} x2 -> per-rank agreement over the reference length, identical-frame count, set overlap."""
    eq_r, tot_r, ident, ov = 0, 0, 0, []
    diff_frames = []
    for f, rl in ref.items():
        ol = ours.get(f, [])
        m = sum(1 for i in range(len(rl)) if i < len(ol) and same(ol[i], rl[i]))
        eq_r += m
        tot_r += len(rl)
        if m == len(rl) and len(ol) >= len(rl):
            ident += 1
        else:
            diff_frames.append(f)
        oset = ol[:len(rl)]
        ov.append(sum(1 for p in rl if any(same(p, q) for q in oset)) / max(1, len(rl)))
    return dict(frames=len(ref), identical_frames=ident, rank_agreement=eq_r / max(1, tot_r),
                mean_set_overlap=float(np.mean(ov)) if ov else float("nan"), differing=diff_frames[:20])


def first_hits(cands, w):
    fh = {}
    for f, rows in cands.items():
        hit = np.array([int(r["hit"]) for r in rows], bool)
        order, _ = fuse_order([fl(r["cfog_peak"]) for r in rows], [fl(r["rift_inliers"]) for r in rows], w, 128)
        h = hit[order]
        fh[f] = int(np.argmax(h)) + 1 if h.any() else None
    return fh


def recall(fh, k, n):
    return sum(1 for v in fh.values() if v is not None and v <= k) / n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("ref")
    ap.add_argument("--base", required=True)
    ap.add_argument("--dsmac", required=True)
    ap.add_argument("--variant", default="heldout")
    ap.add_argument("--weights", default="0.4,0.3,0.3")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    w = [float(x) for x in a.weights.split(",")]
    rep = {}
    fids = set(open(os.path.join(a.out, "done.txt")).read().split())
    rep["frames"] = len(fids)
    # query descriptors
    z = np.load(os.path.join(a.out, "query_desc.npz"))
    ours = {p: {str(k): v for k, v in zip(z["frame_ids"], z[p])} for p in ("caevl", "cvlad")}
    for p, name in REF_EXT[a.variant].items():
        r = np.load(os.path.join(a.ref, "ext_queries", name, "native@cover.npz"))
        table = {str(k): v.astype(np.float32) for k, v in zip(r["frame_ids"], r["desc"])}
        cs = []
        for f, d in ours[p].items():
            t = table[f]
            cs.append(float(d @ t / np.linalg.norm(d) / np.linalg.norm(t)))
        rep[f"query_{p}_cos"] = dict(n=len(cs), min=min(cs), median=float(np.median(cs)),
                                     below_0_9999=int(sum(c < 0.9999 for c in cs)))
    # lists
    ret = {f: pos(rs) for f, rs in read(os.path.join(a.out, "retrieval.csv"), fids=fids).items()}
    ocand = read(os.path.join(a.out, "candidates.csv"), fids=fids)
    rbase = read(a.base, "c2:base@B", fids)
    rds = read(a.dsmac, "c2:dsmac@B", fids)
    rep["base_list"] = list_cmp(ret, {f: pos(rs) for f, rs in rbase.items()})
    rep["dsmac_pool"] = list_cmp({f: pos(rs) for f, rs in ocand.items()}, {f: pos(rs) for f, rs in rds.items()})
    # signals on shared positions
    dc, dr, nr = [], [], 0
    for f, rows in rds.items():
        mine = {p: r for p, r in zip(pos(ocand.get(f, [])), ocand.get(f, []))}
        for p, r in zip(pos(rows), rows):
            o = mine.get(p)
            if o is None:
                continue
            a1, b1 = fl(o["cfog_peak"]), fl(r["cfog_peak"])
            if np.isfinite(a1) and np.isfinite(b1):
                dc.append(abs(a1 - b1))
            elif np.isfinite(a1) != np.isfinite(b1):
                dc.append(np.inf)
            dr.append(abs(fl(o["rift_inliers"]) - fl(r["rift_inliers"])))
            nr += 1
    dc, dr = np.array(dc), np.array(dr)
    rep["signals"] = dict(pairs=nr, cfog_absdiff_p50=float(np.median(dc)) if dc.size else None,
                          cfog_absdiff_p99=float(np.percentile(dc, 99)) if dc.size else None,
                          cfog_absdiff_max=float(dc.max()) if dc.size else None,
                          rift_equal=float((dr == 0).mean()) if dr.size else None,
                          rift_within1=float((dr <= 1).mean()) if dr.size else None,
                          rift_within2=float((dr <= 2).mean()) if dr.size else None,
                          rift_absdiff_max=float(dr.max()) if dr.size else None)
    # final
    fo, fr = first_hits(ocand, w), first_hits(rds, w)
    n = len(fids)
    rep["final"] = dict(weights=w, ours={f"R@{k}": recall(fo, k, n) for k in KS},
                        ref={f"R@{k}": recall(fr, k, n) for k in KS},
                        same_first_hit=sum(1 for f in fids if fo.get(f) == fr.get(f)),
                        both_hit_at16=sum(1 for f in fids if (fo.get(f) or 999) <= 16 and (fr.get(f) or 999) <= 16),
                        only_ours_at16=[f for f in fids if (fo.get(f) or 999) <= 16 < (fr.get(f) or 999)],
                        only_ref_at16=[f for f in fids if (fr.get(f) or 999) <= 16 < (fo.get(f) or 999)])
    bands = defaultdict(list)
    for f, rows in ocand.items():
        bands[rows[0]["band"]].append(f)
    rep["final"]["ours_R@16_by_band"] = {b: (round(sum(1 for f in fs if (fo.get(f) or 999) <= 16) / len(fs), 3), len(fs))
                                          for b, fs in sorted(bands.items())}
    rep["final"]["ref_R@16_by_band"] = {b: round(sum(1 for f in fs if (fr.get(f) or 999) <= 16) / len(fs), 3)
                                         for b, fs in sorted(bands.items())}
    print(json.dumps(rep, indent=1))
    if a.json:
        json.dump(rep, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
