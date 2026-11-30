#!/usr/bin/env python3
"""Dev only: rerank the trained CAEVL funnel's top-N candidates with handcrafted multimodal matchers (CFOG, RIFT).

    python rerank_handcrafted.py run PREP.npz DATASET CAEVL_PRE WEIGHTS CACHE --tune T --test T --out DIR
                                 [--max-n 64] [--workers 32] [--limit N]
    python rerank_handcrafted.py selftest

Candidates: CAEVL (WEIGHTS, tile tokens from CAEVL_PRE) with centring (tile tokens minus their level mean, query
minus the leave-one-out mean of the tuning queries), query Canny 30/90 + blur 1: the best configuration so far
(test funnel R@16 0.734). Per frame, the search disc is scored and NMS (0.5 tile) keeps the top N, in cosine
order: the same pool the funnel takes its top 16/32 from. A hit = candidate within half a tile of the true
footprint centre (the funnel rule). The pool order up to 32 is asserted equal to sweep.py's funnel rank.

Rerank, as ref2_handcrafted_rerank_replay.py (functions in handcrafted.py, defaults unchanged, nothing tuned on
these frames): the full north-up thermal image (sd.query.prepare, before the square stretch) is resampled to
the candidate level's GSD, then CFOG (masked NCC over all shifts by FFT: peak and robust z of the peak) and RIFT
(phase-congruency keypoints, MIM descriptors, mutual NN + translation consensus: inliers) against the 256 px
PAN tile replayed from the eval cache. Orders: cosine, CFOG peak, CFOG z, RIFT inliers, RRF(cosine, CFOG peak),
RRF(cosine, RIFT) with 1/(60 + rank); ties and NaN keep the cosine order. "Refined": tile centre + the matcher's
shift lands within half a tile of the true footprint centre.

Outputs in DIR: candidates.csv (every pool candidate and its scores), ranks.csv (retrieval_eval format, variant =
order; funnel_rank = position of the first hit in that order, for report.py), summary.txt.
"""
import argparse
import csv
import json
import math
import multiprocessing
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "submission", "code"))
import handcrafted as hc  # noqa: E402
from sd import geo, settings  # noqa: E402
from sd.localise import nms_topk  # noqa: E402
from sweep import Caevl, Discs, centre_queries, level_means, ranks, sign_p, unit  # noqa: E402

KS = (1, 4, 8, 16, 32, 64, 128)
RRF_K = 60.0
ORDERS = {"cosine": "cosine", "cfog_peak": "cfog_peak", "cfog_z": "cfog_z", "rift_inliers": "rift_inliers",
          "rrf_cfog": "rrf_cfog", "rrf_rift": "rrf_rift"}
P = dict(cfog_orients=9, cfog_sigma=1.5, rift_scales=4, rift_orients=6, rift_patch=48, rift_tol=3.0, min_overlap=0.5)


# ---------------------------------------------------------------- per frame (worker)
def match_frame(job):
    """CFOG + RIFT of one frame's query against its pool tiles. Returns per-candidate dicts and timings."""
    t0 = time.perf_counter()
    gt, qg, qv = job["gt"], job["qimg"], job["qvalid"]
    qv = hc.clean_mask(qv, 7, 3)  # as ref2's load_gray: close holes, drop the footprint border band
    Qf, qin = hc.cfog_features(qg, qv, P["cfog_orients"], P["cfog_sigma"])
    pq, dq = hc.rift_features(qg, qv, P["rift_scales"], P["rift_orients"], P["rift_patch"])
    tq = time.perf_counter() - t0
    out, qcache, tc, tr = [], {}, 0.0, 0.0
    h, w = qg.shape
    for timg, tval, te, tn in zip(job["timg"], job["tval"], job["te"], job["tn"]):
        tg, tv = timg.astype(np.float32) / 255, hc.clean_mask(tval, 7, 3)
        t1 = time.perf_counter()
        Tf, tin = hc.cfog_features(tg, tv, P["cfog_orients"], P["cfog_sigma"])
        peak, z, sc = hc.cfog_match(Qf, qin, Tf, tin, P["min_overlap"], qcache)
        t2 = time.perf_counter()
        pt, dt = hc.rift_features(tg, tv, P["rift_scales"], P["rift_orients"], P["rift_patch"])
        inl, nm, sr = hc.rift_match(pq, dq, pt, dt, P["rift_tol"])
        t3 = time.perf_counter()
        tc, tr = tc + t2 - t1, tr + t3 - t2
        err = {}
        for name, s in (("cfog", sc), ("rift", sr)):  # query centre in tile px -> estimated footprint centre
            if np.isfinite(s[0]):
                de = (s[0] + (w - 1) / 2 - (tg.shape[1] - 1) / 2) * gt
                dn = ((tg.shape[0] - 1) / 2 - s[1] - (h - 1) / 2) * gt
                err[name] = float(math.hypot(te + de, tn + dn))
            else:
                err[name] = math.nan
        out.append(dict(cfog_peak=peak, cfog_z=z, rift_inliers=inl, rift_matches=nm,
                        cfog_err_m=err["cfog"], rift_err_m=err["rift"]))
    return out, dict(query_s=tq, cfog_s=tc, rift_s=tr, n=len(out), query_kp=len(pq), total_s=time.perf_counter() - t0)


# ---------------------------------------------------------------- report helpers
def first_hit(order_hits):
    return next((i + 1 for i, hflag in enumerate(order_hits) if hflag), math.inf)


def mcnemar(b, c):
    n = b + c
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n) if n else 1.0


def order_of(rows, key):
    if key == "cosine":
        return list(range(len(rows)))
    v = [(-(r[key] if np.isfinite(r[key]) else -np.inf), i) for i, r in enumerate(rows)]
    return [i for _, i in sorted(v)]


def summarise(F, frames, label, n_pool):
    lines = [f"[{label}, n={len(frames)}]"]
    base = {k: F[k]["first"]["cosine"] for k in frames}
    for o in ORDERS:
        r = [F[k]["first"][o] for k in frames]
        line = f"  {o:<14} " + "  ".join(f"@{K} {np.mean([x <= K for x in r]):6.1%}" for K in KS if K <= n_pool)
        if o != "cosine":
            parts = []
            for K in (16, 32):
                b = sum(x <= K < base[k] for x, k in zip(r, frames))
                c = sum(base[k] <= K < x for x, k in zip(r, frames))
                parts.append(f"@{K} +{b}/-{c} p={mcnemar(b, c):.3g}")
            line += "   paired vs cosine: " + "  ".join(parts)
        lines.append(line)
    ub = np.mean([F[k]["any_hit"] for k in frames])
    lines.append(f"  {'upper bound':<14} {ub:6.1%} (a hit anywhere in the top {n_pool})")
    for o in ("cfog_peak", "rift_inliers"):
        r = [F[k]["refined"][o] for k in frames]
        lines.append(f"  refined {o:<14} " + "  ".join(f"@{K} {np.mean([x <= K for x in r]):6.1%}" for K in KS if K <= n_pool))
    return lines


# ---------------------------------------------------------------- run
def run(a):
    from sd.query import prepare
    tiles = np.load(os.path.join(a.pre, "tiles.npy"))
    tok = np.load(os.path.join(a.pre, "tokens.npy")).astype(np.float32)
    D = Discs(a.prep, tiles)
    names = list(D.names)
    tune = sorted(names.index(f) for f in open(a.tune).read().split())
    test = sorted(names.index(f) for f in open(a.test).read().split())
    frames = sorted(set(tune) | set(test))[: a.limit] if a.limit else sorted(set(tune) | set(test))
    T = tok.copy()
    for g, mu in level_means(tiles, tok).items():
        sel = np.isclose(tiles[:, 0], g)
        T[sel] = unit(tok[sel] - mu)
    q = centre_queries(Caevl(a.weights).query(D, {}), D, tune)
    z = np.load(os.path.join(a.cache, "keys.npz"))
    cent, kept = z["cent"], z["kept"]
    at = {tuple(map(float, cent[i])): int(i) for i in kept}
    img = np.load(os.path.join(a.cache, "img.npy"), mmap_mode="r")
    msk = np.load(os.path.join(a.cache, "mask.npy"), mmap_mode="r")
    meta = {r["filename"]: r for r in csv.DictReader(open(os.path.join(a.dataset, "metadata.csv")))}

    jobs, pools = [], {}
    for k in frames:
        it = D.items[k]
        s = T[it["idx"]] @ q[k]
        tile_m = settings.TILE_PX * it["g"]
        pick = nms_topk(s, it["e"], it["n"], tile_m, a.max_n)
        hit = it["dist"][pick] <= tile_m / 2
        f_ref = ranks(s, it)[1]  # sweep.py's funnel rank (top 32): the pool order must reproduce it
        assert first_hit(hit[:32]) == f_ref, (D.names[k], first_hit(hit[:32]), f_ref)
        ti = it["idx"][pick]
        alt, pg, ce, cn, fla, flo, lsc, osc = D.meta[k]
        te, tn = geo.approx_offsets_m(tiles[ti, 1], tiles[ti, 2], fla, flo)  # tile centre - true footprint centre
        rows = [at[(float(g), float(la), float(lo))] for g, la, lo in tiles[ti, :3]]
        tval = np.stack([np.unpackbits(msk[r], axis=-1, count=settings.TILE_PX).astype(bool) for r in rows])
        Q = prepare(meta[D.names[k]], os.path.join(a.dataset, "images", D.names[k]))
        ho, wo = Q["image"].shape
        g0, gt = Q["info"]["gsd"], it["g"]
        w, h = max(8, round(wo * g0 / gt)), max(8, round(ho * g0 / gt))
        interp = cv2.INTER_AREA if w < wo else cv2.INTER_LINEAR
        qimg = cv2.resize(Q["image"].astype(np.float32), (w, h), interpolation=interp)
        qval = cv2.resize(Q["valid"].astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        jobs.append(dict(k=k, gt=gt, qimg=qimg, qvalid=qval, timg=np.stack([img[r] for r in rows]), tval=tval,
                         te=te, tn=tn))
        pools[k] = dict(cos=s[pick], hit=hit, tile=ti, g=gt, alt=alt, pg=pg, tile_m=tile_m)
    print(f"{len(jobs)} frames x top {a.max_n}; {a.workers} workers", flush=True)

    F, timings, t0 = {}, [], time.perf_counter()
    # spawn, not fork: the parent already runs torch/CUDA threads, and forked workers deadlock on their locks
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(a.workers, mp_context=ctx, initializer=cv2.setNumThreads, initargs=(1,)) as ex:
        for n, (job, (res, tim)) in enumerate(zip(jobs, ex.map(match_frame, jobs, chunksize=1)), 1):
            k, pl = job["k"], pools[job["k"]]
            rows = [dict(r, cosine=float(c), hit=bool(hh)) for r, c, hh in zip(res, pl["cos"], pl["hit"])]
            nrank = len(rows)
            for name, key in (("cfog", "cfog_peak"), ("rift", "rift_inliers")):
                o = order_of(rows, key)
                for pos, i in enumerate(o, 1):
                    rows[i][f"rank_{name}"] = pos
            for i, r in enumerate(rows):
                for name in ("cfog", "rift"):
                    r[f"rrf_{name}"] = 1 / (RRF_K + i + 1) + 1 / (RRF_K + r[f"rank_{name}"])
            first = {o: first_hit([rows[i]["hit"] for i in order_of(rows, key)]) for o, key in ORDERS.items()}
            refined = {}
            for o, nm in (("cfog_peak", "cfog"), ("rift_inliers", "rift")):
                ok = [(rows[i][f"{nm}_err_m"] <= pl["tile_m"] / 2) and (nm != "rift" or rows[i]["rift_inliers"] > 0)
                      for i in order_of(rows, o)]
                refined[o] = first_hit(ok)
            F[k] = dict(rows=rows, first=first, refined=refined, any_hit=bool(pl["hit"].any()), n=nrank)
            timings.append(tim)
            if n % 50 == 0 or n == len(jobs):
                print(f"  {n}/{len(jobs)} frames ({time.perf_counter() - t0:.0f} s)", flush=True)
    write(a, D, F, pools, timings, frames, tune, test, time.perf_counter() - t0)


def write(a, D, F, pools, timings, frames, tune, test, wall):
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "candidates.csv"), "w", newline="") as f:
        cols = ["filename", "alt", "pool_rank", "tile_index", "hit", "cosine", "cfog_peak", "cfog_z", "rift_inliers",
                "rift_matches", "cfog_err_m", "rift_err_m", "rank_cfog", "rank_rift", "rrf_cfog", "rrf_rift"]
        wr = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        wr.writeheader()
        for k in frames:
            for i, r in enumerate(F[k]["rows"]):
                wr.writerow(dict(r, filename=D.names[k], alt=pools[k]["alt"], pool_rank=i + 1,
                                 tile_index=int(pools[k]["tile"][i])))
    with open(os.path.join(a.out, "ranks.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["filename", "variant", "rank", "funnel_rank", "alt", "preview_gsd"])
        for o in ORDERS:
            for k in frames:
                fr = F[k]["first"][o]
                wr.writerow([D.names[k], o, "", "" if fr == math.inf else fr, pools[k]["alt"], round(pools[k]["pg"], 3)])
    tm = {key: sum(t[key] for t in timings) for key in ("query_s", "cfog_s", "rift_s", "n")}
    head = [f"CAEVL ({a.weights}) + centring, top {a.max_n} NMS picks reranked by CFOG / RIFT "
            f"(ref2 defaults: {json.dumps(P)})",
            f"CPU per tile (1 core): CFOG {tm['cfog_s'] / tm['n'] * 1000:.1f} ms, RIFT {tm['rift_s'] / tm['n'] * 1000:.0f} ms; "
            f"per query features {tm['query_s'] / len(timings) * 1000:.0f} ms; wall {wall:.0f} s",
            "R@K = first hit (within half a tile of the true footprint centre) in the top K of each order; "
            "paired = frames the order hits within K and cosine misses / the reverse, exact McNemar p.", ""]
    lines = list(head)
    for label, fs in (("test", [k for k in frames if k in set(test)]), ("tune", [k for k in frames if k in set(tune)]),
                      ("all", frames)):
        if fs:
            lines += summarise(F, fs, label, a.max_n) + [""]
    text = "\n".join(lines)
    open(os.path.join(a.out, "summary.txt"), "w").write(text + "\n")
    print(text, flush=True)


# ---------------------------------------------------------------- self-test
def selftest():
    """A known shift between a PAN-like tile and a contrast-inverted, blurred, noisy crop must be recovered."""
    rng = np.random.default_rng(0)
    base = cv2.GaussianBlur(rng.random((256, 256)).astype(np.float32), (0, 0), 4)
    base = cv2.normalize(base, None, 0, 1, cv2.NORM_MINMAX)
    blobs = np.zeros((256, 256), np.float32)
    for _ in range(40):  # sharp structures (fields, roads) so corners exist
        x, y, w, h = rng.integers(0, 230, 4)
        cv2.rectangle(blobs, (int(x), int(y)), (int(x + w % 40 + 5), int(y + h % 40 + 5)), float(rng.random()), -1)
    tile = np.clip(0.4 * base + 0.6 * blobs, 0, 1).astype(np.float32)
    dx, dy = 37, 21
    qimg = 1 - tile[dy:dy + 160, dx:dx + 180]  # contrast inversion (PAN vs LWIR)
    qimg = np.clip(cv2.GaussianBlur(qimg, (0, 0), 0.8) + rng.normal(0, 0.01, qimg.shape), 0, 1).astype(np.float32)
    qv = np.ones(qimg.shape, bool)
    tv = np.ones(tile.shape, bool)
    Qf, qin = hc.cfog_features(qimg, qv)
    Tf, tin = hc.cfog_features(tile, tv)
    peak, z, s = hc.cfog_match(Qf, qin, Tf, tin)
    assert abs(s[0] - dx) <= 1 and abs(s[1] - dy) <= 1, ("cfog", s, peak)
    pq, dq = hc.rift_features(qimg, qv)
    pt, dt = hc.rift_features(tile, tv)
    inl, nm, sr = hc.rift_match(pq, dq, pt, dt)
    print(f"selftest: CFOG shift {s} (true {dx}, {dy}), peak {peak:.2f}, z {z:.1f}; "
          f"RIFT {inl} inliers / {nm} matches, shift {tuple(round(v, 1) for v in sr)}")
    assert inl >= 5 and abs(sr[0] - dx) <= 2 and abs(sr[1] - dy) <= 2, ("rift", inl, sr)
    print("selftest ok")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "selftest"])
    ap.add_argument("args", nargs="*")
    ap.add_argument("--tune")
    ap.add_argument("--test")
    ap.add_argument("--out", default="rerank_handcrafted")
    ap.add_argument("--max-n", type=int, default=64)
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    if a.cmd == "selftest":
        return selftest()
    a.prep, a.dataset, a.pre, a.weights, a.cache = a.args
    run(a)


if __name__ == "__main__":
    main()
