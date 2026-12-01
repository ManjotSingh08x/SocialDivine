#!/usr/bin/env python3
"""Satellite crop render speed: strategies of cre/render_fast.py on REAL coarse lists. Laptop timing, not the Orin.

    python fine_sweep/render_bench.py [--coarse E_heldout] [--n-frames 40] [--kmax 64] [--threads 4]
                                      [--cpus 0,2,4,6] [--strategies s0,s1,...] [--pipeline] [--out ...]

Frames: --n-frames of the test split, stratified by altitude band (seeded), each with the first --kmax positions of
the frozen fusion list --coarse (default E_heldout = CAEVL+CNN-VLAD -> pipeline+CFOG+RIFT, no DSMAC). Crop geometry
is the serve's (fine_match_candidates/geometry.match_geometry at the frame's level). The real lists are used because
their candidates overlap (oracle negatives are spread over 5.5 km and barely overlap, which would understate s3/s4).

The process is pinned to --cpus with OpenCV / BLAS at --threads (the Orin NX at 15 W has 4 cores online). Before
timing, every crop of the frame is rendered once untimed (warm page cache for every strategy alike). Strategies
then run in an order rotated per frame. Per candidate: render ms (s3/s5 also pay a per-frame begin_frame, recorded
separately; s4's lazy blocks are paid by the candidates that first need them). Each crop is compared with s0 at
the same centre (s4: s0 at the snapped centre): mean / p99 abs diff on pixels valid in both, mask disagreement.

--pipeline additionally runs SP+LG (fine_match_candidates SPLGMatcher, 2048 kp, adaptive, query cached) on the GPU
over the same frames: sequential (render, then match, per candidate) vs a 1-worker prefetch that renders the next
candidates while the current one is matched, for s0 and the strategies in --pipeline-strategies.

Outputs (--out, default fine_sweep/results/render_speed, git-ignored): render_pairs.csv, render_frames.csv, pipeline.csv, run.json.
"""
from __future__ import annotations

import argparse
import os
import sys


def _early_threads(argv):
    """Thread caps must be set before numpy / cv2 load."""
    n = "4"
    for i, a in enumerate(argv):
        if a == "--threads" and i + 1 < len(argv):
            n = argv[i + 1]
        elif a.startswith("--threads="):
            n = a.split("=", 1)[1]
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = n


_early_threads(sys.argv)

import concurrent.futures as cf  # noqa: E402
import csv  # noqa: E402
import datetime  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
CRE = os.path.dirname(HERE)
for p in (HERE, CRE, os.path.join(CRE, "fine_match_candidates")):
    if p not in sys.path:
        sys.path.insert(0, p)

import candidates as C  # noqa: E402

BANDS = ("lt150", "150-300", "300-500", "500-800", "800-1200", "ge1200")


def pick_frames(ctxs, n, seed=0):
    """Stratified by band: about n / 6 frames per band (fewer if a band is small), seeded."""
    rng = np.random.default_rng(seed)
    by = {b: sorted((c for c in ctxs if c["band"] == b), key=lambda c: c["frame_id"]) for b in BANDS}
    per = max(1, n // len(BANDS))
    out = []
    for b in BANDS:
        pool = by[b]
        idx = rng.choice(len(pool), size=min(per, len(pool)), replace=False) if pool else []
        out += [pool[i] for i in sorted(idx)]
    return out


def diff_stats(img, valid, img0, valid0):
    if img is None or img0 is None:
        return float("nan"), float("nan"), float("nan")
    b = valid & valid0
    if not b.any():
        return 0.0, 0.0, float((valid != valid0).mean())
    d = np.abs(img - img0)[b]
    return float(d.mean()), float(np.percentile(d, 99)), float((valid != valid0).mean())


def main(argv=None):
    from cre import config
    from cre import render_fast as RF
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--coarse", default="E_heldout", help="frozen fusion list (fusion_sweep/frozen/<name>.json)")
    ap.add_argument("--n-frames", type=int, default=40)
    ap.add_argument("--kmax", type=int, default=64)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--cpus", default="0,2,4,6", help="CPUs to pin to (laptop: one thread per P-core)")
    ap.add_argument("--strategies", default=",".join(RF.NAMES))
    ap.add_argument("--no-diff", action="store_true", help="skip the per-crop comparison with s0")
    ap.add_argument("--pipeline", action="store_true")
    ap.add_argument("--pipeline-strategies", default="s0,s1,s4_512")
    ap.add_argument("--processed-dir", default=config.PROCESSED_DIR)
    ap.add_argument("--sat-dir", default=config.SAT_DIR)
    ap.add_argument("--fusion-root", default=C.DEFAULT_FUSION_ROOT)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "render_speed"))
    a = ap.parse_args(argv)

    cpus = [int(c) for c in a.cpus.split(",") if c != ""]
    if cpus:
        os.sched_setaffinity(0, set(cpus))
    import cv2
    cv2.setNumThreads(a.threads)
    from cre.vendor import geo, query as vquery
    from cre.vendor.mapsrc import MapSet
    import geometry
    names = [s for s in a.strategies.split(",") if s]
    os.makedirs(a.out, exist_ok=True)

    with open(os.path.join(a.processed_dir, "map_index.json")) as f:
        maps = MapSet.from_index(json.load(f), a.sat_dir, a.processed_dir)
    renderers = {n: RF.make_renderer(n, maps) for n in names}
    ref = RF.make_renderer("s0", maps)

    ctxs = C.frame_contexts("test")
    frames = pick_frames(ctxs, a.n_frames)
    prep = []
    for ctx in frames:
        e, n = C._fusion_list(ctx, a.fusion_root, a.coarse, a.kmax, "test")
        if len(e) == 0:
            continue
        lats, lons = geo.local_to_latlon(e, n, ctx["lat_sc"], ctx["lon_sc"])
        q = vquery.prepare(ctx["meta"], ctx["image_path"])
        g = geometry.match_geometry(q["info"], ctx["tile_m"] / 256)
        prep.append((ctx, np.atleast_1d(lats), np.atleast_1d(lons), g, q))
    print(f"{len(prep)} frames ({a.coarse}, up to {a.kmax} candidates), pinned to CPUs {cpus}, {a.threads} threads; "
          f"strategies {names}", flush=True)

    pairs, frows = [], []
    t_all = time.time()
    for fi, (ctx, lats, lons, g, q) in enumerate(prep):
        gsd, w, h = g["g_m"], g["wc"], g["hc"]
        for la, lo in zip(lats, lons):  # warm the page cache, untimed
            maps.render(float(la), float(lo), gsd, w, h)
        rot = fi % len(names)
        for name in names[rot:] + names[:rot]:
            r = renderers[name]
            t = time.perf_counter()
            r.begin_frame(ctx["lat_sc"], ctx["lon_sc"], gsd, w, h, lats, lons)
            begin_ms = (time.perf_counter() - t) * 1e3
            per = []
            for k, (la, lo) in enumerate(zip(lats, lons)):
                t = time.perf_counter()
                img, valid, lat_c, lon_c = r.render(float(la), float(lo), gsd, w, h)
                ms = (time.perf_counter() - t) * 1e3
                info = dict(r.last)
                row = {"strategy": name, "frame_id": ctx["frame_id"], "band": ctx["band"], "alt": ctx["alt"],
                       "g_m": round(gsd, 4), "w": w, "h": h, "rank": k + 1, "render_ms": round(ms, 3),
                       "valid_frac": round(float(valid.mean()), 4) if valid is not None else 0.0,
                       "n_scenes": info.get("n_scenes", ""), "path": info.get("path", ""),
                       "single_scene": int(bool(info.get("single_scene"))),
                       "affine_err_px": round(info["affine_err_px"], 4) if "affine_err_px" in info else "",
                       "new_blocks": info.get("new_blocks", ""),
                       "snap_m": round(info["snap_m"], 3) if "snap_m" in info else ""}
                if not a.no_diff and name != "s0":
                    img0, val0, _, _ = ref.render(lat_c, lon_c, gsd, w, h)
                    row["diff_mean"], row["diff_p99"], row["mask_diff"] = (round(x, 5) for x in
                                                                           diff_stats(img, valid, img0, val0))
                pairs.append(row)
                per.append(ms)
            per = np.array(per)
            fr = {"strategy": name, "frame_id": ctx["frame_id"], "band": ctx["band"], "g_m": round(gsd, 4),
                  "n": len(per), "begin_ms": round(begin_ms, 2)}
            for K in (16, 32, 64):
                fr[f"T{K}_ms"] = round(begin_ms + float(per[:K].sum()), 1)
            frows.append(fr)
        print(f"{fi + 1}/{len(prep)} {ctx['band']} g={gsd:.2f} {len(lats)} cands; "
              + " ".join(f"{fr['strategy']}={fr['T64_ms']:.0f}" for fr in frows[-len(names):])
              + f" ms; {(time.time() - t_all) / 60:.1f} min", flush=True)

    # union / sum of crop areas per frame (how much the candidates overlap)
    for fr in frows:
        if fr["strategy"] != names[0]:
            continue
        ctx, lats, lons, g, _ = next(p for p in prep if p[0]["frame_id"] == fr["frame_id"])
        fr_union = union_ratio(ctx, lats, lons, g)
        for f2 in frows:
            if f2["frame_id"] == fr["frame_id"]:
                f2["union_over_sum"] = fr_union

    write_csv(os.path.join(a.out, "render_pairs.csv"), pairs)
    write_csv(os.path.join(a.out, "render_frames.csv"), frows)

    pipe = []
    if a.pipeline:
        pipe = run_pipeline(prep, maps, [s for s in a.pipeline_strategies.split(",") if s], RF)
        write_csv(os.path.join(a.out, "pipeline.csv"), pipe)

    run = {"date": datetime.datetime.now().isoformat(timespec="seconds"), "host": platform.node(),
           "cpu": platform.processor(), "args": vars(a), "cpus": cpus, "n_frames": len(prep),
           "minutes": round((time.time() - t_all) / 60, 1), "label": "laptop timing, not the Orin"}
    with open(os.path.join(a.out, "run.json"), "w") as f:
        json.dump(run, f, indent=1)
    print(f"wrote {a.out} ({run['minutes']} min)\nRENDER_BENCH_DONE", flush=True)


def union_ratio(ctx, lats, lons, g, res_px=8):
    """Union area / summed area of the frame's crops (axis-aligned rectangles in the frame's local system)."""
    from cre import render_fast as RF
    gsd, w, h = g["g_m"], g["wc"], g["hc"]
    en = np.array([RF.latlon_to_local(float(a), float(b), ctx["lat_sc"], ctx["lon_sc"]) for a, b in zip(lats, lons)])
    U = np.round(en[:, 0] / gsd - w / 2).astype(int) // res_px
    V = np.round(-en[:, 1] / gsd - h / 2).astype(int) // res_px
    U -= U.min()
    V -= V.min()
    W, H = w // res_px, h // res_px
    m = np.zeros((V.max() + H + 1, U.max() + W + 1), bool)
    for u, v in zip(U, V):
        m[v:v + H, u:u + W] = True
    return round(float(m.sum() / (len(U) * W * H)), 3)


def run_pipeline(prep, maps, strategies, RF):
    """SP+LG on the GPU after each render: sequential vs 1-worker prefetch (window 2). -> rows per frame."""
    import torch
    import bench as fmc_bench
    from matchers import SPLGMatcher
    import geometry
    sp_w, lg_w = (os.path.join(fmc_bench.WEIGHTS_DIR, f) for f in fmc_bench.SPLG_WEIGHTS["stock"])
    m = SPLGMatcher(sp_w, lg_w, max_kp=2048, adaptive=True)
    rows = []

    def sync():
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    for fi, (ctx, lats, lons, g, q) in enumerate(prep):
        gsd, w, h = g["g_m"], g["wc"], g["hc"]
        qimg, qmask = geometry.resize_query(q["image"], q["valid"], g["rw"], g["rh"])
        m.prepare_query(qimg, qmask)
        if fi == 0:  # warm-up
            i0, v0 = maps.render(float(lats[0]), float(lons[0]), gsd, w, h)
            if v0 is not None and v0.mean() > 0.2:
                m.match_crops([i0], [v0])
        for name in strategies:
            for mode in ("seq", "prefetch"):
                r = RF.make_renderer(name, maps)
                sync()
                t0 = time.perf_counter()
                r.begin_frame(ctx["lat_sc"], ctx["lon_sc"], gsd, w, h, lats, lons)
                match_ms = 0.0

                def one(k, r=r):
                    return r.render(float(lats[k]), float(lons[k]), gsd, w, h)

                if mode == "seq":
                    crops = (one(k) for k in range(len(lats)))
                else:
                    pool = cf.ThreadPoolExecutor(1)
                    futs = {}

                    def gen():
                        for k in range(len(lats)):
                            for j in (k, k + 1):
                                if j < len(lats) and j not in futs:
                                    futs[j] = pool.submit(one, j)
                            yield futs.pop(k).result()
                    crops = gen()
                for img, valid, _, _ in crops:
                    if img is None or valid.mean() < 0.2:
                        continue
                    t = time.perf_counter()
                    m.match_crops([img], [valid])
                    sync()
                    match_ms += (time.perf_counter() - t) * 1e3
                wall = (time.perf_counter() - t0) * 1e3
                if mode == "prefetch":
                    pool.shutdown()
                rows.append({"strategy": name, "mode": mode, "frame_id": ctx["frame_id"], "band": ctx["band"],
                             "n": len(lats), "wall_ms": round(wall, 1), "match_ms": round(match_ms, 1)})
        print(f"pipeline {fi + 1}/{len(prep)} " + " ".join(
            f"{r_['strategy']}/{r_['mode']}={r_['wall_ms']:.0f}" for r_ in rows[-2 * len(strategies):]), flush=True)
    return rows


def write_csv(path, rows):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
