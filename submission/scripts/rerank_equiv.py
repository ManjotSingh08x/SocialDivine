#!/usr/bin/env python3
"""GPU vs CPU CFOG in the coarse rerank (sd/rerank.py, RERANK_CFOG_GPU) on dumped frames (scripts/rerank_dump.py).

Per frame both variants score the WHOLE pool (RERANK_BUDGET_S = inf), everything else as in serve. Reports
  features  cfog_features (numpy/OpenCV) vs cfog_features_torch on the first --feat-tiles tiles of each frame:
            fraction of float32 values bit-identical, max |diff|, masks identical
  signals   |CFOG peak GPU - CPU| percentiles; RIFT and cosine must be identical (same code)
  order     frames with the identical full order / top-16 order / top-16 set
  recall    R@1/4/16/32 of a right tile (within half a tile of the true footprint centre) for both
  time      rerank seconds per variant and main-thread stage split (info["rerank_t"])

Variants: "cpu" = OLD below (the rerank before the speed-ups; OpenBLAS at the library default); "gpu" = the current
settings, changed by --set NAME=PYVALUE (e.g. --set RERANK_CFOG_DTYPE='"float32"'). --ref-cache DIR keeps the old
variant's results per frame so further variants only run the new one.

    SD_MAP=... SD_PREPROCESS=... python3 scripts/rerank_equiv.py DUMP_DIR OUT.jsonl [--limit N] [--feat-tiles 16]
"""
import argparse
import ast
import glob
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
from sd import blas, geo, settings, rerank, handcrafted as hc  # noqa: E402
from sd.mapsrc import MapSet, load_index  # noqa: E402

KS = (1, 4, 16, 32)
# the rerank as it was before these speed-ups
OLD = dict(RERANK_CFOG_GPU=False, RERANK_RENDER_THREADS=0, BLAS_THREADS=0, RERANK_PC_FAST=False,
           RERANK_CFOG_PIPELINE=False, RERANK_CFOG_DTYPE="float64")


def rank_of_hit(cands, order, fc, tile_m):
    la = np.array([cands[i][0] for i in order])
    lo = np.array([cands[i][1] for i in order])
    e, n = geo.approx_offsets_m(la, lo, fc[0], fc[1])
    hit = np.flatnonzero(np.hypot(e, n) <= tile_m / 2)
    return int(hit[0]) + 1 if hit.size else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dump")
    ap.add_argument("out")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--shard", default="0/1", help="i/k: every k-th frame from the i-th (run k processes in parallel)")
    ap.add_argument("--summary", nargs="*", help="only summarise these OUT.jsonl files (e.g. the shards)")
    ap.add_argument("--feat-tiles", type=int, default=16)
    ap.add_argument("--set", action="append", default=[], metavar="NAME=PYVALUE",
                    help="settings of the new variant (default: the settings as they are, i.e. serve's)")
    ap.add_argument("--ref-cache", help="directory caching the old variant's order and signals per frame")
    a = ap.parse_args()
    if a.summary is not None:
        recs = {}
        for f in [a.out] + a.summary:
            for line in open(f):
                r = json.loads(line)
                recs[r["frame"]] = r
        return summarise(list(recs.values()))
    settings.RERANK_BUDGET_S = math.inf
    dev = torch.device("cuda")
    maps = MapSet.from_index(load_index())
    blas0 = blas.get_threads()             # the old variant keeps the libraries' defaults
    new_cfg = {k: getattr(settings, k) for k in OLD}
    for kv in a.set:
        k, v = kv.split("=", 1)
        new_cfg[k] = ast.literal_eval(v)
    print(f"old {OLD} (OpenBLAS {blas0})\nnew {new_cfg}", flush=True)

    def apply(cfg):
        for k, v in cfg.items():
            setattr(settings, k, v)
        if blas0:
            blas.set_threads(cfg["BLAS_THREADS"] or blas0)

    rrs = {}
    for name, cfg in (("cpu", OLD), ("gpu", new_cfg)):
        apply(cfg)
        rrs[name] = rerank.HandcraftedReranker(maps, dev)
    if a.ref_cache:
        os.makedirs(a.ref_cache, exist_ok=True)
    si, sk = map(int, a.shard.split("/"))
    files = sorted(glob.glob(os.path.join(a.dump, "*.npz")))[: a.limit][si::sk]
    recs = []
    with open(a.out, "w") as fo:
        for k, f in enumerate(files):
            d = np.load(f)
            q = {"image": d["image"], "valid": d["valid"], "info": {"gsd": float(d["gsd"])}}
            g, fc = float(d["g"]), d["fc"]
            cands = [tuple(map(float, c)) for c in d["cands"]]
            out = {}
            ref = os.path.join(a.ref_cache, os.path.basename(f)) if a.ref_cache else None
            if ref and os.path.exists(ref):
                r = np.load(ref, allow_pickle=True)
                out["cpu"] = dict(order=r["order"].tolist(), sig={s: r["sig_" + s] for s in ("pipe", "cos", "cfog", "rift")},
                                  s=float(r["s"]), t=json.loads(str(r["t"])), scored=int(r["scored"]))
            for name, cfg in (("cpu", OLD), ("gpu", new_cfg)):
                if name in out:
                    continue
                apply(cfg)
                rr = rrs[name]
                torch.cuda.synchronize()
                t = time.time()
                _, info = rr(q, g, cands)
                dt = time.time() - t
                order = [cands.index(c) for c in _]
                out[name] = dict(order=order, sig={s: v.copy() for s, v in rr.last_signals.items()}, s=dt,
                                 t=info["rerank_t"], scored=info["rerank_scored"])
                if name == "cpu" and ref:
                    np.savez(ref, order=np.array(order), s=dt, t=json.dumps(info["rerank_t"]),
                             scored=info["rerank_scored"], **{"sig_" + s: v for s, v in out[name]["sig"].items()})
            rr = rrs["gpu"]
            c, gp = out["cpu"], out["gpu"]
            dcf = np.abs(gp["sig"]["cfog"] - c["sig"]["cfog"])
            nan_same = bool((np.isnan(gp["sig"]["cfog"]) == np.isnan(c["sig"]["cfog"])).all())
            tile_m = settings.TILE_PX * g
            rec = {"frame": os.path.basename(f)[:-4], "alt": float(d["alt"]), "n": len(cands),
                   "cfog_absdiff_max": float(np.nanmax(dcf)) if np.isfinite(dcf).any() else 0.0,
                   "cfog_absdiff": [float(x) for x in dcf[np.isfinite(dcf)]],
                   "cfog_exact": float(np.mean(dcf[np.isfinite(dcf)] == 0)) if np.isfinite(dcf).any() else 1.0,
                   "cfog_nan_same": nan_same,
                   "rift_same": bool(np.array_equal(gp["sig"]["rift"], c["sig"]["rift"], equal_nan=True)),
                   "order_same": c["order"] == gp["order"], "top16_same": c["order"][:16] == gp["order"][:16],
                   "top16_set_same": set(c["order"][:16]) == set(gp["order"][:16]),
                   "rank_cpu": rank_of_hit(cands, c["order"], fc, tile_m),
                   "rank_gpu": rank_of_hit(cands, gp["order"], fc, tile_m),
                   "rank_pool": rank_of_hit(cands, list(range(len(cands))), fc, tile_m),
                   "s_cpu": round(c["s"], 3), "s_gpu": round(gp["s"], 3), "t_cpu": c["t"], "t_gpu": gp["t"]}
            # first differing position, if any
            diff = [i for i, (x, y) in enumerate(zip(c["order"], gp["order"])) if x != y]
            rec["first_diff"] = diff[0] if diff else None
            if a.feat_tiles:
                exact, tot, mx, mask_same = 0, 0, 0.0, True
                idx = list(range(min(a.feat_tiles, len(cands))))
                apply(OLD)
                tl = [rr._tile(cands[i][0], cands[i][1], g) for i in idx]       # old: this thread, default BLAS
                apply(new_cfg)
                gr, va = np.stack([t[0] for t in tl]), np.stack([t[1] for t in tl])
                Tg, ig = rerank.cfog_features_torch(gr, va, dev, dtype=getattr(torch, settings.RERANK_CFOG_DTYPE))
                rec["render_same"] = all(np.array_equal(x[0], y[0]) and np.array_equal(x[1], y[1]) for x, y in
                                         zip(tl, rr.pool.map(lambda c: rr._tile_thread(c[0], c[1], g),
                                                             [cands[i] for i in idx])))
                Tg, ig = Tg.cpu().numpy(), ig.cpu().numpy()
                for j, (tg, tv) in enumerate(tl):
                    Tc, ic = hc.cfog_features(tg, tv)
                    exact += int((Tc == Tg[j]).sum())
                    tot += Tc.size
                    mx = max(mx, float(np.abs(Tc - Tg[j]).max()))
                    mask_same &= bool((ic == ig[j]).all())
                rec.update(feat_exact=exact / tot, feat_absdiff_max=mx, feat_mask_same=mask_same)
            fo.write(json.dumps(rec) + "\n")
            fo.flush()
            recs.append(rec)
            print(f"{k} {rec['frame'][:10]} n {rec['n']} cfog max|d| {rec['cfog_absdiff_max']:.2e} order "
                  f"{rec['order_same']} top16 {rec['top16_same']} rank {rec['rank_cpu']}/{rec['rank_gpu']} "
                  f"{rec['s_cpu']:.2f}s/{rec['s_gpu']:.2f}s", flush=True)
    summarise(recs)


def summarise(recs):
    N = len(recs)
    d = np.concatenate([r["cfog_absdiff"] for r in recs])
    print(f"\n{N} frames, {d.size} scored candidates")
    print("CFOG peak |GPU - CPU|: exact {:.4f}; p50 {:.2e} p90 {:.2e} p99 {:.2e} p99.9 {:.2e} max {:.2e}".format(
        np.mean(d == 0), *np.percentile(d, [50, 90, 99, 99.9]), d.max()))
    if "feat_exact" in recs[0]:
        print("CFOG features: float32 values bit-identical {:.6f} (min frame {:.6f}), max |diff| {:.2e}, masks "
              "identical {}/{}".format(np.mean([r["feat_exact"] for r in recs]), min(r["feat_exact"] for r in recs),
                                       max(r["feat_absdiff_max"] for r in recs), sum(r["feat_mask_same"] for r in recs), N))
    for k in ("render_same", "cfog_nan_same", "rift_same", "order_same", "top16_same", "top16_set_same"):
        if k in recs[0]:
            print(f"{k:16s} {sum(r[k] for r in recs)}/{N}")
    for name in ("pool", "cpu", "gpu"):
        rk = [r[f"rank_{name}"] for r in recs]
        print(f"R@k {name:4s} " + "  ".join(f"@{k} {sum(x is not None and x <= k for x in rk) / N:.4f}" for k in KS))
    for name in ("cpu", "gpu"):
        s = np.array([r[f"s_{name}"] for r in recs])
        st = {k: np.mean([r[f"t_{name}"][k] for r in recs]) for k in recs[0][f"t_{name}"]}
        print(f"time {name}: mean {s.mean():.3f} s p50 {np.median(s):.3f} p90 {np.percentile(s, 90):.3f} | main thread "
              + " ".join(f"{k} {v:.3f}" for k, v in st.items()))


if __name__ == "__main__":
    main()
