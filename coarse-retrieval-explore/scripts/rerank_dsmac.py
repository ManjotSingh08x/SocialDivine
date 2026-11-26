#!/usr/bin/env python3
"""DSMAC re-ranking / interleaving on top of any pipeline config (a post-stage: the frozen reranker contract is
patch-token based, DSMAC needs map pixels).

    rerank_dsmac.py CONFIG [CONFIG ...] --split tune|test (--select | --frozen | --variant NAME) [--n-max 64]
                    [--radii 0.25,0.5] [--min-gsd 1.6] [--device cuda] [--processed-dir DIR] [--reports-dir DIR]

Give all configs in one call: the DSMAC disc correlation is computed once per frame and shared by every config.

Per frame (cached in results/<split>/<id>+dsmac/cache/<frame_id>.npz, reused on reruns):
  1. the config's retriever, max_k = EVAL_MAX_K candidates after NMS (= evaluate.py)
  2. DSMAC orientation correlation over the search disc (cre/dsmac.correlate_disc, = dsmac_eval.py)
  3. for the top --n-max candidates and each window radius r (fraction of a tile): the best DSMAC score within r of
     the candidate centre and where it is (cre/dsmac.window_max)
  4. the full-disc DSMAC peaks (for interleaving)
Variants, all scored from the cache with the evaluate.py hit rule (a candidate within tile/2 of the true footprint
centre, NMS at half a tile):
  base                       the config's own order
  dsmac                      full-disc DSMAC peaks alone
  rr_a<alpha>_n<N>_r<r>      top N re-scored by alpha*z(pipeline score) + (1-alpha)*z(DSMAC), moved to the DSMAC
                             position, the rest kept in order, NMS again
  il_<k>                     interleave: base and DSMAC peaks alternately (first k of each, then base), NMS
--select (tune only): every variant is scored per config, variants.csv is written and the best (hit@16, then
hit@32, then hit@8) is saved to configs/caevl/frozen/<id>+dsmac.json. --frozen (test): each config's frozen
variant. --variant NAME: that variant for every config.
Writes <out>/frames.csv (compare.py-compatible) for the chosen / given variant and <out>/summary.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
CRE_ROOT = os.path.dirname(HERE)
for p in (CRE_ROOT, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

from cre import config  # noqa: E402
from cre import resources  # noqa: E402
from cre.dsmac import correlate_disc, disc_peaks, render_disc, window_max  # noqa: E402
from cre.qcache import load_frames  # noqa: E402
from cre.registry import build_retriever, load_cfg_query, load_config  # noqa: E402
from cre.vendor import geo  # noqa: E402
from cre.vendor.mapsrc import MapSet  # noqa: E402
from evaluate import footprint  # noqa: E402

KS = (1, 2, 4, 8, 16, 32, 64, 128)
N_PEAKS = 200                     # full-disc DSMAC peaks kept per frame (recall up to R@128+)
ALPHAS = (0.0, 0.25, 0.5, 0.75)
NS = (16, 32, 64)
IL_KS = (8, 16, 32)
FROZEN_DIR = os.path.join(CRE_ROOT, "configs", "caevl", "frozen")


def _z(x):
    x = np.asarray(x, np.float64)
    fin = np.isfinite(x)
    if not fin.any():
        return np.zeros_like(x)
    x = np.where(fin, x, x[fin].min())
    sd = x.std()
    return np.zeros_like(x) if sd == 0 else (x - x.mean()) / sd


def nms(e, n, radius_m, limit=config.EVAL_MAX_K):
    """Greedy NMS over an ordered list of positions -> kept indices."""
    kept = []
    for i in range(len(e)):
        if all((e[i] - e[j]) ** 2 + (n[i] - n[j]) ** 2 > radius_m * radius_m for j in kept):
            kept.append(i)
            if len(kept) >= limit:
                break
    return kept


def first_hit(e, n, te, tn, half):
    d = np.hypot(np.asarray(e) - te, np.asarray(n) - tn)
    h = np.flatnonzero(d <= half)
    return int(h[0] + 1) if h.size else None


def retrieve_pass(cfg_paths, split, out_dirs, processed_dir, device, log=print):
    """Pass 1: per config, ONE retriever in memory at a time (a shared box's OOM killer stopped the run when all
    configs were loaded together). Writes <out_dir>/cand/<frame_id>.npz: candidate positions (m from the prior),
    pipeline scores, tile size and retrieval time. Resumable per frame."""
    import gc
    frames = [f for f in load_frames(processed_dir) if f.split == split]
    for cfg_path, out_dir in zip(cfg_paths, out_dirs):
        cand = os.path.join(out_dir, "cand")
        os.makedirs(cand, exist_ok=True)
        todo = [fr for fr in frames if not os.path.exists(os.path.join(cand, fr.frame_id + ".npz"))]
        if not todo:
            continue
        cfg = load_config(cfg_path)
        t0 = time.time()
        retriever = build_retriever(cfg, processed_dir, device)[0]
        for fr in todo:
            q, b = load_cfg_query(processed_dir, cfg, fr.frame_id, retriever.index.levels)
            t3 = time.perf_counter()
            res = retriever.retrieve(q, b, max_k=config.EVAL_MAX_K)
            t_ret = time.perf_counter() - t3
            lat = np.array([c.lat for c in res.candidates])
            lon = np.array([c.lon for c in res.candidates])
            ce, cn = geo.approx_offsets_m(lat, lon, fr.lat_sc, fr.lon_sc) if lat.size else (np.zeros(0), np.zeros(0))
            score = np.array([c.fused_score if np.isfinite(c.fused_score) else c.global_score
                              for c in res.candidates])
            np.savez(os.path.join(cand, fr.frame_id + ".npz"), cand_e=np.asarray(ce, np.float64),
                     cand_n=np.asarray(cn, np.float64), cand_score=score, tile_m=res.tile_m, t_retrieve_s=t_ret)
        log(f"  retrieval {cfg['id']}: {len(todo)} frames in {time.time() - t0:.0f} s, "
            f"rss peak {resources.rss_peak_mb():.0f} MB")
        del retriever
        gc.collect()
    return frames


def build_cache(cfg_paths, split, out_dirs, processed_dir, n_max, radii, min_gsd, device):
    """Fill <out_dir>/cache/<frame_id>.npz for every config.
    Pass 1 (retrieve_pass): candidates per config, one retriever at a time.
    Pass 2 (here): frames outer; the DSMAC correlation over the search disc depends only on the frame (preview,
    level, prior), so it is computed once per frame and shared by all configs, which add their window maxima from
    the pass-1 candidates. No retriever is in memory in pass 2. Resumable per (config, frame)."""
    frames = retrieve_pass(cfg_paths, split, out_dirs, processed_dir, device)
    with open(os.path.join(processed_dir, "map_index.json")) as f:
        maps = MapSet.from_index(json.load(f), config.SAT_DIR, processed_dir)
    cdirs = [os.path.join(o, "cache") for o in out_dirs]
    kdirs = [os.path.join(o, "cand") for o in out_dirs]
    for c in cdirs:
        os.makedirs(c, exist_ok=True)
    from concurrent.futures import ThreadPoolExecutor

    def todo_of(fr):
        return [j for j, c in enumerate(cdirs) if not os.path.exists(os.path.join(c, fr.frame_id + ".npz"))]

    def qz(fr):
        return np.load(os.path.join(processed_dir, config.QUERIES_SUBDIR, "native@cover", fr.frame_id + ".npz"))

    def render(fr):  # background thread: CPU map render of a frame, timed on its own
        z = qz(fr)
        t = time.perf_counter()
        out = render_disc(maps, z["preview"], z["preview_valid"].astype(bool), float(z["level"]), fr.lat_sc,
                          fr.lon_sc, fr.centre_off_e, fr.centre_off_n, min_gsd)
        return out, time.perf_counter() - t

    pending = [fr for fr in frames if todo_of(fr)]
    pool = ThreadPoolExecutor(1)
    nxt = pool.submit(render, pending[0]) if pending else None
    t0, done = time.time(), 0
    for i, fr in enumerate(frames, 1):
        todo = todo_of(fr)
        if not todo:
            continue
        rendered, t_render = nxt.result()
        k = pending.index(fr)
        nxt = pool.submit(render, pending[k + 1]) if k + 1 < len(pending) else None   # overlap with the GPU
        z = qz(fr)
        t1 = time.perf_counter()
        ds = correlate_disc(maps, z["preview"], z["preview_valid"].astype(bool), float(z["level"]), fr.lat_sc,
                            fr.lon_sc, fr.centre_off_e, fr.centre_off_n, ("orient",), min_gsd, device,
                            rendered=rendered)
        t_corr = time.perf_counter() - t1 + t_render     # render + correlation, as on a device without overlap
        t2 = time.perf_counter()
        pe, pn, ps = disc_peaks(ds, "orient", N_PEAKS)
        t_peaks = time.perf_counter() - t2
        fp = footprint(fr)
        te, tn = geo.approx_offsets_m(np.array([fp[0]]), np.array([fp[1]]), fr.lat_sc, fr.lon_sc)
        for j in todo:
            c = np.load(os.path.join(kdirs[j], fr.frame_id + ".npz"))
            ce, cn, tile_m = c["cand_e"], c["cand_n"], float(c["tile_m"])
            win = {}
            t4 = time.perf_counter()
            m = min(n_max, len(ce))
            for r in radii:
                sw, e2, n2 = window_max(ds, "orient", ce[:m], cn[:m], r * tile_m)
                win[f"w{r}_s"], win[f"w{r}_e"], win[f"w{r}_n"] = sw, e2, n2
            np.savez(os.path.join(cdirs[j], fr.frame_id + ".npz"), cand_e=ce, cand_n=cn, cand_score=c["cand_score"],
                     peak_e=pe, peak_n=pn, peak_s=ps, true_e=float(np.asarray(te)[0]),
                     true_n=float(np.asarray(tn)[0]), tile_m=tile_m, t_corr_s=t_corr, t_peaks_s=t_peaks,
                     t_retrieve_s=float(c["t_retrieve_s"]), t_window_s=time.perf_counter() - t4, **win)
        del ds
        if device == "cuda":
            torch.cuda.empty_cache()
        done += 1
        if done % 10 == 0:
            print(f"  cache {i}/{len(frames)}  {(time.time() - t0) / done:.1f} s/frame ({len(todo)} configs), "
                  f"rss peak {resources.rss_peak_mb():.0f} MB", flush=True)
    return frames


def rank_variant(c, name):
    """Ordered (east, north) candidate positions for one cached frame under one variant."""
    ce, cn, half = c["cand_e"], c["cand_n"], float(c["tile_m"]) / 2
    if name == "base":
        return ce, cn
    if name == "dsmac":
        return c["peak_e"], c["peak_n"]
    if name.startswith("il_"):
        k = int(name[3:])
        oe, on = [], []
        for i in range(max(len(ce), k)):
            if i < len(ce):
                oe.append(ce[i]); on.append(cn[i])  # noqa: E702
            if i < min(k, len(c["peak_e"])):
                oe.append(c["peak_e"][i]); on.append(c["peak_n"][i])  # noqa: E702
        kept = nms(np.array(oe), np.array(on), half)
        return np.array(oe)[kept], np.array(on)[kept]
    if name.startswith("rr_"):
        a, n, r = name[3:].split("_")
        alpha, n, r = float(a[1:]), int(n[1:]), r[1:]
        s = c[f"w{r}_s"]
        m = min(n, len(s))
        fused = alpha * _z(c["cand_score"][:m]) + (1 - alpha) * _z(s[:m])
        o = np.argsort(-fused, kind="stable")
        e = np.concatenate([c[f"w{r}_e"][:m][o], ce[m:]])
        nn = np.concatenate([c[f"w{r}_n"][:m][o], cn[m:]])
        kept = nms(e, nn, half)
        return e[kept], nn[kept]
    raise ValueError(name)


def all_variants(radii):
    out = ["base", "dsmac"] + [f"il_{k}" for k in IL_KS]
    out += [f"rr_a{a}_n{n}_r{r}" for a in ALPHAS for n in NS for r in radii]
    return out


def score(frames, cdir, name):
    rows = []
    for fr in frames:
        c = np.load(os.path.join(cdir, fr.frame_id + ".npz"))
        e, n = rank_variant(c, name)
        fh = first_hit(e, n, float(c["true_e"]), float(c["true_n"]), float(c["tile_m"]) / 2)
        row = {"frame_id": fr.frame_id, "split": fr.split, "band": fr.band, "alt": fr.alt, "first_hit_rank": fh}
        row.update({f"hit_at_{k}": int(fh is not None and fh <= k) for k in KS})
        row["t_dsmac_corr_s"] = float(c["t_corr_s"])
        row["t_dsmac_peaks_s"] = float(c["t_peaks_s"])
        row["t_retrieve_s"] = float(c["t_retrieve_s"])
        row["t_window_s"] = float(c["t_window_s"])
        # time to produce this variant's list: retrieval + the DSMAC parts it needs
        row["t_variant_s"] = row["t_retrieve_s"] + (row["t_dsmac_corr_s"] if name != "base" else 0.0) + \
            (row["t_window_s"] if name.startswith("rr_") else 0.0) + \
            (row["t_dsmac_peaks_s"] if name == "dsmac" or name.startswith("il_") else 0.0)
        rows.append(row)
    return rows


def stats(rows):
    out = {f"hit@{k}": float(np.mean([r[f"hit_at_{k}"] for r in rows])) for k in KS}
    for b in [x[2] for x in config.ALT_BANDS]:
        sub = [r["hit_at_16"] for r in rows if r["band"] == b]
        out[f"hit@16_{b}"] = float(np.mean(sub)) if sub else float("nan")
    return out


def write_rows(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows([{k: ("" if v is None else v) for k, v in r.items()} for r in rows])


def frozen_path(cid):
    return os.path.join(FROZEN_DIR, cid + "+dsmac.json")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("configs", nargs="+")
    ap.add_argument("--split", required=True, choices=["tune", "test"])
    ap.add_argument("--select", action="store_true", help="tune: choose and freeze the best variant per config")
    ap.add_argument("--frozen", action="store_true", help="score each config's frozen variant")
    ap.add_argument("--variant", default=None, help="score this variant for every config")
    ap.add_argument("--n-max", type=int, default=max(NS))
    ap.add_argument("--radii", default="0.25,0.5")
    ap.add_argument("--min-gsd", type=float, default=1.6)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--processed-dir", default=config.PROCESSED_DIR)
    ap.add_argument("--reports-dir", default=config.REPORTS_DIR)
    a = ap.parse_args(argv)
    if sum([a.select, a.frozen, bool(a.variant)]) != 1:
        ap.error("give exactly one of --select / --frozen / --variant")
    if a.select and a.split != "tune":
        ap.error("--select runs on the tune split only")
    radii = [float(r) for r in a.radii.split(",")]
    cids = [load_config(c)["id"] for c in a.configs]
    out_dirs = [os.path.join(a.reports_dir, a.split, cid + "+dsmac") for cid in cids]
    resources.reset_gpu_peak()
    frames = build_cache(a.configs, a.split, out_dirs, a.processed_dir, a.n_max, radii, a.min_gsd, a.device)
    for cfg_path, cid, out_dir in zip(a.configs, cids, out_dirs):
        cdir = os.path.join(out_dir, "cache")
        if a.select:
            table = [{"variant": v, **stats(score(frames, cdir, v))} for v in all_variants(radii)]
            table.sort(key=lambda r: (-r["hit@16"], -r["hit@32"], -r["hit@8"]))
            write_rows(os.path.join(out_dir, "variants.csv"), table)
            best = table[0]["variant"]
            os.makedirs(FROZEN_DIR, exist_ok=True)
            with open(frozen_path(cid), "w") as f:
                json.dump({"config": os.path.relpath(os.path.abspath(cfg_path), CRE_ROOT), "variant": best,
                           "radii": radii, "n_max": a.n_max, "min_gsd": a.min_gsd, "tune": table[0]}, f, indent=1)
            base = next(r for r in table if r["variant"] == "base")
            print(f"{cid}+dsmac [tune] best {best}: " + "  ".join(f"{k}={table[0][k]:.3f}" for k in
                  ("hit@1", "hit@8", "hit@16", "hit@32")) + "  | base: " +
                  "  ".join(f"{k}={base[k]:.3f}" for k in ("hit@1", "hit@8", "hit@16", "hit@32")))
        elif a.frozen:
            best = json.load(open(frozen_path(cid)))["variant"]
        else:
            best = a.variant
        rows = score(frames, cdir, best)
        write_rows(os.path.join(out_dir, "frames.csv"), rows)
        st = stats(rows)
        with open(os.path.join(out_dir, "summary.json"), "w") as f:
            json.dump({"id": cid + "+dsmac", "split": a.split, "variant": best, "n_frames": len(rows), **st,
                       "resources": {
                           "machine": os.uname().nodename, "device": a.device,
                           "t_variant_s": resources.pct([r["t_variant_s"] for r in rows]),
                           "t_dsmac_corr_s": resources.pct([r["t_dsmac_corr_s"] for r in rows]),
                           "t_window_s": resources.pct([r["t_window_s"] for r in rows]),
                           "t_retrieve_s": resources.pct([r["t_retrieve_s"] for r in rows]),
                           "rss_peak_mb_process": resources.rss_peak_mb(),
                           "gpu_peak_mb_process": resources.gpu_peak_mb(),
                           "note": "memory peaks are for the whole process (all configs in one run)"}},
                      f, indent=1)
        if not a.select:
            print(f"{cid}+dsmac [{a.split}] {best}: " + "  ".join(f"{k}={st[k]:.3f}" for k in
                  ("hit@1", "hit@8", "hit@16", "hit@32")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
