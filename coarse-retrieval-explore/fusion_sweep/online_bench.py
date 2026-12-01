#!/usr/bin/env python3
"""Online coarse retrieval -> (DSMAC) -> CFOG + RIFT rerank, every stage timed, from the raw UAV image.
The same code runs on kratos (reference R@k) and on the Jetson (timing + R@k parity).

    python fusion_sweep/online_bench.py --split tune [--frames-file fusion_sweep/jetson45.txt] [--limit N]
        [--modes A,B,C] [--pools c2:base,c2:dsmac,mx:base,mx:dsmac] [--a-cpu-frames 0] [--warmup 1]
        [--render-workers 3] [--rift-workers 3] [--batch 16] [--min-gsd 1.6] [--device cuda]
        [--out fusion_sweep/results_online] [--allow-non-jetson]

Per frame (shared by every config, each stage timed once):
  prep        cre.querying.prepare_frame: undistort + north-up warp of the raw image (CPU)
  query_c2    native@cover preview (c2 retrieval and DSMAC template); query_mx: squash preview (MixVPR)
  enc_caevl, enc_cvlad, enc_mx   query descriptors (GPU; CNN-VLAD reruns the CAEVL CNN, as deployed)
  retr_c2, retr_mx               CoarseRetriever.retrieve: cosine over the search disc + NMS (EVAL_MAX_K)
  dsmac_render (CPU), dsmac_corr (GPU), dsmac_peaks (GPU, separable max filter)   min_gsd --min-gsd
Pools (top 128): c2 = configs/caevl/frozen/c2_heldout.json (CAEVL + CNN-VLAD), mx = configs/ext/
x4_caevl_mixvpr_heldout.json; ":base" = retrieval order, ":dsmac" = il_8 interleave with the DSMAC peaks.

Per config (pool x input mode), run end to end on its own top 128 (nothing shared between configs):
  input   A: precomputed tiles_u8 rows at the pool level when the tile is fully valid, else render (DSMAC peaks,
             partial tiles); query = evaluate_combinations' resample_query of the frame to the level
          B: render every candidate at the pool level, 256 px (fusion_sweep/match.py); query = native preview
             at the level
          C: exact GSD: render at the query's own preview GSD g0 (long side -> 256 px, no ladder snap) over the
             same ground extent (round(256 * level / g0) px); query resized to g0
  gpu     GpuMatcher: query CFOG + PC, then per --batch chunk cfog_batch and pc_batch (each CUDA-synchronised)
  rift    RIFT keypoints + MIM descriptors + matching on the CPU pool, fed per chunk while the GPU goes on;
          rift_tail = wait after the last GPU chunk
  A_cpu   (first --a-cpu-frames frames, base pools only) evaluate_combinations' CPU CFOG + RIFT as implemented
The fusion (z-scores of pipe / cfog / rift) is fitted offline on the kratos tune output (bench_report.py).

Outputs in <out>/<split>/ (appended per frame, resumable): front.csv (per frame front-stage ms),
configs.csv (per frame and config: stage ms), candidates.csv (ensemble.py format; pool = "<pool>@<mode>"),
run.json (device, guard, settings), done.txt.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import json
import math
import multiprocessing
import os
import platform
import sys
import time
from types import SimpleNamespace

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CRE_ROOT = os.path.dirname(HERE)
for _p in (CRE_ROOT, os.path.join(CRE_ROOT, "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fusion_sweep import handcrafted_ref as ref  # noqa: E402

TOP = 128
IL = "il_8"
TILE = 256
POOL_CFG = {"c2": "configs/caevl/frozen/c2_heldout.json", "mx": "configs/ext/x4_caevl_mixvpr_heldout.json"}
FRONT_COLS = ["frame_id", "band", "alt", "level_c2", "level_mx", "g0", "prep_ms", "query_c2_ms", "query_mx_ms",
              "enc_caevl_ms", "enc_cvlad_ms", "enc_mx_ms", "retr_c2_ms", "retr_mx_ms", "dsmac_render_ms",
              "dsmac_corr_ms", "dsmac_peaks_ms", "dsmac_px", "dsmac_gsd", "il_c2_ms", "il_mx_ms",
              "true_in_c2", "true_in_mx", "gpu_peak_mb", "rss_mb"]
CFG_COLS = ["frame_id", "band", "alt", "pool", "mode", "n_cand", "crop_px", "n_rendered", "n_tiles", "input_wall_ms",
            "input_sum_ms", "qfeat_ms", "cfog_ms", "pc_ms", "gpu_wall_ms", "rift_sum_ms", "rift_tail_ms",
            "cpu_match_sum_ms", "rerank_wall_ms"]
CAND_COLS = ["frame_id", "split", "band", "alt", "pool", "pool_rank", "e", "n", "hit", "src", "cfog_peak", "cfog_z",
             "rift_inliers", "rift_matches", "t_input_ms", "t_cfog_ms", "t_pc_ms", "t_rift_ms"]


# ------------------------------------------------------------------ pool workers (spawned)
_MAPS = None
_CPUQ = (None, None)


def _init_render(processed_dir, sat_dir):
    global _MAPS
    import cv2
    cv2.setNumThreads(1)
    from cre.vendor.mapsrc import MapSet
    with open(os.path.join(processed_dir, "map_index.json")) as f:
        _MAPS = MapSet.from_index(json.load(f), sat_dir, processed_dir)


def _init_cv1():
    import cv2
    cv2.setNumThreads(1)


def render_px(job):
    """(lat_sc, lon_sc, gsd, px, e[k], n[k], clean) -> gray f32 [k,px,px] (k/255 steps), valid, ms per crop.
    clean: "ref" = handcrafted_ref.clean_mask(7, 3) (match.py), "hc" = cre.vendor.handcrafted.clean_mask."""
    from cre.vendor import geo
    from cre.vendor import handcrafted as hc
    lat_sc, lon_sc, gsd, px, e, n, clean = job
    lat, lon = geo.local_to_latlon(np.asarray(e), np.asarray(n), lat_sc, lon_sc)
    g = np.empty((len(e), px, px), np.float32)
    v = np.empty((len(e), px, px), bool)
    ms = np.empty(len(e))
    for i in range(len(e)):
        t = time.perf_counter()
        img, val = _MAPS.render(float(lat[i]), float(lon[i]), gsd, px, px)
        if clean == "hc":   # evaluate_combinations: raw float render, hc.clean_mask
            g[i] = img
            v[i] = hc.clean_mask(val)
        else:
            g[i] = np.round(np.clip(img, 0, 1) * 255).astype(np.float32) / 255
            v[i] = ref.clean_mask(val, 7, 3)
        ms[i] = (time.perf_counter() - t) * 1e3
    return g, v, ms


def rift_task_timed(job):
    from fusion_sweep.match import rift_task_timed as f
    return f(job)


def cpu_score_task(job):
    """evaluate_combinations.score_candidates' CFOG + RIFT maths (cre/vendor/handcrafted, CPU) on given crops.
    -> (k, 4) cfog, rift inliers, cfog ms, rift ms. Query features once per worker and frame."""
    global _CPUQ
    from cre.vendor import handcrafted as hc
    key, qg, qv, tg, tv = job
    if _CPUQ[0] != key:
        qf, qi = hc.cfog_features(qg, qv)
        pq, dq = hc.rift_features(qg, qv)
        _CPUQ = (key, (qf, qi, pq, dq, {}))
    qf, qi, pq, dq, cache = _CPUQ[1]
    out = np.full((len(tg), 4), np.nan)
    for i in range(len(tg)):
        t0 = time.perf_counter()
        tf, ti = hc.cfog_features(tg[i], tv[i])
        shifts, overlap, _, _ = hc.fft_shift_scores(tf, ti, qf, qi, qcache=cache)
        cfog = float(shifts.max()) if overlap.any() else np.nan
        t1 = time.perf_counter()
        pt, dt = hc.rift_features(tg[i], tv[i])
        rift, _, _ = hc.rift_match(pq, dq, pt, dt)
        t2 = time.perf_counter()
        out[i] = (cfog, rift, (t1 - t0) * 1e3, (t2 - t1) * 1e3)
    return out


# ------------------------------------------------------------------ helpers
def sync():
    import torch
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class Timer:
    def __init__(self):
        self.t = {}

    def __call__(self, name):
        tm = self

        class _C:
            def __enter__(self):
                sync()
                self.t0 = time.perf_counter()

            def __exit__(self, *a):
                sync()
                tm.t[name] = tm.t.get(name, 0.0) + (time.perf_counter() - self.t0) * 1e3
        return _C()


def rss_mb():
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS"):
                    return int(line.split()[1]) / 1024
    except OSError:
        pass
    return float("nan")


def select_frames(frames, path, limit):
    if path:
        with open(path) as f:
            want = [l.strip() for l in f if l.strip() and not l.startswith("#")]
        by = {f.frame_id: f for f in frames}
        missing = [w for w in want if w not in by]
        if missing:
            raise KeyError(f"{len(missing)} frames of {path} not in this split, e.g. {missing[:3]}")
        frames = [by[w] for w in want]
    return frames[:limit] if limit else frames


def native_at(prep, frame, g):
    """native preview at exactly level g (as make_query native with a one-level policy)."""
    from cre.levels import make_policy
    from cre.querying import make_query
    return make_query(prep, frame, "native", make_policy("nearest", [g]))


def preview_gsd(prep):
    ho, wo = prep["info"]["shape"]
    from cre import config
    return max(ho, wo) * float(prep["info"]["gsd"]) / config.PREVIEW_PX


def query_exact(prep, g0):
    """Mode C query: the north-up frame resized to g0 (long side -> PREVIEW_PX), no padding."""
    import cv2
    from cre.querying import _resize_valid
    ho, wo = prep["info"]["shape"]
    gsd = float(prep["info"]["gsd"])
    nw, nh = max(1, round(wo * gsd / g0)), max(1, round(ho * gsd / g0))
    u8 = np.rint(prep["image"] * 255).astype(np.uint8)
    interp = cv2.INTER_AREA if g0 > gsd else cv2.INTER_LINEAR
    img = cv2.resize(u8, (nw, nh), interpolation=interp)
    return img.astype(np.float32) / 255, ref.clean_mask(_resize_valid(prep["valid"], nw, nh), 7, 3)


def build_ext_retriever(cfg, processed_dir):
    """registry.build_retriever for scorers made only of ext parts (no reranker): the tune-split centring reads the
    ext descriptors straight from ext_queries/<name>/<cache>.npz instead of loading every cached preview (whose
    tokens these scorers never use, and which the Jetson copy leaves out). Same scorer, same tune descriptors."""
    from cre.ext import load_ext_query
    from cre.qcache import load_frames
    from cre.qcache import cache_dir_name
    from cre.registry import _validate, _with_defaults, build_scorer, ext_names
    from cre.retriever import CoarseRetriever
    from cre.index import TileIndex
    cfg = _validate(_with_defaults(cfg), str(cfg.get("id", "?")))
    if cfg["reranker"]:
        raise ValueError("ext-only configs without a reranker")
    index = TileIndex(processed_dir)
    scorer, store = build_scorer(cfg["scorer"], processed_dir, index)
    names = ext_names(cfg["scorer"])
    cache = cache_dir_name(cfg["aspect"], cfg.get("level_policy", "nearest")) if cfg["aspect"] == "native" \
        else cfg["aspect"]
    tune = [SimpleNamespace(ext={n: load_ext_query(processed_dir, n, cache, fr.frame_id) for n in names})
            for fr in load_frames(processed_dir) if fr.split == "tune"]
    scorer.prepare(store, index.level, [scorer.encode_bundle(b) for b in tune])
    return CoarseRetriever(index, scorer, store, shortlist_n=cfg["shortlist_n"], shortlist_nms=cfg["shortlist_nms"],
                           fuse_alpha=cfg["fuse_alpha"], top_k=cfg["top_k"], nms_tiles=cfg["nms_tiles"])


def append_csv(path, cols, rows):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        if new:
            w.writerow(cols)
        for r in rows:
            w.writerow(["" if (isinstance(x, float) and not math.isfinite(x)) else x for x in (r.get(c, "") for c in cols)])


# ------------------------------------------------------------------ the bench
class Bench:
    def __init__(self, a):
        import torch
        from cre import config
        from cre.ext.caevl import CaevlNet, CaevlVladNet, vlad_model_dir
        from cre.ext.encoders import load_caevl_mixvpr
        from cre.index import TileIndex
        from cre.registry import load_config
        from fusion_sweep.handcrafted_gpu import GpuMatcher
        self.a, self.torch, self.config = a, torch, config
        self.index = TileIndex(a.processed_dir)
        cw = os.path.join(a.caevl_dir, "caevl_heldout_vicregl.pt")
        self.caevl = CaevlNet(cw, a.device)
        self.cvlad = CaevlVladNet(cw, vlad_model_dir(os.path.join(a.processed_dir, "models"), cw, 3, 64), a.device)
        self.mx = load_caevl_mixvpr(os.path.join(a.mixvpr_dir, "mixvpr_heldout_vicregl.pt"), a.device)
        self.cfg = {k: load_config(os.path.join(CRE_ROOT, p)) for k, p in POOL_CFG.items()}
        self.retr = {k: build_ext_retriever(c, a.processed_dir) for k, c in self.cfg.items()}
        self.gm = GpuMatcher(a.device)
        with open(os.path.join(a.processed_dir, "map_index.json")) as f:
            from cre.vendor.mapsrc import MapSet
            self.maps = MapSet.from_index(json.load(f), a.sat_dir, a.processed_dir)
        self.tiles_u8 = np.load(os.path.join(a.processed_dir, "tiles_u8.npy"), mmap_mode="r") \
            if ("A" in a.modes or a.a_cpu_frames > 0) else None
        for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ[k] = "1"
        ctx = multiprocessing.get_context("spawn")
        self.rpool = cf.ProcessPoolExecutor(a.render_workers, mp_context=ctx, initializer=_init_render,
                                            initargs=(a.processed_dir, a.sat_dir))
        self.xpool = cf.ProcessPoolExecutor(a.rift_workers, mp_context=ctx, initializer=_init_cv1)
        # spawn every worker now (imports, map handles) so start-up is not billed to the first frame
        list(self.rpool.map(_noop, range(a.render_workers * 2)))
        list(self.xpool.map(_noop, range(a.rift_workers * 2)))

    def close(self):
        for p in (self.rpool, self.xpool):
            p.shutdown(wait=True, cancel_futures=True)

    # ---- shared front stages
    def front(self, fr):
        from cre import config
        from cre.dsmac import correlate_disc, disc_peaks, render_disc
        from cre.levels import make_policy
        from cre.querying import make_query, prepare_frame
        from cre.vendor import geo
        from evaluate import footprint
        from rerank_dsmac import rank_variant
        T = Timer()
        torch = self.torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        with T("prep_ms"):
            prep = prepare_frame(fr)
        lv = self.index.levels
        with T("query_c2_ms"):
            q2 = make_query(prep, fr, "native", make_policy("cover", lv))
        with T("query_mx_ms"):
            qm = make_query(prep, fr, "squash", make_policy("nearest", lv))
        with T("enc_caevl_ms"):
            d_caevl = self.caevl.encode_u8(q2.preview[None], q2.preview_valid[None], query=True)[0]
        with T("enc_cvlad_ms"):
            d_cvlad = self.cvlad.encode_u8(q2.preview[None], q2.preview_valid[None], query=True)[0]
        with T("enc_mx_ms"):
            d_mx = self.mx.encode_u8(qm.preview[None], qm.preview_valid[None])[0]
        b2 = SimpleNamespace(ext={"caevl_heldout": d_caevl, "cvlad_heldout_conv3_c64": d_cvlad})
        bm = SimpleNamespace(ext={"caevl_mixvpr_heldout": d_mx})
        res = {}
        with T("retr_c2_ms"):
            res["c2"] = self.retr["c2"].retrieve(q2, b2, max_k=config.EVAL_MAX_K)
        with T("retr_mx_ms"):
            res["mx"] = self.retr["mx"].retrieve(qm, bm, max_k=config.EVAL_MAX_K)
        need_dsmac = any(p.endswith(":dsmac") for p in self.a.pools)
        pe = pn = np.zeros(0)
        info = {}
        if need_dsmac:
            pv = q2.preview_valid.astype(bool)
            ce, cn = fr.centre_off_e, fr.centre_off_n
            with T("dsmac_render_ms"):
                rendered = render_disc(self.maps, q2.preview, pv, q2.level, fr.lat_sc, fr.lon_sc, ce, cn,
                                       self.a.min_gsd)
            with T("dsmac_corr_ms"):
                ds = correlate_disc(self.maps, q2.preview, pv, q2.level, fr.lat_sc, fr.lon_sc, ce, cn, ("orient",),
                                    self.a.min_gsd, self.a.device, rendered=rendered)
            with T("dsmac_peaks_ms"):
                pe, pn, _ = disc_peaks(ds, "orient", 200, separable=True)
            info.update(dsmac_px=rendered[0].shape[0], dsmac_gsd=ds.gsd_c)
            del ds, rendered
            # Jetson: CUDA memory IS system RAM; the caching allocator would keep the disc's ~6 GB (1.6 m/px, low
            # altitude) after DSMAC and the OOM killer took the first run (frame 16 of 45)
            gpu_peak = torch.cuda.max_memory_allocated() / 2 ** 20 if torch.cuda.is_available() else float("nan")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            info["dsmac_gpu_peak_mb"] = round(gpu_peak, 1)
        fp = footprint(fr)
        te, tn = (float(np.asarray(x)[0]) for x in geo.approx_offsets_m(np.array([fp[0]]), np.array([fp[1]]),
                                                                       fr.lat_sc, fr.lon_sc))
        pools, rows_of = {}, {}
        for k, r in res.items():
            lat = np.array([c.lat for c in r.candidates])
            lon = np.array([c.lon for c in r.candidates])
            ce_, cn_ = geo.approx_offsets_m(lat, lon, fr.lat_sc, fr.lon_sc) if lat.size else (np.zeros(0), np.zeros(0))
            ce_, cn_ = np.asarray(ce_, np.float64), np.asarray(cn_, np.float64)
            rows_of[k] = {(round(e, 2), round(n, 2)): c.row for e, n, c in zip(ce_, cn_, r.candidates)}
            c = dict(cand_e=ce_, cand_n=cn_, peak_e=pe, peak_n=pn, tile_m=r.tile_m)
            half = r.tile_m / 2
            for var in ("base", "dsmac"):
                name = f"{k}:{var}"
                if name not in self.a.pools:
                    continue
                t0 = time.perf_counter()
                e, n = rank_variant(c, "base" if var == "base" else IL)
                if var == "dsmac":
                    T.t[f"il_{k}_ms"] = (time.perf_counter() - t0) * 1e3
                e, n = np.asarray(e, np.float64)[:TOP], np.asarray(n, np.float64)[:TOP]
                hit = np.hypot(e - te, n - tn) <= half
                pools[name] = dict(e=e, n=n, hit=hit, level=r.level, tile_m=r.tile_m, key=k)
            info[f"true_in_{k}"] = int(any(np.hypot(np.asarray(ce_[:TOP]) - te, np.asarray(cn_[:TOP]) - tn) <= half))
        row = dict(frame_id=fr.frame_id, band=fr.band, alt=fr.alt, level_c2=res["c2"].level, level_mx=res["mx"].level,
                   g0=preview_gsd(prep), **T.t, **info, rss_mb=round(rss_mb(), 1),
                   gpu_peak_mb=round(torch.cuda.max_memory_allocated() / 2 ** 20, 1) if torch.cuda.is_available() else "")
        return prep, pools, rows_of, row

    # ---- one config end to end
    def inputs(self, fr, prep, pool, rows_of, mode):
        """-> (qg, qv, tg, tv, t_ms per crop, src per crop, px, input wall ms, n_rendered, n_tiles)."""
        from cre.vendor import handcrafted as hc
        g, e, n = pool["level"], pool["e"], pool["n"]
        t0 = time.perf_counter()
        if mode == "C":
            g0 = preview_gsd(prep)
            qg, qv = query_exact(prep, g0)
            px, gr, clean = int(round(TILE * g / g0)), g0, "ref"
        elif mode == "B":
            q = native_at(prep, fr, g)
            qg, qv = q.preview.astype(np.float32) / 255, ref.clean_mask(q.preview_valid.astype(bool), 7, 3)
            px, gr, clean = TILE, g, "ref"
        else:   # A
            ho, wo = prep["info"]["shape"]
            gs = float(prep["info"]["gsd"])
            qg, qv = hc.resample_query(prep["image"], prep["valid"], (wo * gs, ho * gs), g)
            qg, qv = qg.astype(np.float32), hc.clean_mask(qv)
            px, gr, clean = TILE, g, "hc"
        N = len(e)
        tg = np.empty((N, px, px), np.float32)
        tv = np.empty((N, px, px), bool)
        tms = np.zeros(N)
        src = np.array(["render"] * N, dtype=object)
        todo = list(range(N))
        if mode == "A":
            rows = rows_of[pool["key"]]
            todo = []
            for i in range(N):
                row = rows.get((round(e[i], 2), round(n[i], 2)))
                if row is not None and self.index.tiles[row, 3] == 1:
                    t = time.perf_counter()
                    tg[i] = np.asarray(self.tiles_u8[row], np.float32) / 255
                    tv[i] = hc.clean_mask(np.ones((TILE, TILE), bool))
                    tms[i] = (time.perf_counter() - t) * 1e3
                    src[i] = "tile"
                else:
                    todo.append(i)
        idx = np.array(todo, int)
        futs = [(idx[s:s + 8], self.rpool.submit(render_px, (fr.lat_sc, fr.lon_sc, gr, px, e[idx[s:s + 8]],
                                                             n[idx[s:s + 8]], clean)))
                for s in range(0, len(idx), 8)]
        for ii, f in futs:
            gg, vv, ms = f.result()
            tg[ii], tv[ii], tms[ii] = gg, vv, ms
        wall = (time.perf_counter() - t0) * 1e3
        return qg, qv, tg, tv, tms, src, px, wall, len(idx), N - len(idx)

    def gpu_rift(self, fid, qg, qv, tg, tv):
        B = self.a.batch
        N = len(tg)
        out = {k: np.full(N, np.nan) for k in ("cfog_peak", "cfog_z", "rift_inliers", "rift_matches", "t_cfog_ms",
                                                "t_pc_ms", "t_rift_ms")}
        t0 = time.perf_counter()
        sync()
        q = self.gm.prep_query(qg, qv)
        qpc = tuple(np.asarray(x)[0] for x in self.gm.pc_batch(qg[None], qv[None]))
        sync()
        t_q = (time.perf_counter() - t0) * 1e3
        futs, t_cfog, t_pc = [], 0.0, 0.0
        for a in range(0, N, B):
            sl = slice(a, min(N, a + B))
            k = sl.stop - sl.start
            t = time.perf_counter()
            peak, z, _ = self.gm.cfog_batch(q, tg[sl], tv[sl], 0.5)
            sync()
            dc = (time.perf_counter() - t) * 1e3
            t = time.perf_counter()
            M, m, mim = self.gm.pc_batch(tg[sl], tv[sl])
            sync()
            dp = (time.perf_counter() - t) * 1e3
            t_cfog, t_pc = t_cfog + dc, t_pc + dp
            out["cfog_peak"][sl], out["cfog_z"][sl] = peak, z
            out["t_cfog_ms"][sl], out["t_pc_ms"][sl] = dc / k, dp / k
            for b in range(sl.start, sl.stop, 8):
                r = slice(b, min(sl.stop, b + 8))
                lo, hi = r.start - sl.start, r.stop - sl.start
                futs.append((r, self.xpool.submit(rift_task_timed, (fid, qg, qv, qpc, tv[r], M[lo:hi], m[lo:hi],
                                                                     mim[lo:hi]))))
        t_gpu_end = time.perf_counter()
        for r, f in futs:
            arr, ms = f.result()
            out["rift_inliers"][r], out["rift_matches"][r] = arr[:, 0], arr[:, 1]
            out["t_rift_ms"][r] = ms
        tail = (time.perf_counter() - t_gpu_end) * 1e3
        st = dict(qfeat_ms=t_q, cfog_ms=t_cfog, pc_ms=t_pc, gpu_wall_ms=(t_gpu_end - t0) * 1e3,
                  rift_sum_ms=float(np.nansum(out["t_rift_ms"])), rift_tail_ms=tail)
        return out, st

    def cpu_match(self, key, qg, qv, tg, tv):
        N = len(tg)
        futs = [(slice(a, min(N, a + 8)), self.xpool.submit(cpu_score_task, (key, qg, qv, tg[a:a + 8], tv[a:a + 8])))
                for a in range(0, N, 8)]
        out = {k: np.full(N, np.nan) for k in ("cfog_peak", "cfog_z", "rift_inliers", "rift_matches", "t_cfog_ms",
                                                "t_pc_ms", "t_rift_ms")}
        t0 = time.perf_counter()
        for r, f in futs:
            arr = f.result()
            out["cfog_peak"][r], out["rift_inliers"][r] = arr[:, 0], arr[:, 1]
            out["t_cfog_ms"][r], out["t_rift_ms"][r] = arr[:, 2], arr[:, 3]
        wall = (time.perf_counter() - t0) * 1e3
        return out, dict(gpu_wall_ms=0.0, cpu_match_sum_ms=float(np.nansum(out["t_cfog_ms"]) + np.nansum(out["t_rift_ms"])),
                         rift_tail_ms=wall)

    def frame(self, fr, a_cpu):
        prep, pools, rows_of, front = self.front(fr)
        cfg_rows, cand_rows = [], []
        for pname, pool in pools.items():
            for mode in self.a.modes + (["A_cpu"] if a_cpu and pname.endswith(":base") else []):
                t0 = time.perf_counter()
                qg, qv, tg, tv, tms, src, px, wall, nr, nt = self.inputs(fr, prep, pool, rows_of,
                                                                         "A" if mode == "A_cpu" else mode)
                if mode == "A_cpu":
                    out, st = self.cpu_match((fr.frame_id, pname), qg, qv, tg, tv)
                else:
                    out, st = self.gpu_rift(fr.frame_id, qg, qv, tg, tv)
                if self.torch.cuda.is_available():
                    self.torch.cuda.empty_cache()   # see front(): keep shared RAM for the next config's crops
                cfg_rows.append(dict(frame_id=fr.frame_id, band=fr.band, alt=fr.alt, pool=pname, mode=mode,
                                     n_cand=len(tg), crop_px=px, n_rendered=nr, n_tiles=nt, input_wall_ms=wall,
                                     input_sum_ms=float(tms.sum()), rerank_wall_ms=(time.perf_counter() - t0) * 1e3,
                                     **st))
                for i in range(len(tg)):
                    cand_rows.append(dict(frame_id=fr.frame_id, split=fr.split, band=fr.band, alt=fr.alt,
                                          pool=f"{pname}@{mode}", pool_rank=i + 1, e=round(float(pool["e"][i]), 2),
                                          n=round(float(pool["n"][i]), 2), hit=int(pool["hit"][i]), src=src[i],
                                          cfog_peak=float(out["cfog_peak"][i]), cfog_z=float(out["cfog_z"][i]),
                                          rift_inliers=float(out["rift_inliers"][i]),
                                          rift_matches=float(out["rift_matches"][i]), t_input_ms=round(float(tms[i]), 3),
                                          t_cfog_ms=round(float(out["t_cfog_ms"][i]), 3),
                                          t_pc_ms=round(float(out["t_pc_ms"][i]), 3),
                                          t_rift_ms=round(float(out["t_rift_ms"][i]), 3)))
        return front, cfg_rows, cand_rows


def _noop(x):
    return x


def guard_state(allow_non_jetson):
    from jetson_timing import enforce_guard
    return enforce_guard(allow_non_jetson)


def main(argv=None):
    from cre import config
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True, choices=["tune", "test"])
    ap.add_argument("--frames-file", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--modes", default="A,B,C")
    ap.add_argument("--pools", default="c2:base,c2:dsmac,mx:base,mx:dsmac")
    ap.add_argument("--a-cpu-frames", type=int, default=0, help="first N frames also run A_cpu on the base pools")
    ap.add_argument("--warmup", type=int, default=1, help="frames run once before timing (not recorded)")
    ap.add_argument("--render-workers", type=int, default=3)
    ap.add_argument("--rift-workers", type=int, default=3)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--min-gsd", type=float, default=1.6)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--processed-dir", default=config.PROCESSED_DIR)
    ap.add_argument("--sat-dir", default=config.SAT_DIR)
    ap.add_argument("--caevl-dir", default=os.environ.get("CAEVL_DIR", os.path.join(config.REPO, "weights", "caevl")))
    ap.add_argument("--mixvpr-dir", default=os.environ.get("MIXVPR_DIR", os.path.join(config.REPO, "weights",
                                                                                         "mixvpr-weights")))
    ap.add_argument("--out", default=os.path.join(HERE, "results_online"))
    ap.add_argument("--jetson", action="store_true", help="require the Jetson 15 W / unlocked-clock guard")
    ap.add_argument("--allow-non-jetson", action="store_true")
    a = ap.parse_args(argv)
    a.modes = [m for m in a.modes.split(",") if m]
    a.pools = [p for p in a.pools.split(",") if p]
    guard = guard_state(a.allow_non_jetson) if a.jetson else {"jetson": False, "label": platform.node()}

    from cre.qcache import load_frames
    frames = select_frames([f for f in load_frames(a.processed_dir) if f.split == a.split], a.frames_file, a.limit)
    out = os.path.join(a.out, a.split)
    os.makedirs(out, exist_ok=True)
    done_p = os.path.join(out, "done.txt")
    done = set(open(done_p).read().split()) if os.path.exists(done_p) else set()
    todo = [f for f in frames if f.frame_id not in done]
    print(f"{a.split}: {len(frames)} frames, {len(todo)} to do, modes {a.modes}, pools {a.pools}, guard {guard}",
          flush=True)
    t_start = time.perf_counter()
    bench = Bench(a)
    startup_s = time.perf_counter() - t_start
    import torch
    with open(os.path.join(out, "run.json"), "w") as f:
        json.dump(dict(vars(a), guard=guard, host=platform.node(), startup_s=round(startup_s, 2),
                       torch=torch.__version__, cuda=torch.cuda.is_available(),
                       gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                       started=time.strftime("%Y-%m-%d %H:%M:%S")), f, indent=1, default=str)
    try:
        for fr in todo[:a.warmup]:
            bench.frame(fr, False)
            print(f"warmup {fr.frame_id} done", flush=True)
        order = {f.frame_id: i for i, f in enumerate(frames)}
        t0 = time.perf_counter()
        for k, fr in enumerate(todo, 1):
            tf = time.perf_counter()
            front, cfg_rows, cand_rows = bench.frame(fr, order[fr.frame_id] < a.a_cpu_frames)
            front["frame_wall_ms"] = (time.perf_counter() - tf) * 1e3
            append_csv(os.path.join(out, "front.csv"), FRONT_COLS + ["frame_wall_ms"], [front])
            append_csv(os.path.join(out, "configs.csv"), CFG_COLS, cfg_rows)
            append_csv(os.path.join(out, "candidates.csv"), CAND_COLS, cand_rows)
            with open(done_p, "a") as f:
                f.write(fr.frame_id + "\n")
            el = time.perf_counter() - t0
            print(f"{k}/{len(todo)} {fr.frame_id[:8]} {fr.band:>8} {front['frame_wall_ms'] / 1e3:6.1f} s  "
                  f"(avg {el / k:.1f} s, eta {(len(todo) - k) * el / k / 60:.0f} min)", flush=True)
    finally:
        bench.close()
    print("done", flush=True)


if __name__ == "__main__":
    main()
