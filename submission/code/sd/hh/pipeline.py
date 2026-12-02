"""Coarse mode "h_heldout": port of Akul/Manjot's H_heldout configuration as run (and Orin-benchmarked) by
coarse-retrieval-explore/fusion_sweep/online_bench.py, pool c2:dsmac, input mode B (render every candidate).

Per frame (q = sd.query.prepare output, the same maths as cre.querying.prepare_frame):
  query     native-aspect preview at the "cover" level (finest level >= long side * GSD / 256), padded to multiples
            of 16 (cre/querying.make_query "native" + cre/levels.Cover)
  encode    CAEVL global + CNN-VLAD conv3/64 clusters of the preview (sd/hh/caevl.py)
  retrieve  per part: unit(tile - level mean) . unit(query - tune-180 query mean) over the search disc, z-scored over
            the disc, fused 0.75 / 0.25 (cre/scorers/{cls,fused}.py); greedy NMS at half a tile, first HH_LIST (200)
            (cre/retriever.py with config c2_heldout, max_k = EVAL_MAX_K)
  DSMAC     orient correlation of the same preview over the disc at max(level, HH_DSMAC_MIN_GSD), 200 separable peaks
            (cre/dsmac.py); il_8 interleave with the 200-list, NMS half a tile (scripts/rerank_dsmac.rank_variant);
            first HH_POOL (128)
  rerank    mode B: every candidate rendered at the level, 256 px; CFOG peak (9 orientations, sigma 1.5, min overlap
            0.5) and phase congruency on the GPU, RIFT keypoints/descriptors/matching on HH_RIFT_WORKERS processes
            (fusion_sweep/handcrafted_gpu.py, match.py rift_task)
  fusion    zw over the pool: sum_k w_k z(s_k), s = (-log pool rank, CFOG peak, RIFT inliers), NaN -> that signal's
            minimum, ties in pool order (fusion_sweep/ensemble.py final_order); HH_FUSION_WEIGHTS
No time budget (as the reference); only the hard-deadline cancel event stops the rerank early.
"""
from __future__ import annotations

import concurrent.futures as cf
import hashlib
import json
import math
import multiprocessing
import os
import time

import cv2
import numpy as np
import torch

from .. import geo, settings
from . import dsmac as hdsmac
from . import handcrafted_ref as ref
from .caevl import HHEncoder

PARTS = ("caevl", "cvlad")
DINO_PATCH = 16          # cre.config.DINO_PATCH: native previews are padded to multiples of it
TILE = 256
MANIFEST = "hh_manifest.json"


# ------------------------------------------------------------------ files
def token_file(pre_dir, variant, part):
    return os.path.join(pre_dir, f"tokens_hh_{variant}_{part}.npy")


def means_file(pre_dir, variant):
    return os.path.join(pre_dir, f"hh_{variant}_means.npz")


def weights_paths(variant):
    if variant not in settings.HH_CAEVL_WEIGHTS:
        raise ValueError(f"HH_VARIANT {variant!r} not in {sorted(settings.HH_CAEVL_WEIGHTS)}")
    return settings.HH_CAEVL_WEIGHTS[variant], settings.HH_VLAD_DIR[variant]


def sha256_file(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def load_query_means(variant):
    """{part: (1024,) float32}: mean descriptor of the 180 tune frames' native@cover previews (frozen constants,
    computed by tools/hheld_query_means.py from the reference ext_queries/*/native@cover.npz, as
    cre/scorers/cls.ClsScorer.prepare does)."""
    with open(settings.HH_QUERY_MEANS) as f:
        d = json.load(f)[variant]
    out = {p: np.asarray(d[p], np.float64).astype(np.float32) for p in PARTS}   # float32 values, stored exactly
    for p, mu in out.items():
        if mu.shape != (1024,) or not np.isfinite(mu).all():
            raise ValueError(f"{settings.HH_QUERY_MEANS}: bad {variant}/{p} mean")
    return out


# ------------------------------------------------------------------ query (cre/querying.make_query, cre/levels)
def cover_level(levels, preview_gsd):
    """cre.levels.Cover: the finest level whose GSD is >= the preview's; the coarsest if none."""
    lv = sorted(float(g) for g in levels)
    return next((g for g in lv if g >= preview_gsd), lv[-1])


def _resize_valid(valid, w, h):
    return cv2.resize(valid.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST) > 0.5


def _pad_to_multiple(img, fill):
    """Pad to multiples of DINO_PATCH, symmetrically (an odd pixel goes bottom/right)."""
    m = DINO_PATCH
    h, w = img.shape
    H, W = -(-h // m) * m, -(-w // m) * m
    top, left = (H - h) // 2, (W - w) // 2
    out = np.full((H, W), fill, dtype=img.dtype)
    out[top:top + h, left:left + w] = img
    return out


def native_preview(q, levels):
    """(preview uint8, preview_valid bool, level) of make_query(prepared, frame, "native", Cover(levels))."""
    img, valid, info = q["image"], q["valid"], q["info"]
    ho, wo = info["shape"]
    gsd = float(info["gsd"])
    u8 = np.rint(img * 255).astype(np.uint8)
    g0 = max(ho, wo) * gsd / TILE
    level0 = cover_level(levels, g0)
    nw = max(1, round(wo * gsd / level0))
    nh = max(1, round(ho * gsd / level0))
    interp = cv2.INTER_AREA if level0 > gsd else cv2.INTER_LINEAR  # shrinking: area; enlarging: bilinear
    resized = cv2.resize(u8, (nw, nh), interpolation=interp)
    return _pad_to_multiple(resized, 0), _pad_to_multiple(_resize_valid(valid, nw, nh), False), float(level0)


# ------------------------------------------------------------------ retrieval (cre/scorers, cre/retriever)
def _unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def _z(x):
    """cre/scorers/fused._z."""
    x = np.asarray(x, np.float64)
    sd = x.std()
    return np.zeros_like(x) if not np.isfinite(sd) or sd == 0 else (x - x.mean()) / sd


def greedy_nms(order, e, n, nms_m, limit):
    """cre/retriever._greedy_nms."""
    limit = int(limit)
    order = np.asarray(order, np.int64).reshape(-1)
    if limit < 1 or order.size == 0:
        return []
    thr = nms_m * nms_m
    cap = min(limit, order.size)
    ke = np.empty(cap, np.float64)
    kn = np.empty(cap, np.float64)
    kept = []
    for i in order:
        c = len(kept)
        if c:
            d2 = (e[i] - ke[:c]) ** 2 + (n[i] - kn[:c]) ** 2
            if not np.all(d2 > thr):
                continue
        ke[c] = e[i]
        kn[c] = n[i]
        kept.append(int(i))
        if len(kept) >= limit:
            break
    return kept


def store_rows(data, idx):
    """cre/index.FeatureStore.rows: float32 copy of data[idx] in the order of idx (I/O on sorted unique rows)."""
    idx = np.asarray(idx, dtype=np.int64).reshape(-1)
    if idx.size == 0:
        return np.zeros((0,) + data.shape[1:], dtype=np.float32)
    uniq, inv = np.unique(idx, return_inverse=True)
    block = np.asarray(data[uniq], dtype=np.float32)
    return block[inv.reshape(-1)]


def level_means(tiles, tokens):
    """{level: float32 mean of the level's rows} as ClsScorer.prepare (float16 rows -> float32, .mean(0))."""
    out = {}
    for g in sorted(set(float(x) for x in tiles[:, 0])):
        rows = np.flatnonzero(np.isclose(tiles[:, 0], g))
        out[g] = store_rows(tokens, rows).mean(0).astype(np.float32)
    return out


class HHIndex:
    """Tile table + the two float16 stores + per-level and tune-query means: CoarseRetriever.retrieve for the
    fused c2 scorer, returning the first `limit` NMS-ed tiles."""

    def __init__(self, tiles, tokens, level_mu, query_mu, part_weights):
        self.lat, self.lon, self.level = tiles[:, 1], tiles[:, 2], tiles[:, 0]
        self.levels = [float(v) for v in np.unique(self.level)]
        self.level_rows = {g: np.flatnonzero(np.isclose(self.level, g)).astype(np.int64) for g in self.levels}
        self.tokens, self.level_mu, self.query_mu = tokens, level_mu, query_mu
        self.part_weights = [float(w) for w in part_weights]

    def _mu(self, part, g):
        d = self.level_mu[part]
        if g in d:
            return d[g]
        k = [x for x in d if np.isclose(x, g)]
        if len(k) != 1:
            raise KeyError(f"level {g} has no mean")
        return d[k[0]]

    def retrieve(self, desc, g, lat_sc, lon_sc, centre_off, limit):
        """desc {part: (d,) float32} -> (rows, e, n, fused score) of the first `limit` tiles after NMS."""
        tile_m = settings.TILE_PX * g
        ce, cn = centre_off
        radius = settings.SEARCH_RADIUS_M + settings.SEARCH_MARGIN_M + math.hypot(ce, cn) + tile_m / 2
        sel = self.level_rows[g]
        e, n = geo.approx_offsets_m(self.lat[sel], self.lon[sel], lat_sc, lon_sc)
        e, n = np.asarray(e), np.asarray(n)
        near = np.flatnonzero(e * e + n * n <= radius * radius)
        rows = sel[near].astype(np.int64)
        e, n = np.asarray(e[near], np.float64), np.asarray(n[near], np.float64)
        if rows.size == 0:
            return rows, e, n, np.zeros(0, np.float32)
        out = np.zeros(rows.size, np.float64)
        for p, w in zip(PARTS, self.part_weights):
            q = np.ascontiguousarray(np.asarray(desc[p], np.float32).reshape(-1))
            q_c = _unit(q - self.query_mu[p]).astype(np.float32)
            t_c = _unit(store_rows(self.tokens[p], rows) - self._mu(p, g)).astype(np.float32)
            out += w * _z((t_c @ q_c).astype(np.float32))
        s = out.astype(np.float32)
        kept = greedy_nms(np.argsort(-s).astype(np.int64), e, n, settings.NMS_RADIUS_TILES * tile_m, limit)
        k = np.asarray(kept, np.int64)
        return rows[k], e[k], n[k], s[k]


# ------------------------------------------------------------------ DSMAC interleave (scripts/rerank_dsmac.py)
def nms_list(e, n, radius_m, limit):
    """rerank_dsmac.nms: greedy NMS over an ordered list of positions -> kept indices."""
    kept = []
    for i in range(len(e)):
        if all((e[i] - e[j]) ** 2 + (n[i] - n[j]) ** 2 > radius_m * radius_m for j in kept):
            kept.append(i)
            if len(kept) >= limit:
                break
    return kept


def interleave(ce, cn, pe, pn, k, tile_m, limit):
    """rerank_dsmac.rank_variant "il_<k>": base and DSMAC peaks alternately (first k of the peaks), NMS at half a
    tile (limit = EVAL_MAX_K). Returns (e, n, source) arrays; source "r" retrieval, "d" DSMAC."""
    oe, on, src = [], [], []
    for i in range(max(len(ce), k)):
        if i < len(ce):
            oe.append(ce[i]); on.append(cn[i]); src.append("r")  # noqa: E702
        if i < min(k, len(pe)):
            oe.append(pe[i]); on.append(pn[i]); src.append("d")  # noqa: E702
    kept = nms_list(np.array(oe), np.array(on), float(tile_m) / 2, limit)
    return np.array(oe)[kept], np.array(on)[kept], np.array(src)[kept]


# ------------------------------------------------------------------ fusion (fusion_sweep/ensemble.py)
def filled(v):
    ok = np.isfinite(v)
    if ok.all():
        return v
    return np.where(ok, v, v[ok].min() if ok.any() else 0.0)


def zscore(v):
    sd = v.std()
    return (v - v.mean()) / sd if sd > 0 else np.zeros_like(v)


def rank_order(score):
    """Indices by descending score, ties in pool order."""
    return np.lexsort((np.arange(len(score)), -np.round(score, 12)))


def fuse_order(cfog, rift, weights, N=None):
    """final_order of zw(pipe + cfog + rift)@N: (order over the pool, fused score of the first N)."""
    n = len(cfog)
    N = min(int(N or n), n)
    sig = {"pipe": -np.log(np.arange(1, n + 1, dtype=np.float64)), "cfog": np.asarray(cfog, np.float64),
           "rift": np.asarray(rift, np.float64)}
    sub = [filled(sig[m][:N]) for m in ("pipe", "cfog", "rift")]
    s = sum(wk * zscore(v) for wk, v in zip(weights, sub))
    return np.concatenate([rank_order(s), np.arange(N, n)]).astype(np.int64), s


# ------------------------------------------------------------------ worker processes (spawned)
_MAPS = None


def _init_render(index, map_dir, pre_dir):
    global _MAPS
    cv2.setNumThreads(1)
    from ..mapsrc import MapSet
    _MAPS = MapSet.from_index(index, map_dir, pre_dir)


def _init_cv1():
    cv2.setNumThreads(1)


def _noop(x):
    return x


def render_px(job, maps=None):
    """online_bench.render_px, clean "ref" (= match.render_task): (lat_sc, lon_sc, gsd, px, e[k], n[k]) ->
    gray f32 [k, px, px] in k/255 steps, valid (clean_mask 7, 3), ms per crop."""
    lat_sc, lon_sc, gsd, px, e, n = job
    maps = maps or _MAPS
    lat, lon = geo.local_to_latlon(np.asarray(e), np.asarray(n), lat_sc, lon_sc)
    lat, lon = np.atleast_1d(lat), np.atleast_1d(lon)
    g = np.empty((len(e), px, px), np.float32)
    v = np.empty((len(e), px, px), bool)
    ms = np.empty(len(e))
    for i in range(len(e)):
        t = time.perf_counter()
        img, val = maps.render(float(lat[i]), float(lon[i]), gsd, px, px)
        g[i] = np.round(np.clip(img, 0, 1) * 255).astype(np.float32) / 255
        v[i] = ref.clean_mask(val, 7, 3)
        ms[i] = (time.perf_counter() - t) * 1e3
    return g, v, ms


_RIFT_Q = (None, None)


def rift_task_timed(job):
    """fusion_sweep/match.py rift_task (+ _timed): RIFT descriptors from the GPU's PC output, rift_match against the
    query (query features once per worker and key) -> ((k, 4) inliers, matches, dx, dy; ms per candidate)."""
    global _RIFT_Q
    from .rift_cpu import rift_from_pc
    t = time.perf_counter()
    fid, qg, qv, qpc, vs, Ms, ms_, mims = job
    if _RIFT_Q[0] != fid:
        _RIFT_Q = (fid, rift_from_pc(qg, qv, qpc[0], qpc[1], qpc[2]))
    pq, dq = _RIFT_Q[1]
    out = np.empty((len(vs), 4))
    for i in range(len(vs)):
        pt, dt = rift_from_pc(None, vs[i], Ms[i], ms_[i], mims[i])
        inl, nm, sh = ref.rift_match(pq, dq, pt, dt, 3.0)
        out[i] = (inl, nm, sh[0], sh[1])
    return out, (time.perf_counter() - t) * 1e3 / max(1, len(vs))


class _Inline:
    """Executor stand-in (workers = 0): runs the task in the calling process."""

    def __init__(self, fn_wrap=None):
        self.wrap = fn_wrap

    def submit(self, fn, *a):
        f = cf.Future()
        try:
            f.set_result(self.wrap(fn, *a) if self.wrap else fn(*a))
        except BaseException as e:  # noqa: BLE001
            f.set_exception(e)
        return f

    def shutdown(self, **kw):
        pass


# ------------------------------------------------------------------ the coarse stage
class HHCoarse:
    """Coarse stage of COARSE = "h_heldout". `tiles` (N, 4) and `index` are the preprocess tiles.npy / index.json;
    the two stores are preprocess/tokens_hh_<variant>_{caevl,cvlad}.npy (code/preprocess --hh, sd/hh/build.py)."""

    def __init__(self, pre_dir, tiles, index, maps, map_dir=None, device="cuda", log=print, cancel=None):
        from .handcrafted_gpu import GpuMatcher
        t = time.time()
        self.variant = v = settings.HH_VARIANT
        wpath, vdir = weights_paths(v)
        man_path = os.path.join(pre_dir, MANIFEST)
        man = json.load(open(man_path)).get(v) if os.path.isfile(man_path) else None
        if man is None:
            raise FileNotFoundError(f"{man_path}: no h_heldout store for variant {v!r}; run code/preprocess --hh")
        if man.get("rows") != len(tiles):
            raise ValueError(f"h_heldout store has {man.get('rows')} rows, tiles.npy {len(tiles)}: rebuild it")
        if settings.HH_CHECK_WEIGHTS and man.get("weights_sha256") != sha256_file(wpath):
            raise ValueError(f"{wpath} is not the checkpoint the h_heldout store was built with")
        self.maps, self.cancel, self.log = maps, cancel, log
        self.device = torch.device(str(device)) if not isinstance(device, torch.device) else device
        if self.device.type == "cuda" and not torch.cuda.is_available():
            self.device = torch.device("cpu")
        self.enc = HHEncoder(wpath, vdir, self.device)
        mmap = "r" if settings.HH_MMAP else None
        tokens = {p: np.load(token_file(pre_dir, v, p), mmap_mode=mmap) for p in PARTS}
        mu_file = means_file(pre_dir, v)
        if os.path.isfile(mu_file):
            with np.load(mu_file) as z:
                level_mu = {p: {float(g): np.asarray(m, np.float32) for g, m in zip(z["levels"], z[p])} for p in PARTS}
        else:
            log(f"h_heldout: {mu_file} missing, level means computed from the stores")
            level_mu = {p: level_means(tiles, tokens[p]) for p in PARTS}
        self.index = HHIndex(tiles, tokens, level_mu, load_query_means(v), settings.HH_PART_WEIGHTS)
        self.levels = self.index.levels
        self.gm = GpuMatcher(self.device, chunk=int(settings.HH_BATCH))
        self._key = 0
        for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            os.environ.setdefault(k, "1")
        ctx = multiprocessing.get_context("spawn")
        rw, xw = int(settings.HH_RENDER_WORKERS), int(settings.HH_RIFT_WORKERS)
        self.rpool = cf.ProcessPoolExecutor(rw, mp_context=ctx, initializer=_init_render,
                                            initargs=(index, map_dir, pre_dir)) if rw > 0 else \
            _Inline(lambda fn, job: fn(job, self.maps))
        self.xpool = cf.ProcessPoolExecutor(xw, mp_context=ctx, initializer=_init_cv1) if xw > 0 else _Inline()
        if rw > 0:
            list(self.rpool.map(_noop, range(rw * 2)))   # spawn now, not on the first frame
        if xw > 0:
            list(self.xpool.map(_noop, range(xw * 2)))
        log(f"h_heldout: variant {v}, {len(tiles)} tiles, stores {'mmap' if mmap else 'RAM'}, fusion "
            f"{tuple(settings.HH_FUSION_WEIGHTS)}, DSMAC {'il_%d' % settings.HH_IL if settings.HH_DSMAC else 'off'} "
            f"at >= {settings.HH_DSMAC_MIN_GSD} m/px, workers render {rw} rift {xw} ({time.time() - t:.1f} s)")

    def close(self):
        for p in (self.rpool, self.xpool):
            p.shutdown(wait=True, cancel_futures=True)

    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize()

    # ---- stages
    def query(self, q):
        return native_preview(q, self.levels)

    def encode(self, preview, pvalid):
        dc, dv = self.enc.encode(preview[None], pvalid[None], query=True)
        return {"caevl": dc[0], "cvlad": dv[0]}

    def dsmac_peaks(self, preview, pvalid, g, lat_sc, lon_sc, centre_off):
        """online_bench.Bench.front's DSMAC: render, correlate (orient), 200 separable peaks -> (pe, pn, info)."""
        pv = pvalid.astype(bool)
        ce, cn = centre_off
        rendered = hdsmac.render_disc(self.maps, preview, pv, g, lat_sc, lon_sc, ce, cn, settings.HH_DSMAC_MIN_GSD)
        ds = hdsmac.correlate_disc(self.maps, preview, pv, g, lat_sc, lon_sc, ce, cn, ("orient",),
                                   settings.HH_DSMAC_MIN_GSD, str(self.device), rendered=rendered)
        pe, pn, _ = hdsmac.disc_peaks(ds, "orient", hdsmac.MAX_PEAKS, separable=True)
        info = {"dsmac_px": rendered[0].shape[0], "dsmac_gsd": ds.gsd_c}
        del ds, rendered
        if self.device.type == "cuda":
            torch.cuda.empty_cache()   # online_bench: on the Orin CUDA memory is system RAM
        return pe, pn, info

    def inputs_b(self, preview, pvalid, g, lat_sc, lon_sc, e, n):
        """Mode B: query = the preview at the level (it is already), every candidate rendered at the level, 256 px."""
        qg = preview.astype(np.float32) / 255
        qv = ref.clean_mask(pvalid.astype(bool), 7, 3)
        N = len(e)
        tg = np.empty((N, TILE, TILE), np.float32)
        tv = np.empty((N, TILE, TILE), bool)
        tms = np.zeros(N)
        idx = np.arange(N)
        futs = [(idx[s:s + 8], self.rpool.submit(render_px, (lat_sc, lon_sc, g, TILE, e[s:s + 8], n[s:s + 8])))
                for s in range(0, N, 8)]
        for ii, f in futs:
            gg, vv, ms = f.result()
            tg[ii], tv[ii], tms[ii] = gg, vv, ms
        return qg, qv, tg, tv, tms

    def gpu_rift(self, key, qg, qv, tg, tv):
        """online_bench.Bench.gpu_rift."""
        B = int(settings.HH_BATCH)
        N = len(tg)
        out = {k: np.full(N, np.nan) for k in ("cfog_peak", "cfog_z", "rift_inliers", "rift_matches", "t_rift_ms")}
        t0 = time.perf_counter()
        q = self.gm.prep_query(qg, qv)
        qpc = tuple(np.asarray(x)[0] for x in self.gm.pc_batch(qg[None], qv[None]))
        futs = []
        for a in range(0, N, B):
            if self.cancel is not None and self.cancel.is_set():
                break
            sl = slice(a, min(N, a + B))
            peak, z, _ = self.gm.cfog_batch(q, tg[sl], tv[sl], 0.5)
            M, m, mim = self.gm.pc_batch(tg[sl], tv[sl])
            out["cfog_peak"][sl], out["cfog_z"][sl] = peak, z
            for b in range(sl.start, sl.stop, 8):
                r = slice(b, min(sl.stop, b + 8))
                lo, hi = r.start - sl.start, r.stop - sl.start
                futs.append((r, self.xpool.submit(rift_task_timed, (key, qg, qv, qpc, tv[r], M[lo:hi], m[lo:hi],
                                                                     mim[lo:hi]))))
        self._sync()
        t_gpu = time.perf_counter()
        for r, f in futs:
            arr, ms = f.result()
            out["rift_inliers"][r], out["rift_matches"][r] = arr[:, 0], arr[:, 1]
            out["t_rift_ms"][r] = ms
        return out, {"hh_gpu_s": t_gpu - t0, "hh_rift_tail_s": time.perf_counter() - t_gpu}

    def run(self, q, lat_sc, lon_sc, mark=None):
        """Every stage of one frame -> dict (lists in pool order, final order, timings)."""
        mark = mark or (lambda *a: None)
        T = {}
        t = time.time()
        preview, pvalid, g = self.query(q)
        desc = self.encode(preview, pvalid)
        T["hh_encode_s"] = time.time() - t
        mark("encode", t)
        t = time.time()
        rows, re_, rn_, rs_ = self.index.retrieve(desc, g, lat_sc, lon_sc, q["centre_offset_m"], settings.HH_LIST)
        T["hh_search_s"] = time.time() - t
        mark("search", t)
        tile_m = settings.TILE_PX * g
        res = dict(level=g, preview=preview, preview_valid=pvalid, desc=desc, ret_rows=rows, ret_e=re_, ret_n=rn_,
                   ret_score=rs_, peak_e=np.zeros(0), peak_n=np.zeros(0))
        if settings.HH_DSMAC and rows.size:
            t = time.time()
            pe, pn, dinfo = self.dsmac_peaks(preview, pvalid, g, lat_sc, lon_sc, q["centre_offset_m"])
            e, n, src = interleave(re_, rn_, pe, pn, int(settings.HH_IL), tile_m, settings.HH_LIST)
            res.update(peak_e=pe, peak_n=pn, **dinfo)
            T["hh_dsmac_s"] = time.time() - t
            mark("dsmac", t)
        else:
            e, n, src = re_, rn_, np.array(["r"] * len(re_))
        e, n, src = (np.asarray(e, np.float64)[:settings.HH_POOL], np.asarray(n, np.float64)[:settings.HH_POOL],
                     np.asarray(src)[:settings.HH_POOL])
        res.update(pool_e=e, pool_n=n, pool_src=src)
        if len(e) and settings.HH_RERANK:
            t = time.time()
            qg, qv, tg, tv, tms = self.inputs_b(preview, pvalid, g, lat_sc, lon_sc, e, n)
            T["hh_input_s"] = time.time() - t
            self._key += 1
            out, st = self.gpu_rift(f"{os.getpid()}-{self._key}", qg, qv, tg, tv)
            T.update(st)
            del tg, tv
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
            order, fused = fuse_order(out["cfog_peak"], out["rift_inliers"], settings.HH_FUSION_WEIGHTS,
                                      settings.HH_POOL)
            res.update(cfog_peak=out["cfog_peak"], cfog_z=out["cfog_z"], rift_inliers=out["rift_inliers"],
                       rift_matches=out["rift_matches"], fused=fused)
            mark("rerank", t)
        else:
            order, fused = np.arange(len(e)), -np.arange(len(e), dtype=np.float64)
            res["fused"] = fused
        res.update(order=order, timings=T)
        return res

    def candidates(self, q, lat_sc, lon_sc, info=None, mark=None):
        """(level, [(lat, lon, score)] in final order): the whole re-ordered pool (the caller cuts to TOP_K)."""
        r = self.run(q, lat_sc, lon_sc, mark)
        o = r["order"]
        e, n = r["pool_e"][o], r["pool_n"][o]
        fused = np.asarray(r["fused"], np.float64)
        sc = fused[o] if len(fused) == len(o) else np.zeros(len(o))     # the pool is never longer than HH_POOL
        if len(e):
            lat, lon = geo.local_to_latlon(e, n, lat_sc, lon_sc)
            lat, lon = np.atleast_1d(lat), np.atleast_1d(lon)
        else:
            lat = lon = np.zeros(0)
        cands = [(float(a), float(b), float(s) if np.isfinite(s) else 0.0) for a, b, s in zip(lat, lon, sc)]
        if info is not None:
            info.update({k: round(v, 3) for k, v in r["timings"].items()},
                        hh_pool=len(o), hh_dsmac_in_pool=int((r["pool_src"] == "d").sum()),
                        **({"dsmac_px": r["dsmac_px"], "dsmac_gsd": r["dsmac_gsd"]} if "dsmac_px" in r else {}))
        return r["level"], cands
