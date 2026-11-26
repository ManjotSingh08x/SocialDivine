#!/usr/bin/env python3
"""CFOG + RIFT matching of every unique candidate of one split (tune | test); see fusion_sweep README / plan.

    python fusion_sweep/match.py --split tune [--limit N] [--backend gpu|cpu] [--workers 20] [--batch 32]
                                 [--prefetch 3] [--processed-dir D] [--reports-dir D] [--out fusion_sweep/results]

Frames: ONLY the files in processed_data/devset/<tune<N>|test<M>>/images (intersected with load_frames of that split).
Pools (top 128 each) come from the DSMAC caches under <reports-dir>/<split>/<cfg>+dsmac/cache; their positions are
deduplicated at 1 m and each (frame, position) is matched once for all pools.

Overlap (main process = GPU stage):
  render pool (spawn, HC_WORKERS / --workers): MapSet.render of the unique candidate crops, in chunks of 8, for the
    next --prefetch frames, submitted ahead of the GPU.
  GPU stage: prep_query, cfog_batch and pc_batch in chunks of --batch; each chunk's phase-congruency output is
    handed to the RIFT pool (rift_from_pc + rift_match, query features once per worker and frame) and the GPU goes on.
  A frame is finalised (npz written) only when more than 2 frames are in flight, so the GPU never waits for RIFT.
  --backend cpu runs goku's reference code (handcrafted_ref) for everything on the pool (parity / timing only).

Outputs under <out>/<split>/: match/<frame_id>.npz (atomic, resumable), logs/match.log, logs/match.done,
gpu_util.csv, candidates.csv, frames_meta.csv, match_resources.json. CSVs carry no absolute or ground-truth positions.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import csv
import json
import math
import multiprocessing
import os
import resource
import subprocess
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CRE_ROOT = os.path.dirname(HERE)
for _p in (CRE_ROOT, os.path.join(CRE_ROOT, "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fusion_sweep import handcrafted_ref as ref  # noqa: E402
from fusion_sweep import pools as P  # noqa: E402

TILE = 256
MIN_OVERLAP = 0.5
RIFT_TOL = 3.0
RENDER_CHUNK = 8
RIFT_CHUNK = 8
MAX_IN_FLIGHT = 2
SIGNALS = ("cfog_peak", "cfog_z", "cfog_dx", "cfog_dy", "rift_inliers", "rift_matches", "rift_dx", "rift_dy",
           "cfog_err_m", "rift_err_m", "t_render_ms", "t_cfog_ms", "t_rift_ms")
CAND_COLS = ["frame_id", "split", "band", "alt", "pool", "pool_rank", "e", "n", "hit", "cfog_peak", "cfog_z",
             "cfog_dx", "cfog_dy", "cfog_err_m", "rift_inliers", "rift_matches", "rift_dx", "rift_dy", "rift_err_m",
             "t_render_ms", "t_cfog_ms", "t_rift_ms"]
FRAME_COLS = ["frame_id", "split", "band", "alt", "prior_offset_m", "tile_m", "n_unique"] + \
    [f"true_in_pool_{p}" for p in P.POOLS] + ["t_query_ms", "t_frame_s"]


# ------------------------------------------------------------------ frame list (split folder only)
def list_split_frames(processed_dir, split):
    """Frames of `split`: the files in devset/<tune<N>|test<M>>/images that load_frames knows as that split."""
    from cre.qcache import _split_dirs, load_frames
    devset = os.path.join(processed_dir, "devset")
    folder = os.path.join(devset, _split_dirs(devset)[split], "images")
    on_disk = {os.path.splitext(f)[0] for f in os.listdir(folder) if not f.endswith(".tmp")}
    frames = [f for f in load_frames(processed_dir) if f.split == split and f.frame_id in on_disk]
    other = {f.frame_id for f in load_frames(processed_dir) if f.split != split}
    assert not (other & {f.frame_id for f in frames}), "a frame of the other split is in this split's folder"
    return frames


# ------------------------------------------------------------------ workers
class _Inline:
    """Executor stand-in for --workers 0 (tests, debugging): runs the task in the calling process."""
    def submit(self, fn, *a):
        f = cf.Future()
        try:
            f.set_result(fn(*a))
        except BaseException as e:  # noqa: BLE001
            f.set_exception(e)
        return f

    def shutdown(self, **kw):
        pass


_MAPS = None
_RIFT_Q = (None, None)
_CPU_Q = (None, None)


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


def render_task(job):
    """job = (lat_sc, lon_sc, gsd, e[k], n[k]) -> (gray f32 [k,256,256] in k/255 steps, valid bool (cleaned), ms/crop)."""
    from cre.vendor import geo
    lat_sc, lon_sc, gsd, e, n = job
    lat, lon = geo.local_to_latlon(np.asarray(e), np.asarray(n), lat_sc, lon_sc)
    g = np.empty((len(e), TILE, TILE), np.float32)
    v = np.empty((len(e), TILE, TILE), bool)
    ms = np.empty(len(e))
    for i in range(len(e)):
        t = time.perf_counter()
        img, val = _MAPS.render(float(lat[i]), float(lon[i]), gsd, TILE, TILE)
        g[i] = np.round(np.clip(img, 0, 1) * 255).astype(np.float32) / 255
        v[i] = ref.clean_mask(val, 7, 3)
        ms[i] = (time.perf_counter() - t) * 1e3
    return g, v, ms


def _rift_query(fid, qg, qv, qpc, rift_from_pc):
    global _RIFT_Q
    if _RIFT_Q[0] != fid:
        _RIFT_Q = (fid, rift_from_pc(qg, qv, qpc[0], qpc[1], qpc[2]))
    return _RIFT_Q[1]


def rift_task(job):
    """GPU-backend RIFT on the pool: descriptors from the GPU's PC output, then rift_match against the query."""
    from fusion_sweep.rift_cpu import rift_from_pc
    fid, qg, qv, qpc, vs, Ms, ms_, mims = job
    pq, dq = _rift_query(fid, qg, qv, qpc, rift_from_pc)
    out = np.empty((len(vs), 4))
    for i in range(len(vs)):
        pt, dt = rift_from_pc(None, vs[i], Ms[i], ms_[i], mims[i])
        inl, nm, sh = ref.rift_match(pq, dq, pt, dt, RIFT_TOL)
        out[i] = (inl, nm, sh[0], sh[1])
    return out


def rift_task_timed(job):
    t = time.perf_counter()
    out = rift_task(job)
    return out, (time.perf_counter() - t) * 1e3 / max(1, len(job[4]))


def cpu_task(job):
    """CPU-reference backend: goku's CFOG and RIFT for a chunk of candidates (query features cached per worker)."""
    global _CPU_Q
    fid, qg, qv, tg, tv = job
    if _CPU_Q[0] != fid:
        Qf, qin = ref.cfog_features(qg, qv, 9, 1.5)
        pq, dq = ref.rift_features(qg, qv, 4, 6, 48)
        _CPU_Q = (fid, (Qf, qin, pq, dq, {}))
    Qf, qin, pq, dq, qc = _CPU_Q[1]
    k = len(tg)
    res = np.full((k, 8), np.nan)
    tms = np.zeros((k, 2))
    for i in range(k):
        t0 = time.perf_counter()
        Tf, tin = ref.cfog_features(tg[i], tv[i], 9, 1.5)
        peak, z, sc = ref.cfog_match(Qf, qin, Tf, tin, MIN_OVERLAP, qc)
        t1 = time.perf_counter()
        pt, dt = ref.rift_features(tg[i], tv[i], 4, 6, 48)
        inl, nm, sr = ref.rift_match(pq, dq, pt, dt, RIFT_TOL)
        t2 = time.perf_counter()
        res[i] = (peak, z, sc[0], sc[1], inl, nm, sr[0], sr[1])
        tms[i] = ((t1 - t0) * 1e3, (t2 - t1) * 1e3)
    return res, tms


# ------------------------------------------------------------------ backends
class Pending:
    def __init__(self, fn):
        self._fn, self._val = fn, None

    def result(self):
        if self._val is None:
            self._val = self._fn()
        return self._val


class GpuBackend:
    name = "gpu"

    def __init__(self, device, batch, rift_pool):
        from fusion_sweep.handcrafted_gpu import GpuMatcher  # torch: main process only
        self.gm, self.batch, self.pool = GpuMatcher(device), batch, rift_pool

    def _sync(self):
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.synchronize()
        except Exception:  # noqa: BLE001
            pass

    def start(self, fid, qg, qv, tg, tv):
        N = len(tg)
        t0 = time.perf_counter()
        q = self.gm.prep_query(qg, qv)
        qpc = tuple(np.asarray(x)[0] for x in self.gm.pc_batch(qg[None], qv[None]))
        self._sync()
        t_query_ms = (time.perf_counter() - t0) * 1e3
        out = {k: np.full(N, np.nan) for k in ("cfog_peak", "cfog_z", "cfog_dx", "cfog_dy", "t_cfog_ms", "t_rift_ms")}
        futs = []
        for a in range(0, N, self.batch):
            sl = slice(a, min(N, a + self.batch))
            t = time.perf_counter()
            peak, z, sh = self.gm.cfog_batch(q, tg[sl], tv[sl], MIN_OVERLAP)
            self._sync()
            tc = (time.perf_counter() - t) * 1e3 / (sl.stop - sl.start)
            t = time.perf_counter()
            M, m, mim = self.gm.pc_batch(tg[sl], tv[sl])
            self._sync()
            tp = (time.perf_counter() - t) * 1e3 / (sl.stop - sl.start)
            out["cfog_peak"][sl], out["cfog_z"][sl] = peak, z
            out["cfog_dx"][sl], out["cfog_dy"][sl] = np.asarray(sh)[:, 0], np.asarray(sh)[:, 1]
            out["t_cfog_ms"][sl], out["t_rift_ms"][sl] = tc, tp
            for b in range(sl.start, sl.stop, RIFT_CHUNK):  # RIFT descriptors + matching on CPU, GPU moves on
                r = slice(b, min(sl.stop, b + RIFT_CHUNK))
                lo, hi = r.start - sl.start, r.stop - sl.start
                futs.append((r, self.pool.submit(rift_task_timed, (fid, qg, qv, qpc, tv[r], M[lo:hi], m[lo:hi],
                                                                   mim[lo:hi]))))

        def finish():
            res = dict(out)
            for k in ("rift_inliers", "rift_matches", "rift_dx", "rift_dy"):
                res[k] = np.full(N, np.nan)
            for r, f in futs:
                arr, ms = f.result()
                res["rift_inliers"][r], res["rift_matches"][r] = arr[:, 0], arr[:, 1]
                res["rift_dx"][r], res["rift_dy"][r] = arr[:, 2], arr[:, 3]
                res["t_rift_ms"][r] += ms
            res["t_query_ms"] = t_query_ms
            return res
        return Pending(finish)


class CpuBackend:
    name = "cpu"

    def __init__(self, pool):
        self.pool = pool

    def start(self, fid, qg, qv, tg, tv):
        N = len(tg)
        futs = [(slice(a, min(N, a + RIFT_CHUNK)),
                 self.pool.submit(cpu_task, (fid, qg, qv, tg[a:a + RIFT_CHUNK], tv[a:a + RIFT_CHUNK])))
                for a in range(0, N, RIFT_CHUNK)]

        def finish():
            res = {k: np.full(N, np.nan) for k in ("cfog_peak", "cfog_z", "cfog_dx", "cfog_dy", "rift_inliers",
                                                    "rift_matches", "rift_dx", "rift_dy", "t_cfog_ms", "t_rift_ms")}
            keys = ("cfog_peak", "cfog_z", "cfog_dx", "cfog_dy", "rift_inliers", "rift_matches", "rift_dx", "rift_dy")
            for r, f in futs:
                arr, tms = f.result()
                for j, k in enumerate(keys):
                    res[k][r] = arr[:, j]
                res["t_cfog_ms"][r], res["t_rift_ms"][r] = tms[:, 0], tms[:, 1]
            res["t_query_ms"] = float("nan")
            return res
        return Pending(finish)


# ------------------------------------------------------------------ monitoring
class GpuSampler(threading.Thread):
    def __init__(self, path, period=10.0):
        super().__init__(daemon=True)
        self.path, self.period, self.stop_ev, self.last = path, period, threading.Event(), float("nan")
        self.samples = []

    def run(self):
        try:
            subprocess.run(["nvidia-smi", "-L"], capture_output=True, check=True, timeout=20)
        except Exception:  # noqa: BLE001
            return  # no nvidia-smi: skip gracefully
        new = not os.path.exists(self.path)
        with open(self.path, "a", newline="") as f:
            wr = csv.writer(f)
            if new:
                wr.writerow(["time_s", "gpu_util_pct", "mem_used_mib"])
            t0 = time.time()
            while not self.stop_ev.is_set():
                try:
                    o = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used",
                                        "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20)
                    u, m = (x.strip() for x in o.stdout.strip().splitlines()[0].split(","))
                    self.last = float(u)
                    self.samples.append(self.last)
                    wr.writerow([round(time.time() - t0, 1), u, m])
                    f.flush()
                except Exception:  # noqa: BLE001
                    pass
                self.stop_ev.wait(self.period)

    def stop(self):
        self.stop_ev.set()


def rss_mb():
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS"):
                    return int(line.split()[1]) / 1024
    except OSError:
        pass
    return float("nan")


def _vmrss_pid(pid):
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("VmRSS"):
                    return int(line.split()[1]) / 1024
    except OSError:
        pass
    return 0.0


def worker_pids(*pools):
    pids = []
    for p in pools:
        pids += [pr.pid for pr in (getattr(p, "_processes", None) or {}).values()]  # None after shutdown
    return pids


class RssTracker:
    """VmRSS of the main process and every live pool worker (peaks of the total, main and one worker)."""
    def __init__(self, pools):
        self.pools = pools
        self.peak_total = self.peak_main = self.peak_worker = 0.0

    def sample(self):
        main = _vmrss_pid(os.getpid())
        ws = [_vmrss_pid(p) for p in worker_pids(*[p for p in self.pools if p is not None])]
        total = main + sum(ws)
        self.peak_total, self.peak_main = max(self.peak_total, total), max(self.peak_main, main)
        self.peak_worker = max([self.peak_worker] + ws)
        return total


# ------------------------------------------------------------------ per-frame logic
def shift_err_m(dx, dy, te, tn, gsd, h, w):
    """goku rerank_handcrafted.match_frame: query centre in tile px -> estimated footprint centre; te, tn = candidate
    centre minus true centre (metres east / north)."""
    ok = np.isfinite(dx) & np.isfinite(dy)
    de = (np.where(ok, dx, 0) + (w - 1) / 2 - (TILE - 1) / 2) * gsd
    dn = ((TILE - 1) / 2 - np.where(ok, dy, 0) - (h - 1) / 2) * gsd
    return np.where(ok, np.hypot(te + de, tn + dn), np.nan)


def query_arrays(processed_dir, frame_id, tile_m, aspect="native@cover"):
    with np.load(os.path.join(processed_dir, "queries", aspect, frame_id + ".npz")) as z:
        assert abs(TILE * float(z["level"]) - tile_m) < 1e-3, \
            f"{frame_id}: query level {float(z['level'])} m/px != pool tile_m/256 = {tile_m / TILE}"
        gray = z["preview"].astype(np.float32) / 255
        valid = ref.clean_mask(z["preview_valid"].astype(bool), 7, 3)
    return gray, valid


def match_path(out_split, frame_id):
    return os.path.join(out_split, "match", frame_id + ".npz")


def atomic_savez(path, **arrays):
    tmp = path + ".tmp.npz"
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def run(a, backend_factory=None, render_fn=None):
    """a: argparse-like namespace. backend_factory(rift_pool) -> backend and render_fn(job) are injectable (tests)."""
    out_split = os.path.join(a.out, a.split)
    for d in ("match", "logs"):
        os.makedirs(os.path.join(out_split, d), exist_ok=True)
    log_f = open(os.path.join(out_split, "logs", "match.log"), "a")

    def log(msg):
        line = time.strftime("%H:%M:%S ") + msg
        print(line, flush=True)
        log_f.write(line + "\n")
        log_f.flush()

    frames = list_split_frames(a.processed_dir, a.split)
    if a.limit:
        frames = frames[:a.limit]
    cache_dirs = {c: os.path.join(a.reports_dir, a.split, c + "+dsmac", "cache") for c in P.CONFIGS}
    missing = [f.frame_id for f in frames for d in cache_dirs.values()
               if not os.path.exists(P.cache_path(d, f.frame_id))]
    if missing:
        raise FileNotFoundError(f"{len(missing)} DSMAC cache files missing, e.g. {missing[:3]} in {cache_dirs}")
    variants = P.frozen_variants(a.frozen_dir)
    todo = [f for f in frames if not os.path.exists(match_path(out_split, f.frame_id))]
    log(f"split={a.split} backend={a.backend} frames={len(frames)} todo={len(todo)} workers={a.workers} "
        f"batch={a.batch} prefetch={a.prefetch} variants={variants}")

    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"  # spawned workers inherit: no BLAS oversubscription
    ctx = multiprocessing.get_context("spawn")
    if a.workers > 0:
        rpool = cf.ProcessPoolExecutor(a.workers, mp_context=ctx, initializer=_init_render,
                                       initargs=(a.processed_dir, a.sat_dir)) if render_fn is None else None
        xpool = cf.ProcessPoolExecutor(a.rift_workers, mp_context=ctx, initializer=_init_cv1)
    else:
        rpool = _Inline() if render_fn is None else None
        xpool = _Inline()
        if render_fn is None:
            _init_render(a.processed_dir, a.sat_dir)
    if render_fn is not None:
        rpool = cf.ThreadPoolExecutor(max(1, a.workers)) if a.workers > 0 else _Inline()
    rfn = render_fn or render_task
    backend = backend_factory(xpool) if backend_factory else (
        GpuBackend("cuda", a.batch, xpool) if a.backend == "gpu" else CpuBackend(xpool))
    rss = RssTracker([rpool, xpool])
    sampler = GpuSampler(os.path.join(out_split, "gpu_util.csv"), a.gpu_period)
    sampler.start()

    def prepare(fr):
        """Main-thread part of the producer: pools, unique positions, query, render sub-tasks submitted."""
        pools = P.build_pools(cache_dirs, variants, fr.frame_id)
        pos, _ = P.unique_positions(pools)
        tile_m = next(iter(pools.values()))["tile_m"]
        gsd = tile_m / TILE
        qg, qv = query_arrays(a.processed_dir, fr.frame_id, tile_m)
        futs = [rpool.submit(rfn, (fr.lat_sc, fr.lon_sc, gsd, pos[i:i + RENDER_CHUNK, 0], pos[i:i + RENDER_CHUNK, 1]))
                for i in range(0, len(pos), RENDER_CHUNK)]
        return dict(fr=fr, pos=pos, tile_m=tile_m, gsd=gsd, qg=qg, qv=qv, futs=futs, t0=time.perf_counter())

    ready, pending = collections.deque(), collections.deque()
    it = iter(todo)
    t_start, done, n_cand = time.time(), 0, 0

    def refill():
        while len(ready) < a.prefetch:
            fr = next(it, None)
            if fr is None:
                return
            ready.append(prepare(fr))

    def finalise(job, handle):
        nonlocal done, n_cand
        res = handle.result()
        fr, pos = job["fr"], job["pos"]
        true_e, true_n, _ = P.truth_of(cache_dirs, fr.frame_id)
        h, w = job["qg"].shape
        te, tn = pos[:, 0] - true_e, pos[:, 1] - true_n
        arrays = {k: np.asarray(res[k], np.float64) for k in SIGNALS if k in res}
        arrays["cfog_err_m"] = shift_err_m(res["cfog_dx"], res["cfog_dy"], te, tn, job["gsd"], h, w)
        arrays["rift_err_m"] = shift_err_m(res["rift_dx"], res["rift_dy"], te, tn, job["gsd"], h, w)
        arrays["t_render_ms"] = job["t_render_ms"]
        atomic_savez(match_path(out_split, fr.frame_id), pos_e=pos[:, 0], pos_n=pos[:, 1], tile_m=job["tile_m"],
                     t_query_ms=float(res["t_query_ms"]), t_frame_s=time.perf_counter() - job["t0"],
                     n_unique=len(pos), **arrays)
        done += 1
        n_cand += len(pos)
        if done % 5 == 0 or done == len(todo):
            el = time.time() - t_start
            log(f"frames {done}/{len(todo)}  {el / done:.2f} s/frame  {n_cand / el:.1f} cand/s  "
                f"gpu {sampler.last:.0f}%  rss main {rss_mb():.0f} MB, total {rss.sample():.0f} MB "
                f"(peak {rss.peak_total:.0f})")

    try:
        refill()
        while ready:
            job = ready.popleft()
            refill()  # keeps `prefetch` frames rendering while the GPU works on this one
            parts = [f.result() for f in job["futs"]]
            tg = np.concatenate([p[0] for p in parts]) if parts else np.zeros((0, TILE, TILE), np.float32)
            tv = np.concatenate([p[1] for p in parts]) if parts else np.zeros((0, TILE, TILE), bool)
            job["t_render_ms"] = np.concatenate([p[2] for p in parts]) if parts else np.zeros(0)
            pending.append((job, backend.start(job["fr"].frame_id, job["qg"], job["qv"], tg, tv)))
            while len(pending) > MAX_IN_FLIGHT:
                finalise(*pending.popleft())
        while pending:
            finalise(*pending.popleft())
    finally:
        sampler.stop()
        for p in (rpool, xpool):
            if p is not None:
                p.shutdown(wait=True, cancel_futures=True)

    rss.sample()
    res_info = {"rss_total_peak_mb": round(rss.peak_total, 1), "rss_peak_mb_main": round(rss.peak_main, 1),
                "rss_peak_mb_max_worker": round(rss.peak_worker, 1), "workers": a.workers, "batch": a.batch,
                "prefetch": a.prefetch, "backend": a.backend, "frames_run": done,
                "wall_s": round(time.time() - t_start, 1), "s_per_frame": round((time.time() - t_start) / max(done, 1), 3),
                "gpu_util_mean_pct": float(np.mean(sampler.samples)) if sampler.samples else None}
    with open(os.path.join(out_split, "match_resources.json"), "w") as f:
        json.dump(res_info, f, indent=1)
    log(f"resources {res_info}")
    build_tables(a, frames, cache_dirs, variants, out_split)
    if not a.limit:
        with open(os.path.join(out_split, "logs", "match.done"), "w") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S\n"))
        log("done")
    log_f.close()


def _num(x):
    return "" if x is None or (isinstance(x, float) and not math.isfinite(x)) else x


def build_tables(a, frames, cache_dirs, variants, out_split):
    """candidates.csv (pool x pool_rank) and frames_meta.csv from the match npz files and rebuilt pools."""
    from cre.vendor import geo
    with open(os.path.join(out_split, "candidates.csv"), "w", newline="") as fc, \
            open(os.path.join(out_split, "frames_meta.csv"), "w", newline="") as fm:
        wc, wm = csv.writer(fc, lineterminator="\n"), csv.writer(fm, lineterminator="\n")
        wc.writerow(CAND_COLS)
        wm.writerow(FRAME_COLS)
        for fr in frames:
            pools = P.build_pools(cache_dirs, variants, fr.frame_id)
            pos, index = P.unique_positions(pools)
            with np.load(match_path(out_split, fr.frame_id)) as z:
                m = {k: z[k] for k in z.files}
            assert len(m["pos_e"]) == len(pos) and np.allclose(m["pos_e"], pos[:, 0]), f"{fr.frame_id}: stale match file"
            for name, p in pools.items():
                idx = index[name]
                for r in range(len(p["e"])):
                    j = idx[r]
                    wc.writerow([fr.frame_id, fr.split, fr.band, fr.alt, name, int(p["pool_rank"][r]),
                                 round(float(p["e"][r]), 2), round(float(p["n"][r]), 2), int(p["hit"][r])] +
                                [_num(float(m[k][j])) for k in CAND_COLS[9:]])
            first = {name: (int(np.flatnonzero(p["hit"])[0]) + 1 if p["hit"].any() else "") for name, p in pools.items()}
            off = float(geo.haversine_m(fr.lat_gt, fr.lon_gt, fr.lat_sc, fr.lon_sc))
            wm.writerow([fr.frame_id, fr.split, fr.band, fr.alt, round(off, 2), float(m["tile_m"]), len(pos)] +
                        [first.get(p, "") for p in P.POOLS] + [_num(float(m["t_query_ms"])), round(float(m["t_frame_s"]), 3)])


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    from cre import config
    ap.add_argument("--split", required=True, choices=["tune", "test"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--backend", default="gpu", choices=["gpu", "cpu"])
    ap.add_argument("--workers", type=int, default=int(os.environ.get("HC_WORKERS", 12)), help="render pool")
    ap.add_argument("--rift-workers", type=int, default=int(os.environ.get("HC_RIFT_WORKERS", 12)),
                    help="RIFT / cpu-backend pool")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--prefetch", type=int, default=3)
    ap.add_argument("--processed-dir", default=config.PROCESSED_DIR)
    ap.add_argument("--reports-dir", default=config.REPORTS_DIR)
    ap.add_argument("--sat-dir", default=config.SAT_DIR)
    ap.add_argument("--frozen-dir", default=os.path.join(CRE_ROOT, "configs", "caevl", "frozen"))
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    ap.add_argument("--gpu-period", type=float, default=10.0)
    return ap.parse_args(argv)


if __name__ == "__main__":
    run(parse())
