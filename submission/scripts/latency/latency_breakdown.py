"""Per-stage latency and memory of the coarse + SP+LG pipeline at RERANK_N=128 / TOP_K=64, on the Orin.

CAEVL -> DSMAC (il_16) -> CFOG/RIFT rerank of 128 (no time budget: all scored) -> top 64 -> SP+LG on every one of the
64 (no deadline, no early stop, no XoFTR pass), each candidate timed as satellite crop render / SP+LG / geometry check.
Run inside the submission image with the harness mounts (run_lat.sh); dev frames only (uses ground truth for nothing
but the altitude bands in lat_table.py).

    python latency_breakdown.py N_FRAMES OUT.csv

Latency: wall-clock per frame per stage. CFOG features / RIFT descriptors / RIFT matching run in RERANK_WORKERS
threads: those columns are CPU time summed over threads and overlap the rerank wall time.
Memory (per phase prepare / coarse_cos / dsmac / rerank / fine, sampled every 20 ms by a thread):
  mem_sys_<phase>    peak system memory in use, MiB (MemTotal - MemAvailable, the whole Orin: CPU and GPU share it)
  mem_rss_<phase>    peak resident memory of this process, MiB
  mem_torch_<phase>  peak torch CUDA allocation in the phase, MiB (torch.cuda.max_memory_allocated)
plus mem_sys_idle (before anything loads) and mem_sys_loaded / mem_rss_loaded (Localiser loaded, before frame 1).
"""
import collections
import csv
import os
import sys
import threading
import time

import cv2
import numpy as np

sys.path.insert(0, "/data/code")
from sd import settings  # noqa: E402

settings.RERANK_N = int(os.environ.get("LAT_RERANK_N", 128))
settings.TOP_K = int(os.environ.get("LAT_TOP_K", 64))
settings.RERANK_BUDGET_S = 1e9
settings.DEADLINE_S = 1e9
settings.HARD_DEADLINE_S = 1e9


def meminfo():
    d = {}
    with open("/proc/meminfo") as f:
        for line in f:
            k, v = line.split(":", 1)
            d[k] = int(v.split()[0]) // 1024
    return d["MemTotal"] - d["MemAvailable"]


def rss():
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) // 1024
    return 0


MEM_IDLE = meminfo()

import torch  # noqa: E402
import sd.dsmac as D  # noqa: E402
import sd.localise as L  # noqa: E402
import sd.rerank as R  # noqa: E402
from sd.query import prepare  # noqa: E402

T = collections.defaultdict(float)
M = collections.defaultdict(int)
phase = ["load"]
lock = threading.Lock()


def set_phase(name):
    """Close the current phase's torch peak, open `name`."""
    with lock:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            M[f"mem_torch_{phase[0]}"] = max(M[f"mem_torch_{phase[0]}"], torch.cuda.max_memory_allocated() >> 20)
            torch.cuda.reset_peak_memory_stats()
        phase[0] = name


def sampler(stop):
    while not stop.is_set():
        s, r = meminfo(), rss()
        with lock:
            p = phase[0]
            M[f"mem_sys_{p}"] = max(M[f"mem_sys_{p}"], s)
            M[f"mem_rss_{p}"] = max(M[f"mem_rss_{p}"], r)
        time.sleep(0.02)


def timed(name, f, sync=False):
    def g(*a, **k):
        t = time.perf_counter()
        r = f(*a, **k)
        if sync and torch.cuda.is_available():
            torch.cuda.synchronize()
        T[name] += time.perf_counter() - t
        return r
    return g


L.Localiser.query_descriptor = timed("caevl_encode", L.Localiser.query_descriptor, sync=True)
D.orient_scores = timed("dsmac_fft_corr", D.orient_scores, sync=True)
D.peaks = timed("dsmac_peaks", D.peaks, sync=True)
R.query_at_level = timed("rr_query_prep", R.query_at_level)
R.HandcraftedReranker._pc = timed("rr_phase_congruency_gpu", R.HandcraftedReranker._pc, sync=True)
R.hc.cfog_features = timed("rr_cfog_features_cpu_sum", R.hc.cfog_features)
R.hc.rift_from_pc = timed("rr_rift_desc_cpu_sum", R.hc.rift_from_pc)
R.hc.rift_match = timed("rr_rift_match_cpu_sum", R.hc.rift_match)
R.TorchNCC.peaks = timed("rr_cfog_ncc_gpu", R.TorchNCC.peaks, sync=True)

stop = threading.Event()
threading.Thread(target=sampler, args=(stop,), daemon=True).start()
loc = L.Localiser()
set_phase("idle")
MEM_LOADED, RSS_LOADED = meminfo(), rss()

_render = loc.maps.render                  # DSMAC disc, rerank tiles and fine crops share this MapSet


def render(*a, **k):
    t = time.perf_counter()
    r = _render(*a, **k)
    T[f"render_{phase[0]}"] += time.perf_counter() - t
    return r


loc.maps.render = render
_dsmac, _rr = loc.dsmac, loc.reranker


class Dsmac:
    def __call__(self, *a, **k):
        set_phase("dsmac")
        t = time.perf_counter()
        r = _dsmac(*a, **k)
        T["dsmac_total"] += time.perf_counter() - t
        return r


class Rerank:
    def __call__(self, *a, **k):
        set_phase("rerank")
        t = time.perf_counter()
        r = _rr(*a, **k)
        T["rerank_total"] += time.perf_counter() - t
        return r


if _dsmac is not None:
    loc.dsmac = Dsmac()
loc.reranker = Rerank()

DS, n, out = "/data/dataset", int(sys.argv[1]), sys.argv[2]
rows = sorted(csv.DictReader(open(os.path.join(DS, "metadata.csv"))), key=lambda r: float(r["alt"]))
rows = rows[:: max(1, len(rows) // n)][:n]
print(f"settings: RERANK_N {settings.RERANK_N} TOP_K {settings.TOP_K} DSMAC_INTERLEAVE {settings.DSMAC_INTERLEAVE} "
      f"MATCHER2 {settings.MATCHER2} TOKENS {settings.TOKENS_DTYPE}; {len(rows)} frames | memory MiB: idle {MEM_IDLE}, "
      f"loaded {MEM_LOADED} (process RSS {RSS_LOADED})", flush=True)
PHASES = ["prepare", "coarse_cos", "dsmac", "rerank", "fine"]
cols = ["filename", "alt", "level", "wc", "hc", "n_cand", "n_matched", "pool_scored", "first_ok_rank", "t_first_ok",
        "query_prepare", "caevl_encode", "coarse_total", "dsmac_total", "render_dsmac", "dsmac_fft_corr", "dsmac_peaks",
        "rerank_total", "render_rerank", "rr_query_prep", "rr_phase_congruency_gpu", "rr_cfog_features_cpu_sum",
        "rr_rift_desc_cpu_sum", "rr_rift_match_cpu_sum", "rr_cfog_ncc_gpu", "fine_setup", "render_fine", "splg_match",
        "splg_geometry", "fine_total_64", "frame_total"] + \
       [f"mem_{k}_{p}" for k in ("sys", "rss", "torch") for p in PHASES] + ["mem_sys_idle", "mem_sys_loaded",
                                                                           "mem_rss_loaded"]
with open(out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(cols)
    for i, r in enumerate(rows):
        T.clear()
        with lock:
            M.clear()
        meta = {k: v for k, v in r.items() if "gtruth" not in k}
        lat_sc, lon_sc = float(r["lat_sc"]), float(r["lon_sc"])
        t_all = time.perf_counter()
        set_phase("prepare")
        q = prepare(meta, os.path.join(DS, "images", r["filename"]))
        T["query_prepare"] = time.perf_counter() - t_all
        set_phase("coarse_cos")
        info = {}
        t = time.perf_counter()
        g, cands = loc.candidates(q, lat_sc, lon_sc, info)
        T["coarse_total"] = time.perf_counter() - t
        set_phase("fine")
        t = time.perf_counter()                     # fine set-up exactly as Localiser.localise
        qi = q["info"]
        ho, wo = qi["shape"]
        margin_m = settings.CROP_MARGIN_TILES * settings.TILE_PX * g
        wc_m, hc_m = wo * qi["gsd"] + 2 * margin_m, ho * qi["gsd"] + 2 * margin_m
        g_m = max(qi["gsd"] / settings.MATCH_UPSAMPLE, max(wc_m, hc_m) / settings.MATCH_LONG_SIDE)
        wc, hc = int(round(wc_m / g_m)), int(round(hc_m / g_m))
        rw, rh = max(16, int(round(wo * qi["gsd"] / g_m))), max(16, int(round(ho * qi["gsd"] / g_m)))
        qimg = cv2.resize(q["image"], (rw, rh), interpolation=cv2.INTER_AREA if rw <= wo else cv2.INTER_LINEAR)
        qmask = cv2.resize(q["valid"].astype(np.uint8), (rw, rh), interpolation=cv2.INTER_NEAREST) > 0
        sx, sy = rw / wo, rh / ho
        quav = ((qi["uav_px"][0] + 0.5) * sx - 0.5, (qi["uav_px"][1] + 0.5) * sy - 0.5)
        T["fine_setup"] = time.perf_counter() - t
        first_ok, t_first_ok, n_matched = None, None, 0
        t_fine = time.perf_counter()
        for k, (la, lo, _) in enumerate(cands):
            sat, smask = loc.maps.render(la, lo, g_m, wc, hc)
            if smask.mean() < 0.2:
                continue
            t = time.perf_counter()
            p0, p1, _ = loc.matcher2(qimg, qmask, sat, smask)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            T["splg_match"] += time.perf_counter() - t
            t = time.perf_counter()
            r2 = loc.evaluate_matches(p0, p1, qmask, smask, quav, g_m, la, lo, wc, hc, lat_sc, lon_sc,
                                      min_inliers=settings.MIN_INLIERS2)
            T["splg_geometry"] += time.perf_counter() - t
            n_matched += 1
            if r2["ok"] and first_ok is None:
                first_ok, t_first_ok = k, time.perf_counter() - t_all
        T["fine_total_64"] = time.perf_counter() - t_fine
        T["frame_total"] = time.perf_counter() - t_all
        set_phase("idle")
        row = dict(filename=r["filename"], alt=r["alt"], level=g, wc=wc, hc=hc, n_cand=len(cands), n_matched=n_matched,
                   pool_scored=info.get("rerank_scored"), first_ok_rank=first_ok,
                   t_first_ok="" if t_first_ok is None else round(t_first_ok, 3),
                   mem_sys_idle=MEM_IDLE, mem_sys_loaded=MEM_LOADED, mem_rss_loaded=RSS_LOADED)
        row.update({k: round(v, 4) for k, v in T.items()})
        with lock:
            row.update(M)
        w.writerow([row.get(c, "") for c in cols])
        f.flush()
        print(f"{i + 1}/{len(rows)} alt {float(r['alt']):5.0f} total {T['frame_total']:5.1f}s coarse "
              f"{T['coarse_total']:5.1f} fine64 {T['fine_total_64']:5.1f} (crop render {T['render_fine']:4.1f}, "
              f"splg {T['splg_match']:4.1f}) first_ok {first_ok} | peak sys {max(M[f'mem_sys_{p}'] for p in PHASES)} MiB",
              flush=True)
        torch.cuda.empty_cache()
stop.set()
print("done", flush=True)
