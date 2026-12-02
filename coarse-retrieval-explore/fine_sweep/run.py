#!/usr/bin/env python3
"""Fine-retrieval sweep: match every frame's union of coarse candidates with each fine matcher, cache per frame.

  python fine_sweep/run.py --split test --fine xoftr,splg2048,splg4096,minimalg2048,minimalg4096,sthn
         [--limit N] [--frames id,...] [--coarse H_heldout,I_heldout,oracle] [--kmax 64]
         [--out fine_sweep/results] [--device cuda] [--render-threads 4]
  Timing run (clean latency incl. inline render, 20 seeded frames, same cache layout):
     python fine_sweep/run.py --split test --timing-sample 20 --render-threads 0 --out fine_sweep/results_timing

Loop: matcher outer (one model in memory at a time), frame inner. Per frame the coarse lists are built
(candidates.coarse_lists), merged into one deduplicated position list (union) and saved to
<out>/<split>/lists/<frame>.npz; the query is prepared once per (matcher, frame); each candidate crop is rendered at
the matcher's geometry (--render-threads workers prefetch in order, 0 = inline), matched, fitted and judged
(fine_matchers.py). Output <out>/<split>/cache/<matcher>/<frame>.npz (atomic; existing files are skipped = resume):
  (--crops cluster: tag <matcher>_cl, plus arrays cluster (int cluster id per row) and t_cluster_ms; each cluster is
   rendered/matched once, its result is copied to all member rows, t_* arrays = the cluster's time / member count so
   they sum to the real cost; n_matches/inliers/conf are the cluster's, not divided. lists/ and pos stay the union.
   The cluster crop has the SINGLE crop size and GSD, centred on the cluster mean; members lie within
   (CLUSTER_CAP - 1) / 2 of the crop side of it. Larger crops at the same GSD break LightGlue: the extra map content
   adds distractor keypoints and dilutes the keypoint budget, and truth inliers fall from ~100 to ~0.)
  arrays (length U): n_matches inliers accepted(bool) fail(int) scale rot_deg est_lat est_lon conf
                     t_render_ms t_feat_ms t_match_ms t_ransac_ms t_total_ms
                     n_kp0 n_kp1 n_raw lg_layers (int32; absent in caches written before they were added)
  scalars: t_query_ms, matcher, machine.
Logs: <out>/<split>/logs/run_<matcher>.log; run_<matcher>.done after a full run (no --limit / --frames).
The first frame of each matcher starts with one untimed warm-up match (CUDA init, cuDNN) on its first crop.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import gc
import os
import subprocess
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CRE = os.path.dirname(HERE)
for _p in (HERE, CRE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import candidates as C  # noqa: E402
import fine_matchers as FM  # noqa: E402

ARRAYS = (("n_matches", np.int32), ("inliers", np.int32), ("accepted", bool), ("fail", np.int32),
          ("scale", np.float64), ("rot_deg", np.float64), ("est_lat", np.float64), ("est_lon", np.float64),
          ("conf", np.float64), ("t_render_ms", np.float64), ("t_feat_ms", np.float64), ("t_match_ms", np.float64),
          ("t_ransac_ms", np.float64), ("t_total_ms", np.float64))
# int32 diagnostics added later (old caches lack them: readers must tolerate absence): query / crop keypoints after the
# validity mask (-1 xoftr / sthn), matches before the mask filter, LightGlue layers run (-1 n/a)
KP_ARRAYS = (("n_kp0", np.int32), ("n_kp1", np.int32), ("n_raw", np.int32), ("lg_layers", np.int32))
# extra arrays written only for matchers that report an uncertainty (uasthn); the scorer reads them optionally
UNC_ARRAYS = (("unc_px_mean", np.float64), ("unc_px_max", np.float64), ("unc_m_mean", np.float64),
              ("unc_m_max", np.float64))
UNC_MATCHERS = ("uasthn",)
# --crops cluster: a member joins a cluster only while the footprint covering all members stays <= CLUSTER_CAP x the
# single crop side, i.e. every member is within 12.5 % of the side of the cluster centre; the crop rendered is the
# single-size crop at that centre (laptop check, 7 test frames, minimalg2048: truth inliers 35-122 vs 35-129 single;
# grown 2x crops at cap 2.0 gave 0-13 on 6 of 7 frames, cap 1.5 single-size lost the truth on 1 of 7)
CLUSTER_CAP = 1.25


# ---- cache ---------------------------------------------------------------------------------------------------------

def cache_file(split_dir, matcher, fid):
    return os.path.join(split_dir, "cache", matcher, f"{fid}.npz")


def write_cache(path, results, t_query_ms, matcher, machine, cluster=None):
    """Atomic: write to <path>.tmp then os.replace. results: list of result dicts (length U). cluster (cluster mode):
    int array, cluster id per row -> extra arrays `cluster` and `t_cluster_ms` (from the result dicts)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    cols = ARRAYS + KP_ARRAYS + (UNC_ARRAYS if matcher in UNC_MATCHERS else ())
    arrays = {k: np.array([r[k] for r in results], dtype=dt) for k, dt in cols}
    if cluster is not None:
        arrays["cluster"] = np.asarray(cluster, np.int64)
        arrays["t_cluster_ms"] = np.array([r["t_cluster_ms"] for r in results], dtype=np.float64)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        np.savez(f, t_query_ms=np.array(float(t_query_ms)), matcher=np.array(matcher), machine=np.array(machine),
                 **arrays)
    os.replace(tmp, path)


def machine_name():
    name = os.uname().nodename
    try:
        import torch
        if torch.cuda.is_available():
            name += " / " + torch.cuda.get_device_name(0)
    except Exception:
        pass
    return name


# ---- rendering -----------------------------------------------------------------------------------------------------

class Renderer:
    """Thread-local MapSets (rasterio datasets are not shared across threads)."""

    def __init__(self, processed_dir, sat_dir, impl="s0"):
        self.processed_dir, self.sat_dir, self.impl = processed_dir, sat_dir, impl
        self.local = threading.local()
        self.fast = None  # cre.render_fast renderer (impl != s0; inline rendering only, it keeps per-frame state)

    def maps(self):
        if not hasattr(self.local, "maps"):
            import json
            import cv2
            from cre.vendor.mapsrc import MapSet
            cv2.setNumThreads(1)
            with open(os.path.join(self.processed_dir, "map_index.json")) as f:
                self.local.maps = MapSet.from_index(json.load(f), self.sat_dir, self.processed_dir)
        return self.local.maps

    def begin_frame(self, ctx, lats, lons, spec):
        """Per-frame set-up of a cre.render_fast strategy (no-op for s0); timed into the first crop."""
        self.begin_ms = 0.0
        if self.impl == "s0":
            return
        t = time.perf_counter()
        if self.fast is None:
            from cre import render_fast
            self.fast = render_fast.make_renderer(self.impl, self.maps())
        self.fast.begin_frame(ctx["lat_sc"], ctx["lon_sc"], spec["gsd"], spec["w"], spec["h"], lats, lons)
        self.begin_ms = (time.perf_counter() - t) * 1e3

    def __call__(self, lat, lon, spec):
        t = time.perf_counter()
        if self.impl == "s0":
            img, valid = self.maps().render(lat, lon, spec["gsd"], spec["w"], spec["h"])
        else:  # the crop centre may be snapped (s4): localisation uses the centre actually rendered
            img, valid, lat, lon = self.fast.render(lat, lon, spec["gsd"], spec["w"], spec["h"])
        ms = (time.perf_counter() - t) * 1e3 + self.begin_ms
        self.begin_ms = 0.0
        if img is None or valid.mean() < FM.S.MIN_CROP_VALID:  # the serve skips such candidates (0.2)
            return FM.Crop(lat, lon, None, None, ms)
        return FM.Crop(lat, lon, img, valid, ms)


def crop_stream(render, lats, lons, spec, pool, window):
    """Crops in candidate order. pool None: render lazily inline; else keep `window` renders in flight."""
    n = len(lats)
    if pool is None:
        for i in range(n):
            yield render(float(lats[i]), float(lons[i]), spec)
        return
    futs, nxt = [], 0
    for i in range(n):
        while nxt < n and nxt - i < window:
            futs.append(pool.submit(render, float(lats[nxt]), float(lons[nxt]), spec))
            nxt += 1
        c = futs[i].result()
        futs[i] = None
        yield c


# ---- per frame -----------------------------------------------------------------------------------------------------

def process_frame(matcher, ctx, lats, lons, render, pool, window, warm, pos=None, crops="single", q=None):
    """-> (results (one per union row), t_query_ms, cluster ids or None). crops="cluster": the union rows are
    clustered (fine_matchers.cluster_candidates), one crop per cluster is rendered and matched, and the cluster's
    result is copied to every member row (t_* divided by the member count)."""
    from cre.vendor import geo
    from cre.vendor import query as vquery
    if q is None:  # live.py passes the already prepared query
        q = vquery.prepare(ctx["meta"], ctx["image_path"])
    t_query = matcher.prepare_query(ctx, q)
    spec = matcher.render_spec
    labels = None
    if crops == "cluster":
        g = spec["gsd"]
        labels, cen, _ = FM.cluster_candidates(pos, spec["w"] * g, spec["h"] * g, cap=CLUSTER_CAP)
        lats, lons = (np.atleast_1d(x) for x in geo.local_to_latlon(cen[:, 0], cen[:, 1], ctx["lat_sc"], ctx["lon_sc"]))
    if hasattr(render, "begin_frame"):
        render.begin_frame(ctx, lats, lons, spec)
    if warm[0]:
        warm[0] = False
        c0 = render(float(lats[0]), float(lons[0]), spec)
        if c0.img is not None:
            matcher.match_candidates(ctx, q, [c0])
    results = matcher.match_candidates(ctx, q, crop_stream(render, lats, lons, spec, pool, window))
    if labels is not None:
        counts = np.bincount(labels, minlength=len(results))
        shares = [FM.spread_cluster_result(r, int(counts[k])) for k, r in enumerate(results)]
        seen = [0] * len(results)
        rows = []
        for k in labels:
            rows.append(shares[k][seen[k]])
            seen[k] += 1
        results = rows
    return results, t_query, labels


def rss_mb():
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS"):
                    return int(line.split()[1]) / 1024
    except OSError:
        pass
    return float("nan")


def gpu_util():
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5).stdout.strip().splitlines()[0]
        u, m = (x.strip() for x in out.split(","))
        return f"gpu {u}% {m} MiB"
    except Exception:
        return "gpu n/a"


class Log:
    def __init__(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.f = open(path, "a", buffering=1)

    def __call__(self, msg):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True)
        self.f.write(line + "\n")


def build_frames(a, log=print):
    """-> list of (ctx, pos, lats, lons); lists saved. Refuses to overwrite lists that differ (cache alignment)."""
    from cre.vendor import geo
    split_dir = os.path.join(a.out, a.split)
    ctxs = C.frame_contexts(a.split, a.processed_dir, a.drone_dir, a.fusion_root, a.limit, a.frames)
    if a.timing_sample:
        ids = sorted(c["frame_id"] for c in ctxs)
        pick = set(np.random.default_rng(0).choice(ids, size=min(a.timing_sample, len(ids)), replace=False).tolist())
        ctxs = [c for c in ctxs if c["frame_id"] in pick]
    names = [n for n in a.coarse]
    out = []
    for ctx in ctxs:
        lists = C.coarse_lists(ctx, a.fusion_root, a.kmax, seed=0, split=a.split)
        lists = {n: v for n, v in lists.items() if n.split("@")[0] in names}  # oracle@k follows oracle
        pos, idx = C.union(lists)
        path = C.lists_path(split_dir, ctx["frame_id"])
        if os.path.exists(path):
            old = C.load_lists(split_dir, ctx["frame_id"])["pos"]
            if old.shape != pos.shape or not np.allclose(old, pos, atol=1e-6):
                raise SystemExit(f"{path}: existing candidate list differs from the one built now "
                                 "(other --coarse / --kmax?). Use a different --out or delete lists/ and cache/.")
        C.save_lists(split_dir, ctx, pos, idx, lists)
        lats, lons = geo.local_to_latlon(pos[:, 0], pos[:, 1], ctx["lat_sc"], ctx["lon_sc"])
        out.append((ctx, pos, np.atleast_1d(lats), np.atleast_1d(lons)))
    return out


def cache_tag(name, crops):
    return name + ("_cl" if crops == "cluster" else "")


def run_matcher(name, frames, a, machine):
    crops = getattr(a, "crops", "single")
    tag = cache_tag(name, crops)
    split_dir = os.path.join(a.out, a.split)
    log = Log(os.path.join(split_dir, "logs", f"run_{tag}.log"))
    done_path = os.path.join(split_dir, "logs", f"run_{tag}.done")
    todo = [f for f in frames if not os.path.exists(cache_file(split_dir, tag, f[0]["frame_id"]))]
    log(f"{tag}: {len(frames)} frames, {len(frames) - len(todo)} cached, {len(todo)} to do; "
        f"render-threads {a.render_threads}; machine {machine}")
    if todo:
        t_load = time.time()
        matcher = FM.make_matcher(name, a.device)
        log(f"{tag}: loaded in {time.time() - t_load:.1f} s")
        render = Renderer(a.processed_dir, a.sat_dir, a.render_impl)
        pool = cf.ThreadPoolExecutor(a.render_threads) if a.render_threads > 0 else None
        window = max(2, 2 * a.render_threads)
        warm = [True]
        t0, ncand, nacc, failed, ncl = time.time(), 0, 0, 0, 0
        for k, (ctx, pos, lats, lons) in enumerate(todo, 1):
            try:
                res, tq, lab = process_frame(matcher, ctx, lats, lons, render, pool, window, warm, pos, crops)
            except Exception as e:  # keep the sweep going; the scorer reports missing frames
                failed += 1
                log(f"{tag} {ctx['frame_id']}: FAILED {e!r} (not cached; a resume retries it)")
                try:
                    import torch
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass
                continue
            write_cache(cache_file(split_dir, tag, ctx["frame_id"]), res, tq, tag, machine, cluster=lab)
            errs = [r["error"] for r in res if r["fail"] == FM.F_ERROR]
            nf = getattr(getattr(matcher, "inner", None), "nonfinite", None)
            if errs or nf:
                log(f"{tag} {ctx['frame_id']}: {len(errs)} fail=-3 candidates"
                    + (f", first error {errs[0]}" if errs else "") + (f"; non-finite matches so far {nf}" if nf else ""))
            ncand += len(res)
            ncl += 0 if lab is None else int(lab.max()) + 1
            nacc += sum(bool(r["accepted"]) for r in res)
            if k % 10 == 0 or k == len(todo):
                el = time.time() - t0
                log(f"{tag}: {k}/{len(todo)} frames, {el / k:.2f} s/frame, {ncand / el:.1f} cand/s, "
                    f"accepted {nacc}/{ncand}" + (f", {ncl} clusters" if crops == "cluster" else "") + f", {gpu_util()}, rss {rss_mb():.0f} MB")
        if pool is not None:
            pool.shutdown()
        del matcher
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        if failed:
            log(f"{tag}: {failed} frames failed; not marking done")
            return
    full = a.limit is None and a.frames is None
    if full and all(os.path.exists(cache_file(split_dir, tag, f[0]["frame_id"])) for f in frames):
        with open(done_path, "w") as f:
            f.write(time.strftime("%Y-%m-%d %H:%M:%S") + "\n")
        log(f"{tag}: done")


def parse_args(argv=None):
    from cre import config
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test", choices=["tune", "test"])
    ap.add_argument("--fine", default=",".join(FM.MATCHERS))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--frames", default=None, help="comma list of frame ids")
    ap.add_argument("--coarse", default=",".join(C.COARSE_NAMES))
    ap.add_argument("--kmax", type=int, default=64)
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--render-threads", type=int, default=4)
    ap.add_argument("--render-impl", default="s0",
                    help="satellite crop renderer: s0 = MapSet.render (default); s1, s2, s3, s4_<block>, s5 = "
                         "cre/render_fast.py strategies (need --render-threads 0)")
    ap.add_argument("--crops", default="single", choices=["single", "cluster"],
                    help="single: one crop per union candidate (default). cluster: candidates within 12.5%% of the "
                         "crop side of a common centre (CLUSTER_CAP) share one single-size crop there, matched once; the result is "
                         "copied to every member row (t_* divided by member count). Cache tag <matcher>_cl with extra "
                         "arrays cluster, t_cluster_ms. Feature matchers only")
    ap.add_argument("--timing-sample", type=int, default=0,
                    help="timing mode: only N frames (seeded default_rng(0) choice of the sorted frame ids); needs "
                         "--render-threads 0 and its own --out, e.g. fine_sweep/results_timing")
    ap.add_argument("--processed-dir", default=config.PROCESSED_DIR)
    ap.add_argument("--drone-dir", default=config.DRONE_DIR)
    ap.add_argument("--sat-dir", default=config.SAT_DIR)
    ap.add_argument("--fusion-root", default=C.DEFAULT_FUSION_ROOT)
    a = ap.parse_args(argv)
    a.fine = [s for s in a.fine.split(",") if s]
    a.coarse = [s for s in a.coarse.split(",") if s]
    a.frames = [s for s in a.frames.split(",") if s] if a.frames else None
    if a.render_impl != "s0" and a.render_threads != 0:
        ap.error("--render-impl other than s0 keeps per-frame state: use --render-threads 0")
    if a.timing_sample and a.render_threads != 0:
        ap.error("--timing-sample needs --render-threads 0 (render time must be measured inline)")
    if a.crops == "cluster" and any(m in ("sthn", "uasthn") for m in a.fine):
        ap.error("--crops cluster needs a feature matcher (STHN crops are a fixed size)")
    for m in a.fine:
        if m not in FM.MATCHERS:
            ap.error(f"unknown matcher {m}; one of {FM.MATCHERS}")
    for c in a.coarse:
        if c not in C.COARSE_NAMES:
            ap.error(f"unknown coarse {c}; one of {C.COARSE_NAMES}")
    return a


def main(argv=None):
    a = parse_args(argv)
    machine = machine_name()
    frames = build_frames(a)
    print(f"{len(frames)} frames; union sizes min/median/max "
          f"{min(len(f[1]) for f in frames)}/{int(np.median([len(f[1]) for f in frames]))}/"
          f"{max(len(f[1]) for f in frames)}", flush=True)
    for name in a.fine:
        run_matcher(name, frames, a, machine)


if __name__ == "__main__":
    main()
