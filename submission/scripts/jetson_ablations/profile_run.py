#!/usr/bin/env python3
"""Profile the solution per stage on a dev set: pipemon spans + own timers (+ optional torch.profiler).

The solution code is NOT modified: its functions are wrapped from here. Stages (rows of the timeline):

  startup   Localiser() incl. import torch, index, map, models, warm-up   (load phase)
  dino      DinoEncoder load (load phase) and every forward pass            (spans)
  xoftr     XoFTRMatcher load (load phase) and every pair match             (spans)
  image     Localiser.localise: one whole image, as serve calls it          (span per image)
  query     sd.query.prepare: undistort + north-up warp + preview
  coarse    Localiser.candidates: DINOv3 embed + cosine + NMS (contains a dino span)
  render    MapSet.render: one satellite crop (per candidate)
  ransac    sd.localise.homography: MAGSAC on the filtered matches

Each wrapped call goes to (1) pipemon (no-op when no daemon runs), (2) a perf_counter span written to
spans.csv (so the report works with or without pipemon), (3) torch.profiler record_function labels.
GPU work inside the spans is synchronous: DINOv3 and XoFTR return CPU arrays.

    python3 profile_run.py --dataset DIR --out OUT/runs/k8 --variant k8 --set TOP_K=8 [--limit 20]
                           [--torch-profile 3] [--gpu-sampler auto]

Paths of the solution: SD_MAP, SD_MODELS, SD_PREPROCESS (as for tools/serve_local.py).
Outputs in --out: per_image.csv, spans.csv, run_info.json, gpu_samples.csv (workstation nvidia-smi sampler),
torch_trace.json + torch_ops.txt + torch_stages.csv (with --torch-profile).
"""
import argparse
import csv
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
from contextlib import nullcontext

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.abspath(os.environ.get("SD_CODE") or os.path.join(HERE, "..", "..", "code"))  # solution's code/
sys.path.insert(0, HERE)
sys.path.insert(0, CODE)
import pipemon as pm  # noqa: E402  (local copy of pipemon/python/pipemon.py)

BINS = [(1, 10), (2, 6), (4, 3), (8, 0)]
STAGES = ["query", "coarse", "dino", "render", "xoftr", "ransac"]


def foreign_gpu_jobs():
    """Other GPU jobs started while we measure (an evaluation harness or a solution container)."""
    me = os.getpid()
    hits = []
    for pid in os.listdir("/proc"):
        if not pid.isdigit() or int(pid) == me:
            continue
        try:
            cmd = open(f"/proc/{pid}/cmdline", "rb").read().replace(b"\0", b" ").decode(errors="ignore")
        except OSError:
            continue
        if "harness/evaluate.py" in cmd or "/data/code/run serve" in cmd:
            hits.append(f"{pid}:{cmd[:60]}")
    return hits


class Recorder:
    """Own span log + per-image stage totals; optionally labels for torch.profiler."""

    def __init__(self):
        self.rows = []          # (t0_ns, t1_ns, stage, item)
        self.item = "-"
        self.acc = {}
        self.count = {}
        self.torch_labels = False

    def reset(self, item):
        self.item, self.acc, self.count = item, {}, {}

    def wrap(self, stage, fn, count=None):
        """count(args) -> work units of one call (e.g. XoFTR pairs in a batched call); default 1."""
        rec = self

        def inner(*a, **k):
            label = nullcontext()
            if rec.torch_labels:
                import torch

                label = torch.profiler.record_function(f"stage::{stage}")
            item = rec.item
            pm.span_start(stage, item)
            t0 = time.monotonic_ns()
            ok = False
            try:
                with label:
                    out = fn(*a, **k)
                ok = True
                return out
            finally:
                t1 = time.monotonic_ns()
                pm.span_end(stage, item, ok)
                rec.rows.append((t0, t1, stage, item))
                rec.acc[stage] = rec.acc.get(stage, 0.0) + (t1 - t0) / 1e9
                rec.count[stage] = rec.count.get(stage, 0) + (count(a) if count else 1)

        inner.__wrapped__ = fn
        return inner

    def wrap_load(self, component, fn):
        def inner(*a, **k):
            pm.loading(component)
            t0 = time.monotonic_ns()
            try:
                return fn(*a, **k)
            finally:
                self.rows.append((t0, time.monotonic_ns(), f"load:{component}", "-"))
                pm.ready(component)

        return inner


def gpu_sampler(path, stop):
    """Workstation/desktop: nvidia-smi every 100 ms (pipemon has no NVIDIA dGPU source). Monotonic timestamps."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    # power.draw.instant; a reading above any GPU workstation's limit (seen once: 749.67 W while waking up) is blanked
    cmd = [exe, "--query-gpu=utilization.gpu,memory.used,power.draw.instant,clocks.sm,temperature.gpu",
           "--format=csv,noheader,nounits", "-lms", "100"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1)

    def run():
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t_ns", "gpu_util_pct", "gpu_mem_mb", "power_w", "sm_mhz", "temp_c"])
            for line in p.stdout:
                if stop.is_set():
                    break
                vals = [v.strip() for v in line.split(",")]
                if len(vals) == 5:
                    try:
                        if not 0 <= float(vals[2]) <= 150:
                            vals[2] = ""
                    except ValueError:
                        vals[2] = ""
                    w.writerow([time.monotonic_ns()] + vals)
                    f.flush()
        p.terminate()

    th = threading.Thread(target=run, daemon=True)
    th.start()
    return p


def set_overrides(settings, pairs):
    applied = {}
    for kv in pairs or []:
        k, v = kv.split("=", 1)
        if not hasattr(settings, k):
            raise SystemExit(f"unknown setting {k}")
        old = getattr(settings, k)
        new = json.loads(v) if not isinstance(old, str) else v
        if isinstance(old, tuple):
            new = tuple(new)
        elif isinstance(old, float):
            new = float(new)
        setattr(settings, k, new)
        applied[k] = new
    return applied


def points(err, sig):
    if err is None:
        return 0
    for k, p in BINS:
        if err <= k * sig:
            return p
    return -20


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, help="images/ + metadata.csv (with *_gtruth for accuracy)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--variant", default="base")
    ap.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a settings.py value")
    ap.add_argument("--limit", type=int, default=20)
    ap.add_argument("--torch-profile", type=int, default=0, metavar="N",
                    help="also run torch.profiler over images 2..N+1 (inflates their timings)")
    ap.add_argument("--gpu-sampler", choices=["auto", "on", "off"], default="auto",
                    help="nvidia-smi sampler (auto: on unless Jetson)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    jetson = os.path.exists("/etc/nv_tegra_release")
    rec = Recorder()
    t_proc = time.monotonic_ns()

    stop = threading.Event()
    smi = None
    if a.gpu_sampler == "on" or (a.gpu_sampler == "auto" and not jetson):
        smi = gpu_sampler(os.path.join(a.out, "gpu_samples.csv"), stop)

    if os.environ.get("SD_FRESH_COMPILE_CACHE"):  # like a container start: no torch.compile / Triton cache from earlier runs
        import tempfile

        cdir = tempfile.mkdtemp(prefix="sd_compile_cache_")
        os.environ["TORCHINDUCTOR_CACHE_DIR"], os.environ["TRITON_CACHE_DIR"] = cdir, os.path.join(cdir, "triton")
    pm.loading("startup")
    t_start = time.monotonic_ns()
    from sd import settings  # noqa: E402

    applied = set_overrides(settings, a.set)
    import numpy as np
    import torch

    from sd import geo, localise as L, mapsrc, models as M

    # --- wrap the solution's functions (from outside; the frozen code is unchanged) ---
    L.prepare = rec.wrap("query", L.prepare)
    L.homography = rec.wrap("ransac", L.homography)
    L.Localiser.candidates = rec.wrap("coarse", L.Localiser.candidates)
    mapsrc.MapSet.render = rec.wrap("render", mapsrc.MapSet.render)
    M.DinoEncoder.__call__ = rec.wrap("dino", M.DinoEncoder.__call__)
    M.XoFTRMatcher.__call__ = rec.wrap("xoftr", M.XoFTRMatcher.__call__)
    # batched XoFTR (XOFTR_BATCH > 1): one span per call, counted as len(crops) pairs. When match_batch falls back
    # to one-at-a-time calls (trt backend, single crop) the inner __call__ spans already record them.
    _mb = M.XoFTRMatcher.match_batch
    _mb_rec = rec.wrap("xoftr", _mb, count=lambda a: len(a[3]))

    def match_batch(self, img0, mask0, imgs1, masks1):
        if self.backend == "trt" or len(imgs1) == 1:
            return _mb(self, img0, mask0, imgs1, masks1)
        return _mb_rec(self, img0, mask0, imgs1, masks1)
    M.XoFTRMatcher.match_batch = match_batch
    M.DinoEncoder.__init__ = rec.wrap_load("dino", M.DinoEncoder.__init__)
    M.XoFTRMatcher.__init__ = rec.wrap_load("xoftr", M.XoFTRMatcher.__init__)  # incl. any TRT build
    L.warmup = rec.wrap_load("warmup", L.warmup)
    image_span = rec.wrap("image", L.Localiser.localise)

    pm.register("models", paths=[settings.MODELS_DIR])
    pm.register("preprocess", paths=[settings.PREPROCESS_DIR])
    loc = L.Localiser()  # XOFTR_BACKEND / TRT_* settings (via --set) are applied by the solution itself
    backend = {"requested": settings.XOFTR_BACKEND, "used": loc.matcher.backend, **loc.matcher.backend_info}
    pm.ready("startup")
    rec.rows.append((t_start, time.monotonic_ns(), "load:startup", "-"))
    startup_s = (time.monotonic_ns() - t_proc) / 1e9

    meta_path = os.path.join(a.dataset, "metadata.csv")
    if not os.path.isfile(meta_path):
        meta_path = os.path.join(a.dataset, "images", "metadata.csv")
    with open(meta_path, newline="") as f:
        rows = list(csv.DictReader(f))[: a.limit]

    prof = None
    if a.torch_profile:
        from torch.profiler import ProfilerActivity, profile

        acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if torch.cuda.is_available() else [])
        prof = profile(activities=acts, profile_memory=True, record_shapes=False)

    out_rows = []
    # every candidate of every image (rank, inliers, ratio, scale, rot, failed checks, lat, lon), flushed per image:
    # any MIN_INLIERS >= the run's value (and ratio/scale/rotation limits) can be replayed offline exactly
    cand_f = open(os.path.join(a.out, "candidates.jsonl"), "w")
    for i, r in enumerate(rows):
        name = r["filename"]
        meta = {k: v for k, v in r.items() if "gtruth" not in k}
        profiling = prof is not None and 1 <= i <= a.torch_profile  # image 0 stays a clean warm image
        if profiling and i == 1:
            rec.torch_labels = True
            prof.__enter__()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        rec.reset(name)
        t0 = time.time()
        status, lat, lon, conf, info = image_span(loc, os.path.join(a.dataset, "images", name), meta, t0)
        total = rec.acc.get("image", 0.0)
        if profiling and i == a.torch_profile:
            prof.__exit__(None, None, None)
            rec.torch_labels = False
        err = sig = None
        if r.get("lat_gtruth") and lat is not None:
            err = float(geo.haversine_m(lat, lon, float(r["lat_gtruth"]), float(r["lon_gtruth"])))
        if r.get("alt"):
            sig = math.sqrt(8 ** 2 + (3 * max(float(r["alt"]), 100.0) / float(r["cam_fx"])) ** 2)
        foreign = foreign_gpu_jobs()
        if foreign:
            print(f"[{a.variant}] !!! another GPU job is running, this image is contaminated: {foreign}", file=sys.stderr, flush=True)
        st = {s: rec.acc.get(s, 0.0) for s in STAGES}
        excl = {"query": st["query"], "coarse_rank": max(0.0, st["coarse"] - st["dino"]), "dino": st["dino"],
                "render": st["render"], "xoftr": st["xoftr"], "ransac": st["ransac"]}
        excl["other"] = max(0.0, total - sum(excl.values()))
        out_rows.append({
            "variant": a.variant, "index": i, "filename": name, "alt": r.get("alt"), "status": status,
            "err_m": round(err, 2) if err is not None else "", "err_sigma": round(err / sig, 3) if err and sig else "",
            "points": points(err, sig) if status == "match" and sig else 0, "total_s": round(total, 4),
            **{f"{k}_s": round(v, 4) for k, v in excl.items()},
            "n_render": rec.count.get("render", 0), "n_xoftr": rec.count.get("xoftr", 0),
            "n_tried": len(info.get("tried", [])), "stopped_at": info.get("stopped_at", ""),
            "gpu_peak_alloc_mb": round(torch.cuda.max_memory_allocated() / 2 ** 20, 1) if torch.cuda.is_available() else "",
            "torch_profiled": int(profiling), "foreign_gpu_job": int(bool(foreign))})
        nf = getattr(loc.matcher, "nonfinite", 0)
        cand_f.write(json.dumps({
            "filename": name, "lat_gt": float(r["lat_gtruth"]) if r.get("lat_gtruth") else None,
            "lon_gt": float(r["lon_gtruth"]) if r.get("lon_gtruth") else None, "sigma_m": sig,
            "lat_sc": float(r["lat_sc"]), "lon_sc": float(r["lon_sc"]), "status": status, "lat": lat, "lon": lon,
            "err_m": err, "points": out_rows[-1]["points"], "total_s": round(total, 4), "ret": info.get("ret"),
            "n_cand": info.get("n_cand"), "stopped_at": info.get("stopped_at"), "tried": info.get("tried", []),
            "nonfinite_total": nf, "foreign_gpu_job": int(bool(foreign))}, default=float) + "\n")
        cand_f.flush()
        print(f"[{a.variant}] {i + 1}/{len(rows)} {name[:8]} {status} {total:.2f}s "
              f"(xoftr {excl['xoftr']:.2f}s x{rec.count.get('xoftr', 0)}, render {excl['render']:.2f}s, "
              f"dino {excl['dino']:.2f}s)" + (" [torch.profiler]" if profiling else ""), file=sys.stderr, flush=True)

    cand_f.close()
    stop.set()
    if smi is not None:
        smi.terminate()
    with open(os.path.join(a.out, "per_image.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
    with open(os.path.join(a.out, "spans.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["t0_ns", "t1_ns", "stage", "item"])
        w.writerows(rec.rows)
    info = {"variant": a.variant, "overrides": applied, "xoftr_backend": backend,
            "dino_compiled": bool(getattr(loc.encoder, "compiled", False)), "host": platform.node(),
            "machine": platform.machine(),
            "jetson": jetson, "torch": torch.__version__, "cuda": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "images": len(out_rows), "startup_s": round(startup_s, 2), "t_process_start_ns": t_proc,
            "settings": {k: v for k, v in settings.snapshot().items() if not k.endswith(("_DIR", "_CKPT", "_REPO"))},
            "pipemon": pm.stats()}
    with open(os.path.join(a.out, "run_info.json"), "w") as f:
        json.dump(info, f, indent=1, default=str)

    if prof is not None:
        prof.export_chrome_trace(os.path.join(a.out, "torch_trace.json"))
        ka = prof.key_averages()
        dev_key = "device_time_total" if hasattr(ka[0], "device_time_total") else "cuda_time_total"
        with open(os.path.join(a.out, "torch_ops.txt"), "w") as f:
            for sort in (f"self_{dev_key.replace('_total', '_total')}", "self_cpu_time_total"):
                try:
                    f.write(f"==== sorted by {sort} ====\n" + ka.table(sort_by=sort, row_limit=30) + "\n\n")
                except Exception as e:  # sort key names differ between torch versions
                    f.write(f"(sort {sort} unavailable: {e})\n")
        with open(os.path.join(a.out, "torch_ops.csv"), "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["name", "count", "cpu_total_ms", "self_cpu_ms", "device_total_ms", "self_device_ms",
                        "self_device_mem_mb"])
            for e in ka:
                w.writerow([e.key, e.count, e.cpu_time_total / 1e3, e.self_cpu_time_total / 1e3,
                            getattr(e, dev_key, 0) / 1e3,
                            getattr(e, "self_" + dev_key, 0) / 1e3,
                            getattr(e, "self_device_memory_usage", getattr(e, "self_cuda_memory_usage", 0)) / 2 ** 20])
    print(f"[{a.variant}] done: {len(out_rows)} images, startup {startup_s:.1f} s -> {a.out}  pipemon {pm.stats()}",
          file=sys.stderr)


if __name__ == "__main__":
    main()
