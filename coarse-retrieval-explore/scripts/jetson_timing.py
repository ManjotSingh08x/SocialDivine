#!/usr/bin/env python3
"""TIMING-ONLY benchmark for the Jetson Orin NX (not accuracy). Refuses to run unless the device is at 15 W with
clocks not locked. The guard is copied from random-input-profile/run.sh (power mode line; devfreq and cpu0 checks).

    python scripts/jetson_timing.py CONFIG [CONFIG ...] [--n-frames 20] [--processed-dir DIR] [--out-dir DIR]
    python scripts/jetson_timing.py --check-only [--allow-non-jetson]

CONFIG is a path to a configs/<id>.json or just the id. Output: results/jetson/<id>_timing.json.
--allow-non-jetson skips the guard only when /etc/nv_tegra_release does not exist (laptop dry runs); the output is
then labelled "not a Jetson".
"""
from __future__ import annotations

import argparse
import datetime
import glob
import json
import os
import re
import resource
import shutil
import subprocess
import sys
import time
from typing import Dict, List, Optional

import numpy as np

CRE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if CRE_ROOT not in sys.path:
    sys.path.insert(0, CRE_ROOT)

from cre import config  # noqa: E402

LABEL = "timing only, not accuracy"
TEGRA_RELEASE = "/etc/nv_tegra_release"
DEVFREQ_GLOB = "/sys/class/devfreq/17000000.g*"                 # GPU devfreq node (run.sh)
CPU0_FREQ_DIR = "/sys/devices/system/cpu/cpu0/cpufreq"
REQUIRED_MODE = "15W"


class GuardError(RuntimeError):
    pass


def read_power_mode() -> str:
    """`nvpmodel -q` -> the value after 'NV Power Mode:' (run.sh power_mode())."""
    if shutil.which("nvpmodel") is None:
        raise GuardError("nvpmodel not found; cannot verify the 15 W power mode")
    try:
        out = subprocess.run(["nvpmodel", "-q"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                             universal_newlines=True, timeout=20).stdout
    except (OSError, subprocess.SubprocessError) as ex:
        raise GuardError(f"nvpmodel -q failed: {ex}")
    m = re.search(r"^NV Power Mode: *(\S+)", out, flags=re.MULTILINE)
    if not m:
        raise GuardError("nvpmodel -q printed no 'NV Power Mode:' line")
    return m.group(1)


def _read_int(path: str) -> int:
    with open(path) as f:
        return int(f.read().strip())


def read_clocks() -> Dict[str, int]:
    """GPU devfreq min/max (Hz) and cpu0 scaling min/max (kHz), as run.sh reads them."""
    nodes = sorted(glob.glob(DEVFREQ_GLOB))
    if not nodes:
        raise GuardError(f"GPU devfreq node not found ({DEVFREQ_GLOB})")
    return {
        "gpu_min_hz": _read_int(os.path.join(nodes[0], "min_freq")),
        "gpu_max_hz": _read_int(os.path.join(nodes[0], "max_freq")),
        "cpu_min_khz": _read_int(os.path.join(CPU0_FREQ_DIR, "scaling_min_freq")),
        "cpu_max_khz": _read_int(os.path.join(CPU0_FREQ_DIR, "scaling_max_freq")),
    }


def enforce_guard(allow_non_jetson: bool = False) -> dict:
    """Return the device state if the run may proceed, else raise GuardError."""
    if not os.path.exists(TEGRA_RELEASE):
        if allow_non_jetson:
            return {"jetson": False, "label": "not a Jetson", "power_mode": None, "clocks": None}
        raise GuardError(f"not a Jetson ({TEGRA_RELEASE} missing). Laptop dry runs need --allow-non-jetson.")
    mode = read_power_mode()
    if mode != REQUIRED_MODE:
        raise GuardError(f"power mode is '{mode}', not {REQUIRED_MODE}. Set it with: sudo nvpmodel -m <15W id>")
    clocks = read_clocks()
    if clocks["gpu_min_hz"] == clocks["gpu_max_hz"] or clocks["cpu_min_khz"] == clocks["cpu_max_khz"]:
        raise GuardError(f"clocks are locked ({clocks}); run 'sudo jetson_clocks --restore' or reboot")
    return {"jetson": True, "label": "Jetson", "power_mode": mode, "clocks": clocks}


def _stat(values) -> Optional[dict]:
    a = np.asarray(values, dtype=np.float64)
    if a.size == 0:
        return None
    return {"median": float(np.median(a)), "p90": float(np.percentile(a, 90)), "n": int(a.size),
            "min": float(a.min()), "max": float(a.max())}


def _resolve_config(arg: str) -> str:
    if os.path.exists(arg):
        return arg
    p = os.path.join(CRE_ROOT, "configs", arg + ".json")
    if os.path.exists(p):
        return p
    raise FileNotFoundError(f"config {arg!r} not found")


def _sync():
    import torch
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def _reranker_store(cfg: dict) -> Optional[str]:
    rr = cfg.get("reranker")
    return rr["store"] if rr else None


def run_config(cfg_path: str, n_frames: int, processed_dir: str, guard: dict, device: str = "cpu") -> dict:
    """Time one pipeline config on n_frames cached test-split queries. Timing only."""
    import torch
    from cre.extract import DinoExtractor
    from cre.index import FeatureStore
    from cre.qcache import load_frames, load_query
    from cre.index import TileIndex
    from cre.registry import build_retriever, build_scorer, load_cfg_query
    from cre.qcache import cache_dir_name

    with open(cfg_path) as f:
        cfg = json.load(f)
    aspect = cfg["aspect"]
    policy = cfg.get("level_policy", "nearest")
    # native previews depend on the level policy (queries/native@cover); squash / pad do not (registry.load_cfg_query)
    qdir = cache_dir_name(aspect, policy) if aspect == "native" else aspect
    frames = [f for f in load_frames(processed_dir) if f.split == "test"]
    cached = [f for f in frames
              if os.path.exists(os.path.join(processed_dir, "queries", qdir, f.frame_id + ".npz"))]
    if not cached:
        raise SystemExit(f"no cached test-split queries in queries/{qdir} of {processed_dir}")
    cached = cached[:n_frames]

    # global store name(s): one for a plain scorer, one per part for "fuse" (registry.build_scorer)
    sc = cfg["scorer"]
    parts = sc["parts"] if sc["type"] == "fuse" else [sc]
    _, gstore = build_scorer(sc, processed_dir, TileIndex(processed_dir))
    global_names = [st.name for st in getattr(gstore, "parts", [gstore])]
    rr_name = _reranker_store(cfg)
    used = global_names + ([rr_name] if rr_name else [])

    t0 = time.time()
    retriever, info = build_retriever(cfg, processed_dir, device=device)
    startup_s = time.time() - t0

    layers = {int(p.get("layer", 24)) for p in parts}
    if rr_name:
        m = re.match(r"patch_L(\d+)_", rr_name)
        if m:
            layers.add(int(m.group(1)))
    layers = sorted(layers)
    extractor = DinoExtractor(model_dir=config.DINO_DIR, device="auto", dtype=config.DINO_DTYPE)

    store_objs = {name: FeatureStore(processed_dir, name) for name in used}
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    def run_one(frame, record: bool):
        query, bundle = load_cfg_query(processed_dir, cfg, frame.frame_id, retriever.index.levels)
        ts = time.time()
        extractor(np.asarray(query.preview, dtype=np.uint8)[None], layers)
        _sync()
        t_extract = (time.time() - ts) * 1e3
        res = retriever.retrieve(query, bundle)
        if not record:
            return None
        rec = {"extract_ms": t_extract, "retrieve": dict(res.timings_ms), "shortlist_len": 0}
        sl = res.shortlist_rows if len(res.shortlist_rows) else res.order_rows[:int(cfg.get("shortlist_n", 100))]
        rec["shortlist_len"] = int(len(sl))
        for tag, name in [(f"global_{n}", n) for n in global_names] + ([("rerank", rr_name)] if rr_name else []):
            st = store_objs[name]
            a = time.time(); st.rows(sl); b = time.time()
            st.rows(sl); c = time.time()
            rec[f"rows_{tag}_cold_ms"] = (b - a) * 1e3
            rec[f"rows_{tag}_warm_ms"] = (c - b) * 1e3
        return rec

    # warm-up: one untimed frame (CUDA kernels, allocator, first page faults)
    run_one(cached[0], record=False)
    records = [run_one(f, record=True) for f in cached]

    retr_keys = sorted(set(k for r in records for k in r["retrieve"]))
    store_bytes = {}
    for name in used:
        store_bytes[name] = os.path.getsize(os.path.join(processed_dir, "stores", name, "data.npy"))
    cuda_peak = (torch.cuda.max_memory_allocated() / 2 ** 20) if torch.cuda.is_available() else None
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0  # KB on Linux

    out = {
        "config_id": cfg.get("id", os.path.splitext(os.path.basename(cfg_path))[0]),
        "label": LABEL,
        "device": {"jetson": guard["jetson"], "label": guard["label"], "power_mode": guard["power_mode"],
                   "clocks": guard["clocks"]},
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "n_frames": len(cached),
        "frame_ids": [f.frame_id for f in cached],
        "config": cfg,
        "startup_s": round(startup_s, 3),
        "extract_ms": _stat([r["extract_ms"] for r in records]),
        "retrieve_ms": {k: _stat([r["retrieve"].get(k, np.nan) for r in records]) for k in retr_keys},
        "store_rows_ms": {
            key: _stat([r[key] for r in records]) for key in records[0] if key.startswith("rows_")
        },
        "shortlist_len": _stat([r["shortlist_len"] for r in records]),
        "rss_peak_mb": round(rss_mb, 1),
        "cuda_max_allocated_mb": None if cuda_peak is None else round(cuda_peak, 1),
        "store_bytes": store_bytes,
    }
    return out


def _print_summary(out: dict) -> None:
    print(f"== {out['config_id']} [{LABEL}] device: {out['device']['label']} (n={out['n_frames']})")
    print(f"   startup {out['startup_s']:.2f} s, RSS peak {out['rss_peak_mb']} MB, "
          f"CUDA peak {out['cuda_max_allocated_mb']} MB")

    def line(name, st):
        if st:
            print(f"   {name:24s} median {st['median']:9.2f} ms   p90 {st['p90']:9.2f} ms")

    line("extract", out["extract_ms"])
    for k, st in out["retrieve_ms"].items():
        line(f"retrieve.{k}", st)
    for k, st in out["store_rows_ms"].items():
        line(k, st)
    for k, b in out["store_bytes"].items():
        print(f"   store {k}: {b / 2 ** 20:.1f} MiB on disk")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("configs", nargs="*")
    ap.add_argument("--n-frames", type=int, default=20)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"], help="reranker device")
    ap.add_argument("--processed-dir", default=config.PROCESSED_DIR)
    ap.add_argument("--out-dir", default=os.path.join(config.REPORTS_DIR, "jetson"))
    ap.add_argument("--allow-non-jetson", action="store_true")
    ap.add_argument("--check-only", action="store_true", help="only run the device guard and print its result")
    args = ap.parse_args(argv)

    try:
        guard = enforce_guard(args.allow_non_jetson)
    except GuardError as ex:
        print(f"REFUSED: {ex}", file=sys.stderr)
        return 2
    print(f"device guard passed: {guard['label']} ({LABEL})")
    if args.check_only:
        return 0
    if not args.configs:
        print("no config given", file=sys.stderr)
        return 2

    os.makedirs(args.out_dir, exist_ok=True)
    for c in args.configs:
        cfg_path = _resolve_config(c)
        out = run_config(cfg_path, args.n_frames, args.processed_dir, guard, device=args.device)
        path = os.path.join(args.out_dir, f"{out['config_id']}_timing.json")
        with open(path, "w") as f:
            json.dump(out, f, indent=1)
        _print_summary(out)
        print(f"   written: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
