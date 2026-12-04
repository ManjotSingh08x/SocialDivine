#!/usr/bin/env python3
"""Uncapped Jetson Orin NX 15W (2-GPU-Core) Profiler & Ablation Runner for Sandboxed T12.

Strictly sandboxed inside coarse-retrieval-explore/T12/ (ZERO edits to submission/).
All configuration IDs use neutral labels (`C0`..`C7`, `T9`, `T11`, `T12`, `OPT-1`..`OPT-8`, `GEN-1`..`GEN-4`).

Key guarantees:
  1. Single-thread BLAS / OMP / OpenCV / PyTorch discipline enforced before numerical imports.
  2. ZERO hard 30 s latency cutoffs during ablation runs (`DEADLINE_S = 1e9`, `HARD_DEADLINE_S = 1e9`,
     `RERANK_BUDGET_S = 1e9`, `T_OPS_BUDGET = False`, `ops_budget_enabled = False`, `T_FAST_TIER = None`)
     so exact true uncapped average, median, p90, p95, and worst-case latencies are reported transparently.
  3. Full 10-stage latency breakdown (`prepare`, `caevl`, `flatfield`, `dsmac`, `rerank`, `t11_s1`,
     `t11_s2`, `b6_stage2e`, `b7_patch_polish`, `total`) + peak unified RAM (process RSS / VmHWM,
     `/proc/meminfo` MemAvailable delta, and `torch.cuda.max_memory_allocated` / `max_memory_reserved`).
  4. Automatic Jetson Orin NX telemetry logging (`nvpmodel -q`, active GPU TPC/GPC/SM cores, devfreq
     clocks, RAM, CPU cores, and `SD_MAP` / `SD_PREPROCESS` / `SD_MODELS`).
  5. Production page-cache hygiene between frames via `sd.hostmem` (`drop_map_pagecache` / `after_frame`).
  6. Emits structured JSON + per-frame JSONL AND updates `jetson_results.json` directly consumable by
     `build_t12_report.py`.

Modes (`--mode`):
  - `dsmac_sweep`  : Uncapped latency, peak VRAM, peak RSS, and recall across B2 `k in {1, 3, 5, 6, 9, 15}`
                     (plus optional `--max-disc-px-list` comparison) over N stratified frames (default 100).
  - `full_ladder`  : Uncapped accuracy + latency + peak unified RAM across `C0, C1, C2_best, C3, C4, C5, C6, C7`.
  - `opt_ablation` : Paired before-vs-after benchmark of `OPT-1..8` on 30 hard + 30 easy frames confirming
                     latency/RAM savings and numerical/answer parity.
"""
from __future__ import annotations

import os

# Single-thread BLAS / OMP discipline BEFORE numpy / cv2 / torch imports
for _env_var in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_env_var, "1")

import argparse
import csv
import datetime
import gc
import glob
import json
import math
import platform
import random
import re
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch

cv2.setNumThreads(1)
torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

# Dynamic repository path resolution (zero hardcoded user paths)
T12_DIR = Path(__file__).resolve().parent
CRE_DIR = T12_DIR.parent
REPO_ROOT = CRE_DIR.parent
SUBMISSION_CODE = REPO_ROOT / "submission" / "code"
for _p in (str(T12_DIR), str(SUBMISSION_CODE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from sd import blas as sd_blas
from sd import dsmac as sd_dsmac
from sd import geo
from sd import hostmem as sd_hostmem
from sd import query as sd_query
from sd import settings
from sd import ttiers
from sd.render_compare_pnp import wgs84_local_to_latlon

import local_optimizations as lo
import t12_blocks as tb

sd_blas.set_threads(1)


# ---------------------------------------------------------------------------
# Constants, Scoring, Altitude Bands & Statistics Helpers
# ---------------------------------------------------------------------------

SCHEMA_VERSION = "t12_jetson_v1"
BANDS_4 = ("0-300 m", "300-1000 m", "1000-2000 m", ">=2000 m")
STAGE_KEYS = (
    "prepare",
    "caevl",
    "flatfield",
    "dsmac",
    "rerank",
    "t11_s1",
    "t11_s2",
    "b6_stage2e",
    "b7_patch_polish",
    "total",
)
LADDER_DEFAULT = ("C0", "C1", "C2_best", "C3", "C4", "C5", "C6", "C7")
DEFAULT_SWEEP_KS = (1, 3, 5, 6, 9, 15)


def altitude_band(alt_m: float) -> str:
    if alt_m < 300.0:
        return "0-300 m"
    if alt_m < 1000.0:
        return "300-1000 m"
    if alt_m < 2000.0:
        return "1000-2000 m"
    return ">=2000 m"


def reference_sigma_m(alt_m: float, cam_fx: float) -> float:
    return math.hypot(8.0, 3.0 * max(float(alt_m), 100.0) / max(float(cam_fx), 1e-6))


def score_points(err_m: Optional[float], sigma_m: float) -> int:
    if err_m is None or not math.isfinite(err_m):
        return 0
    for mult, pts in ((1.0, 10), (2.0, 6), (4.0, 3), (8.0, 0)):
        if err_m <= mult * sigma_m:
            return pts
    return -20


def summarize_dist(values: Sequence[float]) -> Dict[str, Optional[float]]:
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not clean:
        return {"mean": None, "median": None, "p90": None, "p95": None, "max": None, "min": None, "n": 0}
    arr = np.asarray(clean, dtype=np.float64)
    return {
        "mean": round(float(np.mean(arr)), 4),
        "median": round(float(np.median(arr)), 4),
        "p90": round(float(np.percentile(arr, 90)), 4),
        "p95": round(float(np.percentile(arr, 95)), 4),
        "max": round(float(np.max(arr)), 4),
        "min": round(float(np.min(arr)), 4),
        "n": int(arr.size),
    }


def _safe_json(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return None if (math.isnan(obj) or math.isinf(obj)) else round(obj, 6)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else round(v, 6)
    if isinstance(obj, np.ndarray):
        return [_safe_json(x) for x in obj.tolist()]
    if isinstance(obj, Path):
        return _neutral_path_str(obj)
    if isinstance(obj, dict):
        return {str(k): _safe_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_safe_json(x) for x in obj]
    return str(obj)


def _neutral_path_str(p: Any) -> str:
    """Redact user-home path prefixes so outputs never leak host usernames."""
    s = str(p)
    parts = Path(s).parts
    for anchor in ("coarse-retrieval-explore", "submission", "T12", "data", "opt"):
        if anchor in parts:
            idx = parts.index(anchor)
            return "/" + "/".join(parts[idx:]) if s.startswith("/") and anchor in ("data", "opt") else "/".join(parts[idx:])
    if len(parts) >= 3 and parts[0] == "/" and parts[1] == "home":
        return "~/" + "/".join(parts[3:])
    return s


# ---------------------------------------------------------------------------
# Uncapped Budget Policy & Production Page-Cache Hygiene
# ---------------------------------------------------------------------------

def enforce_uncapped_policy() -> Dict[str, Any]:
    """Disable every soft/hard latency cutoff so true uncapped timings are measured."""
    settings.DEADLINE_S = 1e9
    settings.HARD_DEADLINE_S = 1e9
    settings.RERANK_BUDGET_S = 1e9
    settings.T_OPS_BUDGET = False
    settings.T_FAST_TIER = None
    settings.FINE_SCHEDULE = "t11"
    return {
        "uncapped_budget_verified": True,
        "deadline_s": settings.DEADLINE_S,
        "hard_deadline_s": settings.HARD_DEADLINE_S,
        "rerank_budget_s": settings.RERANK_BUDGET_S,
        "t_ops_budget": settings.T_OPS_BUDGET,
        "ops_budget_enabled": False,
        "t_fast_tier": settings.T_FAST_TIER,
    }


def drop_between_frames(loc: Any) -> Dict[str, Any]:
    """Production Jetson memory hygiene between frames via `sd.hostmem`."""
    out: Dict[str, Any] = {}
    if loc is None:
        return out
    # Respect `sd.hostmem.drop_map_pagecache` if exposed, plus `sd.hostmem.after_frame`
    drop_fn = getattr(sd_hostmem, "drop_map_pagecache", None)
    if callable(drop_fn):
        try:
            drop_fn(loc)
            out["drop_map_pagecache"] = True
        except Exception as exc:
            out["drop_map_pagecache_err"] = type(exc).__name__
    try:
        af = sd_hostmem.after_frame(loc)
        if isinstance(af, dict):
            out.update(af)
    except Exception as exc:
        out["after_frame_err"] = type(exc).__name__
    if hasattr(getattr(loc, "maps", None), "drop_page_cache") and not settings.MAP_PAGECACHE_DROP:
        try:
            loc.maps.drop_page_cache()
        except Exception:
            pass
    return out


# ---------------------------------------------------------------------------
# Jetson Orin NX Hardware Telemetry & Memory Sampling
# ---------------------------------------------------------------------------

def _read_text(path: str) -> Optional[str]:
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read().strip()
    except OSError:
        return None


def _parse_meminfo_mb() -> Dict[str, float]:
    out: Dict[str, float] = {}
    txt = _read_text("/proc/meminfo") or ""
    for line in txt.splitlines():
        k, _, rest = line.partition(":")
        if k in ("MemTotal", "MemAvailable", "MemFree", "Cached", "SwapTotal", "SwapFree"):
            parts = rest.split()
            if parts:
                try:
                    out[k] = round(float(parts[0]) / 1024.0, 2)
                except ValueError:
                    pass
    return out


def _proc_mem_mb() -> Dict[str, float]:
    out: Dict[str, float] = {}
    txt = _read_text("/proc/self/status") or ""
    for line in txt.splitlines():
        k, _, rest = line.partition(":")
        if k in ("VmRSS", "VmHWM", "RssAnon", "RssFile", "VmSwap"):
            parts = rest.split()
            if parts:
                try:
                    out[k] = round(float(parts[0]) / 1024.0, 2)
                except ValueError:
                    pass
    try:
        out["rusage_maxrss_mb"] = round(float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0, 2)
    except Exception:
        pass
    return out


def _probe_jetson_gpu_cores() -> Dict[str, Any]:
    """Read Jetson Orin TPC/GPC/SM sysfs nodes and devfreq clock limits when available."""
    info: Dict[str, Any] = {}
    sysfs_candidates = {
        "tpc_pg_mask": (
            "/sys/devices/gpu.0/tpc_pg_mask",
            "/sys/devices/platform/gpu.0/tpc_pg_mask",
            "/sys/devices/platform/17000000.ga10b/tpc_pg_mask",
            "/sys/devices/platform/17000000.gpu/tpc_pg_mask",
        ),
        "gpc_pg_mask": (
            "/sys/devices/gpu.0/gpc_pg_mask",
            "/sys/devices/platform/gpu.0/gpc_pg_mask",
            "/sys/devices/platform/17000000.ga10b/gpc_pg_mask",
            "/sys/devices/platform/17000000.gpu/gpc_pg_mask",
        ),
        "num_tpcs": (
            "/sys/devices/gpu.0/num_tpcs",
            "/sys/devices/platform/gpu.0/num_tpcs",
            "/sys/devices/platform/17000000.ga10b/num_tpcs",
        ),
        "num_gpcs": (
            "/sys/devices/gpu.0/num_gpcs",
            "/sys/devices/platform/gpu.0/num_gpcs",
            "/sys/devices/platform/17000000.ga10b/num_gpcs",
        ),
    }
    for key, paths in sysfs_candidates.items():
        for p in paths:
            val = _read_text(p)
            if val is not None:
                info[key] = val
                break

    devfreq_nodes = sorted(glob.glob("/sys/class/devfreq/17000000.g*"))
    if devfreq_nodes:
        node = devfreq_nodes[0]
        for fname in ("min_freq", "max_freq", "cur_freq"):
            v = _read_text(os.path.join(node, fname))
            if v is not None:
                try:
                    info[f"gpu_{fname}_mhz"] = round(int(v) / 1e6, 1)
                except ValueError:
                    pass
    return info


def collect_hardware_telemetry() -> Dict[str, Any]:
    """Auto-detect Jetson Orin NX power mode, GPU cores/SMs, RAM, CPUs, and SD_* env paths."""
    tegra_release = _read_text("/etc/nv_tegra_release")
    is_jetson = tegra_release is not None

    nvp_mode = None
    nvp_id = None
    nvp_raw = None
    if shutil.which("nvpmodel") is not None:
        try:
            proc = subprocess.run(
                ["nvpmodel", "-q"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=10,
            )
            nvp_raw = proc.stdout.strip()
            m_mode = re.search(r"^NV Power Mode:\s*(\S+)", nvp_raw, flags=re.MULTILINE)
            if m_mode:
                nvp_mode = m_mode.group(1)
            m_id = re.search(r"^\s*(\d+)\s*$", nvp_raw, flags=re.MULTILINE)
            if m_id:
                nvp_id = int(m_id.group(1))
        except (OSError, subprocess.SubprocessError):
            pass

    cuda_avail = torch.cuda.is_available()
    gpu_info: Dict[str, Any] = {"cuda_available": cuda_avail}
    if cuda_avail:
        props = torch.cuda.get_device_properties(0)
        gpu_info.update({
            "device_name": torch.cuda.get_device_name(0),
            "compute_capability": f"sm_{props.major}{props.minor}",
            "multi_processor_count": int(props.multi_processor_count),
            "total_vram_mb": round(float(props.total_memory) / (1024.0 ** 2), 1),
        })
    gpu_info.update(_probe_jetson_gpu_cores())

    mem = _parse_meminfo_mb()
    cpu_online = _read_text("/sys/devices/system/cpu/online")
    cpu0_min = _read_text("/sys/devices/system/cpu/cpu0/cpufreq/scaling_min_freq")
    cpu0_max = _read_text("/sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq")

    hw_label = (
        f"{gpu_info.get('device_name', 'Jetson Orin NX')} "
        f"({nvp_mode or 'unknown-mode'}, {gpu_info.get('multi_processor_count', '?')} SMs)"
        if is_jetson
        else f"Non-Jetson Dry-Run Host ({platform.machine()}, {gpu_info.get('device_name', 'CPU')})"
    )

    return {
        "hardware_label": hw_label,
        "is_jetson": is_jetson,
        "arch": platform.machine(),
        "tegra_release": tegra_release,
        "nvpmodel_mode": nvp_mode,
        "nvpmodel_id": nvp_id,
        "gpu": gpu_info,
        "cpu": {
            "logical_cores": os.cpu_count(),
            "online_mask": cpu_online,
            "cpu0_min_mhz": round(int(cpu0_min) / 1000.0, 1) if (cpu0_min and cpu0_min.isdigit()) else None,
            "cpu0_max_mhz": round(int(cpu0_max) / 1000.0, 1) if (cpu0_max and cpu0_max.isdigit()) else None,
        },
        "memory_mb": mem,
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "cv2": cv2.__version__,
            "numpy": np.__version__,
        },
        "env": {
            "SD_MAP": _neutral_path_str(os.environ.get("SD_MAP", settings.MAP_DIR)),
            "SD_PREPROCESS": _neutral_path_str(os.environ.get("SD_PREPROCESS", settings.PREPROCESS_DIR)),
            "SD_MODELS": _neutral_path_str(os.environ.get("SD_MODELS", settings.MODELS_DIR)),
            "SD_IMAGES": _neutral_path_str(os.environ.get("SD_IMAGES", settings.IMAGES_DIR)),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
        },
    }


def sample_frame_memory_start() -> Dict[str, Any]:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    return {
        "meminfo_before": _parse_meminfo_mb(),
        "proc_before": _proc_mem_mb(),
    }


def sample_frame_memory_end(start_snap: Dict[str, Any]) -> Dict[str, Optional[float]]:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        cuda_peak_alloc_mb = round(float(torch.cuda.max_memory_allocated()) / (1024.0 ** 2), 2)
        cuda_peak_res_mb = round(float(torch.cuda.max_memory_reserved()) / (1024.0 ** 2), 2)
    else:
        cuda_peak_alloc_mb = 0.0
        cuda_peak_res_mb = 0.0

    mem_after = _parse_meminfo_mb()
    proc_after = _proc_mem_mb()
    avail_before = start_snap["meminfo_before"].get("MemAvailable")
    avail_after = mem_after.get("MemAvailable")
    avail_delta = (
        round(float(avail_before) - float(avail_after), 2)
        if (avail_before is not None and avail_after is not None)
        else None
    )
    return {
        "rss_before_mb": start_snap["proc_before"].get("VmRSS"),
        "rss_after_mb": proc_after.get("VmRSS"),
        "vmhwm_mb": proc_after.get("VmHWM") or proc_after.get("rusage_maxrss_mb"),
        "mem_avail_before_mb": avail_before,
        "mem_avail_after_mb": avail_after,
        "mem_avail_delta_mb": avail_delta,
        "mem_total_mb": mem_after.get("MemTotal"),
        "cuda_peak_alloc_mb": cuda_peak_alloc_mb,
        "cuda_peak_reserved_mb": cuda_peak_res_mb,
    }


# ---------------------------------------------------------------------------
# Dataset Loading & Stratified Sampling Across All 4 Altitude Bands
# ---------------------------------------------------------------------------

def load_metadata_rows(metadata_csv: Path) -> List[Dict[str, str]]:
    with metadata_csv.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def select_stratified_frames(
    rows: Sequence[Dict[str, str]],
    n_frames: int,
    seed: int = 42,
) -> List[Dict[str, str]]:
    """Deterministically sample `n_frames` covering all 4 altitude bands cleanly."""
    if n_frames <= 0 or n_frames >= len(rows):
        return list(rows)
    rng = random.Random(seed)
    by_band: Dict[str, List[Dict[str, str]]] = {b: [] for b in BANDS_4}
    for r in rows:
        alt_m = float(sd_query.fnum(r, "alt"))
        by_band[altitude_band(alt_m)].append(r)
    for b in BANDS_4:
        rng.shuffle(by_band[b])

    # Allocate proportionally with a minimum floor of min(len(band), n_frames // 4) to guarantee coverage
    selected: List[Dict[str, str]] = []
    used_names: set[str] = set()
    non_empty = [b for b in BANDS_4 if by_band[b]]
    if not non_empty:
        return []

    base_quota = max(1, n_frames // len(non_empty))
    for b in non_empty:
        take = min(len(by_band[b]), base_quota)
        for r in by_band[b][:take]:
            selected.append(r)
            used_names.add(r["filename"])

    # Fill remainder proportionally from remaining pool across bands in round-robin order
    rem_idx = {b: min(len(by_band[b]), base_quota) for b in non_empty}
    while len(selected) < n_frames:
        progressed = False
        for b in non_empty:
            if len(selected) >= n_frames:
                break
            idx = rem_idx[b]
            if idx < len(by_band[b]):
                r = by_band[b][idx]
                rem_idx[b] += 1
                if r["filename"] not in used_names:
                    selected.append(r)
                    used_names.add(r["filename"])
                    progressed = True
        if not progressed:
            break

    return selected


def select_hard_easy_frames(
    rows: Sequence[Dict[str, str]],
    n_hard: int,
    n_easy: int,
    *,
    hard_list_path: Optional[Path] = None,
    seed: int = 42,
) -> Tuple[List[Tuple[Dict[str, str], str]], str]:
    """Select `n_hard` hard + `n_easy` easy frames for paired OPT-1..8 ablation.

    Supports:
      - JSONL from a prior baseline run (hard = rejected or Stage 2; easy = accepted in Stage 1)
      - JSON/text list of hard filenames
      - Deterministic altitude/tilt-stratified proxy fallback when no prior hard list is provided.
    """
    hard_names: set[str] = set()
    easy_names: set[str] = set()
    source = "altitude_tilt_proxy"

    if hard_list_path is not None and hard_list_path.exists():
        text = hard_list_path.read_text(encoding="utf-8").strip()
        if hard_list_path.suffix == ".jsonl":
            source = f"baseline_jsonl:{hard_list_path.name}"
            for line in text.splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                fn = rec.get("filename")
                if not fn:
                    continue
                if (not rec.get("answered")) or (str(rec.get("stage", "")) != "stage1"):
                    hard_names.add(fn)
                else:
                    easy_names.add(fn)
        elif hard_list_path.suffix == ".json":
            source = f"hard_list_json:{hard_list_path.name}"
            data = json.loads(text)
            if isinstance(data, dict):
                hard_names.update(data.get("hard", []))
                easy_names.update(data.get("easy", []))
            elif isinstance(data, list):
                hard_names.update(str(x) for x in data)
        else:
            source = f"hard_list_txt:{hard_list_path.name}"
            hard_names.update(line.strip() for line in text.splitlines() if line.strip())

    rng = random.Random(seed)
    by_fn = {r["filename"]: r for r in rows}

    if hard_names:
        hard_pool = [by_fn[fn] for fn in sorted(hard_names) if fn in by_fn]
        easy_pool = (
            [by_fn[fn] for fn in sorted(easy_names) if fn in by_fn]
            if easy_names
            else [r for r in rows if r["filename"] not in hard_names]
        )
        rng.shuffle(hard_pool)
        rng.shuffle(easy_pool)
        picked_hard = select_stratified_frames(hard_pool, n_hard, seed=seed) if len(hard_pool) > n_hard else hard_pool
        picked_easy = select_stratified_frames(easy_pool, n_easy, seed=seed + 1) if len(easy_pool) > n_easy else easy_pool
    else:
        # Proxy: prioritize extreme low (<300 m) / high (>=1500 m) / high-tilt frames as hard candidates
        scored: List[Tuple[float, Dict[str, str]]] = []
        for r in rows:
            alt_m = float(sd_query.fnum(r, "alt"))
            pitch = abs(float(sd_query.fnum(r, "pitch")))
            roll = abs(float(sd_query.fnum(r, "roll")))
            # Normalize roll/pitch wrapping near 360 deg
            pitch = min(pitch, abs(360.0 - pitch))
            roll = min(roll, abs(360.0 - roll))
            difficulty = (1.0 if alt_m < 300.0 or alt_m >= 1500.0 else 0.0) + 0.05 * (pitch + roll)
            scored.append((difficulty, r))
        scored.sort(key=lambda x: -x[0])
        mid = max(n_hard, len(scored) // 2)
        hard_pool = [r for _, r in scored[:mid]]
        easy_pool = [r for _, r in scored[mid:]]
        picked_hard = select_stratified_frames(hard_pool, n_hard, seed=seed)
        picked_easy = select_stratified_frames(easy_pool, n_easy, seed=seed + 1)

    paired: List[Tuple[Dict[str, str], str]] = [(r, "hard") for r in picked_hard] + [(r, "easy") for r in picked_easy]
    return paired, source


def build_synthetic_dryrun_rows(n_frames: int, seed: int = 42) -> List[Dict[str, str]]:
    """Build deterministic mock metadata rows spanning all 4 altitude bands for `--dry-run`."""
    rng = random.Random(seed)
    alt_ranges = [(120.0, 290.0), (350.0, 950.0), (1050.0, 1950.0), (2050.0, 2900.0)]
    rows: List[Dict[str, str]] = []
    for i in range(max(4, n_frames)):
        lo_a, hi_a = alt_ranges[i % 4]
        alt_m = rng.uniform(lo_a, hi_a)
        lat_gt = 27.08 + rng.uniform(-0.02, 0.02)
        lon_gt = 71.45 + rng.uniform(-0.02, 0.02)
        rows.append({
            "filename": f"mock_{i:04d}.png",
            "lat_sc": f"{lat_gt + rng.uniform(-0.015, 0.015):.6f}",
            "lon_sc": f"{lon_gt + rng.uniform(-0.015, 0.015):.6f}",
            "lat_gtruth": f"{lat_gt:.6f}",
            "lon_gtruth": f"{lon_gt:.6f}",
            "alt": f"{alt_m:.2f}",
            "alt_takeoff_pt_dem": "191.0",
            "yaw": f"{rng.uniform(0.0, 360.0):.2f}",
            "pitch": f"{rng.uniform(-5.0, 5.0):.2f}",
            "roll": f"{rng.uniform(-5.0, 5.0):.2f}",
            "cam_fx": "202.405",
            "cam_fy": "202.303",
            "cam_cx": "163.49",
            "cam_cy": "121.69",
            "cam_k1": "-0.277",
            "cam_k2": "0.065",
            "cam_k3": "0.0",
            "cam_p1": "0.00086",
            "cam_p2": "-0.00014",
        })
    return rows


# ---------------------------------------------------------------------------
# Configuration Factory & Live Uncapped Per-Frame Execution Engine
# ---------------------------------------------------------------------------

def build_ladder_configs(
    config_ids: Sequence[str],
    c2_best_k: int = 9,
    max_disc_px: Optional[int] = None,
    use_opt678_on_c7: bool = True,
) -> List[Dict[str, Any]]:
    """Construct configuration dictionaries for `full_ladder` (C0..C7)."""
    out: List[Dict[str, Any]] = []
    for raw_id in config_ids:
        cid = raw_id.strip()
        if cid == "C2_best":
            cfg = tb.make_config(
                f"C2_k{c2_best_k}",
                b1_erode=True,
                b2_sweep_k=int(c2_best_k),
                b2_max_disc_px=max_disc_px,
            )
            cfg["id"] = "C2_best"
            cfg["opt_use_opt2"] = False
            cfg["opt_use_opt3"] = True
            cfg["opt_use_opt4_or_7"] = "opt7"
            cfg["opt_use_opt6"] = False
            cfg["opt_use_opt8"] = False
        else:
            overrides: Dict[str, Any] = {}
            if cid in ("C3", "C4", "C5", "C6", "C7"):
                overrides["b2_sweep_k"] = int(c2_best_k)
                overrides["b2_max_disc_px"] = max_disc_px
            cfg = tb.make_config(cid, **overrides)
            cfg["opt_use_opt2"] = bool(cfg.get("b3_flatfield") or cfg.get("b6_stage2e") or cfg.get("b7_patch_polish"))
            cfg["opt_use_opt3"] = True
            cfg["opt_use_opt4_or_7"] = "none" if cid == "C0" else "opt7"
            cfg["opt_use_opt6"] = bool(use_opt678_on_c7 and cid == "C7" and cfg.get("b7_patch_polish"))
            cfg["opt_use_opt8"] = bool(use_opt678_on_c7 and cid == "C7" and cfg.get("b6_stage2e"))
        out.append(cfg)
    return out


def build_opt_ablation_configs(
    c2_best_k: int = 9,
    max_disc_px: Optional[int] = None,
    granular: bool = False,
) -> List[Dict[str, Any]]:
    """Build paired OPT-1..8 before/after configurations on top of C7 (T12)."""
    base_kw = dict(b2_sweep_k=int(c2_best_k), b2_max_disc_px=max_disc_px)

    c_no_opts = tb.make_config(
        "C7",
        **base_kw,
        opt_rc_qfeat_cache=False,
        opt_share_b7_render=False,
    )
    c_no_opts["id"] = "C7_no_opts"
    c_no_opts["opt_use_opt2"] = False
    c_no_opts["opt_use_opt3"] = False
    c_no_opts["opt_use_opt4_or_7"] = "naive"
    c_no_opts["opt_use_opt6"] = False
    c_no_opts["opt_use_opt8"] = False

    c_opt1_5 = tb.make_config("C7", **base_kw)
    c_opt1_5["id"] = "C7_opt1_5"
    c_opt1_5["opt_use_opt2"] = True
    c_opt1_5["opt_use_opt3"] = True
    c_opt1_5["opt_use_opt4_or_7"] = "opt4"
    c_opt1_5["opt_use_opt6"] = False
    c_opt1_5["opt_use_opt8"] = False

    c_opt1_8 = tb.make_config("C7", **base_kw)
    c_opt1_8["id"] = "C7_opt1_8"
    c_opt1_8["opt_use_opt2"] = True
    c_opt1_8["opt_use_opt3"] = True
    c_opt1_8["opt_use_opt4_or_7"] = "opt7"
    c_opt1_8["opt_use_opt6"] = True
    c_opt1_8["opt_use_opt8"] = True

    if not granular:
        return [c_no_opts, c_opt1_5, c_opt1_8]

    c_opt1_6 = dict(c_opt1_5, id="C7_opt1_6", opt_use_opt6=True)
    c_opt1_7 = dict(c_opt1_6, id="C7_opt1_7", opt_use_opt4_or_7="opt7")
    return [c_no_opts, c_opt1_5, c_opt1_6, c_opt1_7, c_opt1_8]


def _orient_scores_sweep_opt4_safe(
    I: torch.Tensor,
    Vi: torch.Tensor,
    Ts: Sequence[torch.Tensor],
    Vt: torch.Tensor,
    return_best_idx: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """OPT-4 single-buffer FFT sweep using PyTorch-safe in-place conjugation (`Gt.imag.neg_()`)."""
    from sd.handcrafted import next_fast_len

    H, W = I.shape
    h, w = Vt.shape
    shape = (next_fast_len(H), next_fast_len(W))
    oh, ow = H - h + 1, W - w + 1
    M = Vt.float()
    n_m = M.sum().clamp_min(1.0)
    Mf = torch.conj(torch.fft.rfft2(M, s=shape))
    valid_frac = (sd_dsmac._rcorr(Vi, Mf, shape)[:oh, :ow] / n_m).contiguous()

    gx, gy = sd_dsmac._grad(I)
    mag = torch.sqrt(gx * gx + gy * gy) * Vi
    ang2 = 2.0 * torch.atan2(gy, gx)
    del gx, gy
    e_i = sd_dsmac._rcorr(mag * mag, Mf, shape)[:oh, :ow].clamp_min(1e-8).contiguous()
    del Mf

    Gi = torch.zeros(shape, dtype=torch.complex64, device=I.device)
    Gi[:H, :W] = torch.polar(mag, ang2)
    del mag, ang2
    Gi = torch.fft.fft2(Gi)

    Gt = torch.empty(shape, dtype=torch.complex64, device=I.device)
    best: Optional[torch.Tensor] = None
    best_idx: Optional[torch.Tensor] = (
        torch.zeros((oh, ow), dtype=torch.int16, device=I.device) if return_best_idx else None
    )

    for ti, T in enumerate(Ts):
        tx, ty = sd_dsmac._grad(T)
        tmag = torch.sqrt(tx * tx + ty * ty) * M
        e_t = (tmag * tmag).sum().clamp_min(1e-8)
        Gt.zero_()
        Gt[:h, :w] = torch.polar(tmag, 2.0 * torch.atan2(ty, tx))
        del tx, ty, tmag
        Gt = torch.fft.fft2(Gt)
        Gt.imag.neg_()
        Gt.mul_(Gi)
        num = torch.fft.ifft2(Gt).real[:oh, :ow] / torch.sqrt(e_t)
        if best is None:
            best = num.contiguous()
        else:
            if return_best_idx and best_idx is not None:
                better = num > best
                best = torch.where(better, num, best)
                best_idx = torch.where(better, torch.full_like(best_idx, ti), best_idx)
            else:
                best = torch.maximum(best, num)

    del Gi, Gt
    assert best is not None
    return best / torch.sqrt(e_i), valid_frac, best_idx


def _run_dsmac_dispatch(
    dsmac_runner: Any,
    q_for_dsmac: Dict[str, Any],
    g: float,
    lat_sc: float,
    lon_sc: float,
    k: int,
    cfg_t12: Dict[str, Any],
) -> Tuple[List[Tuple[float, float, float]], Dict[str, Any]]:
    """Run DSMAC honoring `opt_use_opt4_or_7` (`none` | `naive` | `opt4` | `opt7`)."""
    mode = str(cfg_t12.get("opt_use_opt4_or_7", "opt7"))
    erode = bool(cfg_t12.get("b1_erode", False))
    sweep_k = int(cfg_t12.get("b2_sweep_k", 1))
    max_disc_px = cfg_t12.get("b2_max_disc_px")

    if mode == "opt7" and (erode or sweep_k > 1):
        return lo.run_dsmac_t12_opt7(
            dsmac_runner, q_for_dsmac, g, lat_sc, lon_sc, k,
            erode_border=erode, sweep_k=sweep_k, max_disc_px=max_disc_px,
        )
    if mode == "none" or (not erode and sweep_k == 1):
        return tb.run_dsmac_t12(
            dsmac_runner, q_for_dsmac, g, lat_sc, lon_sc, k,
            erode_border=False, sweep_k=1, max_disc_px=max_disc_px,
        )

    # `naive` (no OPT-4/OPT-7) or `opt4` (OPT-4 without OPT-7)
    orig_fn = tb.orient_scores_sweep_opt
    tb.orient_scores_sweep_opt = (
        lo.orient_scores_sweep_naive_ref if mode == "naive" else _orient_scores_sweep_opt4_safe
    )
    try:
        return tb.run_dsmac_t12(
            dsmac_runner, q_for_dsmac, g, lat_sc, lon_sc, k,
            erode_border=erode, sweep_k=sweep_k, max_disc_px=max_disc_px,
        )
    finally:
        tb.orient_scores_sweep_opt = orig_fn


def _compute_rank_hit(
    cands: Sequence[Tuple[float, float, float]],
    ce: float,
    cn: float,
    gt_lat: Optional[float],
    gt_lon: Optional[float],
    tile_m: float,
) -> Optional[int]:
    """1-based rank of first candidate whose shifted UAV position lies within `tile_m` of GT."""
    if gt_lat is None or gt_lon is None or not math.isfinite(gt_lat) or not math.isfinite(gt_lon):
        return None
    for idx, c in enumerate(cands, start=1):
        u_la, u_lo = wgs84_local_to_latlon(-ce, -cn, float(c[0]), float(c[1]))
        if ttiers.geodesic_m(u_la, u_lo, gt_lat, gt_lon) <= float(tile_m):
            return idx
    return None


def run_frame_uncapped(
    loc: Any,
    image_path: Path,
    meta: Dict[str, str],
    cfg_t12: Dict[str, Any],
    *,
    frame_idx: int,
    pool: int = 128,
    top_k: int = 28,
    coarse_only: bool = False,
    run_rerank: bool = True,
    split_tag: Optional[str] = None,
) -> Dict[str, Any]:
    """Execute one frame end-to-end (or coarse-only) with UNCAPPED timing and full 10-stage + RAM profiling."""
    mem_start = sample_frame_memory_start()
    t_total_0 = time.perf_counter()

    stage_s: Dict[str, float] = {k: 0.0 for k in STAGE_KEYS}
    lat_sc = float(sd_query.fnum(meta, "lat_sc"))
    lon_sc = float(sd_query.fnum(meta, "lon_sc"))
    alt_raw = float(sd_query.fnum(meta, "alt"))
    cam_fx = float(sd_query.fnum(meta, "cam_fx"))
    sigma_m = reference_sigma_m(alt_raw, cam_fx)
    gt_lat = float(meta["lat_gtruth"]) if meta.get("lat_gtruth") not in (None, "") else None
    gt_lon = float(meta["lon_gtruth"]) if meta.get("lon_gtruth") not in (None, "") else None

    # Resolve DEM for this search centre
    dem, dem_active, _dem_reason = loc._t_dem_for(lat_sc, lon_sc)

    # B4: Flyable-ground median-DEM AGL correction before query preparation
    meta_eff = dict(meta)
    takeoff_dem_eff: Optional[float] = None
    b4_info: Dict[str, Any] = {"b4_active": False}
    if cfg_t12.get("b4_flyable_dem"):
        meta_eff, takeoff_dem_eff, b4_info = tb.apply_b4_flyable_dem_agl(meta_eff, dem, lat_sc, lon_sc)

    # Stage 1: prepare
    t0 = time.perf_counter()
    q = sd_query.prepare(meta_eff, str(image_path))
    stage_s["prepare"] = time.perf_counter() - t0

    # Stage 2: caevl
    t0 = time.perf_counter()
    g = min(loc.levels, key=lambda L: abs(math.log(q["preview_gsd"] / L)))
    lats, lons, toks = loc.by_level[g]
    tile_m = float(settings.TILE_PX * g)
    ce, cn = q["centre_offset_m"]
    e, n = geo.approx_offsets_m(lats, lons, lat_sc, lon_sc)
    radius = settings.SEARCH_RADIUS_M + settings.SEARCH_MARGIN_M + math.hypot(ce, cn) + tile_m * 0.5
    near = np.flatnonzero(e * e + n * n <= radius * radius)
    cands: List[Tuple[float, float, float]] = []
    scores = np.zeros(0, dtype=np.float32)
    if near.size > 0:
        qt = loc.query_descriptor(q["preview"], q["preview_valid"])
        scores = toks[near].astype(np.float32) @ qt
        from sd.localise import nms_topk
        picked = near[nms_topk(scores, e[near], n[near], tile_m, pool)]
        score_of = dict(zip(near.tolist(), scores.tolist()))
        cands = [(float(lats[i]), float(lons[i]), score_of[int(i)]) for i in picked]
    stage_s["caevl"] = time.perf_counter() - t0

    # Stage 3: flatfield (B3 + OPT-2)
    t0 = time.perf_counter()
    q_grad = tb.ensure_shared_flatfield(q, meta_eff) if cfg_t12.get("b3_flatfield") else q
    stage_s["flatfield"] = time.perf_counter() - t0

    # Stage 4: dsmac (B1 + B2 + OPT-4/OPT-7)
    t0 = time.perf_counter()
    dinfo: Dict[str, Any] = {}
    dsmac_peaks: List[Tuple[float, float, float]] = []
    if loc.dsmac is not None and near.size > 0:
        dsmac_peaks, dinfo = _run_dsmac_dispatch(
            loc.dsmac, q_grad, g, lat_sc, lon_sc, settings.DSMAC_INTERLEAVE, cfg_t12,
        )
        pk_for_il = dsmac_peaks
        if pk_for_il:
            pe, pn = geo.approx_offsets_m(
                np.array([p[0] for p in pk_for_il]),
                np.array([p[1] for p in pk_for_il]),
                lat_sc, lon_sc,
            )
            en, nn = e[near], n[near]
            nearest = [int(np.argmin((en - a) ** 2 + (nn - b) ** 2)) for a, b in zip(pe, pn)]
            pk_for_il = [(la, lo, float(scores[j])) for (la, lo, _), j in zip(pk_for_il, nearest)]
        cands, _ = sd_dsmac.interleave(cands, pk_for_il, settings.DSMAC_INTERLEAVE, tile_m, lat_sc, lon_sc)
        cands = cands[:pool]
    stage_s["dsmac"] = time.perf_counter() - t0

    # Stage 5: rerank (CFOG + RIFT, uncapped!)
    t0 = time.perf_counter()
    if run_rerank and loc.reranker is not None and cands:
        cands, _rinfo = loc.reranker(q_grad, g, cands)
    stage_s["rerank"] = time.perf_counter() - t0

    dsmac_rank_hit = _compute_rank_hit(dsmac_peaks, ce, cn, gt_lat, gt_lon, tile_m)
    coarse_rank_hit = _compute_rank_hit(cands, ce, cn, gt_lat, gt_lon, tile_m)

    out: Dict[str, Any] = {
        "answered": False,
        "stage": "coarse_only" if coarse_only else "rejected",
        "cand_idx": -1,
        "est_lat": float("nan"),
        "est_lon": float("nan"),
        "inliers": 0,
        "reproj_px": float("nan"),
    }
    b7_info: Dict[str, Any] = {"b7_applied": False}
    opt8_stats: Dict[str, Any] = {"hits": 0, "misses": 0, "sources": {}}
    oom_events = int(bool(dinfo.get("dsmac_oom")))

    if not coarse_only and cands:
        t11_cfg = ttiers.tier_cfg(settings.T_TIERS["t11"])
        t11_cfg.ops_budget_enabled = False
        if not dem_active:
            t11_cfg.takeoff_dem_m = None
        elif takeoff_dem_eff is not None:
            t11_cfg.takeoff_dem_m = float(takeoff_dem_eff)

        env = {"matcher": loc.matcher2, "maps": loc.maps, "dem": dem, "evaluate": loc.evaluate_matches}
        cands_ll = [(c[0], c[1]) for c in cands[:top_k]]
        fcache: Dict[str, Any] = {}

        if cfg_t12.get("opt_use_opt2", True) and (
            cfg_t12.get("b3_flatfield") or cfg_t12.get("b6_stage2e") or cfg_t12.get("b7_patch_polish")
        ):
            K, q_val, _, modes = tb.prepare_modes_fast(q)
            yaw_i = float(sd_query.fnum(meta_eff, "yaw"))
            pitch_i = float(sd_query.fnum(meta_eff, "pitch"))
            roll_i = float(sd_query.fnum(meta_eff, "roll"))
            fcache.update(
                K=K, q_val=q_val, modes=modes, R_m=ttiers.body_to_ned_q(yaw_i, pitch_i, roll_i),
                nu={}, qprep={}, qfeat={}, cand_memo={}, s1_crops={}, s2a_sfeat={}, quad_patches={},
            )

        # Split T11 Stage 1 vs Stage 2 timing cleanly via the `mark(stage, start)` callback!
        t_s2_start: List[Optional[float]] = [None]
        qprep_calls = [0]

        def _mark_split(st_name: str, t_start_wall: float) -> None:
            if t_s2_start[0] is not None:
                return
            if st_name == "t_qprep":
                qprep_calls[0] += 1
                if qprep_calls[0] >= 2:
                    t_s2_start[0] = t_start_wall
            elif st_name.startswith("t_s2") or st_name in ("t_render_quad", "t_rc_verify"):
                t_s2_start[0] = t_start_wall

        orig_pass2 = ttiers.run_pass2_dual_render_compare
        last_render_bundle: List[Optional[Dict[str, Any]]] = [None]
        last_p_use: List[Any] = [None]

        if cfg_t12.get("opt_rc_qfeat_cache"):
            def _wrapped_pass2(matcher_obj, maps, dem_in, q_views, q_valid, K_in, yaw_i, pitch_i, roll_i, alt_i,
                               init_lat, init_lon, init_R, init_z, cfg_in, up_override=None,
                               return_both_unstrat_and_strat=False, filter_threshold=0.10):
                m_dict = fcache.get("modes", {})
                vkeys = []
                for arr in q_views:
                    found = None
                    for mk, mv in m_dict.items():
                        if arr is mv:
                            found = mk
                            break
                    if found is None:
                        found = f"_anon_{len(m_dict)}"
                        m_dict[found] = arr
                    vkeys.append(found)
                want_bnd = bool(cfg_t12.get("opt_share_b7_render") and cfg_t12.get("b7_patch_polish"))
                res_p = tb.run_pass2_cached(
                    matcher_obj, maps, dem_in, vkeys, m_dict, q_valid, K_in,
                    yaw_i, pitch_i, roll_i, alt_i, init_lat, init_lon, init_R, init_z, cfg_in, fcache,
                    up_override=up_override, return_both_unstrat_and_strat=return_both_unstrat_and_strat,
                    filter_threshold=filter_threshold, return_render_bundle=want_bnd,
                )
                if want_bnd:
                    pv, pp, occ, agl_e, bnd = res_p
                    if pp is not None and pp.used_pnp:
                        last_p_use[0] = pp
                        last_render_bundle[0] = bnd
                    elif pv is not None and pv.used_pnp:
                        last_p_use[0] = pv
                        last_render_bundle[0] = bnd
                    return pv, pp, occ, agl_e
                return res_p
            ttiers.run_pass2_dual_render_compare = _wrapped_pass2

        try:
            t_t11_wall0 = time.time()
            t_t11_0 = time.perf_counter()
            out = ttiers.run_on_list(
                env, q, meta_eff, g, lat_sc, lon_sc, cands_ll, t11_cfg, fcache,
                budget=None, mark=_mark_split,
            )
            t_t11_tot = time.perf_counter() - t_t11_0
            if t_s2_start[0] is None:
                stage_s["t11_s1"] = t_t11_tot
                stage_s["t11_s2"] = 0.0
            else:
                s1_dt = max(0.0, min(t_t11_tot, float(t_s2_start[0]) - t_t11_wall0))
                stage_s["t11_s1"] = s1_dt
                stage_s["t11_s2"] = max(0.0, t_t11_tot - s1_dt)
        except torch.OutOfMemoryError:
            oom_events += 1
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        finally:
            ttiers.run_pass2_dual_render_compare = orig_pass2

        p_for_b7 = last_p_use[0]
        bnd_for_b7 = last_render_bundle[0]

        # Stage 8: B6 Stage 2e (OPT-3 + OPT-5 + OPT-7 + OPT-8)
        if not out.get("answered") and cfg_t12.get("b6_stage2e"):
            t0 = time.perf_counter()
            g_peaks = dinfo.get("global_peaks_uav") if cfg_t12.get("opt_use_opt3", True) else None
            use_opt7_b6 = str(cfg_t12.get("opt_use_opt4_or_7", "opt7")) == "opt7"
            use_opt8_b6 = bool(cfg_t12.get("opt_use_opt8", False))
            try:
                if use_opt8_b6 or use_opt7_b6:
                    b6_res = lo.run_b6_stage2e_orient_rc_opt8(
                        env, q, meta_eff, g, lat_sc, lon_sc, cands_ll, t11_cfg, fcache,
                        global_peaks_uav=g_peaks,
                        local_k=int(cfg_t12["b6_local_k"]),
                        max_try=int(cfg_t12["b6_max_try"]),
                        local_sweep_k=int(cfg_t12["b6_local_sweep_k"]),
                        min_inl_override=cfg_t12.get("b6_min_inl"),
                        max_reproj_override=cfg_t12.get("b6_max_reproj"),
                        polish_view_carryover=bool(cfg_t12["b11_polish_view_carryover"]),
                        use_opt7=use_opt7_b6,
                        use_opt8=use_opt8_b6,
                    )
                else:
                    orig_sw = tb.orient_scores_sweep_opt
                    tb.orient_scores_sweep_opt = (
                        lo.orient_scores_sweep_naive_ref
                        if str(cfg_t12.get("opt_use_opt4_or_7")) == "naive"
                        else _orient_scores_sweep_opt4_safe
                    )
                    try:
                        b6_res = tb.run_b6_stage2e_orient_rc(
                            env, q, meta_eff, g, lat_sc, lon_sc, cands_ll, t11_cfg, fcache,
                            global_peaks_uav=g_peaks,
                            local_k=int(cfg_t12["b6_local_k"]),
                            max_try=int(cfg_t12["b6_max_try"]),
                            local_sweep_k=int(cfg_t12["b6_local_sweep_k"]),
                            min_inl_override=cfg_t12.get("b6_min_inl"),
                            max_reproj_override=cfg_t12.get("b6_max_reproj"),
                            polish_view_carryover=bool(cfg_t12["b11_polish_view_carryover"]),
                        )
                    finally:
                        tb.orient_scores_sweep_opt = orig_sw
                if b6_res is not None:
                    out, p_for_b7, bnd_for_b7 = b6_res
            except torch.OutOfMemoryError:
                oom_events += 1
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            stage_s["b6_stage2e"] = time.perf_counter() - t0
            opt8_stats = dict(fcache.get("opt8_stats", opt8_stats))

        # Stage 9: B7 3D-DEM Dense Sub-Patch Polish (OPT-1 + OPT-6)
        if out.get("answered") and cfg_t12.get("b7_patch_polish"):
            t0 = time.perf_counter()
            if "K" not in fcache:
                K, q_val, _, modes = tb.prepare_modes_fast(q) if cfg_t12.get("opt_use_opt2", True) else ttiers.prepare_modes(q)
                fcache.update(K=K, q_val=q_val, modes=modes)
            K, q_val, modes = fcache["K"], fcache["q_val"], fcache["modes"]
            init_pose = p_for_b7 if p_for_b7 is not None else SimpleNamespace(
                used_pnp=False, est_lat=float(out["est_lat"]), est_lon=float(out["est_lon"]),
            )
            if p_for_b7 is not None and ttiers.geodesic_m(p_for_b7.est_lat, p_for_b7.est_lon, out["est_lat"], out["est_lon"]) > 5.0:
                init_pose = SimpleNamespace(used_pnp=False, est_lat=float(out["est_lat"]), est_lon=float(out["est_lon"]))
                bnd_for_b7 = None

            q_view_b7 = modes.get("ff", modes["ff_dde"])
            b7_fn = lo.run_b7_dem_patch_polish_opt6 if cfg_t12.get("opt_use_opt6") else tb.run_b7_dem_patch_polish
            try:
                p_b7, b7_info = b7_fn(
                    env["maps"], env["dem"], q_view_b7, q_val, K,
                    float(sd_query.fnum(meta_eff, "yaw")),
                    float(sd_query.fnum(meta_eff, "pitch")),
                    float(sd_query.fnum(meta_eff, "roll")),
                    float(sd_query.fnum(meta_eff, "alt")),
                    lat_sc, lon_sc, init_pose, t11_cfg,
                    render_bundle=bnd_for_b7 if cfg_t12.get("opt_share_b7_render") else None,
                    up=float(cfg_t12["b7_up"]),
                    grid_n=int(cfg_t12["b7_grid_n"]),
                    patch_frac=float(cfg_t12["b7_patch_frac"]),
                    search_px_base=float(cfg_t12["b7_search_px"]),
                    min_patch_score=float(cfg_t12["b7_min_score"]),
                    min_valid_patches=int(cfg_t12["b7_min_valid"]),
                    min_inlier_frac=float(cfg_t12["b7_min_inl_frac"]),
                    max_reproj_base_px=float(cfg_t12["b7_max_reproj"]),
                    min_occ=float(cfg_t12["b7_min_occ"]),
                )
                if b7_info.get("b7_applied"):
                    out["est_lat"] = float(p_b7.est_lat)
                    out["est_lon"] = float(p_b7.est_lon)
                    out["reproj_px"] = float(p_b7.reproj_med_px)
                    out["stage"] = str(out["stage"]) + "+b7"
            except torch.OutOfMemoryError:
                oom_events += 1
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            stage_s["b7_patch_polish"] = time.perf_counter() - t0

    stage_s["total"] = time.perf_counter() - t_total_0
    mem_end = sample_frame_memory_end(mem_start)

    answered = bool(out.get("answered"))
    est_lat = float(out["est_lat"]) if (answered and math.isfinite(float(out.get("est_lat", float("nan"))))) else None
    est_lon = float(out["est_lon"]) if (answered and math.isfinite(float(out.get("est_lon", float("nan"))))) else None
    err_m = (
        ttiers.geodesic_m(est_lat, est_lon, gt_lat, gt_lon)
        if (est_lat is not None and est_lon is not None and gt_lat is not None and gt_lon is not None)
        else None
    )
    pts = score_points(err_m, sigma_m) if answered else 0

    return {
        "config_id": str(cfg_t12["id"]),
        "frame_idx": int(frame_idx),
        "filename": str(meta["filename"]),
        "split_tag": split_tag,
        "alt_m": round(alt_raw, 2),
        "alt_band": altitude_band(alt_raw),
        "cam_fx": round(cam_fx, 3),
        "sigma_m": round(sigma_m, 3),
        "answered": answered,
        "stage": str(out.get("stage", "rejected")),
        "cand_idx": int(out.get("cand_idx", -1)),
        "est_lat": est_lat,
        "est_lon": est_lon,
        "gt_lat": gt_lat,
        "gt_lon": gt_lon,
        "err_m": round(err_m, 3) if err_m is not None else None,
        "points": int(pts),
        "inliers": int(out.get("inliers", 0)),
        "reproj_px": round(float(out["reproj_px"]), 3) if math.isfinite(float(out.get("reproj_px", float("nan")))) else None,
        "dsmac_rank_hit": dsmac_rank_hit,
        "coarse_rank_hit": coarse_rank_hit,
        "oom_events": int(oom_events),
        "stage_s": {k: round(float(stage_s[k]), 4) for k in STAGE_KEYS},
        "memory_mb": mem_end,
        "opt_info": {
            "b4_active": bool(b4_info.get("b4_active", False)),
            "b7_applied": bool(b7_info.get("b7_applied", False)),
            "opt6_backend": b7_info.get("opt6_backend"),
            "opt7_skipped_zero": int((dinfo.get("opt7_stats") or {}).get("skipped_zero_templates", 0)),
            "opt8_hits": int(opt8_stats.get("hits", 0)),
            "opt8_misses": int(opt8_stats.get("misses", 0)),
            "dsmac_px": dinfo.get("dsmac_px"),
            "dsmac_gsd": dinfo.get("dsmac_gsd"),
            "dsmac_sweep_k": dinfo.get("dsmac_sweep_k"),
        },
    }


def run_frame_dryrun_mock(
    meta: Dict[str, str],
    cfg_t12: Dict[str, Any],
    *,
    frame_idx: int,
    coarse_only: bool = False,
    split_tag: Optional[str] = None,
) -> Dict[str, Any]:
    """Emit a deterministic schema-accurate mock per-frame record for `--dry-run` (zero hardware I/O)."""
    rng = random.Random(hash((str(cfg_t12["id"]), str(meta["filename"]), frame_idx)) & 0xFFFFFFFF)
    alt_raw = float(sd_query.fnum(meta, "alt"))
    cam_fx = float(sd_query.fnum(meta, "cam_fx"))
    sigma_m = reference_sigma_m(alt_raw, cam_fx)
    gt_lat = float(meta["lat_gtruth"]) if meta.get("lat_gtruth") not in (None, "") else 27.10
    gt_lon = float(meta["lon_gtruth"]) if meta.get("lon_gtruth") not in (None, "") else 71.45

    sweep_k = int(cfg_t12.get("b2_sweep_k", 1))
    use_opt7 = str(cfg_t12.get("opt_use_opt4_or_7", "opt7")) == "opt7"
    use_opt6 = bool(cfg_t12.get("opt_use_opt6", False))
    use_opt8 = bool(cfg_t12.get("opt_use_opt8", False))
    opt_scale = 0.78 if (use_opt7 and cfg_t12.get("opt_rc_qfeat_cache")) else (0.88 if cfg_t12.get("opt_rc_qfeat_cache") else 1.0)

    is_hard = (split_tag == "hard") or (alt_raw < 300.0) or (alt_raw >= 2000.0)
    dsmac_s = (0.35 + 0.08 * sweep_k) * (0.72 if use_opt7 else 1.0) * rng.uniform(0.85, 1.15)
    stage_s = {
        "prepare": round(rng.uniform(0.02, 0.04), 4),
        "caevl": round(rng.uniform(0.06, 0.11), 4),
        "flatfield": round(0.004 if cfg_t12.get("b3_flatfield") else 0.0, 4),
        "dsmac": round(dsmac_s, 4),
        "rerank": round(rng.uniform(1.1, 1.9), 4),
        "t11_s1": 0.0 if coarse_only else round(rng.uniform(0.4, 2.2) * opt_scale, 4),
        "t11_s2": 0.0 if (coarse_only or not is_hard) else round(rng.uniform(1.2, 4.5) * opt_scale, 4),
        "b6_stage2e": 0.0 if (coarse_only or not cfg_t12.get("b6_stage2e") or not is_hard) else round(rng.uniform(0.8, 2.0) * (0.82 if use_opt8 else 1.0), 4),
        "b7_patch_polish": 0.0 if (coarse_only or not cfg_t12.get("b7_patch_polish")) else round((0.025 if use_opt6 else 0.095) * rng.uniform(0.9, 1.1), 4),
    }
    stage_s["total"] = round(sum(stage_s.values()), 4)

    # Deterministic answer parity across OPT-only toggles for the same frame!
    base_rng = random.Random(hash((str(meta["filename"]), bool(cfg_t12.get("b6_stage2e")))) & 0xFFFFFFFF)
    answered = False if coarse_only else (base_rng.random() < (0.93 if cfg_t12.get("b6_stage2e") else 0.88))
    err_m = round(base_rng.uniform(2.0, 1.4 * sigma_m), 3) if answered else None
    pts = score_points(err_m, sigma_m) if answered else 0
    if answered and err_m is not None:
        est_lat, est_lon = wgs84_local_to_latlon(err_m * 0.7, err_m * 0.7, gt_lat, gt_lon)
    else:
        est_lat, est_lon = None, None

    mem_now = _parse_meminfo_mb()
    proc_now = _proc_mem_mb()
    return {
        "config_id": str(cfg_t12["id"]),
        "frame_idx": int(frame_idx),
        "filename": str(meta["filename"]),
        "split_tag": split_tag,
        "alt_m": round(alt_raw, 2),
        "alt_band": altitude_band(alt_raw),
        "cam_fx": round(cam_fx, 3),
        "sigma_m": round(sigma_m, 3),
        "answered": answered,
        "stage": "coarse_only" if coarse_only else ("stage1" if (answered and not is_hard) else ("stage2e_orient_rc" if (answered and cfg_t12.get("b6_stage2e")) else ("stage2a_ff065" if answered else "rejected"))),
        "cand_idx": 0 if answered else -1,
        "est_lat": round(est_lat, 7) if est_lat is not None else None,
        "est_lon": round(est_lon, 7) if est_lon is not None else None,
        "gt_lat": round(gt_lat, 7),
        "gt_lon": round(gt_lon, 7),
        "err_m": err_m,
        "points": int(pts),
        "inliers": 180 if answered else 0,
        "reproj_px": 0.95 if answered else None,
        "dsmac_rank_hit": 1 if base_rng.random() < 0.75 else 5,
        "coarse_rank_hit": 1 if base_rng.random() < 0.85 else 12,
        "oom_events": 0,
        "stage_s": stage_s,
        "memory_mb": {
            "rss_before_mb": proc_now.get("VmRSS", 256.0),
            "rss_after_mb": round((proc_now.get("VmRSS") or 256.0) + 12.0 * opt_scale, 2),
            "vmhwm_mb": round((proc_now.get("VmHWM") or proc_now.get("VmRSS") or 256.0) + 24.0 * opt_scale, 2),
            "mem_avail_before_mb": mem_now.get("MemAvailable", 8192.0),
            "mem_avail_after_mb": round((mem_now.get("MemAvailable") or 8192.0) - 64.0 * opt_scale, 2),
            "mem_avail_delta_mb": round(64.0 * opt_scale, 2),
            "mem_total_mb": mem_now.get("MemTotal", 16384.0),
            "cuda_peak_alloc_mb": round((480.0 + 18.0 * sweep_k) * (0.75 if use_opt7 else 1.0), 2),
            "cuda_peak_reserved_mb": round((640.0 + 24.0 * sweep_k) * (0.75 if use_opt7 else 1.0), 2),
        },
        "opt_info": {
            "b4_active": bool(cfg_t12.get("b4_flyable_dem", False)),
            "b7_applied": bool(answered and cfg_t12.get("b7_patch_polish", False)),
            "opt6_backend": "rfft2:cuda" if use_opt6 else "cv2:ref",
            "opt7_skipped_zero": 0,
            "opt8_hits": 6 if (use_opt8 and is_hard) else 0,
            "opt8_misses": 2 if (use_opt8 and is_hard) else (8 if (cfg_t12.get("b6_stage2e") and is_hard) else 0),
            "dsmac_px": 2560 if cfg_t12.get("b2_max_disc_px") else 3480,
            "dsmac_gsd": 3.2,
            "dsmac_sweep_k": sweep_k,
        },
    }


# ---------------------------------------------------------------------------
# Aggregation, Paired OPT Parity Comparison & Report-Compatible JSON Export
# ---------------------------------------------------------------------------

def _summarize_subset_accuracy(recs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(recs)
    if n == 0:
        return {
            "n_frames": 0, "answered": 0, "avail_pct": 0.0, "pts_sum": 0, "max_pts": 0,
            "avg_pts": 0.0, "accuracy_ratio": 0.0, "final_score_60": 0.0, "wrong_sum": 0,
            "within_1sigma": 0, "within_2sigma": 0, "within_4sigma": 0,
            "med_err_m": None, "p90_err_m": None,
        }
    answered_recs = [r for r in recs if r.get("answered")]
    pts_list = [int(r.get("points", 0)) for r in recs]
    errs = [float(r["err_m"]) for r in answered_recs if r.get("err_m") is not None]
    pts_sum = sum(pts_list)
    acc_ratio = pts_sum / float(10 * n)
    return {
        "n_frames": n,
        "answered": len(answered_recs),
        "avail_pct": round(100.0 * len(answered_recs) / float(n), 2),
        "pts_sum": int(pts_sum),
        "max_pts": int(10 * n),
        "avg_pts": round(pts_sum / float(n), 4),
        "accuracy_ratio": round(acc_ratio, 4),
        "final_score_60": round(60.0 * max(0.0, acc_ratio), 2),
        "wrong_sum": sum(1 for p in pts_list if p == -20),
        "within_1sigma": sum(1 for p in pts_list if p == 10),
        "within_2sigma": sum(1 for p in pts_list if p in (10, 6)),
        "within_4sigma": sum(1 for p in pts_list if p in (10, 6, 3)),
        "med_err_m": round(float(np.median(errs)), 2) if errs else None,
        "p90_err_m": round(float(np.percentile(errs, 90)), 2) if errs else None,
    }


def _summarize_recall(recs: Sequence[Dict[str, Any]]) -> Dict[str, Optional[float]]:
    n = len(recs)
    if n == 0:
        return {}
    out: Dict[str, Optional[float]] = {}
    for k in (1, 4, 16, 28, 32):
        hits = sum(1 for r in recs if r.get("coarse_rank_hit") is not None and int(r["coarse_rank_hit"]) <= k)
        out[f"r_at_{k}"] = round(hits / float(n), 4)
    for k in (1, 4, 16):
        hits = sum(1 for r in recs if r.get("dsmac_rank_hit") is not None and int(r["dsmac_rank_hit"]) <= k)
        out[f"dsmac_r_at_{k}"] = round(hits / float(n), 4)
    return out


def aggregate_config_records(
    cfg_t12: Dict[str, Any],
    recs: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    """Aggregate per-frame records into summary statistics directly consumable by `build_t12_report.py`."""
    n = len(recs)
    acc = _summarize_subset_accuracy(recs)
    recalls = _summarize_recall(recs)

    stage_stats = {k: summarize_dist([r["stage_s"][k] for r in recs]) for k in STAGE_KEYS}
    coarse_vals = [
        r["stage_s"]["prepare"] + r["stage_s"]["caevl"] + r["stage_s"]["flatfield"] + r["stage_s"]["dsmac"] + r["stage_s"]["rerank"]
        for r in recs
    ]
    fine_vals = [
        r["stage_s"]["t11_s1"] + r["stage_s"]["t11_s2"] + r["stage_s"]["b6_stage2e"] + r["stage_s"]["b7_patch_polish"]
        for r in recs
    ]
    coarse_st = summarize_dist(coarse_vals)
    fine_st = summarize_dist(fine_vals)
    tot_st = stage_stats["total"]

    rss_after = [r["memory_mb"]["rss_after_mb"] for r in recs if r["memory_mb"].get("rss_after_mb") is not None]
    vmhwms = [r["memory_mb"]["vmhwm_mb"] for r in recs if r["memory_mb"].get("vmhwm_mb") is not None]
    av_deltas = [r["memory_mb"]["mem_avail_delta_mb"] for r in recs if r["memory_mb"].get("mem_avail_delta_mb") is not None]
    av_afters = [r["memory_mb"]["mem_avail_after_mb"] for r in recs if r["memory_mb"].get("mem_avail_after_mb") is not None]
    mem_totals = [r["memory_mb"]["mem_total_mb"] for r in recs if r["memory_mb"].get("mem_total_mb") is not None]
    cuda_allocs = [r["memory_mb"]["cuda_peak_alloc_mb"] for r in recs if r["memory_mb"].get("cuda_peak_alloc_mb") is not None]
    cuda_res = [r["memory_mb"]["cuda_peak_reserved_mb"] for r in recs if r["memory_mb"].get("cuda_peak_reserved_mb") is not None]

    peak_rss_mb = round(max(rss_after), 2) if rss_after else None
    max_vmhwm_mb = round(max(vmhwms), 2) if vmhwms else peak_rss_mb
    peak_cuda_alloc_mb = round(max(cuda_allocs), 2) if cuda_allocs else 0.0
    peak_cuda_res_mb = round(max(cuda_res), 2) if cuda_res else 0.0
    min_avail_mb = round(min(av_afters), 2) if av_afters else None
    mem_total_mb = round(max(mem_totals), 2) if mem_totals else None
    peak_unified_used_mb = (
        round(mem_total_mb - min_avail_mb, 2)
        if (mem_total_mb is not None and min_avail_mb is not None)
        else (round((max_vmhwm_mb or 0.0) + peak_cuda_res_mb, 2))
    )
    peak_ram_gib = round(peak_unified_used_mb / 1024.0, 3)

    by_band4: Dict[str, Any] = {}
    for b in BANDS_4:
        sub = [r for r in recs if r.get("alt_band") == b]
        sub_acc = _summarize_subset_accuracy(sub)
        sub_tot = summarize_dist([r["stage_s"]["total"] for r in sub])
        sub_dsmac = summarize_dist([r["stage_s"]["dsmac"] for r in sub])
        by_band4[b] = {
            **sub_acc,
            "mean_s": sub_tot["mean"],
            "med_s": sub_tot["median"],
            "p90_s": sub_tot["p90"],
            "p95_s": sub_tot["p95"],
            "max_s": sub_tot["max"],
            "dsmac_mean_s": sub_dsmac["mean"],
            "dsmac_p95_s": sub_dsmac["p95"],
            "dsmac_max_s": sub_dsmac["max"],
            "recall": _summarize_recall(sub),
        }

    opt6_backends: Dict[str, int] = {}
    for r in recs:
        bk = r["opt_info"].get("opt6_backend")
        if bk:
            opt6_backends[str(bk)] = opt6_backends.get(str(bk), 0) + 1

    return {
        "config_id": str(cfg_t12["id"]),
        "config": dict(cfg_t12),
        "n_frames": n,
        # Top-level report-friendly fields (consumed directly by build_t12_report.py Section 6.3 & Fig 08)
        "coarse_mean_s": coarse_st["mean"],
        "fine_mean_s": fine_st["mean"],
        "mean_s": tot_st["mean"],
        "med_s": tot_st["median"],
        "p90_s": tot_st["p90"],
        "p95_s": tot_st["p95"],
        "max_s": tot_st["max"],
        "peak_ram_gib": peak_ram_gib,
        "soft_cuts": 0,
        "hard_rejects": 0,
        "oom_count": int(sum(int(r.get("oom_events", 0)) for r in recs)),
        "wrong_sum": acc["wrong_sum"],
        "avg_pts": acc["avg_pts"],
        "pts_sum": acc["pts_sum"],
        "avail_pct": acc["avail_pct"],
        "med_err_m": acc["med_err_m"],
        "p90_err_m": acc["p90_err_m"],
        # Detailed structured sections
        "accuracy": acc,
        "recall": recalls,
        "latency_s": stage_stats,
        "memory_mb": {
            "peak_rss_mb": peak_rss_mb,
            "mean_rss_mb": round(float(np.mean(rss_after)), 2) if rss_after else None,
            "max_vmhwm_mb": max_vmhwm_mb,
            "peak_mem_avail_delta_mb": round(max(av_deltas), 2) if av_deltas else None,
            "mean_mem_avail_delta_mb": round(float(np.mean(av_deltas)), 2) if av_deltas else None,
            "min_mem_avail_mb": min_avail_mb,
            "peak_unified_used_mb": peak_unified_used_mb,
            "peak_cuda_alloc_mb": peak_cuda_alloc_mb,
            "peak_cuda_reserved_mb": peak_cuda_res_mb,
        },
        "opt_telemetry": {
            "b4_active_frames": sum(1 for r in recs if r["opt_info"].get("b4_active")),
            "b6_rescued_frames": sum(1 for r in recs if str(r.get("stage", "")).startswith("stage2e")),
            "b7_applied_frames": sum(1 for r in recs if r["opt_info"].get("b7_applied")),
            "opt6_backend_counts": opt6_backends,
            "opt7_skipped_zero_templates": sum(int(r["opt_info"].get("opt7_skipped_zero", 0)) for r in recs),
            "opt8_crop_hits": sum(int(r["opt_info"].get("opt8_hits", 0)) for r in recs),
            "opt8_crop_misses": sum(int(r["opt_info"].get("opt8_misses", 0)) for r in recs),
        },
        "by_band4": by_band4,
    }


def compute_paired_opt_comparison(
    before_recs: Sequence[Dict[str, Any]],
    after_recs: Sequence[Dict[str, Any]],
    before_id: str,
    after_id: str,
) -> Dict[str, Any]:
    """Paired before-vs-after latency, RAM, and answer parity audit across matched frames."""
    b_map = {r["filename"]: r for r in before_recs}
    a_map = {r["filename"]: r for r in after_recs}
    common = [fn for fn in b_map if fn in a_map]

    def _pair_slice(fns: Sequence[str]) -> Dict[str, Any]:
        if not fns:
            return {"n_frames": 0}
        b_tot = [b_map[fn]["stage_s"]["total"] for fn in fns]
        a_tot = [a_map[fn]["stage_s"]["total"] for fn in fns]
        stage_delta = {
            k: round(
                float(np.mean([b_map[fn]["stage_s"][k] for fn in fns]))
                - float(np.mean([a_map[fn]["stage_s"][k] for fn in fns])),
                4,
            )
            for k in STAGE_KEYS
        }
        status_exact = sum(1 for fn in fns if bool(b_map[fn]["answered"]) == bool(a_map[fn]["answered"]))
        pos_diffs: List[float] = []
        for fn in fns:
            rb, ra = b_map[fn], a_map[fn]
            if rb["answered"] and ra["answered"] and rb["est_lat"] is not None and ra["est_lat"] is not None:
                pos_diffs.append(ttiers.geodesic_m(rb["est_lat"], rb["est_lon"], ra["est_lat"], ra["est_lon"]))
        pts_b = sum(int(b_map[fn]["points"]) for fn in fns)
        pts_a = sum(int(a_map[fn]["points"]) for fn in fns)
        mean_b = float(np.mean(b_tot))
        mean_a = float(np.mean(a_tot))
        b_cuda = max((b_map[fn]["memory_mb"].get("cuda_peak_alloc_mb") or 0.0) for fn in fns)
        a_cuda = max((a_map[fn]["memory_mb"].get("cuda_peak_alloc_mb") or 0.0) for fn in fns)
        b_rss = max((b_map[fn]["memory_mb"].get("rss_after_mb") or 0.0) for fn in fns)
        a_rss = max((a_map[fn]["memory_mb"].get("rss_after_mb") or 0.0) for fn in fns)
        max_pos_diff = round(max(pos_diffs), 4) if pos_diffs else 0.0
        med_pos_diff = round(float(np.median(pos_diffs)), 4) if pos_diffs else 0.0
        return {
            "n_frames": len(fns),
            "mean_before_s": round(mean_b, 4),
            "mean_after_s": round(mean_a, 4),
            "mean_saved_s": round(mean_b - mean_a, 4),
            "speedup_mean": round(mean_b / max(mean_a, 1e-9), 3),
            "p95_before_s": round(float(np.percentile(b_tot, 95)), 4),
            "p95_after_s": round(float(np.percentile(a_tot, 95)), 4),
            "max_before_s": round(float(np.max(b_tot)), 4),
            "max_after_s": round(float(np.max(a_tot)), 4),
            "stage_mean_saved_s": stage_delta,
            "peak_cuda_alloc_before_mb": round(b_cuda, 2),
            "peak_cuda_alloc_after_mb": round(a_cuda, 2),
            "peak_cuda_alloc_saved_mb": round(b_cuda - a_cuda, 2),
            "peak_rss_before_mb": round(b_rss, 2),
            "peak_rss_after_mb": round(a_rss, 2),
            "peak_rss_saved_mb": round(b_rss - a_rss, 2),
            "answer_status_exact_matches": int(status_exact),
            "answer_status_match_rate": round(status_exact / float(len(fns)), 4),
            "points_before": int(pts_b),
            "points_after": int(pts_a),
            "points_delta": int(pts_a - pts_b),
            "max_pos_diff_m": max_pos_diff,
            "median_pos_diff_m": med_pos_diff,
            "parity_pass": bool(status_exact == len(fns) and max_pos_diff <= 0.5 and pts_a == pts_b),
        }

    hard_fns = [fn for fn in common if b_map[fn].get("split_tag") == "hard"]
    easy_fns = [fn for fn in common if b_map[fn].get("split_tag") == "easy"]
    return {
        "before_id": before_id,
        "after_id": after_id,
        "all": _pair_slice(common),
        "hard": _pair_slice(hard_fns),
        "easy": _pair_slice(easy_fns),
    }


def write_jsonl(path: Path, records: Sequence[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(_safe_json(r), ensure_ascii=True) + "\n")


def update_report_jetson_json(
    out_dir: Path,
    mode: str,
    hw: Dict[str, Any],
    n_frames: int,
    config_summaries: Sequence[Dict[str, Any]],
    extra: Optional[Dict[str, Any]] = None,
) -> Path:
    """Write/update `jetson_results.json` in `out_dir` directly consumable by `build_t12_report.py`."""
    target = out_dir / "jetson_results.json"
    existing: Dict[str, Any] = {}
    if target.exists():
        try:
            existing = json.loads(target.read_text(encoding="utf-8"))
        except Exception:
            existing = {}

    existing["schema_version"] = SCHEMA_VERSION
    existing["hardware"] = hw["hardware_label"]
    existing["hardware_telemetry"] = hw
    existing["updated_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()

    if mode == "full_ladder":
        existing["n_frames"] = int(n_frames)
        for cs in config_summaries:
            existing[str(cs["config_id"])] = cs
    else:
        existing[mode] = {
            "n_frames": int(n_frames),
            "configs": list(config_summaries),
            **(extra or {}),
        }

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(_safe_json(existing), indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    return target


# ---------------------------------------------------------------------------
# CLI & Main Orchestration
# ---------------------------------------------------------------------------

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Uncapped Jetson Orin NX 15W (2-GPU-Core) profiler & ablation runner for sandboxed T12.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    ap.add_argument(
        "--mode",
        choices=("dsmac_sweep", "full_ladder", "opt_ablation"),
        required=True,
        help="Benchmark mode to execute.",
    )
    ap.add_argument("--metadata", type=Path, default=None, help="Path to dataset metadata.csv.")
    ap.add_argument("--images-dir", type=Path, default=None, help="Path to thermal images directory.")
    ap.add_argument("--map-dir", type=Path, default=None, help="Override SD_MAP directory.")
    ap.add_argument("--preprocess-dir", type=Path, default=None, help="Override SD_PREPROCESS directory.")
    ap.add_argument("--models-dir", type=Path, default=None, help="Override SD_MODELS directory.")
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=T12_DIR / "results_jetson",
        help="Output directory for JSON summaries, per-frame JSONL, and jetson_results.json.",
    )
    ap.add_argument("--device", default="auto", help="Torch device for Localiser ('auto', 'cuda', 'cpu').")
    ap.add_argument("--n-frames", type=int, default=100, help="Stratified frame count for dsmac_sweep / full_ladder (0 = all).")
    ap.add_argument("--n-hard", type=int, default=30, help="Hard frame count for opt_ablation.")
    ap.add_argument("--n-easy", type=int, default=30, help="Easy frame count for opt_ablation.")
    ap.add_argument("--hard-list", type=Path, default=None, help="Optional baseline JSONL / JSON / txt identifying hard frames.")
    ap.add_argument("--seed", type=int, default=42, help="Deterministic frame sampling seed.")
    ap.add_argument("--sweep-ks", default="1,3,5,6,9,15", help="Comma-separated B2 template counts for dsmac_sweep.")
    ap.add_argument(
        "--max-disc-px-list",
        default="none",
        help="Comma-separated max_disc_px values for dsmac_sweep (e.g. 'none,2560,3200').",
    )
    ap.add_argument("--dsmac-with-rerank", action="store_true", help="Also run CFOG+RIFT rerank during dsmac_sweep.")
    ap.add_argument("--no-opt7", action="store_true", help="Disable OPT-7 during dsmac_sweep (uses OPT-4).")
    ap.add_argument(
        "--configs",
        default=",".join(LADDER_DEFAULT),
        help="Comma-separated config IDs for full_ladder.",
    )
    ap.add_argument("--c2-best-k", type=int, default=9, help="Selected B2 sweep_k for C2_best and C3..C7.")
    ap.add_argument("--max-disc-px", type=int, default=None, help="Optional max_disc_px cap for C2_best..C7.")
    ap.add_argument("--granular-opts", action="store_true", help="Also isolate OPT-6, OPT-7, OPT-8 individually in opt_ablation.")
    ap.add_argument("--pool", type=int, default=128, help="Coarse candidate pool size before rerank.")
    ap.add_argument("--top-k", type=int, default=28, help="Top-K candidates passed to fine cascade.")
    ap.add_argument("--require-jetson-15w", action="store_true", help="Abort if not running on Jetson Orin in 15W mode.")
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify CLI, telemetry, uncapped policy, config setup, and JSON/JSONL schema locally without loading models or touching Jetson.",
    )
    return ap.parse_args(argv)


def _parse_optional_int_list(raw: str) -> List[Optional[int]]:
    out: List[Optional[int]] = []
    for tok in raw.split(","):
        t = tok.strip().lower()
        if not t or t in ("none", "null", "0"):
            out.append(None)
        else:
            out.append(int(t))
    return out or [None]


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    # Apply environment overrides before any Localiser initialization
    if args.map_dir is not None:
        os.environ["SD_MAP"] = str(args.map_dir)
        settings.MAP_DIR = str(args.map_dir)
    if args.preprocess_dir is not None:
        os.environ["SD_PREPROCESS"] = str(args.preprocess_dir)
        settings.PREPROCESS_DIR = str(args.preprocess_dir)
    if args.models_dir is not None:
        os.environ["SD_MODELS"] = str(args.models_dir)
        settings.MODELS_DIR = str(args.models_dir)
    if args.images_dir is not None:
        os.environ["SD_IMAGES"] = str(args.images_dir)
        settings.IMAGES_DIR = str(args.images_dir)

    uncapped = enforce_uncapped_policy()
    hw = collect_hardware_telemetry()
    print(f"[jetson-prof] hardware: {hw['hardware_label']}", flush=True)
    print(f"[jetson-prof] uncapped policy: {json.dumps(uncapped)}", flush=True)

    if args.require_jetson_15w and not args.dry_run:
        if not hw["is_jetson"]:
            print("ERROR: --require-jetson-15w set, but /etc/nv_tegra_release is absent.", file=sys.stderr)
            return 2
        if hw.get("nvpmodel_mode") != "15W":
            print(f"ERROR: Jetson power mode is {hw.get('nvpmodel_mode')!r}, expected '15W'.", file=sys.stderr)
            return 2

    # Load or synthesize metadata rows
    if args.metadata is not None and args.metadata.exists():
        all_rows = load_metadata_rows(args.metadata)
        meta_label = _neutral_path_str(args.metadata)
    elif args.dry_run:
        default_tune = CRE_DIR / "processed_data" / "devset" / "tune100" / "metadata.csv"
        if default_tune.exists():
            all_rows = load_metadata_rows(default_tune)
            meta_label = _neutral_path_str(default_tune)
        else:
            all_rows = build_synthetic_dryrun_rows(max(args.n_frames, args.n_hard + args.n_easy, 16), seed=args.seed)
            meta_label = "synthetic_dryrun_mock"
    else:
        print("ERROR: --metadata CSV path is required for live execution.", file=sys.stderr)
        return 2

    images_dir = args.images_dir
    if images_dir is None and args.metadata is not None:
        cand_dir = args.metadata.parent / "images"
        images_dir = cand_dir if cand_dir.is_dir() else Path(settings.IMAGES_DIR)
    elif images_dir is None:
        images_dir = Path(settings.IMAGES_DIR)

    # Build frame schedule and config list per mode
    split_source = "stratified_4band"
    if args.mode == "dsmac_sweep":
        n_req = min(12, args.n_frames) if args.dry_run else args.n_frames
        selected_rows = select_stratified_frames(all_rows, n_req, seed=args.seed)
        frame_items: List[Tuple[Dict[str, str], Optional[str]]] = [(r, None) for r in selected_rows]
        sweep_ks = [int(x.strip()) for x in args.sweep_ks.split(",") if x.strip()]
        disc_caps = _parse_optional_int_list(args.max_disc_px_list)
        configs: List[Dict[str, Any]] = []
        for cap in disc_caps:
            for sk in sweep_ks:
                cap_tag = f"_px{cap}" if cap is not None else ""
                cid = f"B2_k{sk}{cap_tag}"
                cfg = tb.make_config(cid, b1_erode=True, b2_sweep_k=sk, b2_max_disc_px=cap)
                cfg["opt_use_opt4_or_7"] = "opt4" if args.no_opt7 else "opt7"
                cfg["opt_use_opt2"] = False
                cfg["opt_use_opt3"] = True
                cfg["opt_use_opt6"] = False
                cfg["opt_use_opt8"] = False
                configs.append(cfg)
    elif args.mode == "full_ladder":
        n_req = min(12, args.n_frames) if args.dry_run else args.n_frames
        selected_rows = select_stratified_frames(all_rows, n_req, seed=args.seed)
        frame_items = [(r, None) for r in selected_rows]
        cfg_ids = [x.strip() for x in args.configs.split(",") if x.strip()]
        configs = build_ladder_configs(cfg_ids, c2_best_k=args.c2_best_k, max_disc_px=args.max_disc_px)
    else:  # opt_ablation
        nh = min(6, args.n_hard) if args.dry_run else args.n_hard
        ne = min(6, args.n_easy) if args.dry_run else args.n_easy
        hard_list = args.hard_list
        if hard_list is None:
            auto_c0 = args.out_dir / "full_ladder_C0_frames.jsonl"
            if auto_c0.exists():
                hard_list = auto_c0
        frame_items_raw, split_source = select_hard_easy_frames(
            all_rows, nh, ne, hard_list_path=hard_list, seed=args.seed,
        )
        frame_items = [(r, tag) for (r, tag) in frame_items_raw]
        configs = build_opt_ablation_configs(
            c2_best_k=args.c2_best_k, max_disc_px=args.max_disc_px, granular=args.granular_opts,
        )

    band_counts = {b: 0 for b in BANDS_4}
    for r, _ in frame_items:
        band_counts[altitude_band(float(sd_query.fnum(r, "alt")))] += 1

    # Initialize Localiser once for live runs (skipped completely on --dry-run)
    loc = None
    if not args.dry_run:
        from sd.localise import Localiser
        t_init = time.perf_counter()
        loc = Localiser(
            preprocess_dir=settings.PREPROCESS_DIR,
            map_dir=settings.MAP_DIR,
            device=args.device,
        )
        # Re-enforce uncapped settings and single-thread BLAS after Localiser init
        enforce_uncapped_policy()
        sd_blas.set_threads(1)
        print(f"[jetson-prof] Localiser ready in {time.perf_counter() - t_init:.2f} s", flush=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_records: List[Dict[str, Any]] = []
    per_cfg_records: Dict[str, List[Dict[str, Any]]] = {}
    config_summaries: List[Dict[str, Any]] = []

    coarse_only = args.mode == "dsmac_sweep"
    run_rerank = bool(args.dsmac_with_rerank) if coarse_only else True

    for cfg_t12 in configs:
        cid = str(cfg_t12["id"])
        cfg_recs: List[Dict[str, Any]] = []
        t_cfg_0 = time.perf_counter()
        for f_idx, (row, stag) in enumerate(frame_items):
            if args.dry_run:
                rec = run_frame_dryrun_mock(
                    row, cfg_t12, frame_idx=f_idx, coarse_only=coarse_only, split_tag=stag,
                )
            else:
                img_path = images_dir / row["filename"]
                rec = run_frame_uncapped(
                    loc, img_path, row, cfg_t12,
                    frame_idx=f_idx, pool=args.pool, top_k=args.top_k,
                    coarse_only=coarse_only, run_rerank=run_rerank, split_tag=stag,
                )
                drop_between_frames(loc)
                gc.collect()
            cfg_recs.append(rec)
            all_records.append(rec)

        per_cfg_records[cid] = cfg_recs
        write_jsonl(args.out_dir / f"{args.mode}_{cid}_frames.jsonl", cfg_recs)
        cs = aggregate_config_records(cfg_t12, cfg_recs)
        config_summaries.append(cs)
        print(
            f"[jetson-prof] {cid:<14} n={cs['n_frames']:>3} "
            f"avg_pts={cs['avg_pts']:.3f} wrong={cs['wrong_sum']} "
            f"mean={cs['mean_s']:.3f}s p95={cs['p95_s']:.3f}s max={cs['max_s']:.3f}s "
            f"dsmac_mean={cs['latency_s']['dsmac']['mean']:.3f}s "
            f"peak_cuda={cs['memory_mb']['peak_cuda_alloc_mb']:.1f}MB "
            f"peak_ram={cs['peak_ram_gib']:.2f}GiB ({time.perf_counter() - t_cfg_0:.2f}s wall)",
            flush=True,
        )

    write_jsonl(args.out_dir / f"{args.mode}_all_frames.jsonl", all_records)

    paired_opt: List[Dict[str, Any]] = []
    if args.mode == "opt_ablation":
        if "C7_no_opts" in per_cfg_records and "C7_opt1_8" in per_cfg_records:
            paired_opt.append(
                compute_paired_opt_comparison(
                    per_cfg_records["C7_no_opts"], per_cfg_records["C7_opt1_8"],
                    "C7_no_opts", "C7_opt1_8",
                )
            )
        if "C7_opt1_5" in per_cfg_records and "C7_opt1_8" in per_cfg_records:
            paired_opt.append(
                compute_paired_opt_comparison(
                    per_cfg_records["C7_opt1_5"], per_cfg_records["C7_opt1_8"],
                    "C7_opt1_5", "C7_opt1_8",
                )
            )

    summary = {
        "schema_version": SCHEMA_VERSION,
        "mode": args.mode,
        "dry_run": bool(args.dry_run),
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "hardware": hw,
        "uncapped_policy": uncapped,
        "dataset": {
            "metadata_csv": meta_label,
            "n_frames": len(frame_items),
            "altitude_band_counts": band_counts,
            "selection_source": split_source,
            "seed": int(args.seed),
        },
        "configs": config_summaries,
        "paired_opt_comparison": paired_opt,
    }

    summary_path = args.out_dir / f"{args.mode}_summary.json"
    summary_path.write_text(json.dumps(_safe_json(summary), indent=2, ensure_ascii=True) + "\n", encoding="utf-8")

    report_json_path = update_report_jetson_json(
        args.out_dir, args.mode, hw, len(frame_items), config_summaries,
        extra={"paired_opt_comparison": paired_opt} if paired_opt else None,
    )
    print(f"[jetson-prof] wrote summary: {_neutral_path_str(summary_path)}", flush=True)
    print(f"[jetson-prof] updated report payload: {_neutral_path_str(report_json_path)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
