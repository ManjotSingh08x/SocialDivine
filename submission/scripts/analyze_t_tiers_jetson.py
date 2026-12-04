#!/usr/bin/env python3
"""Comprehensive Jetson Orin NX latency, Gantt, memory forensics, and accuracy analyzer for T8 / T9 / T10.

Parses harness evaluation directories (serve.stderr.log, results.csv, metadata_used.csv,
runtime_profile.csv, summary.json, optional *_sampler.csv) and produces:
  1. gantt_overall_avg.png       - Average stage-breakdown Gantt for T8, T9, T10
  2. gantt_overall_worst.png     - Exact chronological Gantt of the worst-case frame for T8, T9, T10
  3. gantt_by_alt_avg.png        - Per-altitude-band average stage Gantt for T8, T9, T10
  4. gantt_by_alt_worst.png      - Per-altitude-band worst-case chronological Gantt for T8, T9, T10
  5. memory_timeline_400.png     - Process RSS / Anon / File / Swap, Host MemAvailable, CUDA Peak, I/O & fault forensics
  6. before_vs_after_settings.png - Paired before-vs-after comparison (legacy RAM pyramids vs 10k-safe mmap centred_map)
  7. accuracy_and_cdf.png        - Latency CDFs, accuracy by altitude band, exit-stage attribution, power/energy
  8. forensics_summary.json      - Full quantitative ledger + exact frame/stage locations of any silent memory events

Usage:
  python3 submission/scripts/analyze_t_tiers_jetson.py \
      --t8 /path/to/r42_test_t8 \
      --t9 /path/to/r42_test_t9 \
      --t10 /path/to/r42_test_t10 \
      --legacy /path/to/r42_tune_t9_legacy \
      --new-paired /path/to/r42_tune_t9 \
      --out /path/to/plots_out
"""
from __future__ import annotations

import argparse
import ast
import csv
import glob
import json
import math
import os
import re
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

# ---------------------------------------------------------------------------
# Constants: Altitude bands, stage taxonomy, colors
# ---------------------------------------------------------------------------
ALT_BANDS = [
    ("0-300 m", 0.0, 300.0),
    ("300-1000 m", 300.0, 1000.0),
    ("1000-2000 m", 1000.0, 2000.0),
    (">=2000 m", 2000.0, 1e9),
]
ALT_BAND_NAMES = [b[0] for b in ALT_BANDS]

# Canonical stage groups (plain-English labels, ordered left-to-right for avg Gantt)
STAGE_ORDER = [
    "Prepare & Undistort",
    "Coarse Encode (CAEVL)",
    "Token Search (mmap)",
    "Phase-Corr Rerank",
    "Fine Query Setup",
    "Map Tile Read (Rasterio)",
    "Stage 1 Match (1.0x)",
    "Stage 2 Up 1.5x (T8)",
    "Stage 2a Zoom 0.65x",
    "Stage 2b Tail Ranks",
    "Stage 2c/2d 4-Corner",
    "3D Pose + Verify/Polish",
    "Python / Overhead",
]

STAGE_COLORS = {
    "Prepare & Undistort":      "#6C7A89",
    "Coarse Encode (CAEVL)":    "#2B5C8F",
    "Token Search (mmap)":      "#4E89AE",
    "Phase-Corr Rerank":        "#76B7B2",
    "Fine Query Setup":         "#B07AA1",
    "Map Tile Read (Rasterio)": "#F28E2B",
    "Stage 1 Match (1.0x)":     "#59A14F",
    "Stage 2 Up 1.5x (T8)":     "#EDC948",
    "Stage 2a Zoom 0.65x":      "#E15759",
    "Stage 2b Tail Ranks":      "#FF9DA7",
    "Stage 2c/2d 4-Corner":     "#9C755F",
    "3D Pose + Verify/Polish":  "#1F77B4",
    "Python / Overhead":        "#D3D3D3",
}

RAW_TO_GROUP = {
    "prepare":          "Prepare & Undistort",
    "encode":           "Coarse Encode (CAEVL)",
    "search":           "Token Search (mmap)",
    "dsmac":            "Phase-Corr Rerank",
    "rerank":           "Phase-Corr Rerank",
    "t_modes":          "Fine Query Setup",
    "t_qprep":          "Fine Query Setup",
    "t_render":         "Map Tile Read (Rasterio)",
    "t_render_quad":    "Map Tile Read (Rasterio)",
    "render":           "Map Tile Read (Rasterio)",
    "t_s1":             "Stage 1 Match (1.0x)",
    "m2":               "Stage 1 Match (1.0x)",
    "m1":               "Stage 1 Match (1.0x)",
    "t_s2_up15_ff":     "Stage 2 Up 1.5x (T8)",
    "up":               "Stage 2 Up 1.5x (T8)",
    "t_s2a_blur":       "Stage 2a Zoom 0.65x",
    "t_s2b_tail":       "Stage 2b Tail Ranks",
    "t_s2c_quad":       "Stage 2c/2d 4-Corner",
    "t_s2d_quad":       "Stage 2c/2d 4-Corner",
    "t_pnp1":           "3D Pose + Verify/Polish",
    "t_rc_verify":      "3D Pose + Verify/Polish",
    "t_rc_veto":        "3D Pose + Verify/Polish",
    "t_rc_polish15":    "3D Pose + Verify/Polish",
    "t_rc_polish20":    "3D Pose + Verify/Polish",
    "pnp":              "3D Pose + Verify/Polish",
    "veto":             "3D Pose + Verify/Polish",
    "refit":            "3D Pose + Verify/Polish",
}

TIER_COLORS = {
    "T8": "#2B8CBE",
    "T9": "#2CA25F",
    "T10": "#D95F02",
    "T11": "#7570B3",
}

FRAME_RE = re.compile(r"^(\S+\.png): (match|no_match) ([0-9.]+)s (\{.*\})\s*$")
HOSTMEM_RE = re.compile(r"^\[hostmem\] after (\S+\.png) (\{.*\})\s*$")
STALL_RE = re.compile(r"^\[diag\] stall (\{.*\})\s*$")
NVMAP_RE = re.compile(r"(NvMap|ENOMEM|OutOfMemory|CUDA error|out of memory|cudaMalloc|error 12)", re.I)


def alt_band(alt_m: float) -> str:
    for name, lo, hi in ALT_BANDS:
        if lo <= alt_m < hi:
            return name
    return ">=2000 m"


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


def score_frame(status: str, err_m: float | None, alt_m: float, cam_fx: float) -> tuple[int, float, bool]:
    """Official endterm/e2e/score.py scoring rule."""
    sigma = math.hypot(8.0, 3.0 * max(alt_m, 100.0) / max(cam_fx, 1.0))
    if status != "match" or err_m is None or not math.isfinite(err_m):
        return 0, sigma, False
    if err_m <= 1.0 * sigma:
        return 10, sigma, False
    if err_m <= 2.0 * sigma:
        return 6, sigma, False
    if err_m <= 4.0 * sigma:
        return 3, sigma, False
    if err_m <= 8.0 * sigma:
        return 0, sigma, False
    return -20, sigma, True


def safe_literal_eval(s: str) -> dict:
    # Replace bare nan / inf / -inf tokens safely before literal_eval
    cleaned = re.sub(r"(?<![A-Za-z0-9_])(-?inf|nan)(?![A-Za-z0-9_])", "None", s)
    return ast.literal_eval(cleaned)


def parse_run(run_dir: str, label: str) -> dict:
    """Load all logs, CSVs, and telemetry from a harness run directory."""
    rdir = Path(run_dir)
    out: dict = {
        "label": label,
        "run_dir": str(rdir),
        "summary": {},
        "frames": [],
        "raw_nvmap_lines": [],
        "raw_stall_lines": [],
        "raw_warning_lines": [],
        "hostmem_events": [],
        "sampler": [],
    }

    # 1. summary.json
    sum_p = rdir / "summary.json"
    if sum_p.exists():
        out["summary"] = json.loads(sum_p.read_text())

    # 2. metadata_used.csv
    meta_map = {}
    meta_p = rdir / "metadata_used.csv"
    if meta_p.exists():
        with meta_p.open() as f:
            for row in csv.DictReader(f):
                meta_map[row["filename"]] = row

    # 3. results.csv
    res_map = {}
    res_p = rdir / "results.csv"
    if res_p.exists():
        with res_p.open() as f:
            for row in csv.DictReader(f):
                res_map[row["filename"]] = row

    # 4. runtime_profile.csv
    prof_map = {}
    prof_p = rdir / "runtime_profile.csv"
    if prof_p.exists():
        with prof_p.open() as f:
            for row in csv.DictReader(f):
                prof_map[row["filename"]] = row

    # 5. serve.stderr.log
    stderr_p = rdir / "serve.stderr.log"
    frame_info_map = {}
    frame_order = []
    last_seen_frame = "<boot>"
    if stderr_p.exists():
        with stderr_p.open(errors="replace") as f:
            for lineno, raw_line in enumerate(f, 1):
                line = raw_line.rstrip("\r\n")
                m = FRAME_RE.match(line)
                if m:
                    fname, status, secs, dict_s = m.group(1), m.group(2), float(m.group(3)), m.group(4)
                    try:
                        info = safe_literal_eval(dict_s)
                    except Exception:
                        info = {}
                    frame_info_map[fname] = {
                        "stderr_status": status,
                        "stderr_s": secs,
                        "info": info,
                    }
                    frame_order.append(fname)
                    last_seen_frame = fname
                    continue
                hm = HOSTMEM_RE.match(line)
                if hm:
                    try:
                        d = safe_literal_eval(hm.group(2))
                    except Exception:
                        d = {"raw": hm.group(2)}
                    out["hostmem_events"].append({"frame": hm.group(1), "line": lineno, "detail": d})
                    continue
                sm = STALL_RE.match(line)
                if sm:
                    try:
                        d = safe_literal_eval(sm.group(1))
                    except Exception:
                        d = {"raw": sm.group(1)}
                    out["raw_stall_lines"].append({"after_frame": last_seen_frame, "line": lineno, "detail": d})
                    continue
                if NVMAP_RE.search(line) and not line.startswith("["):
                    out["raw_nvmap_lines"].append({"after_frame": last_seen_frame, "line": lineno, "text": line[:200]})
                elif "WARNING:" in line or "Traceback" in line or "RESTART" in line or "exiting for a fresh worker" in line:
                    out["raw_warning_lines"].append({"after_frame": last_seen_frame, "line": lineno, "text": line[:200]})

    # 6. Sampler CSV (optional)
    sampler_files = sorted(glob.glob(str(rdir / "*sampler*.csv")))
    if sampler_files:
        with open(sampler_files[0]) as f:
            for row in csv.DictReader(f):
                parsed = {}
                for k, v in row.items():
                    try:
                        parsed[k] = float(v)
                    except (ValueError, TypeError):
                        parsed[k] = v
                out["sampler"].append(parsed)

    # Assemble unified per-frame records in evaluation order
    ordered_names = list(res_map.keys()) if res_map else frame_order
    for idx, fname in enumerate(ordered_names):
        meta = meta_map.get(fname, {})
        res = res_map.get(fname, {})
        prof = prof_map.get(fname, {})
        srec = frame_info_map.get(fname, {})
        info = srec.get("info", {})
        diag = info.get("diag", {}) if isinstance(info.get("diag"), dict) else {}
        tinfo = info.get("t", {}) if isinstance(info.get("t"), dict) else {}

        alt_m = float(meta["alt"]) if meta.get("alt") else float("nan")
        cam_fx = float(meta["cam_fx"]) if meta.get("cam_fx") else 202.4
        band = alt_band(alt_m) if math.isfinite(alt_m) else "unknown"

        status = res.get("status", srec.get("stderr_status", "no_match"))
        err_m = None
        if status == "match" and res.get("lat") and meta.get("lat_gtruth"):
            try:
                err_m = haversine_m(
                    float(res["lat"]), float(res["lon"]),
                    float(meta["lat_gtruth"]), float(meta["lon_gtruth"]),
                )
            except Exception:
                err_m = None
        pts, sigma_m, is_wrong = score_frame(status, err_m, alt_m if math.isfinite(alt_m) else 500.0, cam_fx)

        wall_s = float(prof["seconds"]) if prof.get("seconds") else float(srec.get("stderr_s", 0.0))
        stderr_s = float(srec.get("stderr_s", wall_s))

        # Parse chronological timeline intervals from info["tl"]
        raw_tl = info.get("tl", []) or []
        intervals = []
        stage_sums = {k: 0.0 for k in STAGE_ORDER}
        for item in raw_tl:
            if not isinstance(item, (list, tuple)) or len(item) != 3:
                continue
            sname, a, b = item[0], float(item[1]), float(item[2])
            if sname == "start":
                continue
            dt = max(0.0, b - a)
            grp = RAW_TO_GROUP.get(sname, "Python / Overhead")
            intervals.append((grp, sname, a, b))
            stage_sums[grp] += dt

        attributed = sum(v for k, v in stage_sums.items() if k != "Python / Overhead")
        overhead = max(0.0, stderr_s - attributed)
        stage_sums["Python / Overhead"] += overhead

        # Memory & silent-failure fields
        vm_dict = diag.get("vm", {}) if isinstance(diag.get("vm"), dict) else {}
        host_mb = diag.get("host_mb", {}) if isinstance(diag.get("host_mb"), dict) else {}
        slow_reads = diag.get("slow_reads", []) or []
        stalls = diag.get("stalls", []) or []
        stderr_ev = diag.get("stderr", []) or []
        seg_at = diag.get("seg_at", []) or []

        # Detect any NvMap / ENOMEM in per-frame captured stderr tee
        frame_nvmap = [ev for ev in stderr_ev if NVMAP_RE.search(str(ev[1]))]
        # Detect any retry stages from seg_at (stage, t, new_segs, retries)
        retry_stages = [(x[0], x[1], x[3]) for x in seg_at if len(x) >= 4 and x[3] > 0]

        rec = {
            "idx": idx,
            "filename": fname,
            "alt_m": alt_m,
            "band": band,
            "lat_sc": float(meta["lat_sc"]) if meta.get("lat_sc") else None,
            "lon_sc": float(meta["lon_sc"]) if meta.get("lon_sc") else None,
            "lat_gtruth": float(meta["lat_gtruth"]) if meta.get("lat_gtruth") else None,
            "lon_gtruth": float(meta["lon_gtruth"]) if meta.get("lon_gtruth") else None,
            "cam_fx": cam_fx,
            "yaw": float(meta["yaw"]) if meta.get("yaw") else None,
            "pitch": float(meta["pitch"]) if meta.get("pitch") else None,
            "roll": float(meta["roll"]) if meta.get("roll") else None,
            "status": status,
            "est_lat": float(res["lat"]) if res.get("lat") else None,
            "est_lon": float(res["lon"]) if res.get("lon") else None,
            "confidence": float(res["confidence"]) if res.get("confidence") else None,
            "err_m": err_m,
            "sigma_m": sigma_m,
            "points": pts,
            "wrong": is_wrong,
            "wall_s": wall_s,
            "stderr_s": stderr_s,
            "stage_exit": tinfo.get("stage", info.get("by", "rejected" if status != "match" else "match")),
            "tier_used": tinfo.get("tier", label.lower()),
            "fast_fallback": tinfo.get("fast"),
            "dem_active": tinfo.get("dem_active"),
            "dem_reason": tinfo.get("dem_reason"),
            "inliers": tinfo.get("inliers", 0),
            "reproj_px": tinfo.get("reproj_px"),
            "refused": tinfo.get("refused"),
            "hard_deadline": bool(info.get("hard_deadline", False)),
            "blocked_by_prev": bool(info.get("blocked_by_previous", False)),
            "raw_tl": raw_tl,
            "intervals": intervals,
            "stage_sums": stage_sums,
            # Harness runtime_profile
            "prof_mem_peak_mib": float(prof["mem_peak_mib"]) if prof.get("mem_peak_mib") else None,
            "power_mean_w": float(prof["power_mean_w"]) if prof.get("power_mean_w") else None,
            "power_peak_w": float(prof["power_peak_w"]) if prof.get("power_peak_w") else None,
            "energy_j": float(prof["energy_j"]) if prof.get("energy_j") else None,
            # Process / CUDA / Kernel diag
            "vmrss_mib": diag.get("vmrss"),
            "rssanon_mib": diag.get("rssanon"),
            "rssfile_mib": diag.get("rssfile"),
            "vmswap_mib": diag.get("vmswap"),
            "threads": diag.get("threads"),
            "mem_avail_mib": host_mb.get("MemAvailable"),
            "mem_free_mib": host_mb.get("MemFree"),
            "cached_mib": host_mb.get("Cached"),
            "cuda_alloc_mb": diag.get("alloc_mb"),
            "cuda_res_mb": diag.get("reserved_mb"),
            "cuda_peak_mb": diag.get("peak_mb"),
            "cuda_peak_res_mb": diag.get("peak_res_mb"),
            "alloc_retries": int(diag.get("alloc_retries", 0) or 0),
            "ooms": int(diag.get("ooms", 0) or 0),
            "cudamalloc": int(diag.get("cudamalloc", 0) or 0),
            "gdal_mb": diag.get("gdal_mb"),
            "reads": int(diag.get("reads", 0) or 0),
            "read_s": float(diag.get("read_s", 0.0) or 0.0),
            "slow_reads": slow_reads,
            "stalls": stalls,
            "frame_nvmap": frame_nvmap,
            "retry_stages": retry_stages,
            "vm_deltas": vm_dict,
        }
        out["frames"].append(rec)

    return out


# ---------------------------------------------------------------------------
# Quantitative aggregation & silent-failure forensics
# ---------------------------------------------------------------------------
def quantiles(vals: list[float]) -> dict:
    v = sorted(x for x in vals if x is not None and math.isfinite(x))
    if not v:
        return {"n": 0, "mean": None, "median": None, "p90": None, "p95": None, "max": None, "min": None}
    n = len(v)
    return {
        "n": n,
        "mean": round(float(np.mean(v)), 3),
        "median": round(float(np.median(v)), 3),
        "p90": round(float(np.percentile(v, 90)), 3),
        "p95": round(float(np.percentile(v, 95)), 3),
        "max": round(float(v[-1]), 3),
        "min": round(float(v[0]), 3),
    }


def summarize_run(run: dict) -> dict:
    frames = run["frames"]
    n = len(frames)
    wall = [f["wall_s"] for f in frames]
    matched = [f for f in frames if f["status"] == "match"]
    wrongs = [f for f in frames if f["wrong"]]
    errs = [f["err_m"] for f in matched if f["err_m"] is not None]
    total_pts = sum(f["points"] for f in frames)
    acc = total_pts / (10.0 * n) if n else 0.0
    score60 = 60.0 * acc

    # Stage mean durations (overall)
    stage_means = {
        s: round(float(np.mean([f["stage_sums"][s] for f in frames])), 3) if n else 0.0
        for s in STAGE_ORDER
    }

    # Worst-case overall frame
    worst = max(frames, key=lambda f: f["wall_s"]) if frames else None

    # Per-altitude breakdown
    by_alt = {}
    for band in ALT_BAND_NAMES:
        bf = [f for f in frames if f["band"] == band]
        bn = len(bf)
        b_match = [f for f in bf if f["status"] == "match"]
        b_wrong = [f for f in bf if f["wrong"]]
        b_errs = [f["err_m"] for f in b_match if f["err_m"] is not None]
        b_pts = sum(f["points"] for f in bf)
        b_worst = max(bf, key=lambda f: f["wall_s"]) if bf else None
        by_alt[band] = {
            "n": bn,
            "matched": len(b_match),
            "availability": round(len(b_match) / bn, 4) if bn else 0.0,
            "wrong": len(b_wrong),
            "points": b_pts,
            "score60": round(60.0 * b_pts / (10.0 * bn), 2) if bn else 0.0,
            "med_err_m": round(float(np.median(b_errs)), 2) if b_errs else None,
            "p90_err_m": round(float(np.percentile(b_errs, 90)), 2) if b_errs else None,
            "latency": quantiles([f["wall_s"] for f in bf]),
            "stage_means": {
                s: round(float(np.mean([f["stage_sums"][s] for f in bf])), 3) if bn else 0.0
                for s in STAGE_ORDER
            },
            "worst_frame": {
                "filename": b_worst["filename"],
                "wall_s": round(b_worst["wall_s"], 3),
                "alt_m": round(b_worst["alt_m"], 1),
                "status": b_worst["status"],
                "stage_exit": b_worst["stage_exit"],
                "refused": b_worst["refused"],
                "hard_deadline": b_worst["hard_deadline"],
            } if b_worst else None,
        }

    # Memory & silent-failure forensics
    vmrss = [f["vmrss_mib"] for f in frames if f["vmrss_mib"] is not None]
    rssanon = [f["rssanon_mib"] for f in frames if f["rssanon_mib"] is not None]
    rssfile = [f["rssfile_mib"] for f in frames if f["rssfile_mib"] is not None]
    vmswap = [f["vmswap_mib"] for f in frames if f["vmswap_mib"] is not None]
    memavail = [f["mem_avail_mib"] for f in frames if f["mem_avail_mib"] is not None]
    cuda_peak = [f["cuda_peak_res_mb"] for f in frames if f["cuda_peak_res_mb"] is not None]
    cuda_alloc = [f["cuda_alloc_mb"] for f in frames if f["cuda_alloc_mb"] is not None]

    # Linear RSS slope (MiB per 100 frames) after 10-frame warmup
    rss_slope_per_100 = None
    if len(vmrss) >= 20:
        x = np.arange(10, len(vmrss), dtype=float)
        y = np.array(vmrss[10:], dtype=float)
        slope = float(np.polyfit(x, y, 1)[0])
        rss_slope_per_100 = round(slope * 100.0, 2)

    # Silent-error event ledger (pinpoint exact frame, altitude, and stage!)
    events = {
        "nvmap_or_enomem": [],
        "cuda_ooms": [],
        "cuda_alloc_retries": [],
        "swap_nonzero_frames": [],
        "slow_reads": [],
        "watchdog_stalls": [],
        "budget_refused": [],
        "hard_deadlines": [],
        "fast_fallbacks": [],
        "direct_reclaim_or_compaction": [],
        "dem_inactive_frames": [],
    }
    for f in frames:
        base = {"idx": f["idx"], "filename": f["filename"], "alt_m": round(f["alt_m"], 1),
                "band": f["band"], "wall_s": round(f["wall_s"], 2), "stage_exit": f["stage_exit"]}
        if f["frame_nvmap"]:
            events["nvmap_or_enomem"].append({**base, "lines": f["frame_nvmap"]})
        if f["ooms"] > 0:
            events["cuda_ooms"].append({**base, "ooms": f["ooms"]})
        if f["alloc_retries"] > 0:
            events["cuda_alloc_retries"].append({**base, "retries": f["alloc_retries"], "stages": f["retry_stages"]})
        if (f["vmswap_mib"] or 0) > 0:
            events["swap_nonzero_frames"].append({**base, "vmswap_mib": f["vmswap_mib"]})
        if f["slow_reads"]:
            events["slow_reads"].append({**base, "count": len(f["slow_reads"]), "details": f["slow_reads"][:5]})
        if f["stalls"]:
            events["watchdog_stalls"].append({**base, "stalls": f["stalls"]})
        if f["refused"]:
            events["budget_refused"].append({**base, "refused": f["refused"]})
        if f["hard_deadline"]:
            events["hard_deadlines"].append({**base, "blocked_by_prev": f["blocked_by_prev"]})
        if f["fast_fallback"]:
            events["fast_fallbacks"].append({**base, "fast": f["fast_fallback"]})
        vm = f["vm_deltas"]
        if any(vm.get(k, 0) > 0 for k in ("allocstall_normal", "allocstall_movable", "pgscan_direct", "compact_stall", "pswpin", "pswpout")):
            events["direct_reclaim_or_compaction"].append({
                **base,
                "vm": {k: vm[k] for k in ("allocstall_normal", "allocstall_movable", "pgscan_direct",
                                          "compact_stall", "pswpin", "pswpout") if vm.get(k, 0) > 0},
            })
        if f["dem_active"] is False:
            events["dem_inactive_frames"].append({**base, "reason": f["dem_reason"]})

    # Also summarize kernel/raw stderr counts
    sum_json = run.get("summary", {})
    startups = sum_json.get("startups_s", [])
    profile = sum_json.get("profile", {})

    return {
        "label": run["label"],
        "n_frames": n,
        "boot_s": round(float(startups[0]), 2) if startups else None,
        "restarts": sum_json.get("restarts", 0),
        "crashes": sum_json.get("crashes", 0),
        "late": sum_json.get("late", 0),
        "timeouts": sum_json.get("timeouts", 0),
        "matched": len(matched),
        "availability": round(len(matched) / n, 4) if n else 0.0,
        "wrong": len(wrongs),
        "wrong_frames": [{"filename": f["filename"], "alt_m": round(f["alt_m"], 1), "err_m": round(f["err_m"], 1),
                          "stage_exit": f["stage_exit"]} for f in wrongs],
        "total_points": total_pts,
        "score60": round(score60, 2),
        "med_err_m": round(float(np.median(errs)), 2) if errs else None,
        "p90_err_m": round(float(np.percentile(errs, 90)), 2) if errs else None,
        "latency": quantiles(wall),
        "read_s": quantiles([f["read_s"] for f in frames]),
        "power_mean_w": quantiles([f["power_mean_w"] for f in frames if f["power_mean_w"] is not None]),
        "energy_total_j": profile.get("energy_total_j"),
        "prof_mem_peak_mib": profile.get("mem_peak_mib"),
        "stage_means": stage_means,
        "exit_stage_counts": dict(Counter(f["stage_exit"] for f in frames)),
        "worst_frame": {
            "filename": worst["filename"],
            "wall_s": round(worst["wall_s"], 3),
            "alt_m": round(worst["alt_m"], 1),
            "band": worst["band"],
            "status": worst["status"],
            "stage_exit": worst["stage_exit"],
            "refused": worst["refused"],
            "hard_deadline": worst["hard_deadline"],
        } if worst else None,
        "by_altitude": by_alt,
        "memory": {
            "vmrss_mib": quantiles(vmrss),
            "rssanon_mib": quantiles(rssanon),
            "rssfile_mib": quantiles(rssfile),
            "vmswap_mib": quantiles(vmswap),
            "mem_avail_mib": quantiles(memavail),
            "cuda_peak_res_mb": quantiles(cuda_peak),
            "cuda_alloc_mb": quantiles(cuda_alloc),
            "rss_slope_mib_per_100_frames": rss_slope_per_100,
            "hostmem_cleanups": len(run["hostmem_events"]),
        },
        "silent_errors": {
            "counts": {k: len(v) for k, v in events.items()},
            "total_alloc_retries": sum(f["alloc_retries"] for f in frames),
            "total_ooms": sum(f["ooms"] for f in frames),
            "total_slow_reads": sum(len(f["slow_reads"]) for f in frames),
            "raw_nvmap_stderr_lines": len(run["raw_nvmap_lines"]),
            "raw_stall_stderr_lines": len(run["raw_stall_lines"]),
            "events": events,
            "raw_nvmap_samples": run["raw_nvmap_lines"][:10],
            "raw_warning_samples": run["raw_warning_lines"][:10],
        },
    }


def paired_bootstrap_ci(run_a: dict, run_b: dict, n_boot: int = 5000, seed: int = 42) -> dict:
    """Paired bootstrap 95% CI for (B - A) on score/60 and mean latency."""
    fa = {f["filename"]: f for f in run_a["frames"]}
    fb = {f["filename"]: f for f in run_b["frames"]}
    common = sorted(set(fa) & set(fb))
    if not common:
        return {}
    rng = np.random.default_rng(seed)
    pa = np.array([fa[k]["points"] for k in common], dtype=float)
    pb = np.array([fb[k]["points"] for k in common], dtype=float)
    la = np.array([fa[k]["wall_s"] for k in common], dtype=float)
    lb = np.array([fb[k]["wall_s"] for k in common], dtype=float)
    n = len(common)
    idx = rng.integers(0, n, size=(n_boot, n))
    d_score60 = 6.0 * (pb[idx].mean(axis=1) - pa[idx].mean(axis=1))
    d_lat = lb[idx].mean(axis=1) - la[idx].mean(axis=1)
    return {
        "n_common": n,
        "delta_score60": round(float(6.0 * (pb.mean() - pa.mean())), 2),
        "delta_score60_ci95": [round(float(np.percentile(d_score60, 2.5)), 2),
                               round(float(np.percentile(d_score60, 97.5)), 2)],
        "p_b_gt_a_score": round(float(np.mean(d_score60 > 0)), 4),
        "delta_lat_s": round(float(lb.mean() - la.mean()), 3),
        "delta_lat_s_ci95": [round(float(np.percentile(d_lat, 2.5)), 3),
                             round(float(np.percentile(d_lat, 97.5)), 3)],
    }


# ---------------------------------------------------------------------------
# Plotting utilities
# ---------------------------------------------------------------------------
def _style():
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 8.5,
        "figure.facecolor": "white",
        "axes.facecolor": "#FAFAFA",
        "axes.grid": True,
        "grid.alpha": 0.35,
        "grid.linestyle": "--",
    })


def _active_stages(stage_dicts: list[dict[str, float]], thresh: float = 0.015) -> list[str]:
    return [s for s in STAGE_ORDER if any(d.get(s, 0.0) >= thresh for d in stage_dicts)]


def _draw_stacked_gantt_row(ax, y: float, stage_means: dict[str, float], height: float = 0.56,
                            right_label: str | None = None, annotate_min_s: float = 0.55):
    left = 0.0
    for s in STAGE_ORDER:
        w = stage_means.get(s, 0.0)
        if w <= 1e-4:
            continue
        ax.barh(y, w, left=left, height=height, color=STAGE_COLORS[s], edgecolor="white", linewidth=0.5)
        if w >= annotate_min_s:
            ax.text(left + w / 2.0, y, f"{w:.2f}s", ha="center", va="center",
                    fontsize=7.8, color="white" if s not in ("Stage 2 Up 1.5x (T8)", "Python / Overhead", "Stage 2b Tail Ranks") else "#111111",
                    fontweight="bold")
        left += w
    if right_label:
        ax.text(left + 0.12, y, right_label, ha="left", va="center", fontsize=8.8, fontweight="bold", color="#222222")
    return left


def _draw_chronological_gantt_row(ax, y: float, frame: dict, height: float = 0.56, right_label: str | None = None):
    intervals = frame["intervals"]
    max_t = frame["wall_s"]
    # Draw subtle background bar spanning [0, wall_s] for Python/Overhead gaps
    ax.barh(y, max_t, left=0.0, height=height, color=STAGE_COLORS["Python / Overhead"],
            edgecolor="#BBBBBB", linewidth=0.5, zorder=1)
    for grp, _raw, a, b in intervals:
        w = max(0.01, b - a)
        ax.barh(y, w, left=a, height=height, color=STAGE_COLORS[grp],
                edgecolor="white", linewidth=0.25, zorder=2)
    # Mark slow reads if any
    if frame["slow_reads"]:
        ax.scatter([max_t], [y], marker="v", s=45, color="#D62728", zorder=5)
    if right_label:
        ax.text(max_t + 0.25, y, right_label, ha="left", va="center", fontsize=8.3, fontweight="bold", color="#222222")
    return max_t


def _legend_handles(stages: list[str]):
    return [mpatches.Patch(color=STAGE_COLORS[s], label=s) for s in stages]


# 1. Overall Average Gantt
def plot_gantt_overall_avg(runs: list[dict], summaries: list[dict], out_path: Path):
    _style()
    fig, ax = plt.subplots(figsize=(13.5, 4.8), dpi=180)
    used_stages = _active_stages([s["stage_means"] for s in summaries])

    y_pos = np.arange(len(runs))[::-1]
    xmax = 0.0
    for y, run, sm in zip(y_pos, runs, summaries):
        lat = sm["latency"]
        lbl = f"mean {lat['mean']:.2f}s  (p50 {lat['median']:.2f}s | p95 {lat['p95']:.2f}s | max {lat['max']:.2f}s)"
        end = _draw_stacked_gantt_row(ax, y, sm["stage_means"], height=0.54, right_label=lbl, annotate_min_s=0.45)
        xmax = max(xmax, end)

    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{r['label']}\n(n={s['n_frames']}, {s['score60']:.1f}/60)" for r, s in zip(runs, summaries)],
                       fontweight="bold")
    ax.set_xlabel("Average Frame Latency Breakdown (seconds on Jetson Orin NX 15W, 10,000 km²-safe mmap)")
    ax.set_title("Overall Average Latency Gantt Chart — T8 vs T9 vs T10 (rand42_test400)")
    ax.set_xlim(0, max(xmax * 1.48, 8.0))
    ax.legend(handles=_legend_handles(used_stages), loc="upper center", bbox_to_anchor=(0.5, -0.18),
              ncol=4, frameon=True, facecolor="white")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


# 2. Overall Worst-Case Chronological Gantt
def plot_gantt_overall_worst(runs: list[dict], summaries: list[dict], out_path: Path):
    _style()
    fig, ax = plt.subplots(figsize=(14.5, 5.2), dpi=180)
    worst_frames = [max(r["frames"], key=lambda f: f["wall_s"]) for r in runs]
    used_stages = _active_stages([f["stage_sums"] for f in worst_frames], thresh=0.005)
    if "Python / Overhead" not in used_stages:
        used_stages.append("Python / Overhead")

    y_pos = np.arange(len(runs))[::-1]
    xmax = 0.0
    for y, run, wf in zip(y_pos, runs, worst_frames):
        ref_tag = f" | budget:{wf['refused']}" if wf["refused"] else ""
        dl_tag = " | HARD DEADLINE" if wf["hard_deadline"] else ""
        lbl = f"{wf['wall_s']:.2f}s  [{wf['filename'][:10]}… | {wf['alt_m']:.0f}m | {wf['status']} ({wf['stage_exit']}){ref_tag}{dl_tag}]"
        end = _draw_chronological_gantt_row(ax, y, wf, height=0.54, right_label=lbl)
        xmax = max(xmax, end)

    ax.axvline(29.0, color="#E67E22", linestyle="--", linewidth=1.3, label="Soft deadline (29.0 s)")
    ax.axvline(30.0, color="#C0392B", linestyle="-", linewidth=1.5, label="Hard deadline (30.0 s)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{r['label']}\nWorst Frame" for r in runs], fontweight="bold")
    ax.set_xlabel("True Chronological Wall-Clock Time Inside Slowest Frame (seconds on Jetson Orin NX 15W)")
    ax.set_title("Overall Worst-Case Frame Chronological Gantt Chart — T8 vs T9 vs T10")
    ax.set_xlim(0, max(31.5, xmax * 1.45))

    handles = _legend_handles(used_stages)
    handles.append(plt.Line2D([0], [0], color="#E67E22", linestyle="--", lw=1.3, label="Soft deadline (29 s)"))
    handles.append(plt.Line2D([0], [0], color="#C0392B", linestyle="-", lw=1.5, label="Hard deadline (30 s)"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=4, frameon=True, facecolor="white")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


# 3. Per-Altitude Average Gantt (4 panels)
def plot_gantt_by_alt_avg(runs: list[dict], summaries: list[dict], out_path: Path):
    _style()
    fig, axes = plt.subplots(2, 2, figsize=(16.0, 9.2), dpi=180)
    axes = axes.flatten()
    all_stage_dicts = [s["by_altitude"][b]["stage_means"] for s in summaries for b in ALT_BAND_NAMES]
    used_stages = _active_stages(all_stage_dicts)

    global_max = max(
        (s["by_altitude"][b]["latency"]["mean"] or 0.0)
        for s in summaries for b in ALT_BAND_NAMES
    )
    xlim = max(global_max * 1.55, 8.0)

    for ax, band in zip(axes, ALT_BAND_NAMES):
        y_pos = np.arange(len(runs))[::-1]
        n_band = summaries[0]["by_altitude"][band]["n"]
        for y, run, sm in zip(y_pos, runs, summaries):
            bs = sm["by_altitude"][band]
            lat = bs["latency"]
            lbl = f"{lat['mean']:.2f}s (p95 {lat['p95']:.2f}s | {bs['availability']*100:.0f}% avail)"
            _draw_stacked_gantt_row(ax, y, bs["stage_means"], height=0.54, right_label=lbl, annotate_min_s=0.55)
        ax.set_yticks(y_pos)
        ax.set_yticklabels([r["label"] for r in runs], fontweight="bold")
        ax.set_xlim(0, xlim)
        ax.set_xlabel("Mean Stage Time (s)")
        ax.set_title(f"Altitude Band: {band}  (n = {n_band} frames)")

    fig.suptitle("Per-Altitude Average Latency Gantt Charts — T8 vs T9 vs T10 (Jetson Orin NX 15W)",
                 fontsize=13.5, fontweight="bold", y=0.99)
    fig.legend(handles=_legend_handles(used_stages), loc="lower center", bbox_to_anchor=(0.5, -0.02),
               ncol=5, frameon=True, facecolor="white")
    fig.tight_layout(rect=[0, 0.06, 1, 0.96])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


# 4. Per-Altitude Worst-Case Chronological Gantt (4 panels)
def plot_gantt_by_alt_worst(runs: list[dict], summaries: list[dict], out_path: Path):
    _style()
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 9.6), dpi=180)
    axes = axes.flatten()

    worst_map = {}
    used_dicts = []
    for band in ALT_BAND_NAMES:
        for r in runs:
            bf = [f for f in r["frames"] if f["band"] == band]
            if bf:
                wf = max(bf, key=lambda f: f["wall_s"])
                worst_map[(band, r["label"])] = wf
                used_dicts.append(wf["stage_sums"])
    used_stages = _active_stages(used_dicts, thresh=0.005)
    if "Python / Overhead" not in used_stages:
        used_stages.append("Python / Overhead")

    for ax, band in zip(axes, ALT_BAND_NAMES):
        y_pos = np.arange(len(runs))[::-1]
        n_band = summaries[0]["by_altitude"][band]["n"]
        xmax = 24.0
        for y, run in zip(y_pos, runs):
            wf = worst_map.get((band, run["label"]))
            if wf is None:
                continue
            ref_tag = " [budget]" if wf["refused"] else ""
            lbl = f"{wf['wall_s']:.2f}s ({wf['alt_m']:.0f}m, {wf['stage_exit']}){ref_tag}"
            end = _draw_chronological_gantt_row(ax, y, wf, height=0.54, right_label=lbl)
            xmax = max(xmax, end)
        ax.axvline(29.0, color="#E67E22", linestyle="--", linewidth=1.1)
        ax.axvline(30.0, color="#C0392B", linestyle="-", linewidth=1.3)
        ax.set_yticks(y_pos)
        ax.set_yticklabels([r["label"] for r in runs], fontweight="bold")
        ax.set_xlim(0, max(31.0, xmax * 1.42))
        ax.set_xlabel("Chronological Wall-Clock Time (s)")
        ax.set_title(f"Worst-Case Frame in {band}  (n = {n_band} frames)")

    fig.suptitle("Per-Altitude Worst-Case Frame Chronological Gantt Charts — T8 vs T9 vs T10",
                 fontsize=13.5, fontweight="bold", y=0.99)
    handles = _legend_handles(used_stages)
    handles.append(plt.Line2D([0], [0], color="#E67E22", linestyle="--", lw=1.2, label="Soft deadline (29 s)"))
    handles.append(plt.Line2D([0], [0], color="#C0392B", linestyle="-", lw=1.3, label="Hard deadline (30 s)"))
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, -0.02),
               ncol=5, frameon=True, facecolor="white")
    fig.tight_layout(rect=[0, 0.06, 1, 0.96])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


# 5. Memory Timeline & Silent-Failure Forensics
def plot_memory_timeline(runs: list[dict], summaries: list[dict], out_path: Path):
    _style()
    fig, axes = plt.subplots(3, 1, figsize=(15.0, 11.0), dpi=180, sharex=True)

    # Panel 1: Process VmRSS + VmSwap
    ax1 = axes[0]
    for r, sm in zip(runs, summaries):
        c = TIER_COLORS.get(r["label"], "#333333")
        xs = [f["idx"] + 1 for f in r["frames"] if f["vmrss_mib"] is not None]
        rss = [f["vmrss_mib"] for f in r["frames"] if f["vmrss_mib"] is not None]
        anon = [f["rssanon_mib"] for f in r["frames"] if f["rssanon_mib"] is not None]
        swap = [f["vmswap_mib"] for f in r["frames"] if f["vmswap_mib"] is not None]
        slope = sm["memory"]["rss_slope_mib_per_100_frames"]
        slope_s = f", drift {slope:+.1f} MiB/100f" if slope is not None else ""
        if xs:
            ax1.plot(xs, rss, color=c, lw=1.6, label=f"{r['label']} VmRSS (max {max(rss)} MiB{slope_s})")
            if anon and len(anon) == len(xs):
                ax1.plot(xs, anon, color=c, lw=0.9, linestyle=":", alpha=0.75, label=f"{r['label']} RssAnon")
            if swap and max(swap) > 0:
                ax1.plot(xs, swap, color=c, lw=1.1, linestyle="--", label=f"{r['label']} VmSwap (max {max(swap)} MiB)")
    ax1.set_ylabel("Process Memory (MiB)")
    ax1.set_title("Process RSS / Anon / Swap Over Evaluation Stream (Zero-Leak Check, 10,000 km²-Safe mmap)")
    ax1.legend(loc="upper right", ncol=3, fontsize=8.2)

    # Panel 2: Host MemAvailable & CUDA Peak Reserved
    ax2 = axes[1]
    for r in runs:
        c = TIER_COLORS.get(r["label"], "#333333")
        xs_m = [f["idx"] + 1 for f in r["frames"] if f["mem_avail_mib"] is not None]
        ma = [f["mem_avail_mib"] for f in r["frames"] if f["mem_avail_mib"] is not None]
        xs_c = [f["idx"] + 1 for f in r["frames"] if f["cuda_peak_res_mb"] is not None]
        cp = [f["cuda_peak_res_mb"] for f in r["frames"] if f["cuda_peak_res_mb"] is not None]
        if xs_m:
            ax2.plot(xs_m, ma, color=c, lw=1.6, label=f"{r['label']} Host MemAvailable (min {min(ma)} MiB)")
        if xs_c:
            ax2.plot(xs_c, cp, color=c, lw=1.1, linestyle="--", alpha=0.85,
                     label=f"{r['label']} CUDA Peak Reserved (max {max(cp):.0f} MB)")
    ax2.axhline(2048, color="#C0392B", linestyle=":", lw=1.1, label="2,048 MiB low-memory danger line")
    ax2.set_ylabel("Memory (MiB / MB)")
    ax2.set_title("Host Available RAM Headroom & Per-Frame CUDA Peak Reserved Memory")
    ax2.legend(loc="center right", ncol=2, fontsize=8.2)

    # Panel 3: Per-frame Map Tile Read I/O + Silent Error Callouts
    ax3 = axes[2]
    for r, sm in zip(runs, summaries):
        c = TIER_COLORS.get(r["label"], "#333333")
        xs = [f["idx"] + 1 for f in r["frames"]]
        rs = [f["read_s"] for f in r["frames"]]
        ax3.plot(xs, rs, color=c, lw=1.1, alpha=0.85,
                 label=f"{r['label']} Map Read I/O (mean {sm['read_s']['mean']:.2f}s, max {sm['read_s']['max']:.2f}s)")
        # Highlight any silent memory anomaly
        anom_x, anom_y = [], []
        for f in r["frames"]:
            if f["frame_nvmap"] or f["ooms"] > 0 or f["alloc_retries"] > 0 or f["stalls"]:
                anom_x.append(f["idx"] + 1)
                anom_y.append(f["read_s"])
        if anom_x:
            ax3.scatter(anom_x, anom_y, color="#D62728", s=40, marker="x", zorder=6,
                        label=f"{r['label']} Memory/Stall Alert ({len(anom_x)})")

    se_text = "  |  ".join(
        f"{sm['label']}: OOM={sm['silent_errors']['total_ooms']}, "
        f"Retries={sm['silent_errors']['total_alloc_retries']}, "
        f"NvMap={sm['silent_errors']['raw_nvmap_stderr_lines']}, "
        f"Swap>0={sm['silent_errors']['counts']['swap_nonzero_frames']}, "
        f"SlowReads={sm['silent_errors']['total_slow_reads']}, "
        f"Stalls={sm['silent_errors']['counts']['watchdog_stalls']}"
        for sm in summaries
    )
    ax3.text(0.5, 0.92, se_text, transform=ax3.transAxes, ha="center", va="top", fontsize=8.2,
             bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFF8E7", edgecolor="#E0B45A"))
    ax3.set_xlabel("Frame Index (Chronological Evaluation Order)")
    ax3.set_ylabel("Map Tile Read Time (s)")
    ax3.set_title("Per-Frame Rasterio Map Read Time & Silent Memory-Error Forensic Ledger")
    ax3.legend(loc="upper right", ncol=2, fontsize=8.2)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


# 6. Before vs After Settings Comparison
def plot_before_vs_after(legacy_sm: dict, new_sm: dict, out_path: Path):
    _style()
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), dpi=180)
    c_old, c_new = "#B07AA1", "#2CA25F"
    labels = ["Legacy\n(caevl_full +\nPYRAMID_IN_RAM=True)", "New 10k-Safe\n(centred_map +\nmmap + XoFTR-skip)"]

    # Panel 1: Cold-start boot time
    ax = axes[0]
    b_old = legacy_sm["boot_s"] or 0.0
    b_new = new_sm["boot_s"] or 0.0
    bars = ax.bar([0, 1], [b_old, b_new], color=[c_old, c_new], width=0.52)
    for bar, v in zip(bars, [b_old, b_new]):
        ax.text(bar.get_x() + bar.get_width() / 2, v + max(b_old, b_new) * 0.03, f"{v:.2f} s",
                ha="center", va="bottom", fontweight="bold")
    if b_old > 0:
        pct = 100.0 * (b_new - b_old) / b_old
        ax.set_title(f"Cold-Start Boot Time\n({pct:+.1f}% change)")
    else:
        ax.set_title("Cold-Start Boot Time")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Seconds")
    ax.set_ylim(0, max(b_old, b_new, 1.0) * 1.25)

    # Panel 2: Memory (VmRSS Peak, VmSwap Peak, Host MemAvailable Min)
    ax = axes[1]
    metrics = ["Peak VmRSS", "Peak VmSwap", "Min MemAvail"]
    v_old = [
        legacy_sm["memory"]["vmrss_mib"]["max"] or 0.0,
        legacy_sm["memory"]["vmswap_mib"]["max"] or 0.0,
        legacy_sm["memory"]["mem_avail_mib"]["min"] or 0.0,
    ]
    v_new = [
        new_sm["memory"]["vmrss_mib"]["max"] or 0.0,
        new_sm["memory"]["vmswap_mib"]["max"] or 0.0,
        new_sm["memory"]["mem_avail_mib"]["min"] or 0.0,
    ]
    x = np.arange(len(metrics))
    w = 0.34
    b1 = ax.bar(x - w / 2, v_old, width=w, color=c_old, label="Legacy (RAM pyramids)")
    b2 = ax.bar(x + w / 2, v_new, width=w, color=c_new, label="New (10k-safe mmap)")
    for b, v in list(zip(b1, v_old)) + list(zip(b2, v_new)):
        ax.text(b.get_x() + b.get_width() / 2, v + 180, f"{v:.0f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.set_ylabel("MiB")
    rss_delta = v_new[0] - v_old[0]
    avail_delta = v_new[2] - v_old[2]
    ax.set_title(f"Memory Footprint (rand42_tune100, T9)\n(RSS {rss_delta:+.0f} MiB | Avail {avail_delta:+.0f} MiB)")
    ax.set_ylim(0, max(v_old + v_new + [1000.0]) * 1.22)
    ax.legend(loc="upper right", fontsize=8.0)

    # Panel 3: Latency (Mean, p95, Max)
    ax = axes[2]
    l_names = ["Mean", "p95", "Max"]
    l_old = [legacy_sm["latency"]["mean"], legacy_sm["latency"]["p95"], legacy_sm["latency"]["max"]]
    l_new = [new_sm["latency"]["mean"], new_sm["latency"]["p95"], new_sm["latency"]["max"]]
    x = np.arange(len(l_names))
    b1 = ax.bar(x - w / 2, l_old, width=w, color=c_old, label="Legacy")
    b2 = ax.bar(x + w / 2, l_new, width=w, color=c_new, label="New 10k-safe")
    for b, v in list(zip(b1, l_old)) + list(zip(b2, l_new)):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.3, f"{v:.2f}s", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    d_mean = 100.0 * (l_new[0] - l_old[0]) / max(l_old[0], 1e-6)
    ax.set_xticks(x)
    ax.set_xticklabels(l_names)
    ax.set_ylabel("Frame Latency (s)")
    ax.set_title(f"Frame Latency Impact (Paired T9, n=100)\n(Mean {d_mean:+.1f}% | Score {legacy_sm['score60']:.1f} -> {new_sm['score60']:.1f}/60)")
    ax.set_ylim(0, max(l_old + l_new + [5.0]) * 1.25)
    ax.legend(loc="upper left", fontsize=8.0)

    fig.suptitle("Impact of New 10,000 km²-Safe Settings (Pre-Centred mmap Store + Disk-Backed Pyramids + XoFTR Skip)",
                 fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


# 7. Accuracy, Latency CDF, Exit Stage & Energy Dashboard
def plot_accuracy_and_cdf(runs: list[dict], summaries: list[dict], out_path: Path):
    _style()
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.2), dpi=180)

    # Top-left: Latency CDF
    ax = axes[0, 0]
    for r, sm in zip(runs, summaries):
        c = TIER_COLORS.get(r["label"], "#333333")
        w = np.sort([f["wall_s"] for f in r["frames"]])
        y = np.arange(1, len(w) + 1) / len(w) * 100.0
        ax.plot(w, y, color=c, lw=2.0,
                label=f"{r['label']} (mean {sm['latency']['mean']:.2f}s, p95 {sm['latency']['p95']:.2f}s, max {sm['latency']['max']:.2f}s)")
    ax.axvline(29.0, color="#E67E22", linestyle="--", lw=1.2, label="Soft deadline (29 s)")
    ax.axvline(30.0, color="#C0392B", linestyle="-", lw=1.3, label="Hard deadline (30 s)")
    ax.set_xlabel("Frame Wall-Clock Latency (s)")
    ax.set_ylabel("Cumulative % of Frames")
    ax.set_title("Frame Latency Empirical CDF (Jetson Orin NX 15W)")
    ax.set_xlim(0, 31.5)
    ax.set_ylim(0, 102)
    ax.legend(loc="lower right", fontsize=8.2)

    # Top-right: Official Score (/60) by Altitude Band
    ax = axes[0, 1]
    x = np.arange(len(ALT_BAND_NAMES))
    w = 0.26
    for i, (r, sm) in enumerate(zip(runs, summaries)):
        c = TIER_COLORS.get(r["label"], "#333333")
        vals = [sm["by_altitude"][b]["score60"] for b in ALT_BAND_NAMES]
        bars = ax.bar(x + (i - 1) * w, vals, width=w, color=c,
                      label=f"{r['label']} (Overall {sm['score60']:.2f}/60, wrong={sm['wrong']})")
        for bar, v, b in zip(bars, vals, ALT_BAND_NAMES):
            wr = sm["by_altitude"][b]["wrong"]
            tag = f"{v:.1f}" + (f"\n({wr}W)" if wr else "")
            ax.text(bar.get_x() + bar.get_width() / 2, max(v, 0) + 1.0, tag,
                    ha="center", va="bottom", fontsize=7.6, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{b}\n(n={summaries[0]['by_altitude'][b]['n']})" for b in ALT_BAND_NAMES])
    ax.set_ylabel("Official Score (/60)")
    ax.set_title("Localization Score (/60) by Altitude Band (W = Wrong -20 Answers)")
    ax.set_ylim(0, 68)
    ax.legend(loc="upper right", fontsize=8.2)

    # Bottom-left: Exit Stage Breakdown
    ax = axes[1, 0]
    exit_keys = [
        "stage1", "stage1_b_inside", "stage2_up15_ff",
        "stage2a_ff065", "stage2a_raw065", "stage2b_tail_raw",
        "stage2c_quad_ff065", "stage2d_quad_raw15", "rejected",
    ]
    present_keys = [k for k in exit_keys if any(sm["exit_stage_counts"].get(k, 0) > 0 for sm in summaries)]
    xk = np.arange(len(present_keys))
    w = 0.26
    for i, (r, sm) in enumerate(zip(runs, summaries)):
        c = TIER_COLORS.get(r["label"], "#333333")
        cnts = [sm["exit_stage_counts"].get(k, 0) for k in present_keys]
        bars = ax.bar(xk + (i - 1) * w, cnts, width=w, color=c, label=r["label"])
        for bar, v in zip(bars, cnts):
            if v > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, v + 1.5, str(v), ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(xk)
    ax.set_xticklabels(present_keys, rotation=24, ha="right", fontsize=8.2)
    ax.set_ylabel("Number of Frames")
    ax.set_title("Cascade Exit-Stage Attribution (Where Each Frame Terminated)")
    ax.legend(loc="upper right", fontsize=8.2)

    # Bottom-right: Median Error (m) by Altitude Band + Energy Summary
    ax = axes[1, 1]
    x = np.arange(len(ALT_BAND_NAMES))
    w = 0.26
    for i, (r, sm) in enumerate(zip(runs, summaries)):
        c = TIER_COLORS.get(r["label"], "#333333")
        errs = [sm["by_altitude"][b]["med_err_m"] or 0.0 for b in ALT_BAND_NAMES]
        ej = sm["energy_total_j"]
        elbl = f", {ej/1000:.1f} kJ" if ej else ""
        bars = ax.bar(x + (i - 1) * w, errs, width=w, color=c,
                      label=f"{r['label']} (overall med {sm['med_err_m']:.2f}m{elbl})")
        for bar, v in zip(bars, errs):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.35, f"{v:.1f}m", ha="center", va="bottom", fontsize=7.8)
    ax.set_xticks(x)
    ax.set_xticklabels(ALT_BAND_NAMES)
    ax.set_ylabel("Median Horizontal Error (meters)")
    ax.set_title("Median Localization Error (m) by Altitude Band & Total Run Energy")
    ax.legend(loc="upper left", fontsize=8.2)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def export_per_query_records(runs: list[dict], out_dir: Path, prefix: str = "per_query") -> None:
    """Save exact per-query timings, predictions, errors, memory, power, and raw chronological timelines
    as both flat CSV (for pandas/Excel) and JSONL (with full raw [stage, t0, t1] arrays) for downstream analysis."""
    stage_col_map = {
        "Prepare & Undistort":      "t_prepare_s",
        "Coarse Encode (CAEVL)":    "t_encode_s",
        "Token Search (mmap)":      "t_search_s",
        "Phase-Corr Rerank":        "t_rerank_s",
        "Fine Query Setup":         "t_fine_qprep_s",
        "Map Tile Read (Rasterio)": "t_render_s",
        "Stage 1 Match (1.0x)":     "t_s1_s",
        "Stage 2 Up 1.5x (T8)":     "t_s2_up15_s",
        "Stage 2a Zoom 0.65x":      "t_s2a_s",
        "Stage 2b Tail Ranks":      "t_s2b_s",
        "Stage 2c/2d 4-Corner":     "t_s2cd_s",
        "3D Pose + Verify/Polish":  "t_pnp_verify_s",
        "Python / Overhead":        "t_overhead_s",
    }
    csv_cols = [
        "run_label", "idx", "filename", "alt_m", "band", "lat_sc", "lon_sc",
        "lat_gtruth", "lon_gtruth", "cam_fx", "yaw", "pitch", "roll",
        "status", "est_lat", "est_lon", "confidence", "err_m", "sigma_m", "points", "wrong",
        "wall_s", "stderr_s", "stage_exit", "tier_used", "fast_fallback",
        "dem_active", "dem_reason", "inliers", "reproj_px", "refused", "hard_deadline",
        *stage_col_map.values(),
        "reads", "read_s", "n_slow_reads", "n_stalls", "n_nvmap", "alloc_retries", "ooms",
        "vmrss_mib", "rssanon_mib", "rssfile_mib", "vmswap_mib", "mem_avail_mib",
        "cuda_alloc_mb", "cuda_res_mb", "cuda_peak_mb", "cuda_peak_res_mb", "gdal_mb",
        "prof_mem_peak_mib", "power_mean_w", "power_peak_w", "energy_j",
        "raw_tl_json", "slow_reads_json", "vm_deltas_json",
    ]

    csv_path = out_dir / f"{prefix}_timings_and_results.csv"
    jsonl_path = out_dir / f"{prefix}_timings_and_results.jsonl"
    with csv_path.open("w", newline="", encoding="utf-8") as fcsv, jsonl_path.open("w", encoding="utf-8") as fjl:
        writer = csv.DictWriter(fcsv, fieldnames=csv_cols)
        writer.writeheader()
        for r in runs:
            lbl = r["label"]
            for f in r["frames"]:
                row = {
                    "run_label": lbl,
                    "idx": f["idx"],
                    "filename": f["filename"],
                    "alt_m": round(f["alt_m"], 3) if f["alt_m"] is not None and math.isfinite(f["alt_m"]) else "",
                    "band": f["band"],
                    "lat_sc": f["lat_sc"],
                    "lon_sc": f["lon_sc"],
                    "lat_gtruth": f["lat_gtruth"],
                    "lon_gtruth": f["lon_gtruth"],
                    "cam_fx": f["cam_fx"],
                    "yaw": f["yaw"],
                    "pitch": f["pitch"],
                    "roll": f["roll"],
                    "status": f["status"],
                    "est_lat": f["est_lat"],
                    "est_lon": f["est_lon"],
                    "confidence": f["confidence"],
                    "err_m": round(f["err_m"], 4) if f["err_m"] is not None else "",
                    "sigma_m": round(f["sigma_m"], 4),
                    "points": f["points"],
                    "wrong": int(f["wrong"]),
                    "wall_s": round(f["wall_s"], 4),
                    "stderr_s": round(f["stderr_s"], 4),
                    "stage_exit": f["stage_exit"],
                    "tier_used": f["tier_used"],
                    "fast_fallback": f["fast_fallback"] or "",
                    "dem_active": f["dem_active"],
                    "dem_reason": f["dem_reason"] or "",
                    "inliers": f["inliers"],
                    "reproj_px": f["reproj_px"],
                    "refused": f["refused"] or "",
                    "hard_deadline": int(f["hard_deadline"]),
                    "reads": f["reads"],
                    "read_s": round(f["read_s"], 4),
                    "n_slow_reads": len(f["slow_reads"]),
                    "n_stalls": len(f["stalls"]),
                    "n_nvmap": len(f["frame_nvmap"]),
                    "alloc_retries": f["alloc_retries"],
                    "ooms": f["ooms"],
                    "vmrss_mib": f["vmrss_mib"],
                    "rssanon_mib": f["rssanon_mib"],
                    "rssfile_mib": f["rssfile_mib"],
                    "vmswap_mib": f["vmswap_mib"],
                    "mem_avail_mib": f["mem_avail_mib"],
                    "cuda_alloc_mb": f["cuda_alloc_mb"],
                    "cuda_res_mb": f["cuda_res_mb"],
                    "cuda_peak_mb": f["cuda_peak_mb"],
                    "cuda_peak_res_mb": f["cuda_peak_res_mb"],
                    "gdal_mb": f["gdal_mb"],
                    "prof_mem_peak_mib": f["prof_mem_peak_mib"],
                    "power_mean_w": f["power_mean_w"],
                    "power_peak_w": f["power_peak_w"],
                    "energy_j": f["energy_j"],
                    "raw_tl_json": json.dumps(f["raw_tl"]),
                    "slow_reads_json": json.dumps(f["slow_reads"]),
                    "vm_deltas_json": json.dumps(f["vm_deltas"]),
                }
                for st_name, col_name in stage_col_map.items():
                    row[col_name] = round(f["stage_sums"].get(st_name, 0.0), 4)
                writer.writerow(row)
                jl_rec = dict(row)
                jl_rec["raw_tl"] = f["raw_tl"]
                jl_rec["slow_reads"] = f["slow_reads"]
                jl_rec["stalls"] = f["stalls"]
                jl_rec["frame_nvmap"] = f["frame_nvmap"]
                jl_rec["vm_deltas"] = f["vm_deltas"]
                jl_rec.pop("raw_tl_json", None)
                jl_rec.pop("slow_reads_json", None)
                jl_rec.pop("vm_deltas_json", None)
                fjl.write(json.dumps(jl_rec) + "\n")


def main():
    ap = argparse.ArgumentParser(description="Analyze Jetson T8/T9/T10 runs and generate Gantt & memory plots.")
    ap.add_argument("--t8", required=True, help="Run directory for T8")
    ap.add_argument("--t9", required=True, help="Run directory for T9")
    ap.add_argument("--t10", required=True, help="Run directory for T10")
    ap.add_argument("--t11", help="Optional run directory for T11")
    ap.add_argument("--legacy", help="Optional legacy baseline run dir (e.g. r42_tune_t9_legacy)")
    ap.add_argument("--new-paired", help="Optional paired new-settings run dir (e.g. r42_tune_t9)")
    ap.add_argument("--tune-t8", help="Optional tune100 T8 run dir to export per-query CSV/JSONL")
    ap.add_argument("--tune-t10", help="Optional tune100 T10 run dir to export per-query CSV/JSONL")
    ap.add_argument("--tune-t11", help="Optional tune100 T11 run dir to export per-query CSV/JSONL")
    ap.add_argument("--out", required=True, help="Output directory for PNG charts and forensics_summary.json")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    runs = [
        parse_run(args.t8, "T8"),
        parse_run(args.t9, "T9"),
        parse_run(args.t10, "T10"),
    ]
    if args.t11:
        runs.append(parse_run(args.t11, "T11"))
    summaries = [summarize_run(r) for r in runs]

    # Paired bootstrap CIs
    boot = {
        "T9_vs_T8": paired_bootstrap_ci(runs[0], runs[1]),
        "T10_vs_T9": paired_bootstrap_ci(runs[1], runs[2]),
        "T10_vs_T8": paired_bootstrap_ci(runs[0], runs[2]),
    }
    if len(runs) >= 4:
        boot["T11_vs_T9"] = paired_bootstrap_ci(runs[1], runs[3])
        boot["T11_vs_T10"] = paired_bootstrap_ci(runs[2], runs[3])
        boot["T11_vs_T8"] = paired_bootstrap_ci(runs[0], runs[3])

    # Generate core 6 plots + per-query exports
    plot_gantt_overall_avg(runs, summaries, out_dir / "gantt_overall_avg.png")
    plot_gantt_overall_worst(runs, summaries, out_dir / "gantt_overall_worst.png")
    plot_gantt_by_alt_avg(runs, summaries, out_dir / "gantt_by_alt_avg.png")
    plot_gantt_by_alt_worst(runs, summaries, out_dir / "gantt_by_alt_worst.png")
    plot_memory_timeline(runs, summaries, out_dir / "memory_timeline_400.png")
    plot_accuracy_and_cdf(runs, summaries, out_dir / "accuracy_and_cdf.png")
    export_per_query_records(runs, out_dir, prefix="test400_per_query")

    # Optional before-vs-after comparison
    before_after = None
    if args.legacy and args.new_paired:
        r_old = parse_run(args.legacy, "Legacy_T9")
        r_new = parse_run(args.new_paired, "New_T9")
        sm_old = summarize_run(r_old)
        sm_new = summarize_run(r_new)
        plot_before_vs_after(sm_old, sm_new, out_dir / "before_vs_after_settings.png")
        export_per_query_records([r_old, r_new], out_dir, prefix="tune100_paired_before_after")
        before_after = {
            "legacy": sm_old,
            "new_paired": sm_new,
            "paired_bootstrap": paired_bootstrap_ci(r_old, r_new),
        }

    # Export all tune100 tiers together if provided
    tune_runs = []
    if args.tune_t8:
        tune_runs.append(parse_run(args.tune_t8, "Tune_T8"))
    if args.new_paired:
        tune_runs.append(parse_run(args.new_paired, "Tune_T9"))
    if args.tune_t10:
        tune_runs.append(parse_run(args.tune_t10, "Tune_T10"))
    if args.tune_t11:
        tune_runs.append(parse_run(args.tune_t11, "Tune_T11"))
    if args.legacy:
        tune_runs.append(parse_run(args.legacy, "Tune_Legacy_T9"))
    if tune_runs:
        export_per_query_records(tune_runs, out_dir, prefix="tune100_all_per_query")

    report = {
        "tiers": {sm["label"]: sm for sm in summaries},
        "paired_bootstrap": boot,
        "before_vs_after": before_after,
    }
    (out_dir / "forensics_summary.json").write_text(json.dumps(report, indent=2))
    print(f"Wrote analysis & PNG charts to {out_dir}")
    for sm in summaries:
        se = sm["silent_errors"]
        print(
            f"  {sm['label']:3s}: score={sm['score60']:5.2f}/60 avail={sm['availability']*100:5.1f}% "
            f"wrong={sm['wrong']} med_err={sm['med_err_m']}m | "
            f"lat mean={sm['latency']['mean']:.2f}s p95={sm['latency']['p95']:.2f}s max={sm['latency']['max']:.2f}s | "
            f"RSS_max={sm['memory']['vmrss_mib']['max']}MiB Swap_max={sm['memory']['vmswap_mib']['max']}MiB "
            f"Avail_min={sm['memory']['mem_avail_mib']['min']}MiB | "
            f"OOM={se['total_ooms']} Retries={se['total_alloc_retries']} NvMap={se['raw_nvmap_stderr_lines']} "
            f"SlowReads={se['total_slow_reads']} Stalls={se['counts']['watchdog_stalls']}"
        )


if __name__ == "__main__":
    main()
