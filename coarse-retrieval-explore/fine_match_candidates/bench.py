#!/usr/bin/env python3
"""LATENCY ONLY (not accuracy): XoFTR vs SuperPoint+LightGlue on the baseline's coarse candidates.

    python bench.py --xoftr-src ../../submission/code/XoFTR --xoftr-ckpt ../../submission/models/xoftr/weights_xoftr_640.ckpt
                    [--coarse p0_cls] [--split test] [--n-frames 30] [--k-max-splg 64] [--k-max-xoftr 24]
                    [--variants all|name,name] [--splg-weights stock|minima] [--out-dir results/<jetson|laptop>]
                    [--allow-non-jetson]

For each of the first --n-frames frames of --split (offset priors from processed_data/devset), the candidates of
results/<split>/<coarse>/candidates.csv (rank 1..K_max, NMS-ed; baseline = p0_cls, centred DINOv3 CLS) are
rendered once at the serve's crop geometry (render_ms per crop). Every variant then matches the same crops: query
preparation once, then per candidate the matcher plus mask filter + MAGSAC (the serve's evaluate_matches cost).
Every candidate is tried (no early exit on a strong match), so per-frame sums are the worst case the deadline sees.
Variant order rotates per frame (thermal drift spreads over all variants); one untimed warm-up frame per variant.
Resumable: (variant, frame) pairs already in pairs.csv are skipped. report.py turns pairs.csv into the K table.

On a Jetson it refuses to run unless the board is at 15 W with unlocked clocks (guard of scripts/jetson_timing.py).
"""
from __future__ import annotations

import argparse
import csv
import datetime
import glob
import json
import os
import platform
import resource
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CRE_ROOT = os.path.dirname(HERE)
REPO = os.path.dirname(CRE_ROOT)
for p in (HERE, CRE_ROOT, os.path.join(CRE_ROOT, "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import fmc_settings as S  # noqa: E402
import geometry  # noqa: E402

LABEL = "timing only, not accuracy"
WEIGHTS_DIR = os.path.join(CRE_ROOT, "processed_data", "models", "splg")
SPLG_WEIGHTS = {"stock": ("superpoint_v1.pth", "superpoint_lightglue_v0-1_arxiv.pth"),
                "minima": ("superpoint_v1.pth", "minima_lightglue.pth")}

# name -> (kind, kwargs). xoftr_fp16 is the shipped baseline.
VARIANTS = {
    "xoftr_fp16": ("xoftr", {"backend": "autocast_fp16"}),
    **{f"splg_{k}_{'adapt' if a else 'noadapt'}_cache": ("splg", {"max_kp": k, "adaptive": a})
       for k in (1024, 2048, 4096) for a in (True, False)},
    "splg_2048_adapt_nocache": ("splg", {"max_kp": 2048, "cache_query": False}),
    "splg_2048_adapt_cache_b4": ("splg", {"max_kp": 2048, "batch": 4}),
    "splg_2048_adapt_cache_b8": ("splg", {"max_kp": 2048, "batch": 8}),
}
COLS = ["variant", "frame_id", "band", "alt", "level", "g_m", "q_w", "q_h", "crop_w", "crop_h", "rank", "hit",
        "query_prep_ms", "qfeat_ms", "render_ms", "feat_ms", "match_ms", "ransac_ms", "n_kp0", "n_kp1",
        "n_matches", "inliers", "lg_layers"]


def thermal_c():
    """Max thermal-zone temperature in deg C (Jetson sysfs), or None."""
    temps = []
    for z in glob.glob("/sys/class/thermal/thermal_zone*/temp"):
        try:
            with open(z) as f:
                temps.append(int(f.read().strip()) / 1000.0)
        except (OSError, ValueError):
            pass
    return max(temps) if temps else None


def gpu_cur_hz():
    nodes = sorted(glob.glob("/sys/class/devfreq/17000000.g*/cur_freq"))
    try:
        with open(nodes[0]) as f:
            return int(f.read().strip())
    except (IndexError, OSError, ValueError):
        return None


def nvpmodel_q():
    import subprocess
    try:
        return subprocess.run(["nvpmodel", "-q"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                              universal_newlines=True, timeout=20).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def build_matcher(name, a, device):
    kind, kw = VARIANTS[name]
    if kind == "xoftr":
        from matchers import XoFTRMatcher
        return XoFTRMatcher(a.xoftr_src, a.xoftr_ckpt, device=device, **kw)
    from matchers import SPLGMatcher
    sp, lg = (os.path.join(a.weights_dir, f) for f in SPLG_WEIGHTS[a.splg_weights])
    return SPLGMatcher(sp, lg, device=device, **kw)


def load_inputs(a):
    pd_ = a.processed_dir
    with open(os.path.join(pd_, "devset", "frames.csv")) as f:
        frames = [r for r in csv.DictReader(f) if r["split"] == a.split]
    res = os.path.join(a.coarse_dir or os.path.join(CRE_ROOT, "results"), a.split, a.coarse)
    with open(os.path.join(res, "frames.csv")) as f:
        level_of = {r["frame_id"]: float(r["level"]) for r in csv.DictReader(f)}
    kmax = max(a.k_max_splg, a.k_max_xoftr)
    cands = {}
    with open(os.path.join(res, "candidates.csv")) as f:
        for r in csv.DictReader(f):
            if int(r["rank"]) <= kmax:
                cands.setdefault(r["frame_id"], []).append(r)
    for v in cands.values():
        v.sort(key=lambda r: int(r["rank"]))
    with open(os.path.join(a.drone_dir, "metadata.csv")) as f:
        meta_of = {os.path.splitext(r["filename"])[0]: r for r in csv.DictReader(f)}
    # spread over altitude: frames sorted by altitude, then every n-th (crop size and keypoint load vary with it)
    frames = [fr for fr in frames if fr["frame_id"] in cands and fr["frame_id"] in level_of]
    have = max((len(v) for v in cands.values()), default=0)
    if have < kmax:
        print(f"WARNING: {a.coarse}/candidates.csv holds at most {have} candidates per frame (< K_max {kmax}); "
              f"re-run scripts/evaluate.py with a larger top_k to measure beyond {have}", flush=True)
    frames.sort(key=lambda fr: float(fr["alt"]))
    if a.n_frames and a.n_frames < len(frames):
        idx = np.unique(np.linspace(0, len(frames) - 1, a.n_frames).round().astype(int))
        frames = [frames[i] for i in idx]
    return frames, level_of, cands, meta_of


def prepare_frame(fr, level, cands, meta_of, maps, a, kmax):
    """Query prep (timed), the serve's crop geometry, and all crops rendered once (timed per crop)."""
    from cre.vendor import query as sdq
    meta = dict(meta_of[fr["frame_id"]])
    meta["lat_sc"], meta["lon_sc"] = fr["lat_sc"], fr["lon_sc"]       # the offset prior, never the truth
    t = time.perf_counter()
    q = sdq.prepare(meta, os.path.join(a.drone_dir, "frames", fr["filename"]))
    geo_ = geometry.match_geometry(q["info"], level)
    qimg, qmask = geometry.resize_query(q["image"], q["valid"], geo_["rw"], geo_["rh"])
    query_prep_ms = (time.perf_counter() - t) * 1e3
    crops = []
    for c in cands[:kmax]:
        t = time.perf_counter()
        sat, smask = maps.render(float(c["lat"]), float(c["lon"]), geo_["g_m"], geo_["wc"], geo_["hc"])
        ms = (time.perf_counter() - t) * 1e3
        if smask.mean() < S.MIN_CROP_VALID:  # serve skips it (render cost still paid)
            continue
        crops.append({"rank": int(c["rank"]), "hit": int(c["hit"]), "sat": sat, "smask": smask, "render_ms": ms})
    return {"qimg": qimg, "qmask": qmask, "geo": geo_, "query_prep_ms": query_prep_ms, "crops": crops}


def run_variant(m, fd, kmax):
    """One variant on one prepared frame -> rows (one per candidate)."""
    crops = fd["crops"][:kmax]
    qfeat_ms = m.prepare_query(fd["qimg"], fd["qmask"])
    res = m.match_crops([c["sat"] for c in crops], [c["smask"] for c in crops])
    rows = []
    for c, r in zip(crops, res):
        t = time.perf_counter()
        n_matches, inliers = geometry.filter_and_fit(r["p0"], r["p1"], fd["qmask"], c["smask"])
        ransac_ms = (time.perf_counter() - t) * 1e3
        rows.append({"rank": c["rank"], "hit": c["hit"], "qfeat_ms": round(qfeat_ms, 2),
                     "render_ms": round(c["render_ms"], 2), "feat_ms": round(r["parts_ms"]["feat"], 2),
                     "match_ms": round(r["parts_ms"]["match"], 2), "ransac_ms": round(ransac_ms, 2),
                     "n_kp0": r["n_kp0"], "n_kp1": r["n_kp1"], "n_matches": n_matches, "inliers": inliers,
                     "lg_layers": r.get("lg_layers", "")})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--xoftr-src", required=True, help="XoFTR sources (has src/), e.g. ../../submission/code/XoFTR")
    ap.add_argument("--xoftr-ckpt", required=True, help="weights_xoftr_640.ckpt")
    ap.add_argument("--coarse", default="p0_cls", help="coarse config whose candidates are matched (baseline p0_cls)")
    ap.add_argument("--coarse-dir", default=None,
                    help="results root holding <split>/<coarse>/candidates.csv (default ../results; "
                         "results/coarse_k64 has 64 per frame)")
    ap.add_argument("--split", default="test", choices=["tune", "test"])
    ap.add_argument("--n-frames", type=int, default=30)
    ap.add_argument("--k-max-splg", type=int, default=64)
    ap.add_argument("--k-max-xoftr", type=int, default=24)
    ap.add_argument("--variants", default="all", help="'all' or a comma list of: " + ", ".join(VARIANTS))
    ap.add_argument("--splg-weights", default="stock", choices=sorted(SPLG_WEIGHTS))
    ap.add_argument("--weights-dir", default=WEIGHTS_DIR)
    ap.add_argument("--processed-dir", default=os.path.join(CRE_ROOT, "processed_data"))
    ap.add_argument("--drone-dir", default=os.environ.get("CRE_DRONE", os.path.join(REPO, "refdata", "drone", "d1")))
    ap.add_argument("--sat-dir", default=os.environ.get("CRE_SAT", os.path.join(REPO, "refdata", "satellite", "cartosat3_pan")))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--allow-non-jetson", action="store_true", help="laptop dry run (only when not a Jetson)")
    a = ap.parse_args(argv)

    from jetson_timing import GuardError, enforce_guard
    try:
        guard = enforce_guard(a.allow_non_jetson)
    except GuardError as e:
        raise SystemExit(f"REFUSED: {e}")
    out_dir = a.out_dir or os.path.join(HERE, "results", "jetson" if guard["jetson"] else "laptop")
    os.makedirs(out_dir, exist_ok=True)
    names = list(VARIANTS) if a.variants == "all" else [v.strip() for v in a.variants.split(",") if v.strip()]
    for n in names:
        if n not in VARIANTS:
            raise SystemExit(f"unknown variant {n}; known: {', '.join(VARIANTS)}")
    kmax_of = {n: a.k_max_xoftr if VARIANTS[n][0] == "xoftr" else a.k_max_splg for n in names}

    import torch
    torch.manual_seed(S.SEED)
    torch.backends.cudnn.benchmark = False        # the serve's seed_all setting
    import cv2
    cv2.setRNGSeed(S.SEED)
    from cre.vendor.mapsrc import MapSet, load_index
    from matchers import pick_device
    device = pick_device(a.device)

    frames, level_of, cands, meta_of = load_inputs(a)
    pre = os.path.join(a.processed_dir, "sd_preprocess")
    maps = MapSet.from_index(load_index(pre), a.sat_dir, pre)

    pairs_path = os.path.join(out_dir, "pairs.csv")
    done = set()
    if os.path.exists(pairs_path):
        with open(pairs_path) as f:
            done = {(r["variant"], r["frame_id"]) for r in csv.DictReader(f)}
    new = not os.path.exists(pairs_path)
    fo = open(pairs_path, "a", newline="")
    w = csv.DictWriter(fo, fieldnames=COLS)
    if new:
        w.writeheader()

    # all models stay loaded (as a serve with both matchers would); loading is untimed
    t = time.perf_counter()
    models = {n: build_matcher(n, a, device) for n in names}
    load_s = time.perf_counter() - t
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    temp0 = thermal_c()
    print(f"[{LABEL}] {guard['label']} | {len(frames)} frames | variants {names} | models loaded in {load_s:.1f} s",
          flush=True)

    warm = set()
    t_all = time.time()
    guard_checks, gpu_hz = 0, []
    nvp_start = nvpmodel_q() if guard["jetson"] else None
    for i, fr in enumerate(frames):
        fid = fr["frame_id"]
        todo = [n for n in names if (n, fid) not in done]
        if not todo:
            continue
        if guard["jetson"]:  # 15 W + unlocked clocks re-checked before every frame (untimed); abort on any change
            try:
                g2 = enforce_guard(False)
            except GuardError as e:
                fo.close()
                raise SystemExit(f"REFUSED mid-run before frame {i + 1}: {e}")
            if g2["clocks"] != guard["clocks"]:
                fo.close()
                raise SystemExit(f"REFUSED mid-run: clock limits changed {guard['clocks']} -> {g2['clocks']}")
            guard_checks += 1
        fd = prepare_frame(fr, level_of[fid], cands[fid], meta_of, maps, a, max(kmax_of.values()))
        if not fd["crops"]:
            continue
        rot = i % len(todo)
        for n in todo[rot:] + todo[:rot]:
            m = models[n]
            if n not in warm:  # untimed warm-up on this frame (CUDA kernels, allocator, cudnn plans)
                run_variant(m, fd, min(4, kmax_of[n]))
                warm.add(n)
            for r in run_variant(m, fd, kmax_of[n]):
                g = fd["geo"]
                w.writerow({"variant": n, "frame_id": fid, "band": fr["band"], "alt": fr["alt"],
                            "level": level_of[fid], "g_m": round(g["g_m"], 4), "q_w": g["rw"], "q_h": g["rh"],
                            "crop_w": g["wc"], "crop_h": g["hc"], "query_prep_ms": round(fd["query_prep_ms"], 2),
                            **r})
            fo.flush()
        gpu_hz.append(gpu_cur_hz())
        el = time.time() - t_all
        print(f"{i + 1}/{len(frames)} frames ({fr['band']}, crop {fd['geo']['wc']}x{fd['geo']['hc']}, "
              f"{len(fd['crops'])} crops), {el / 60:.1f} min, temp {thermal_c()}", flush=True)
    fo.close()

    run = {"label": LABEL, "guard": guard, "date": datetime.datetime.now().isoformat(timespec="seconds"),
           "host": platform.node(), "args": vars(a), "variants": {n: VARIANTS[n] for n in names},
           "torch": torch.__version__, "cuda": torch.version.cuda, "device": str(device),
           "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
           "model_load_s": round(load_s, 1), "guard_checks_passed": guard_checks,
           "nvpmodel_q_start": nvp_start, "nvpmodel_q_end": nvpmodel_q() if guard["jetson"] else None,
           "gpu_cur_hz_after_frames": gpu_hz, "temp_c_start": temp0, "temp_c_end": thermal_c(),
           "cuda_peak_mb": round(torch.cuda.max_memory_allocated() / 2 ** 20, 1) if device.type == "cuda" else None,
           "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1),
           "xoftr_nonfinite": {n: getattr(m, "nonfinite", None) for n, m in models.items() if VARIANTS[n][0] == "xoftr"},
           "settings": {k: getattr(S, k) for k in dir(S) if k.isupper()}}
    run_path = os.path.join(out_dir, f"run_{datetime.datetime.now():%Y%m%d_%H%M%S}.json")  # one per (resumed) run
    with open(run_path, "w") as f:
        json.dump(run, f, indent=1, default=str)
    print(f"wrote {pairs_path} and {os.path.basename(run_path)} ({(time.time() - t_all) / 60:.1f} min)")


if __name__ == "__main__":
    main()
