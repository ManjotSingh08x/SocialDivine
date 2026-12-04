#!/usr/bin/env python3
"""Multi-GPU (4-GPU) parallel multi-seed (100-tune / 400-test) evaluator for T8, T9, T10, T11
across CAEVL vs MixVPR backbones and CAEVL coarse candidate counts K in {16, 24, 32, 48}.

Uses the exact production sd.localise.Localiser, sd.ttiers, sd.query, and 10,000 km2-safe mmap
defaults (PYRAMID_IN_RAM=False, PREPROCESS_PRE_CENTRE=True). Saves exact per-query timings,
stage timelines, op counts, Orin 15W latency models, predictions, and errors for downstream analysis.

Subcommands:
  make-splits   Generate stratified 100/400 splits for seeds (seed=42 matches Jetson verbatim)
  coarse        Extract top-52 coarse+DSMAC+rerank candidates per (seed, backbone) across GPUs
  fine          Run all (backbone, K, tier, seed) fine cascade evaluations across GPUs
  live-parity   Verify exact live Localiser.localise() parity on seed=42
  aggregate     Compute multi-seed mean +/- std tables, paired CIs, and comparison PNG charts
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing as mp
import os
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Constants & official scoring
# ---------------------------------------------------------------------------
ALT_BANDS = [
    ("0-300 m", 0.0, 300.0),
    ("300-1000 m", 300.0, 1000.0),
    ("1000-2000 m", 1000.0, 2000.0),
    (">=2000 m", 2000.0, 1e9),
]
ALT_BAND_NAMES = [b[0] for b in ALT_BANDS]

RAW_TO_COL = {
    "prepare":          "t_prepare_s",
    "encode":           "t_encode_s",
    "search":           "t_search_s",
    "dsmac":            "t_rerank_s",
    "rerank":           "t_rerank_s",
    "t_modes":          "t_fine_qprep_s",
    "t_qprep":          "t_fine_qprep_s",
    "t_render":         "t_render_s",
    "t_render_quad":    "t_render_s",
    "render":           "t_render_s",
    "t_s1":             "t_s1_s",
    "t_s2_up15_ff":     "t_s2_up15_s",
    "t_s2a_blur":       "t_s2a_s",
    "t_s2b_tail":       "t_s2b_s",
    "t_s2c_quad":       "t_s2cd_s",
    "t_s2d_quad":       "t_s2cd_s",
    "t_pnp1":           "t_pnp_verify_s",
    "t_rc_verify":      "t_pnp_verify_s",
    "t_rc_veto":        "t_pnp_verify_s",
    "t_rc_polish15":    "t_pnp_verify_s",
    "t_rc_polish20":    "t_pnp_verify_s",
}
STAGE_COLS = [
    "t_prepare_s", "t_encode_s", "t_search_s", "t_rerank_s",
    "t_fine_qprep_s", "t_render_s", "t_s1_s", "t_s2_up15_s",
    "t_s2a_s", "t_s2b_s", "t_s2cd_s", "t_pnp_verify_s", "t_overhead_s",
]


def alt_band(alt_m: float) -> str:
    for name, lo, hi in ALT_BANDS:
        if lo <= alt_m < hi:
            return name
    return ">=2000 m"


def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = math.radians(lat2 - lat1), math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * r * math.asin(min(1.0, math.sqrt(a)))


def score_frame(status: str, err_m: float | None, alt_m: float, cam_fx: float) -> tuple[int, float, bool]:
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


def perturb_prior(lat_gt: float, lon_gt: float, rng: random.Random, radius_m: float = 5000.0) -> tuple[float, float]:
    """Area-uniform random perturbation within radius_m of ground truth."""
    r = radius_m * math.sqrt(rng.random())
    theta = 2.0 * math.pi * rng.random()
    dn = r * math.cos(theta)
    de = r * math.sin(theta)
    m_lat = 111132.92 - 559.82 * math.cos(2 * math.radians(lat_gt))
    m_lon = 111412.84 * math.cos(math.radians(lat_gt))
    return lat_gt + dn / m_lat, lon_gt + de / m_lon


# ---------------------------------------------------------------------------
# Subcommand 1: make-splits
# ---------------------------------------------------------------------------
def cmd_make_splits(args):
    src_meta = Path(args.d1_meta)
    rows = list(csv.DictReader(src_meta.open()))
    by_fname = {r["filename"]: r for r in rows}
    fieldnames = list(rows[0].keys())
    out_root = Path(args.splits_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    # Load Jetson seed=42 manifest if provided so seed=42 is 100% byte-identical
    jetson_42 = json.loads(Path(args.jetson_seed42_manifest).read_text()) if args.jetson_seed42_manifest else None

    for seed in args.seeds:
        sdir = out_root / f"seed_{seed}"
        sdir.mkdir(parents=True, exist_ok=True)
        tune_rows, test_rows = [], []

        if seed == 42 and (sdir / "tune100.csv").exists() and (sdir / "test400.csv").exists():
            tune_rows = list(csv.DictReader((sdir / "tune100.csv").open()))
            test_rows = list(csv.DictReader((sdir / "test400.csv").open()))
            print(f"seed 42: preserved exact Jetson tune100.csv ({len(tune_rows)}) & test400.csv ({len(test_rows)})")
        elif seed == 42 and jetson_42 is not None:
            # Reuse exact Jetson seed=42 split & lat_sc/lon_sc
            tune_fnames = set(jetson_42["tune_files"])
            test_fnames = set(jetson_42["test_files"])
            priors = jetson_42.get("priors", {})
            for fn in jetson_42["tune_files"]:
                r = dict(by_fname[fn])
                if fn in priors:
                    r["lat_sc"] = f"{priors[fn][0]:.6f}"
                    r["lon_sc"] = f"{priors[fn][1]:.6f}"
                tune_rows.append(r)
            for fn in jetson_42["test_files"]:
                r = dict(by_fname[fn])
                if fn in priors:
                    r["lat_sc"] = f"{priors[fn][0]:.6f}"
                    r["lon_sc"] = f"{priors[fn][1]:.6f}"
                test_rows.append(r)
            # If jetson manifest didn't store priors directly, read Jetson's tune/test metadata or regenerate
            if not priors:
                rng = random.Random(42)
                # Reproduce exact same rng order as Jetson split script if needed
                for r in tune_rows + test_rows:
                    lat_sc, lon_sc = perturb_prior(float(r["lat_gtruth"]), float(r["lon_gtruth"]), rng)
                    r["lat_sc"] = f"{lat_sc:.6f}"
                    r["lon_sc"] = f"{lon_sc:.6f}"
        else:
            rng = random.Random(seed)
            by_band = defaultdict(list)
            for r in rows:
                by_band[alt_band(float(r["alt"]))].append(r)
            for band in ALT_BAND_NAMES:
                group = list(by_band[band])
                rng.shuffle(group)
                n_tune = int(round(len(group) * 0.20))
                for i, orig in enumerate(group):
                    r = dict(orig)
                    lat_sc, lon_sc = perturb_prior(float(r["lat_gtruth"]), float(r["lon_gtruth"]), rng)
                    r["lat_sc"] = f"{lat_sc:.6f}"
                    r["lon_sc"] = f"{lon_sc:.6f}"
                    if i < n_tune:
                        tune_rows.append(r)
                    else:
                        test_rows.append(r)
            # Adjust exact 100/400 if rounding caused +/-1
            while len(tune_rows) > 100:
                test_rows.append(tune_rows.pop())
            while len(tune_rows) < 100:
                tune_rows.append(test_rows.pop())
            tune_rows.sort(key=lambda r: r["filename"])
            test_rows.sort(key=lambda r: r["filename"])

        for split_name, srows in [("tune100", tune_rows), ("test400", test_rows)]:
            with (sdir / f"{split_name}.csv").open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fieldnames)
                w.writeheader()
                w.writerows(srows)

        manifest = {
            "seed": seed,
            "n_tune": len(tune_rows),
            "n_test": len(test_rows),
            "tune_bands": dict(Counter(alt_band(float(r["alt"])) for r in tune_rows)),
            "test_bands": dict(Counter(alt_band(float(r["alt"])) for r in test_rows)),
            "tune_files": [r["filename"] for r in tune_rows],
            "test_files": [r["filename"] for r in test_rows],
        }
        (sdir / "manifest.json").write_text(json.dumps(manifest, indent=2))
        print(f"seed {seed}: tune={len(tune_rows)} {manifest['tune_bands']} | test={len(test_rows)} {manifest['test_bands']}")


# ---------------------------------------------------------------------------
# Helper: configure sd.settings inside worker process
# ---------------------------------------------------------------------------
def _setup_sd_env(code_dir: str, map_dir: str, models_dir: str, store_dir: str, images_dir: str,
                  backbone: str, fine_schedule: str, fine_matching: bool):
    os.environ["SD_MAP"] = map_dir
    os.environ["SD_MODELS"] = models_dir
    os.environ["SD_PREPROCESS"] = store_dir
    os.environ["SD_IMAGES"] = images_dir
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    if code_dir not in sys.path:
        sys.path.insert(0, code_dir)
    from sd import settings
    settings.MAP_DIR = map_dir
    settings.MODELS_DIR = models_dir
    settings.PREPROCESS_DIR = store_dir
    settings.IMAGES_DIR = images_dir
    settings.CAEVL_WEIGHTS = os.path.join(models_dir, "caevl", "caevl.pt")
    settings.MIXVPR_WEIGHTS = os.path.join(models_dir, "mixvpr", "mixvpr_all_scenes_vicregl.pt")
    settings.DISK_LG_WEIGHTS = os.path.join(models_dir, "disklg", "epipolar-save.pth")
    settings.DISK_LG_CKPT = os.path.join(models_dir, "disklg", "lg_disk_epipolar_v1_p67.pt")
    settings.PNP_DEM = os.path.join(models_dir, "dem", "Copernicus_DSM_COG_10_N27_00_E071_00_DEM.tif")
    settings.RETRIEVAL_ENCODER = backbone
    settings.FINE_SCHEDULE = fine_schedule
    settings.FINE_MATCHING = fine_matching
    settings.PYRAMID_IN_RAM = False
    settings.MAP_PAGECACHE_DROP = False   # 314 GB RAM server; avoid unnecessary fadvise contention across 8 workers
    settings.NUMPY_HUGEPAGE = False
    settings.DIAG = False
    return settings


# ---------------------------------------------------------------------------
# Subcommand 2: coarse (parallel across GPUs)
# ---------------------------------------------------------------------------
def _coarse_worker(gpu_id: int, tasks: list[tuple[int, str, dict]], cfg: dict, out_part_path: str):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    settings = _setup_sd_env(
        cfg["code_dir"], cfg["map_dir"], cfg["models_dir"], cfg["store_dir"], cfg["images_dir"],
        backbone=cfg["backbone"], fine_schedule="t9", fine_matching=False,
    )
    from sd.localise import Localiser
    from sd.query import fnum, prepare

    loc = Localiser()
    k_max = int(cfg["k_max"])
    with open(out_part_path, "w", encoding="utf-8") as fout:
        for seed, split_name, meta in tasks:
            t0 = time.time()
            loc._tl, loc._t0 = [("start", 0.0, 0.0)], t0
            img_path = os.path.join(cfg["images_dir"], meta["filename"])
            lat_sc, lon_sc = fnum(meta, "lat_sc"), fnum(meta, "lon_sc")
            lat_gt, lon_gt = fnum(meta, "lat_gtruth"), fnum(meta, "lon_gtruth")
            alt_m = fnum(meta, "alt")

            t_p = time.time()
            q = prepare(meta, img_path)
            loc._mark("prepare", t_p)
            info = {"tl": loc._tl}
            g, cands = loc.candidates(q, lat_sc, lon_sc, info, k=k_max)
            coarse_wall_s = time.time() - t0

            # Compute coarse recall rank: tile covers ground truth if distance <= 0.5 * 256 * g * sqrt(2)
            # (using standard 0.5 * tile_m * 1.4142 cover radius around footprint centre)
            ce, cn = q["centre_offset_m"]
            from sd import geo
            fp_gt_lat, fp_gt_lon = geo.local_to_latlon(ce, cn, lat_gt, lon_gt)
            half_tile_m = 0.5 * settings.TILE_PX * float(g)
            cover_r_m = half_tile_m * math.sqrt(2.0)
            true_rank = None
            min_dist_m = float("inf")
            cands_ser = []
            for rank_i, (la, lo, sc) in enumerate(cands, 1):
                cands_ser.append([round(float(la), 8), round(float(lo), 8), round(float(sc), 5)])
                dm = haversine_m(float(la), float(lo), float(fp_gt_lat), float(fp_gt_lon))
                if dm < min_dist_m:
                    min_dist_m = dm
                if true_rank is None and dm <= cover_r_m:
                    true_rank = rank_i

            rec = {
                "seed": seed,
                "split": split_name,
                "backbone": cfg["backbone"],
                "filename": meta["filename"],
                "meta": meta,
                "alt_m": alt_m,
                "band": alt_band(alt_m),
                "g": float(g),
                "n_cand": len(cands_ser),
                "cands": cands_ser,
                "coarse_tl": list(loc._tl),
                "coarse_wall_s": round(coarse_wall_s, 4),
                "true_rank": true_rank,
                "min_cand_dist_m": round(min_dist_m, 2) if math.isfinite(min_dist_m) else None,
            }
            fout.write(json.dumps(rec) + "\n")


def cmd_coarse(args):
    gpus = [int(x) for x in args.gpus.split(",")]
    n_workers = len(gpus) * args.workers_per_gpu
    out_dir = Path(args.out_dir) / "coarse"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Gather all (seed, split, meta) items across requested seeds
    all_items = []
    for seed in args.seeds:
        sdir = Path(args.splits_dir) / f"seed_{seed}"
        for split_name in ("tune100", "test400"):
            with (sdir / f"{split_name}.csv").open() as f:
                for row in csv.DictReader(f):
                    all_items.append((seed, split_name, row))

    print(f"[coarse] backbone={args.backbone} total_frames={len(all_items)} workers={n_workers} gpus={gpus} k_max={args.k_max}")
    t_start = time.time()
    shards = [all_items[i::n_workers] for i in range(n_workers)]
    cfg = {
        "code_dir": args.code_dir, "map_dir": args.map_dir, "models_dir": args.models_dir,
        "store_dir": args.store_dir, "images_dir": args.images_dir,
        "backbone": args.backbone, "k_max": args.k_max,
    }
    ctx = mp.get_context("spawn")
    procs = []
    part_paths = []
    for wi in range(n_workers):
        gpu_id = gpus[wi % len(gpus)]
        pp = str(out_dir / f".part_{args.backbone}_{wi}.jsonl")
        part_paths.append(pp)
        p = ctx.Process(target=_coarse_worker, args=(gpu_id, shards[wi], cfg, pp))
        p.start()
        procs.append(p)
    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"coarse worker exited with code {p.exitcode}")

    # Merge by seed and compute recall tables
    by_seed = defaultdict(list)
    for pp in part_paths:
        with open(pp) as f:
            for line in f:
                rec = json.loads(line)
                by_seed[rec["seed"]].append(rec)
        os.remove(pp)

    recall_summary = {}
    for seed in args.seeds:
        recs = sorted(by_seed[seed], key=lambda r: (r["split"], r["filename"]))
        out_path = out_dir / f"{args.backbone}_seed{seed}.jsonl"
        with out_path.open("w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
        # Compute R@k on test400 and tune100
        rs = {}
        for sp in ("tune100", "test400"):
            sr = [r for r in recs if r["split"] == sp]
            n = len(sr)
            rs[sp] = {
                f"R@{k}": round(sum(1 for r in sr if r["true_rank"] is not None and r["true_rank"] <= k) / max(1, n), 4)
                for k in (1, 4, 16, 20, 24, 28, 32, 36, 48, 52)
            }
            rs[sp]["coarse_mean_s"] = round(float(np.mean([r["coarse_wall_s"] for r in sr])), 3)
        recall_summary[str(seed)] = rs
        print(f"  [{args.backbone} seed={seed}] test400: "
              + " ".join(f"{k}={v*100:.1f}%" for k, v in rs["test400"].items() if k.startswith("R@")))

    (out_dir / f"{args.backbone}_recall_summary.json").write_text(json.dumps(recall_summary, indent=2))
    print(f"[coarse] {args.backbone} finished in {time.time() - t_start:.1f} s")


# ---------------------------------------------------------------------------
# Subcommand 3: fine (parallel across GPUs)
# ---------------------------------------------------------------------------
def _make_tier_cfg_dict(settings, tier: str, k_stage1: int, s2b_gap: int = 4) -> tuple[dict, int]:
    """Build tier config dict with expanded Stage 1 (s1_k=k_stage1) and Stage 2b gap (+s2b_gap)."""
    d = dict(settings.T_TIERS[tier])
    d["s1_k"] = int(k_stage1)
    if d.get("s2b_enabled"):
        d["s2b_k_tail_max"] = int(k_stage1 + s2b_gap)
        k_need = int(k_stage1 + s2b_gap)
    else:
        k_need = int(k_stage1)
    return d, k_need


def _sum_stage_cols(coarse_tl: list, fine_tl: list, total_wall_s: float) -> dict[str, float]:
    sums = {c: 0.0 for c in STAGE_COLS}
    for tl in (coarse_tl, fine_tl):
        for item in tl:
            if len(item) != 3 or item[0] == "start":
                continue
            col = RAW_TO_COL.get(item[0], "t_overhead_s")
            sums[col] += max(0.0, float(item[2]) - float(item[1]))
    attr = sum(v for k, v in sums.items() if k != "t_overhead_s")
    sums["t_overhead_s"] = max(0.0, total_wall_s - attr)
    return {k: round(v, 4) for k, v in sums.items()}


def _summarize_split(records: list[dict]) -> dict:
    n = len(records)
    if not n:
        return {}
    matched = [r for r in records if r["status"] == "match"]
    wrongs = [r for r in records if r["wrong"]]
    errs = [r["err_m"] for r in matched if r["err_m"] is not None]
    pts = sum(r["points"] for r in records)
    score60 = 60.0 * pts / (10.0 * n)
    gpu_lat = sorted(r["total_wall_s"] for r in records)
    fine_lat = sorted(r["fine_wall_s"] for r in records)
    orin_lat = sorted(r["orin_model_s"] for r in records)

    def _q(v):
        return {
            "mean": round(float(np.mean(v)), 3),
            "median": round(float(np.median(v)), 3),
            "p95": round(float(np.percentile(v, 95)), 3),
            "max": round(float(v[-1]), 3),
        }

    by_alt = {}
    for band in ALT_BAND_NAMES:
        br = [r for r in records if r["band"] == band]
        bn = len(br)
        if not bn:
            continue
        bm = [r for r in br if r["status"] == "match"]
        bw = [r for r in br if r["wrong"]]
        be = [r["err_m"] for r in bm if r["err_m"] is not None]
        bp = sum(r["points"] for r in br)
        by_alt[band] = {
            "n": bn,
            "matched": len(bm),
            "availability": round(len(bm) / bn, 4),
            "wrong": len(bw),
            "score60": round(60.0 * bp / (10.0 * bn), 2),
            "med_err_m": round(float(np.median(be)), 2) if be else None,
            "gpu_wall_s": _q(sorted(r["total_wall_s"] for r in br)),
            "orin_fine_s": _q(sorted(r["orin_model_s"] for r in br)),
        }

    return {
        "n": n,
        "matched": len(matched),
        "availability": round(len(matched) / n, 4),
        "wrong": len(wrongs),
        "wrong_frames": [{"filename": r["filename"], "alt_m": round(r["alt_m"], 1),
                          "err_m": round(r["err_m"], 1), "stage_exit": r["stage_exit"],
                          "cand_idx": r["cand_idx"]} for r in wrongs],
        "points": pts,
        "score60": round(score60, 2),
        "med_err_m": round(float(np.median(errs)), 2) if errs else None,
        "p90_err_m": round(float(np.percentile(errs, 90)), 2) if errs else None,
        "gpu_total_s": _q(gpu_lat),
        "gpu_fine_s": _q(fine_lat),
        "orin_fine_s": _q(orin_lat),
        "exit_stages": dict(Counter(r["stage_exit"] for r in records)),
        "by_altitude": by_alt,
    }


def _fine_worker(gpu_id: int, jobs: list[dict], cfg: dict):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    settings = _setup_sd_env(
        cfg["code_dir"], cfg["map_dir"], cfg["models_dir"], cfg["store_dir"], cfg["images_dir"],
        backbone="caevl", fine_schedule="t9", fine_matching=True,
    )
    from sd import ttiers
    from sd.localise import Localiser
    from sd.query import fnum, prepare

    # Load ONE Localiser (gives us matcher2=DISK+LG p100, maps=MapSet mmap, tdem, evaluate_matches)
    loc = Localiser()
    out_runs = Path(cfg["out_dir"]) / "runs"

    # Cache coarse JSONLs per (backbone, seed) in worker RAM (tiny ~5 MB each)
    coarse_cache: dict[tuple[str, int], list[dict]] = {}

    for job in jobs:
        backbone, seed, k_val, tier = job["backbone"], job["seed"], job["k"], job["tier"]
        run_name = f"{backbone}_k{k_val}_{tier}_seed{seed}"
        rdir = out_runs / run_name
        rdir.mkdir(parents=True, exist_ok=True)
        sum_file = rdir / "summary.json"
        if sum_file.exists() and not cfg["overwrite"]:
            continue

        ckey = (backbone, seed)
        if ckey not in coarse_cache:
            cpath = Path(cfg["out_dir"]) / "coarse" / f"{backbone}_seed{seed}.jsonl"
            coarse_cache[ckey] = [json.loads(line) for line in cpath.open()]
        coarse_recs = coarse_cache[ckey]

        tier_dict, k_need = _make_tier_cfg_dict(settings, tier, k_val, s2b_gap=cfg["s2b_gap"])
        tcfg = ttiers.tier_cfg(tier_dict)
        t_job0 = time.time()
        results = []

        for idx, crec in enumerate(coarse_recs):
            meta = crec["meta"]
            fname = crec["filename"]
            img_path = os.path.join(cfg["images_dir"], fname)
            lat_sc, lon_sc = fnum(meta, "lat_sc"), fnum(meta, "lon_sc")
            lat_gt, lon_gt = fnum(meta, "lat_gtruth"), fnum(meta, "lon_gtruth")
            alt_m = float(crec["alt_m"])
            cam_fx = fnum(meta, "cam_fx")
            g = float(crec["g"])
            cands_latlon = [(c[0], c[1]) for c in crec["cands"][:k_need]]

            t0_fine = time.time()
            fine_tl = []

            def _mark(st, t_s):
                fine_tl.append((st, round(t_s - t0_fine, 4), round(time.time() - t0_fine, 4)))

            q = prepare(meta, img_path)
            dem, dem_active, dem_reason = loc._t_dem_for(lat_sc, lon_sc)
            cfg_use = ttiers.tier_cfg(dict(tier_dict))
            if not dem_active and cfg_use.takeoff_dem_m is not None:
                cfg_use.takeoff_dem_m = None

            budget = ttiers.Budget(t0_fine, settings.DEADLINE_S, settings.T_COST_PRIOR_S, loc.cancel)
            env = {"matcher": loc.matcher2, "maps": loc.maps, "dem": dem, "evaluate": loc.evaluate_matches}
            out = ttiers.run_on_list(env, q, meta, g, lat_sc, lon_sc, cands_latlon, cfg_use, {},
                                     budget=budget, mark=_mark)
            fine_wall_s = time.time() - t0_fine
            coarse_wall_s = float(crec["coarse_wall_s"])
            total_wall_s = coarse_wall_s + fine_wall_s

            status = "match" if out["answered"] else "no_match"
            est_lat = float(out["est_lat"]) if out["answered"] else None
            est_lon = float(out["est_lon"]) if out["answered"] else None
            err_m = haversine_m(est_lat, est_lon, lat_gt, lon_gt) if est_lat is not None else None
            pts, sigma_m, is_wrong = score_frame(status, err_m, alt_m, cam_fx)
            orin_fine_s = round(float(ttiers.calibrated_orin_nx_15w_s(out["ops"])), 3)
            stage_sums = _sum_stage_cols(crec["coarse_tl"], fine_tl, total_wall_s)

            rec = {
                "run_name": run_name,
                "backbone": backbone,
                "k_stage1": k_val,
                "k_need": k_need,
                "tier": tier,
                "seed": seed,
                "split": crec["split"],
                "idx": idx,
                "filename": fname,
                "alt_m": round(alt_m, 3),
                "band": crec["band"],
                "lat_sc": lat_sc,
                "lon_sc": lon_sc,
                "lat_gtruth": lat_gt,
                "lon_gtruth": lon_gt,
                "cam_fx": cam_fx,
                "true_rank": crec["true_rank"],
                "status": status,
                "est_lat": est_lat,
                "est_lon": est_lon,
                "err_m": round(err_m, 4) if err_m is not None else None,
                "sigma_m": round(sigma_m, 4),
                "points": pts,
                "wrong": int(is_wrong),
                "stage_exit": out["stage"],
                "cand_idx": int(out["cand_idx"]),
                "inliers": int(out["inliers"]),
                "reproj_px": round(float(out["reproj_px"]), 3) if out["reproj_px"] is not None and math.isfinite(out["reproj_px"]) else None,
                "dem_active": dem_active,
                "dem_reason": dem_reason,
                "refused": out.get("refused") or "",
                "coarse_wall_s": round(coarse_wall_s, 4),
                "fine_wall_s": round(fine_wall_s, 4),
                "total_wall_s": round(total_wall_s, 4),
                "orin_model_s": orin_fine_s,
                **stage_sums,
                "ops": out["ops"],
                "coarse_tl": crec["coarse_tl"],
                "fine_tl": fine_tl,
            }
            results.append(rec)

        # Write per-query CSV + JSONL
        csv_cols = [
            "run_name", "backbone", "k_stage1", "k_need", "tier", "seed", "split", "idx", "filename",
            "alt_m", "band", "lat_sc", "lon_sc", "lat_gtruth", "lon_gtruth", "cam_fx", "true_rank",
            "status", "est_lat", "est_lon", "err_m", "sigma_m", "points", "wrong",
            "stage_exit", "cand_idx", "inliers", "reproj_px", "dem_active", "refused",
            "coarse_wall_s", "fine_wall_s", "total_wall_s", "orin_model_s",
            *STAGE_COLS,
        ]
        with (rdir / "per_query.csv").open("w", newline="", encoding="utf-8") as fcsv, \
             (rdir / "per_query.jsonl").open("w", encoding="utf-8") as fjl:
            w = csv.DictWriter(fcsv, fieldnames=csv_cols)
            w.writeheader()
            for r in results:
                w.writerow({c: r.get(c, "") for c in csv_cols})
                fjl.write(json.dumps(r) + "\n")

        summary = {
            "run_name": run_name,
            "backbone": backbone,
            "k_stage1": k_val,
            "k_need": k_need,
            "tier": tier,
            "seed": seed,
            "gpu_id": gpu_id,
            "elapsed_s": round(time.time() - t_job0, 1),
            "tune100": _summarize_split([r for r in results if r["split"] == "tune100"]),
            "test400": _summarize_split([r for r in results if r["split"] == "test400"]),
        }
        sum_file.write_text(json.dumps(summary, indent=2))
        t4 = summary["test400"]
        t1 = summary["tune100"]
        print(
            f"[GPU {gpu_id}] {run_name:28s} | tune={t1['score60']:5.2f}/60 (W={t1['wrong']}) | "
            f"test={t4['score60']:5.2f}/60 (avail={t4['availability']*100:4.1f}%, W={t4['wrong']}, med={t4['med_err_m']}m) | "
            f"orin_fine mean={t4['orin_fine_s']['mean']:.2f}s max={t4['orin_fine_s']['max']:.2f}s | {summary['elapsed_s']:.0f}s",
            flush=True,
        )


def cmd_fine(args):
    gpus = [int(x) for x in args.gpus.split(",")]
    n_workers = len(gpus) * args.workers_per_gpu
    tiers = args.tiers.split(",")
    jobs = []
    # 1. CAEVL across all requested K values (e.g., 16,24,32,48)
    for k_val in [int(x) for x in args.caevl_ks.split(",")]:
        for seed in args.seeds:
            for tier in tiers:
                jobs.append({"backbone": "caevl", "seed": seed, "k": k_val, "tier": tier})
    # 2. MixVPR across requested K values (default: 16)
    if args.mixvpr_ks:
        for k_val in [int(x) for x in args.mixvpr_ks.split(",")]:
            for seed in args.seeds:
                for tier in tiers:
                    jobs.append({"backbone": "mixvpr", "seed": seed, "k": k_val, "tier": tier})

    print(f"[fine] total_jobs={len(jobs)} workers={n_workers} gpus={gpus} s2b_gap={args.s2b_gap}")
    t0 = time.time()
    # Round-robin distribute jobs so heavy T10/T11/K=48 jobs balance evenly across workers
    buckets = [jobs[i::n_workers] for i in range(n_workers)]
    cfg = {
        "code_dir": args.code_dir, "map_dir": args.map_dir, "models_dir": args.models_dir,
        "store_dir": args.caevl_store, "images_dir": args.images_dir,
        "out_dir": args.out_dir, "s2b_gap": args.s2b_gap, "overwrite": args.overwrite,
    }
    ctx = mp.get_context("spawn")
    procs = []
    for wi in range(n_workers):
        if not buckets[wi]:
            continue
        gpu_id = gpus[wi % len(gpus)]
        p = ctx.Process(target=_fine_worker, args=(gpu_id, buckets[wi], cfg))
        p.start()
        procs.append(p)
    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"fine worker exited with code {p.exitcode}")
    print(f"[fine] ALL {len(jobs)} jobs finished in {time.time() - t0:.1f} s")


# ---------------------------------------------------------------------------
# Subcommand 4: live-parity (verify exact match against Localiser.localise())
# ---------------------------------------------------------------------------
def cmd_live_parity(args):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    settings = _setup_sd_env(
        args.code_dir, args.map_dir, args.models_dir, args.store_dir, args.images_dir,
        backbone="caevl", fine_schedule=args.tier, fine_matching=True,
    )
    from sd.localise import Localiser

    loc = Localiser()
    cached_p = Path(args.out_dir) / "runs" / f"caevl_k16_{args.tier}_seed42" / "per_query.jsonl"
    cached = {r["filename"]: r for r in (json.loads(l) for l in cached_p.open()) if r["split"] == "test400"}
    test_csv = Path(args.splits_dir) / "seed_42" / "test400.csv"
    rows = list(csv.DictReader(test_csv.open()))[: args.limit]
    exact, diffs = 0, []
    for meta in rows:
        fn = meta["filename"]
        st, la, lo, _cf, info = loc.localise(os.path.join(args.images_dir, fn), meta)
        cr = cached[fn]
        same_st = (st == cr["status"])
        same_stage = (info.get("t", {}).get("stage") == cr["stage_exit"])
        same_pos = True
        if st == "match" and cr["est_lat"] is not None:
            same_pos = haversine_m(la, lo, cr["est_lat"], cr["est_lon"]) < 0.05
        if same_st and same_stage and same_pos:
            exact += 1
        else:
            diffs.append({"filename": fn, "live": (st, info.get("t", {}).get("stage")),
                          "cached": (cr["status"], cr["stage_exit"])})
    print(f"[live-parity] caevl k=16 {args.tier} seed=42: {exact}/{len(rows)} exact matches (diffs={len(diffs)})")
    if diffs:
        print("  sample diffs:", diffs[:5])


# ---------------------------------------------------------------------------
# Subcommand 5: aggregate (multi-seed summary tables + publication plots)
# ---------------------------------------------------------------------------
def cmd_aggregate(args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(args.out_dir)
    runs_dir = out_dir / "runs"
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    all_sums = {}
    for sp in sorted(runs_dir.glob("*/summary.json")):
        d = json.loads(sp.read_text())
        key = (d["backbone"], d["k_stage1"], d["tier"], d["seed"])
        all_sums[key] = d

    seeds = args.seeds
    tiers = ["t8", "t9", "t10", "t11"]
    tier_labels = {"t8": "T8", "t9": "T9", "t10": "T10", "t11": "T11"}
    tier_colors = {"t8": "#2B8CBE", "t9": "#2CA25F", "t10": "#D95F02", "t11": "#7570B3"}

    def agg_group(backbone: str, k_val: int, tier: str, split: str = "test400") -> dict | None:
        vals = [all_sums[(backbone, k_val, tier, s)][split] for s in seeds if (backbone, k_val, tier, s) in all_sums]
        if not vals:
            return None
        scores = [v["score60"] for v in vals]
        avails = [v["availability"] * 100.0 for v in vals]
        wrongs = [v["wrong"] for v in vals]
        meds = [v["med_err_m"] for v in vals if v["med_err_m"] is not None]
        orin_means = [v["orin_fine_s"]["mean"] for v in vals]
        orin_p95s = [v["orin_fine_s"]["p95"] for v in vals]
        orin_maxs = [v["orin_fine_s"]["max"] for v in vals]
        gpu_means = [v["gpu_total_s"]["mean"] for v in vals]
        by_alt = {}
        for b in ALT_BAND_NAMES:
            bv = [v["by_altitude"][b] for v in vals if b in v["by_altitude"]]
            if bv:
                by_alt[b] = {
                    "score60_mean": round(float(np.mean([x["score60"] for x in bv])), 2),
                    "score60_std": round(float(np.std([x["score60"] for x in bv])), 2),
                    "avail_mean": round(float(np.mean([x["availability"] * 100 for x in bv])), 1),
                    "wrong_total": int(sum(x["wrong"] for x in bv)),
                    "orin_mean_s": round(float(np.mean([x["orin_fine_s"]["mean"] for x in bv])), 2),
                    "orin_max_s": round(float(np.max([x["orin_fine_s"]["max"] for x in bv])), 2),
                }
        return {
            "n_seeds": len(vals),
            "score60_mean": round(float(np.mean(scores)), 2),
            "score60_std": round(float(np.std(scores)), 2),
            "per_seed_score60": {str(s): all_sums[(backbone, k_val, tier, s)][split]["score60"]
                                 for s in seeds if (backbone, k_val, tier, s) in all_sums},
            "avail_mean_pct": round(float(np.mean(avails)), 2),
            "wrong_total": int(sum(wrongs)),
            "wrong_per_seed": {str(s): all_sums[(backbone, k_val, tier, s)][split]["wrong"]
                               for s in seeds if (backbone, k_val, tier, s) in all_sums},
            "med_err_mean_m": round(float(np.mean(meds)), 2) if meds else None,
            "orin_fine_mean_s": round(float(np.mean(orin_means)), 2),
            "orin_fine_p95_s": round(float(np.mean(orin_p95s)), 2),
            "orin_fine_max_s": round(float(np.max(orin_maxs)), 2),
            "gpu_total_mean_s": round(float(np.mean(gpu_means)), 3),
            "by_altitude": by_alt,
        }

    report = {"seeds": seeds, "test400": {}, "tune100": {}}
    caevl_ks = [int(x) for x in args.caevl_ks.split(",")]
    for sp in ("tune100", "test400"):
        for bb, ks in [("caevl", caevl_ks), ("mixvpr", [16])]:
            for k in ks:
                for t in tiers:
                    g = agg_group(bb, k, t, sp)
                    if g:
                        report[sp][f"{bb}_k{k}_{t}"] = g

    (out_dir / "multiseed_summary.json").write_text(json.dumps(report, indent=2))

    # Plot 1: CAEVL vs MixVPR (K=16) across T8/T9/T10/T11
    plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3, "figure.facecolor": "white"})
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2), dpi=180)
    x = np.arange(len(tiers))
    w = 0.35
    for idx_bb, (bb, col, lbl) in enumerate([("caevl", "#2B5C8F", "CAEVL CNN (pre-centred)"),
                                              ("mixvpr", "#E15759", "MixVPR ResNet-50 (pre-centred)")]):
        means = [report["test400"].get(f"{bb}_k16_{t}", {}).get("score60_mean", 0) for t in tiers]
        stds = [report["test400"].get(f"{bb}_k16_{t}", {}).get("score60_std", 0) for t in tiers]
        wrongs = [report["test400"].get(f"{bb}_k16_{t}", {}).get("wrong_total", 0) for t in tiers]
        bars = axes[0].bar(x + (idx_bb - 0.5) * w, means, width=w, yerr=stds, capsize=4, color=col, label=lbl)
        for bar, m, wr in zip(bars, means, wrongs):
            axes[0].text(bar.get_x() + bar.get_width() / 2, m + 1.1, f"{m:.2f}\n({wr}W)", ha="center", va="bottom",
                         fontsize=8.3, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([tier_labels[t] for t in tiers], fontweight="bold")
    axes[0].set_ylabel("Official Score (/60), mean ± std across 4 seeds")
    axes[0].set_title("CAEVL vs MixVPR Backbone Across T8–T11 (4-Seed test400, W = Total Wrong)")
    axes[0].set_ylim(0, 66)
    axes[0].legend(loc="lower right")

    # Right panel: Per-seed scatter for CAEVL K=16 across T8..T11
    for t in tiers:
        g = report["test400"].get(f"caevl_k16_{t}")
        if not g:
            continue
        ys = [g["per_seed_score60"].get(str(s), 0) for s in seeds]
        axes[1].plot(range(len(seeds)), ys, marker="o", lw=2.0, color=tier_colors[t],
                     label=f"{tier_labels[t]} (mean {g['score60_mean']:.2f} ± {g['score60_std']:.2f})")
    axes[1].set_xticks(range(len(seeds)))
    axes[1].set_xticklabels([f"seed {s}" + ("\n(=Jetson)" if s == 42 else "") for s in seeds], fontweight="bold")
    axes[1].set_ylabel("Official Score (/60)")
    axes[1].set_title("Cross-Seed Stability (CAEVL K=16, test400)")
    axes[1].legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(plots_dir / "multiseed_backbone_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # Plot 2: CAEVL Candidate Count Sweep K in {16, 24, 32, 48}
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=180)
    for t in tiers:
        ys_sc = [report["test400"].get(f"caevl_k{k}_{t}", {}).get("score60_mean", 0) for k in caevl_ks]
        ys_sd = [report["test400"].get(f"caevl_k{k}_{t}", {}).get("score60_std", 0) for k in caevl_ks]
        ys_wr = [report["test400"].get(f"caevl_k{k}_{t}", {}).get("wrong_total", 0) for k in caevl_ks]
        ys_om = [report["test400"].get(f"caevl_k{k}_{t}", {}).get("orin_fine_mean_s", 0) for k in caevl_ks]
        ys_ox = [report["test400"].get(f"caevl_k{k}_{t}", {}).get("orin_fine_max_s", 0) for k in caevl_ks]
        axes[0].errorbar(caevl_ks, ys_sc, yerr=ys_sd, marker="o", lw=2.0, capsize=4, color=tier_colors[t], label=tier_labels[t])
        axes[1].plot(caevl_ks, ys_wr, marker="s", lw=2.0, color=tier_colors[t], label=tier_labels[t])
        axes[2].plot(caevl_ks, ys_om, marker="o", lw=2.0, color=tier_colors[t], label=f"{tier_labels[t]} mean")
        axes[2].plot(caevl_ks, ys_ox, marker="^", lw=1.2, linestyle="--", color=tier_colors[t], alpha=0.75, label=f"{tier_labels[t]} max")
    axes[0].set_xticks(caevl_ks); axes[0].set_xlabel("Stage-1 Candidates K (Stage-2b = K+4)")
    axes[0].set_ylabel("Official Score (/60)"); axes[0].set_title("Accuracy vs Coarse Candidates K (4-Seed Mean ± Std)")
    axes[0].legend()
    axes[1].set_xticks(caevl_ks); axes[1].set_xlabel("Stage-1 Candidates K")
    axes[1].set_ylabel("Total -20 Wrong Answers (across 1,600 test frames)"); axes[1].set_title("Wrong-Answer Risk vs K")
    axes[1].legend()
    axes[2].axhline(23.0, color="#C0392B", linestyle=":", lw=1.3, label="Orin 15W fine budget (~23 s)")
    axes[2].set_xticks(caevl_ks); axes[2].set_xlabel("Stage-1 Candidates K")
    axes[2].set_ylabel("Modelled Jetson Orin NX 15W Fine Latency (s)"); axes[2].set_title("Orin 15W Fine Latency vs K (Mean & Max)")
    axes[2].legend(fontsize=7.8, ncol=2)
    fig.tight_layout()
    fig.savefig(plots_dir / "multiseed_k_sweep.png", bbox_inches="tight")
    plt.close(fig)

    # Plot 3: T11 vs T9 vs T10 by Altitude Band (Accuracy + Orin Fine Time)
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.2), dpi=180)
    xb = np.arange(len(ALT_BAND_NAMES))
    wb = 0.20
    for i, t in enumerate(tiers):
        g = report["test400"].get(f"caevl_k16_{t}", {})
        sc = [g.get("by_altitude", {}).get(b, {}).get("score60_mean", 0) for b in ALT_BAND_NAMES]
        om = [g.get("by_altitude", {}).get(b, {}).get("orin_mean_s", 0) for b in ALT_BAND_NAMES]
        b1 = axes[0].bar(xb + (i - 1.5) * wb, sc, width=wb, color=tier_colors[t], label=tier_labels[t])
        b2 = axes[1].bar(xb + (i - 1.5) * wb, om, width=wb, color=tier_colors[t], label=tier_labels[t])
        for bar, v in zip(b1, sc):
            axes[0].text(bar.get_x() + bar.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)
        for bar, v in zip(b2, om):
            axes[1].text(bar.get_x() + bar.get_width() / 2, v + 0.1, f"{v:.2f}s", ha="center", va="bottom", fontsize=7.5)
    axes[0].set_xticks(xb); axes[0].set_xticklabels(ALT_BAND_NAMES, fontweight="bold")
    axes[0].set_ylabel("Score (/60)"); axes[0].set_title("Score by Altitude Band (4-Seed Mean, CAEVL K=16)")
    axes[0].set_ylim(0, 68); axes[0].legend()
    axes[1].set_xticks(xb); axes[1].set_xticklabels(ALT_BAND_NAMES, fontweight="bold")
    axes[1].set_ylabel("Modelled Orin 15W Fine Time (s)"); axes[1].set_title("T11 Altitude Gate Effect: Mean Fine Latency by Band")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(plots_dir / "multiseed_t11_altitude_analysis.png", bbox_inches="tight")
    plt.close(fig)

    print(f"[aggregate] wrote {out_dir / 'multiseed_summary.json'} and 3 PNG charts to {plots_dir}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("make-splits")
    p1.add_argument("--d1-meta", required=True)
    p1.add_argument("--splits-dir", required=True)
    p1.add_argument("--jetson-seed42-manifest", default=None)
    p1.add_argument("--seeds", type=int, nargs="+", default=[42, 101, 202, 303])

    p2 = sub.add_parser("coarse")
    p2.add_argument("--backbone", required=True, choices=["caevl", "mixvpr"])
    p2.add_argument("--code-dir", required=True)
    p2.add_argument("--map-dir", required=True)
    p2.add_argument("--models-dir", required=True)
    p2.add_argument("--store-dir", required=True)
    p2.add_argument("--images-dir", required=True)
    p2.add_argument("--splits-dir", required=True)
    p2.add_argument("--out-dir", required=True)
    p2.add_argument("--seeds", type=int, nargs="+", default=[42, 101, 202, 303])
    p2.add_argument("--k-max", type=int, default=52)
    p2.add_argument("--gpus", default="0,1,2,3")
    p2.add_argument("--workers-per-gpu", type=int, default=2)

    p3 = sub.add_parser("fine")
    p3.add_argument("--code-dir", required=True)
    p3.add_argument("--map-dir", required=True)
    p3.add_argument("--models-dir", required=True)
    p3.add_argument("--caevl-store", required=True)
    p3.add_argument("--images-dir", required=True)
    p3.add_argument("--out-dir", required=True)
    p3.add_argument("--seeds", type=int, nargs="+", default=[42, 101, 202, 303])
    p3.add_argument("--tiers", default="t8,t9,t10,t11")
    p3.add_argument("--caevl-ks", default="16,24,32,48")
    p3.add_argument("--mixvpr-ks", default="16")
    p3.add_argument("--s2b-gap", type=int, default=4)
    p3.add_argument("--gpus", default="0,1,2,3")
    p3.add_argument("--workers-per-gpu", type=int, default=2)
    p3.add_argument("--overwrite", action="store_true")

    p4 = sub.add_parser("live-parity")
    p4.add_argument("--code-dir", required=True)
    p4.add_argument("--map-dir", required=True)
    p4.add_argument("--models-dir", required=True)
    p4.add_argument("--store-dir", required=True)
    p4.add_argument("--images-dir", required=True)
    p4.add_argument("--splits-dir", required=True)
    p4.add_argument("--out-dir", required=True)
    p4.add_argument("--tier", default="t11")
    p4.add_argument("--gpu", type=int, default=0)
    p4.add_argument("--limit", type=int, default=50)

    p5 = sub.add_parser("aggregate")
    p5.add_argument("--out-dir", required=True)
    p5.add_argument("--seeds", type=int, nargs="+", default=[42, 101, 202, 303])
    p5.add_argument("--caevl-ks", default="16,24,32,48")

    args = ap.parse_args()
    {"make-splits": cmd_make_splits, "coarse": cmd_coarse, "fine": cmd_fine,
     "live-parity": cmd_live_parity, "aggregate": cmd_aggregate}[args.cmd](args)


if __name__ == "__main__":
    main()
