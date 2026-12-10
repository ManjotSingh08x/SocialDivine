#!/usr/bin/env python3
"""Zero-touch held-out evaluation worker for parameter_gen/ arms on vitallab2 GPUs.

Applies SD_OVERRIDES + clean in-process hooks (without modifying submission/code/sd/) for:
  - query_mean_path (cross-site or synthetic query_mean.json, bypassing weights_sha256 only for deliberate cross-site tests)
  - centring_alpha  (unit(qt - alpha * thermal_mean))
  - b3_before_caevl (apply Huber flat-field before CAEVL preview encoding)
  - single_frame_dem_alt_tol (per-row DEM-roughness adaptive verify_alt_rel_tol)

Supports atomic --resume per frame so interrupted GPU workers never lose progress.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np


def score_points(status: str, err_m: float | None) -> float:
    """Official SocialDivine competition scoring: <=15m -> 10, 15..100m linear -> 0, >100m -> -10."""
    if status != "match" or err_m is None or not math.isfinite(err_m):
        return 0.0
    if err_m <= 15.0:
        return 10.0
    if err_m <= 100.0:
        return 10.0 * (100.0 - err_m) / 85.0
    return -10.0


def run_arm(
    manifest_path: Path,
    site: str,
    arm_id: str,
    submission_dir: Path,
    store_dir: Path,
    map_dir: Path,
    models_dir: Path,
    split_dir: Path,
    out_dir: Path,
    max_frames: int = 0,
    resume: bool = True,
) -> None:
    manifest = json.loads(manifest_path.read_text())
    arm = next(a for a in manifest["arms_by_site"][site] if a["arm_id"] == arm_id)
    sd_overrides = dict(arm.get("sd_overrides") or {})
    sd_overrides["FINE_SCHEDULE"] = "t13"
    hooks = dict(arm.get("hooks") or {})

    # Write temp SD_OVERRIDES JSON before importing sd.settings
    ovr_fd, ovr_path = tempfile.mkstemp(prefix=f"ovr_{site}_{arm_id}_", suffix=".json")
    os.close(ovr_fd)
    Path(ovr_path).write_text(json.dumps(sd_overrides))
    os.environ["SD_OVERRIDES"] = ovr_path
    os.environ["SD_MODELS"] = str(models_dir)
    os.environ["SD_MAP"] = str(map_dir)
    if str(submission_dir / "code") not in sys.path:
        sys.path.insert(0, str(submission_dir / "code"))

    from sd import centring, geo, localise, query, settings, t12_ops, ttiers

    # Verify overrides took effect
    cfg_active = settings.resolve_tier_config("t13")
    loc = localise.Localiser(str(store_dir))

    # --- Apply read-only in-process hooks ---
    active_hooks: Dict[str, Any] = {}
    if hooks.get("query_mean_path"):
        qm_p = Path(hooks["query_mean_path"])
        qd = json.loads(qm_p.read_text())
        mu = np.array(qd["mean"], dtype=np.float32)
        if mu.shape == (1024,) and np.isfinite(mu).all():
            loc.thermal_mean = mu
            active_hooks["query_mean_path"] = str(qm_p)
            active_hooks["query_mean_norm"] = round(float(np.linalg.norm(mu)), 5)

    if hooks.get("centring_alpha") is not None:
        alpha = float(hooks["centring_alpha"])
        active_hooks["centring_alpha"] = alpha

        def _qdesc_alpha(preview, valid=None):
            qt = loc.encoder(preview, valid, query=True)
            if loc.thermal_mean is not None and alpha != 0.0:
                qt = centring.unit(qt - alpha * loc.thermal_mean).astype(np.float32)
            return qt[0]

        loc.query_descriptor = _qdesc_alpha

    if hooks.get("b3_before_caevl"):
        active_hooks["b3_before_caevl"] = True
        orig_cands = loc.candidates

        def _cands_b3(q, lat_sc, lon_sc, info=None, k=None, meta=None, blk=None, deadline=None):
            if meta is not None:
                q_ff = t12_ops.ensure_shared_flatfield(q, meta)
                # Build 256x256 flat-fielded preview for CAEVL without mutating q["image"]
                im_f, vm_f = q_ff["image"], q_ff["valid"]
                prev_f = cv2.resize(np.clip(np.rint(im_f * 255.0), 0, 255).astype(np.uint8),
                                    (settings.TILE_PX, settings.TILE_PX), interpolation=cv2.INTER_AREA)
                prev_v = cv2.resize(vm_f.astype(np.uint8), (settings.TILE_PX, settings.TILE_PX),
                                    interpolation=cv2.INTER_NEAREST) > 0
                q_mod = dict(q, preview=prev_f, preview_valid=prev_v)
                return orig_cands(q_mod, lat_sc, lon_sc, info=info, k=k, meta=meta, blk=blk, deadline=deadline)
            return orig_cands(q, lat_sc, lon_sc, info=info, k=k, meta=meta, blk=blk, deadline=deadline)

        loc.candidates = _cands_b3

    if hooks.get("single_frame_dem_alt_tol"):
        active_hooks["single_frame_dem_alt_tol"] = True
        orig_rol = ttiers.run_on_list

        def _rol_sf_dem(env, q, meta, g, lat_sc, lon_sc, cands_ll, cfg, fcache, **kw):
            dem = env.get("dem")
            alt_m = max(30.0, float(q.get("agl") or query.fnum(meta, "alt")))
            iqr_z = 0.0
            if dem is not None and not getattr(dem, "is_flat", False):
                rad = float(settings.SEARCH_RADIUS_M)
                lin = np.linspace(-rad, rad, 17, dtype=np.float64)
                eg, ng = np.meshgrid(lin, lin)
                ins = (eg * eg + ng * ng) <= (rad * rad)
                las, los = geo.local_to_latlon(eg[ins], ng[ins], float(lat_sc), float(lon_sc))
                zs = np.asarray(dem.sample(las, los), dtype=np.float64)
                zf = zs[np.isfinite(zs)]
                if zf.size >= 16:
                    iqr_z = float(np.percentile(zf, 75) - np.percentile(zf, 25))
            # Single-frame per-row DEM-roughness adaptive alt_rel_tol: tight on flat, wider on steep hills
            tol = min(0.25, max(0.10, 0.10 + 0.5 * (iqr_z / alt_m)))
            cfg.verify_alt_rel_tol = float(tol)
            return orig_rol(env, q, meta, g, lat_sc, lon_sc, cands_ll, cfg, fcache, **kw)

        ttiers.run_on_list = _rol_sf_dem

    # Load held-out split
    with open(split_dir / "metadata.csv") as f:
        rows = list(csv.DictReader(f))
    if max_frames > 0:
        rows = rows[:max_frames]

    out_dir.mkdir(parents=True, exist_ok=True)
    frames_path = out_dir / f"frames_{site}_test400_{arm_id}.jsonl"
    summary_path = out_dir / f"summary_{site}_test400_{arm_id}.json"

    done_ids = set()
    existing_records: List[Dict[str, Any]] = []
    if resume and frames_path.is_file():
        for line in frames_path.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                done_ids.add(rec["frame_id"])
                existing_records.append(rec)

    t_run = time.time()
    print(f"[{site}:{arm_id}] Starting ({len(done_ids)}/{len(rows)} resumed) | ovr={sd_overrides} | hooks={active_hooks}", flush=True)

    with frames_path.open("a" if resume else "w") as fout:
        for idx, meta in enumerate(rows, 1):
            fid = meta["filename"]
            if fid in done_ids:
                continue
            img_path = str(split_dir / "images" / fid)
            gt_lat, gt_lon = float(meta["lat_gtruth"]), float(meta["lon_gtruth"])
            alt_m = float(meta["alt"])
            t0 = time.time()
            status, lat_est, lon_est, conf, info = loc.localise(img_path, meta, t0=t0)
            tot_s = time.time() - t0
            err_m = float(geo.haversine_m(lat_est, lon_est, gt_lat, gt_lon)) if (status == "match" and lat_est is not None) else None
            pts = score_points(status, err_m)
            tinfo = info.get("t", {})
            rec = {
                "idx": idx,
                "frame_id": fid,
                "alt": round(alt_m, 2),
                "arm_id": arm_id,
                "status": status,
                "stage": tinfo.get("stage", "rejected"),
                "cand_idx": tinfo.get("cand_idx", -1),
                "inliers": int(tinfo.get("inliers", 0)),
                "err_m": round(err_m, 3) if err_m is not None else None,
                "points": round(pts, 4),
                "level_g": info.get("level"),
                "dsmac_s": info.get("dsmac_s"),
                "rerank_s": info.get("rerank_s"),
                "orin_fine_s": tinfo.get("orin_model_s", 0.0),
                "total_s": round(tot_s, 3),
            }
            fout.write(json.dumps(rec) + "\n")
            fout.flush()
            existing_records.append(rec)
            if len(existing_records) % 50 == 0 or len(existing_records) == len(rows):
                pts_s = sum(r["points"] for r in existing_records)
                w_n = sum(1 for r in existing_records if r["status"] == "match" and r["points"] < 0)
                c_n = sum(1 for r in existing_records if r["status"] == "match" and r["points"] > 0)
                print(f"  [{site}:{arm_id} {len(existing_records):3d}/{len(rows)}] {time.time()-t_run:5.1f}s | pts={pts_s:.1f} ({pts_s/len(existing_records):.2f}/10) acc={100*c_n/len(existing_records):.1f}% W={w_n}", flush=True)

    # Write final atomic summary JSON
    def _band(rs):
        if not rs:
            return {"n": 0}
        pts_s = sum(r["points"] for r in rs)
        c_n = sum(1 for r in rs if r["status"] == "match" and r["points"] > 0)
        w_n = sum(1 for r in rs if r["status"] == "match" and r["points"] < 0)
        errs = [r["err_m"] for r in rs if r["status"] == "match" and r["points"] > 0 and r["err_m"] is not None]
        return {
            "n": len(rs),
            "points": round(pts_s, 2),
            "pts_out_of_10": round(pts_s / len(rs), 4),
            "correct": c_n,
            "acc_pct": round(100.0 * c_n / len(rs), 2),
            "wrong": w_n,
            "no_match": len(rs) - c_n - w_n,
            "med_err_m": round(statistics.median(errs), 2) if errs else None,
            "orin_fine_mean_s": round(statistics.mean(r.get("orin_fine_s", 0.0) for r in rs), 3),
        }

    summary = {
        "site": site,
        "arm_id": arm_id,
        "group": arm["group"],
        "param": arm["param"],
        "desc": arm["desc"],
        "manifest_sha256": manifest["manifest_sha256"],
        "sd_overrides": sd_overrides,
        "active_hooks": active_hooks,
        "active_settings_check": {
            "CENTRE_DESCRIPTORS": settings.CENTRE_DESCRIPTORS,
            "CAEVL_CANNY_QUERY": list(settings.CAEVL_CANNY_QUERY),
            "DSMAC_MIN_GSD": settings.DSMAC_MIN_GSD,
            "DSMAC_INTERLEAVE": settings.DSMAC_INTERLEAVE,
            "RERANK_WEIGHTS": list(settings.RERANK_WEIGHTS),
            "b2_dsmac_sweep_k": cfg_active["b2_dsmac_sweep_k"],
            "b13_dsmac_gsd": cfg_active["b13_dsmac_gsd"],
            "b13_dsmac_interleave": cfg_active["b13_dsmac_interleave"],
            "b13_rerank_weights": list(cfg_active["b13_rerank_weights"]),
            "s1_thr": cfg_active["s1_thr"],
            "verify_min_pnp_inliers": cfg_active["verify_min_pnp_inliers"],
            "verify_max_reproj_px": cfg_active["verify_max_reproj_px"],
            "verify_min_grid_occ": cfg_active["verify_min_grid_occ"],
            "verify_alt_rel_tol": cfg_active["verify_alt_rel_tol"],
        },
        "all": _band(existing_records),
        "lt200": _band([r for r in existing_records if r["alt"] < 200.0]),
        "ge200": _band([r for r in existing_records if r["alt"] >= 200.0]),
        "elapsed_s": round(time.time() - t_run, 1),
    }
    tmp_s = summary_path.with_suffix(".tmp")
    tmp_s.write_text(json.dumps(summary, indent=2))
    tmp_s.replace(summary_path)
    try:
        os.unlink(ovr_path)
    except OSError:
        pass
    print(
        f"[DONE {site}:{arm_id}] ALL={summary['all'].get('pts_out_of_10', 0.0):.2f}/10 (W={summary['all'].get('wrong', 0)}) | "
        f"<200={summary['lt200'].get('pts_out_of_10', 0.0):.2f} | >=200={summary['ge200'].get('pts_out_of_10', 0.0):.2f}",
        flush=True,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--site", required=True, choices=["pokhran", "dahisar"])
    ap.add_argument("--arm-id", required=True)
    ap.add_argument("--submission-dir", required=True)
    ap.add_argument("--store-dir", required=True)
    ap.add_argument("--map-dir", required=True)
    ap.add_argument("--models-dir", required=True)
    ap.add_argument("--split-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--no-resume", action="store_true")
    args = ap.parse_args()
    run_arm(
        manifest_path=Path(args.manifest),
        site=args.site,
        arm_id=args.arm_id,
        submission_dir=Path(args.submission_dir),
        store_dir=Path(args.store_dir),
        map_dir=Path(args.map_dir),
        models_dir=Path(args.models_dir),
        split_dir=Path(args.split_dir),
        out_dir=Path(args.out_dir),
        max_frames=args.max_frames,
        resume=not args.no_resume,
    )


if __name__ == "__main__":
    main()
