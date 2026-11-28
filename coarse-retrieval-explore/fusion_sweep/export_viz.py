#!/usr/bin/env python3
"""Export a per-frame visual bundle of the test split for the outlier notebook (fusion_sweep/outliers.ipynb).

    export_viz.py [--rows H_heldout I_heldout] [--top 8] [--out DIR] [--device cuda]

Runs on kratos after the fusion sweep (needs processed_data, the DSMAC caches and fusion_sweep/results/test).
For every test frame it writes DIR/frames/<frame_id>.npz and copies the original drone image to
DIR/images/<file>, plus DIR/index.csv (one row per frame: ranks, failure-analysis features). DIR is meant to be
copied to the laptop's refdata/fusion_sweep_viz/ (git-ignored: it holds competition imagery).

npz contents (uint8 images, positions in metres east/north of the search centre lat_sc/lon_sc):
  preview, preview_valid           the north-up thermal preview the matchers used (native@cover, at the level GSD)
  gt, gt_valid                     the map crop centred on the true footprint centre, 256 px at the level GSD
  gt_context, gt_context_valid     the same centre, 512 px (twice the extent), for orientation
  overview, overview_valid, overview_half_m   the map around the search centre, 2 x 7.5 km, for the location plot
  <row>_pool_e, _pool_n, _pool_hit   every candidate of the row's 128 pool (pool order)
  <row>_crops, <row>_valid         the top --top candidates of each frozen row, 256 px crops, final order
  <row>_rank, _pool_rank, _e, _n, _hit, _cfog, _rift, _fused, _dist_m   per-candidate table
  truth_e, truth_n, tile_m, gsd
The final orders are recomputed with ensemble.final_order and the frozen JSONs, exactly as scored in the report;
the script asserts its first-hit rank equals results/test/frames.csv for every frame.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CRE_ROOT = os.path.dirname(HERE)
for _p in (CRE_ROOT, HERE, os.path.join(CRE_ROOT, "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cre import config  # noqa: E402
from fusion_sweep import ensemble as ens  # noqa: E402
from fusion_sweep import handcrafted_ref as ref  # noqa: E402
from fusion_sweep import match as M  # noqa: E402
from fusion_sweep import pools as P  # noqa: E402

CTX = 512
OV_PX = 640          # overview of the whole search area, rendered around the search centre
OV_R = 7500.0        # half-width of the overview (m): search radius 5 km + margin 0.5 km + up to half a tile


def first_dist_rank(e, n, te, tn, half):
    d = np.hypot(np.asarray(e) - te, np.asarray(n) - tn)
    h = np.flatnonzero(d <= half)
    return int(h[0] + 1) if h.size else None


def img_stats(gray_u8, valid):
    v = valid.astype(bool)
    if v.sum() < 16:
        return float("nan"), float("nan"), float("nan")
    edges = cv2.Canny(gray_u8, 30, 90) > 0
    inner = cv2.erode(v.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    return float(v.mean()), float(gray_u8[v].std()), float(edges[inner].mean()) if inner.any() else float("nan")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", nargs="+", default=["H_heldout", "I_heldout"])
    ap.add_argument("--top", type=int, default=8)
    ap.add_argument("--processed-dir", default=config.PROCESSED_DIR)
    ap.add_argument("--reports-dir", default=config.REPORTS_DIR)
    ap.add_argument("--sat-dir", default=config.SAT_DIR)
    ap.add_argument("--root", default=HERE, help="fusion_sweep directory (results/, frozen/)")
    ap.add_argument("--out", default=os.path.join(config.PROCESSED_DIR, "fusion_sweep_viz"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args(argv)

    specs = {r: json.load(open(os.path.join(a.root, "frozen", r + ".json"))) for r in a.rows}
    cands = ens.load_candidates(os.path.join(a.root, "results", "test", "candidates.csv"), expect_split="test")
    with open(os.path.join(a.root, "results", "test", "frames.csv"), newline="") as f:
        ref_ranks = {r["frame_id"]: r for r in csv.DictReader(f)}
    frames = M.list_split_frames(a.processed_dir, "test")
    if a.limit:
        frames = frames[: a.limit]
    from cre.qcache import _split_dirs
    img_dir = os.path.join(a.processed_dir, "devset", _split_dirs(os.path.join(a.processed_dir, "devset"))["test"],
                           "images")
    M._init_render(a.processed_dir, a.sat_dir)
    maps = M._MAPS
    from cre.vendor import geo
    backend = M.GpuBackend(a.device, 32, M._Inline())
    c0 = os.path.join(a.reports_dir, "test", "c0_heldout+dsmac", "cache")

    os.makedirs(os.path.join(a.out, "frames"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "images"), exist_ok=True)
    index = []
    for i, fr in enumerate(frames, 1):
        fid = fr.frame_id
        cache = np.load(os.path.join(c0, fid + ".npz"))
        te, tn, tile_m = float(cache["true_e"]), float(cache["true_n"]), float(cache["tile_m"])
        gsd, half = tile_m / M.TILE, tile_m / 2
        qg, qv = M.query_arrays(a.processed_dir, fid, tile_m)
        with np.load(os.path.join(a.processed_dir, "queries", "native@cover", fid + ".npz")) as z:
            prev_u8, prev_valid = z["preview"].astype(np.uint8), z["preview_valid"].astype(bool)
        # ground truth crop (+ context) and its matcher scores
        tg, tv, _ = M.render_task((fr.lat_sc, fr.lon_sc, gsd, [te], [tn]))
        lat, lon = geo.local_to_latlon(np.array([te]), np.array([tn]), fr.lat_sc, fr.lon_sc)
        ctx, ctx_v = maps.render(float(lat[0]), float(lon[0]), gsd, CTX, CTX)
        ov, ov_v = maps.render(fr.lat_sc, fr.lon_sc, 2 * OV_R / OV_PX, OV_PX, OV_PX)
        truth = backend.start(fid, qg, qv, tg, tv).result()
        out = {"preview": prev_u8, "preview_valid": prev_valid,
               "gt": np.round(tg[0] * 255).astype(np.uint8), "gt_valid": tv[0],
               "gt_context": np.round(np.clip(ctx, 0, 1) * 255).astype(np.uint8), "gt_context_valid": ctx_v,
               "overview": np.round(np.clip(ov, 0, 1) * 255).astype(np.uint8), "overview_valid": ov_v,
               "overview_half_m": OV_R, "search_radius_m": config.SEARCH_RADIUS_M,
               "truth_e": te, "truth_n": tn, "tile_m": tile_m, "gsd": gsd}
        row = {"frame_id": fid, "file": fr.filename, "band": fr.band, "alt": fr.alt,
               "yaw": fr.meta.get("yaw", ""), "pitch": fr.meta.get("pitch", ""), "roll": fr.meta.get("roll", ""),
               "prior_offset_m": round(float(np.hypot(te, tn)), 1), "tile_m": round(tile_m, 1),
               "gsd": round(gsd, 3),
               "truth_rank_caevl": first_dist_rank(cache["cand_e"], cache["cand_n"], te, tn, half),
               "truth_rank_dsmac_alone": first_dist_rank(cache["peak_e"], cache["peak_n"], te, tn, half),
               "truth_cfog_peak": float(truth["cfog_peak"][0]), "truth_rift_inliers": float(truth["rift_inliers"][0])}
        for r, spec in specs.items():
            F = cands[spec["pool"]].get(fid)
            if F is None:
                row[f"first_hit_{r}"] = ""
                continue
            order = ens.final_order(F, spec)
            fused = np.full(len(F.hit), np.nan)
            if spec.get("members"):
                N = min(int(spec["N"]), len(F.hit))
                fused[:N] = ens.fused_score(F, spec["members"], spec["kind"], N, spec.get("weights"))
            fh = ens.first_hit(F, order)
            want = ref_ranks[fid].get(f"first_hit_{r}", "")
            assert (str(fh) if fh is not None else "") == want, (fid, r, fh, want)
            top = order[: a.top]
            rows = [F.rows[j] for j in top]
            e = np.array([float(x["e"]) for x in rows])
            n = np.array([float(x["n"]) for x in rows])
            g, v, _ = M.render_task((fr.lat_sc, fr.lon_sc, gsd, e, n))
            pool_hit_ranks = [int(x["pool_rank"]) for x, h in zip(F.rows, F.hit) if h]
            out.update({f"{r}_crops": np.round(g * 255).astype(np.uint8), f"{r}_valid": v,
                        f"{r}_rank": np.arange(1, len(top) + 1),
                        f"{r}_pool_rank": np.array([int(x["pool_rank"]) for x in rows]),
                        f"{r}_e": e, f"{r}_n": n, f"{r}_hit": F.hit[top],
                        f"{r}_cfog": F.sig["cfog"][top], f"{r}_rift": F.sig["rift"][top],
                        f"{r}_fused": fused[top], f"{r}_dist_m": np.hypot(e - te, n - tn),
                        f"{r}_pool_e": np.array([float(x["e"]) for x in F.rows]),
                        f"{r}_pool_n": np.array([float(x["n"]) for x in F.rows]), f"{r}_pool_hit": F.hit})
            row[f"first_hit_{r}"] = "" if fh is None else fh
            row[f"truth_pool_rank_{r}"] = min(pool_hit_ranks) if pool_hit_ranks else ""
            row[f"top1_cfog_{r}"] = float(F.sig["cfog"][order[0]])
            row[f"top1_rift_{r}"] = float(F.sig["rift"][order[0]])
            row[f"top1_dist_m_{r}"] = round(float(np.hypot(e[0] - te, n[0] - tn)), 1)
        pv, ps, pe = img_stats(prev_u8, prev_valid)
        gv, gs, ge = img_stats(out["gt"], tv[0])
        row.update(preview_valid_frac=round(pv, 3), preview_std=round(ps, 2), preview_edge_density=round(pe, 4),
                   gt_valid_frac=round(gv, 3), gt_std=round(gs, 2), gt_edge_density=round(ge, 4))
        tmp = os.path.join(a.out, "frames", fid + ".tmp.npz")
        np.savez_compressed(tmp, **out)
        os.replace(tmp, os.path.join(a.out, "frames", fid + ".npz"))
        dst = os.path.join(a.out, "images", fr.filename)
        if not os.path.exists(dst):
            shutil.copyfile(os.path.join(img_dir, fr.filename), dst)
        index.append(row)
        if i % 40 == 0:
            print(f"  {i}/{len(frames)}", flush=True)
    cols = list(dict.fromkeys(k for r in index for k in r))
    with open(os.path.join(a.out, "index.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(index)
    print(f"wrote {len(index)} frames to {a.out}")


if __name__ == "__main__":
    main()
