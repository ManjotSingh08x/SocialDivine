#!/usr/bin/env python3
"""Preliminary evaluation of a training milestone checkpoint (ckpt_p33 / p67 / p100), launched in the background by
train.py so results appear on Drive while training continues. Tune split only: the test split stays reserved for the
final frozen choice (sweep.py step 6).

  python milestone_eval.py --kind desc --ckpt runs/desc_disk_adapter/ckpt_p33.pt --pct 33
  python milestone_eval.py --kind lg   --ckpt runs/lg_disk_official/ckpt_p67.pt --pct 67 --extractor official

What it measures (margin m0.10, query x1.0, setting s0 = the 9.1 grid's default):
  desc  true-tile funnel on the 180 tune frames for the stage-1 descriptor with the official DISK-LightGlue:
        descriptor-NN precision / repeatability (the gate-1a quantities; matches are not meaningful, LightGlue was
        trained for the old descriptor space)
  lg    the same funnel for (extractor, retrained LightGlue) - GT-consistent matches / inliers (gate-1b quantity) -
        plus the full protocol on the 180 tune frames: points at thresholds 30 and the best tune threshold, answered,
        wrong (> 8 sigma), and the per-band table
Reference rows (official DISK-LG, F_disk) are computed once and cached. Output (Drive, via results/):
  results/milestones/<arm>.json  (summary, read by analyze_milestones.py)    results/milestones/gate_<arm>.csv
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import resource
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import exp  # noqa: E402

A, MS = exp.A, exp.MS
MARGIN, SETTING = "m0.10", 0
OUTDIR = os.path.join(A.OUT, "milestones")
FUNNEL_COLS = ("rep6", "nnprec6", "n_match", "match_gt12", "n_inl", "inl_gt12")
OUTCOME_COLS = (
    "answered", "points", "err_m", "err_sigma", "wrong_gt8",
    "chosen_rank", "chosen_hit", "chosen_inliers", "truth_fail_only_inside",
)


@contextlib.contextmanager
def _local_cache_ctx():
    """Temporarily redirect A.OUT to a local directory when FRE_LOCAL_CACHE is set or A.OUT resolves under
    Google Drive (/content/drive), keeping OUTDIR on the real results/milestones/."""
    old_out = A.OUT
    env_cache = os.environ.get("FRE_LOCAL_CACHE")
    use_local = bool(env_cache) or os.path.realpath(old_out).startswith("/content/drive")
    if use_local:
        local_dir = env_cache or "/tmp/fre_ms_cache"
        os.makedirs(local_dir, exist_ok=True)
        A.OUT = local_dir
    try:
        yield A.OUT
    finally:
        A.OUT = old_out


def _write_json_safe(path, obj):
    """Atomic JSON write with direct-write fallback for Google Drive / rclone FUSE rename races."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, default=str)
        f.flush()
    try:
        os.replace(tmp, path)
    except FileNotFoundError:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w") as f:
            json.dump(obj, f, indent=1, default=str)
            f.flush()


def _write_csv_safe(df, path):
    """Atomic CSV write with direct-write fallback for Google Drive / rclone FUSE rename races."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    df.to_csv(tmp, index=False)
    try:
        os.replace(tmp, path)
    except FileNotFoundError:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        df.to_csv(path, index=False)


def register(arm, ext, lg, subpixel=False, disk_weights="depth"):
    inner = f"fre|disk|{ext}|{lg}"
    extra = {}
    if subpixel:
        extra["subpixel"] = True
    if disk_weights != "depth":
        extra["disk_weights"] = disk_weights
    sets = exp._settings_with(**extra) if extra else exp.SETTINGS
    desc = f"milestone: extractor {ext}, LG {lg}" + (f" ({extra})" if extra else "")
    A.ARMS[arm] = (inner, sets, desc)
    A.ARM_DOCS[arm] = ("milestone checkpoint", "", "", "", "")
    return arm


def funnel(arm):
    import pandas as pd
    p = os.path.join(OUTDIR, f"gate_{arm}.csv")
    if not os.path.exists(p):
        exp.gate([arm], MARGIN, SETTING, log=print, out=p)
    d = pd.read_csv(p)
    cols = [c for c in ("rep6", "rep6_chance", "nnprec6", "n_match", "match_gt12", "n_inl", "inl_gt12") if c in d]
    med = d[cols].median().round(4).to_dict()
    med["accept_like"] = round(float((d.inl_gt12 >= 30).mean()), 4) if "inl_gt12" in d else None
    med["by_band_inl_gt12"] = d.groupby("group").inl_gt12.median().round(1).to_dict() if "inl_gt12" in d else {}
    return med


def _save_frames_csv(arm, d, best_thr, safe_thr, gpu_mem_peak_mb, rss_mb):
    """Write full per-query diagnostic CSV to OUTDIR/frames_<arm>.csv (must run while A.OUT points to caches)."""
    import numpy as np
    import pandas as pd

    frames_by_id = {}
    try:
        for ctx, L in MS.frames("tune"):
            frames_by_id[str(ctx["frame_id"])] = L
    except Exception:  # noqa: BLE001
        frames_by_id = {}

    base_thr = best_thr if best_thr in set(d["thr"].unique()) else int(d["thr"].iloc[0])
    base = (
        d[d["thr"] == base_thr]
        .sort_values(["frame_id", "coarse"])
        .drop_duplicates(subset=["frame_id", "coarse"])
        .reset_index(drop=True)
    )

    cache_info = {}
    for fid in base["frame_id"].unique():
        fid_s = str(fid)
        p = A.cache_file("tune", arm, MARGIN, SETTING, fid)
        if not os.path.exists(p):
            continue
        try:
            Z = MS.load_npz(p)
        except Exception:  # noqa: BLE001
            continue
        tq = float(Z["t_query_ms"]) if "t_query_ms" in Z else float("nan")
        rows_z = Z["rows"] if "rows" in Z else np.array([], dtype=np.int32)
        n_cands = int(len(rows_z))
        if "t_total_ms" in Z and len(Z["t_total_ms"]) > 0 and np.isfinite(Z["t_total_ms"]).any():
            t_cands_sum = float(np.nansum(Z["t_total_ms"]))
        else:
            t_cands_sum = float("nan")
        row_to_inl = (
            {int(r): int(v) for r, v in zip(rows_z, Z["inliers"])}
            if "inliers" in Z and len(Z["inliers"]) == len(rows_z) else {}
        )
        cache_info[fid_s] = {
            "t_query_ms": tq,
            "n_cands_matched": n_cands,
            "t_cands_sum": t_cands_sum,
            "row_to_inl": row_to_inl,
        }

    out = pd.DataFrame({
        "frame_id": base["frame_id"].astype(str),
        "group": base["group"],
        "coarse": base["coarse"],
        "alt_m": base["alt"] if "alt" in base else np.nan,
        "g_m": base["g_m"] if "g_m" in base else np.nan,
        "query_w": base["query_w"] if "query_w" in base else np.nan,
        "query_h": base["query_h"] if "query_h" in base else np.nan,
        "crop_w": base["crop_w"] if "crop_w" in base else np.nan,
        "crop_h": base["crop_h"] if "crop_h" in base else np.nan,
        "sigma_m": base["sigma"] if "sigma" in base else np.nan,
    })

    t_query_list, n_cands_list, t_total_list = [], [], []
    t_ms_per_cand_col = base["t_ms_per_cand"].tolist() if "t_ms_per_cand" in base else [float("nan")] * len(base)
    for fid_s, t_cand in zip(out["frame_id"].tolist(), t_ms_per_cand_col):
        ci = cache_info.get(fid_s)
        if ci is not None:
            tq = ci["t_query_ms"]
            nc = ci["n_cands_matched"]
            tsum = ci["t_cands_sum"]
            if not np.isfinite(tsum) and np.isfinite(t_cand):
                tsum = float(t_cand) * nc
            ttot = (tq + tsum) if (np.isfinite(tq) and np.isfinite(tsum)) else float("nan")
        else:
            tq, nc, ttot = float("nan"), -1, float("nan")
        t_query_list.append(tq)
        n_cands_list.append(nc)
        t_total_list.append(ttot)

    out["t_query_ms"] = t_query_list
    out["t_ms_per_cand"] = t_ms_per_cand_col
    out["t_total_frame_ms"] = t_total_list
    out["n_cands_matched"] = n_cands_list
    out["gpu_mem_peak_mb"] = float(gpu_mem_peak_mb)
    out["rss_mb"] = float(rss_mb)

    gate_path = os.path.join(OUTDIR, f"gate_{arm}.csv")
    if os.path.exists(gate_path):
        try:
            gdf = pd.read_csv(gate_path, dtype={"frame_id": str})
            keep_f = [c for c in FUNNEL_COLS if c in gdf.columns]
            if "frame_id" in gdf.columns and keep_f:
                gdf = gdf[["frame_id", *keep_f]].drop_duplicates(subset=["frame_id"], keep="first")
                out = out.merge(gdf, on="frame_id", how="left")
        except Exception:  # noqa: BLE001
            pass
    for c in FUNNEL_COLS:
        if c not in out.columns:
            out[c] = np.nan

    def _chosen_inl(fid_s, coarse, rank):
        if rank is None or not np.isfinite(rank) or int(rank) <= 0:
            return -1
        ci = cache_info.get(fid_s)
        if ci is None or not ci["row_to_inl"]:
            return -1
        L = frames_by_id.get(fid_s)
        if L is not None:
            try:
                sel = MS.SC._select(L, coarse, MS.OBJ_K)
                idx = int(rank) - 1
                if 0 <= idx < len(sel):
                    return int(ci["row_to_inl"].get(int(sel[idx]), -1))
            except Exception:  # noqa: BLE001
                pass
        return int(ci["row_to_inl"].get(int(rank) - 1, -1))

    key_idx = list(zip(out["frame_id"].tolist(), out["coarse"].tolist()))
    for suf, thr_val in (("t30", 30), ("best", best_thr), ("safe", safe_thr)):
        if thr_val is None or d[d["thr"] == thr_val].empty:
            for c in OUTCOME_COLS:
                out[f"{c}_{suf}"] = np.nan
            continue
        sub = d[d["thr"] == thr_val].drop_duplicates(subset=["frame_id", "coarse"])
        rows_by_key = {(str(r["frame_id"]), r["coarse"]): r for _, r in sub.iterrows()}
        col_vals = {c: [] for c in OUTCOME_COLS}
        for fid_s, coarse in key_idx:
            r = rows_by_key.get((fid_s, coarse))
            if r is None:
                for c in OUTCOME_COLS:
                    col_vals[c].append(np.nan)
                continue
            ans = bool(r["answered"])
            es = float(r["err_sigma"]) if pd.notna(r["err_sigma"]) else float("nan")
            cr = int(r["chosen_rank"]) if pd.notna(r["chosen_rank"]) else -1
            col_vals["answered"].append(ans)
            col_vals["points"].append(float(r["points"]) if pd.notna(r["points"]) else float("nan"))
            col_vals["err_m"].append(float(r["err_m"]) if pd.notna(r["err_m"]) else float("nan"))
            col_vals["err_sigma"].append(es)
            col_vals["wrong_gt8"].append(bool(np.isfinite(es) and es > 8.0))
            col_vals["chosen_rank"].append(cr)
            col_vals["chosen_hit"].append(bool(r["chosen_hit"]) if pd.notna(r["chosen_hit"]) else False)
            if "chosen_inliers" in r.index and pd.notna(r["chosen_inliers"]):
                col_vals["chosen_inliers"].append(int(r["chosen_inliers"]))
            else:
                col_vals["chosen_inliers"].append(_chosen_inl(fid_s, coarse, cr))
            col_vals["truth_fail_only_inside"].append(
                bool(r["truth_fail_only_inside"])
                if ("truth_fail_only_inside" in r.index and pd.notna(r["truth_fail_only_inside"])) else False
            )
        for c in OUTCOME_COLS:
            out[f"{c}_{suf}"] = col_vals[c]

    out_path = os.path.join(OUTDIR, f"frames_{arm}.csv")
    _write_csv_safe(out, out_path)
    return out_path


def protocol(arm):
    """Run the arm on the 180 tune frames in this process (the milestone arm is registered only here, so a
    subprocess `exp.py run` would not know it), score it, and save per-query diagnostics."""
    import torch

    cuda_avail = torch.cuda.is_available()
    with _local_cache_ctx():
        if cuda_avail:
            torch.cuda.reset_peak_memory_stats()
        A.run("tune", [arm], [MARGIN], settings={arm: [SETTING]}, log=print)
        gpu_mem_peak_mb = round(float(torch.cuda.max_memory_allocated()) / (1024.0 * 1024.0), 2) if cuda_avail else 0.0
        rss_mb = round(float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0, 2)
        df = A.score("tune", arm, MARGIN, settings=[SETTING])
        if df.empty or "rule" not in df:
            return {"error": "no tune caches scored"}
        d = df[(df.rule == MS.OBJ_RULE) & (df.k == MS.OBJ_K)]
        if d.empty:
            return {"error": "no objective rows"}
        per_thr = d.groupby("thr")["points"].mean()
        wrong_by_thr = d.assign(_wrong=d["err_sigma"] > 8).groupby("thr")["_wrong"].mean()
        best_thr = int(per_thr.idxmax())
        safe_cands = [int(t) for t in per_thr.index if float(wrong_by_thr.loc[t]) <= 0.005]
        if safe_cands:
            safe_thr = max(safe_cands, key=lambda t: (round(float(per_thr.loc[t]), 9), t))
            points_safe_thr = round(float(per_thr.loc[safe_thr]), 3)
        else:
            safe_thr = None
            points_safe_thr = None
        ms_per_cand_mean = (
            round(float(d["t_ms_per_cand"].mean()), 3)
            if ("t_ms_per_cand" in d and d["t_ms_per_cand"].notna().any()) else None
        )
        out = {
            "frames": int(d.frame_id.nunique()),
            "points_thr30": round(float(per_thr.get(30, float("nan"))), 3),
            "best_thr": best_thr,
            "points_best_thr": round(float(per_thr.max()), 3),
            "safe_thr": safe_thr,
            "points_safe_thr": points_safe_thr,
            "ms_per_cand_mean": ms_per_cand_mean,
            "gpu_mem_peak_mb": gpu_mem_peak_mb,
            "rss_mb": rss_mb,
        }
        thrs_to_store = []
        for t in (30, best_thr, safe_thr):
            if t is not None and t not in thrs_to_store:
                thrs_to_store.append(t)
        for t in thrs_to_store:
            x = d[d.thr == t]
            out[f"t{t}"] = {
                "answered": round(float(x.answered.mean()), 3),
                "wrong": round(float((x.err_sigma > 8).mean()), 4),
                "le_1sigma": round(float((x.err_sigma <= 1).mean()), 3),
                "by_band": x.groupby("group").points.mean().round(2).to_dict(),
            }
        _save_frames_csv(arm, d, best_thr, safe_thr, gpu_mem_peak_mb, rss_mb)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kind", choices=("desc", "lg"), required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--pct", type=int, required=True)
    ap.add_argument("--extractor", default="official", help="lg: 'official' or the stage-1 checkpoint")
    ap.add_argument("--subpixel", action="store_true", help="enable parabolic sub-pixel keypoint refinement")
    ap.add_argument("--disk-weights", choices=("depth", "epipolar"), default="depth",
                    help="DISK pretrained weights ('depth' or 'epipolar')")
    a = ap.parse_args(argv)
    os.makedirs(OUTDIR, exist_ok=True)
    t0 = time.time()
    run = os.path.basename(os.path.dirname(os.path.abspath(a.ckpt)))
    arm = f"MS_{run}_p{a.pct}"
    ck = os.path.abspath(a.ckpt)
    ref = "F_disk"                    # official DISK-LG; shares its m0.10 s0 caches with sweep.py step 1
    if a.kind == "desc":
        register(arm, ck, "official", subpixel=a.subpixel, disk_weights=a.disk_weights)
    else:
        ext = "disk" if a.extractor in ("official", "disk") else os.path.abspath(a.extractor)
        register(arm, ext, ck, subpixel=a.subpixel, disk_weights=a.disk_weights)
    res = {"arm": arm, "run": run, "kind": a.kind, "pct": a.pct, "ckpt": ck, "margin": MARGIN, "setting": SETTING,
           "subpixel": bool(a.subpixel), "disk_weights": a.disk_weights,
           "funnel": funnel(arm), "funnel_ref_F_disk": funnel(ref)}
    if a.kind == "lg":
        res["protocol"] = protocol(arm)
        rp = os.path.join(OUTDIR, "protocol_F_disk.json")
        if not os.path.exists(rp):
            _write_json_safe(rp, protocol(ref))
        res["protocol_ref_F_disk"] = json.load(open(rp))
    res["minutes"] = round((time.time() - t0) / 60, 1)
    res["created"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    p = os.path.join(OUTDIR, f"{arm}.json")
    _write_json_safe(p, res)
    print(json.dumps(res, default=str)[:2000])
    print(f"wrote {p}")
    import subprocess
    subprocess.run([sys.executable, os.path.join(HERE, "analyze_milestones.py")], cwd=HERE, check=False)


if __name__ == "__main__":
    main()
