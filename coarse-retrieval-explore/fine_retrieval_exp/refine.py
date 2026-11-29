#!/usr/bin/env python3
"""Refinement pass (FIXES.md 9.1 item 4): once a frame has an accepted answer, re-match once on a tight crop centred on
that estimate, at the drone's own GSD, and keep the refit if it passes the same acceptance gates.

Why: ~27 % of answered frames land at +6 / +3 (imprecise homography) instead of +10. A second, centred, tight crop
has fewer distractors and the query's whole footprint inside it, so the refit should be more precise. It runs once
per answered frame, so its latency cost is one candidate.

  python refine.py run    --split tune --arm F_disk --margin m0.10 --setting 0 --thr 30 [--refine-margin m0.05]
  python refine.py score  --split tune --arm F_disk --margin m0.10 --setting 0 --thr 30 [--refine-thr 30]
  python refine.py run / score --split test ...     only after the on / off decision was made on tune (--allow-test)

For each frame and each coarse list (H_heldout, I_heldout, k = 32, first_accepted, the base arm's cached result at
`--thr`): the chosen candidate's estimate is the centre of the refinement crop. Cache: results/<split>/<arm>_refine/
<margin>/s<setting>_t<thr>_<refine margin>/<frame>.npz with the base estimate and the refit per coarse list.
Score: the refit replaces the base estimate only if it is accepted at --refine-thr (same scale / rotation / inside /
prior gates); otherwise the base answer stands. Frames without an answer are untouched.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import exp  # noqa: E402,F401   (registers the arms, points ablate at this folder's results / frozen)

A = exp.A
MS = exp.MS
SC = MS.SC
K, RULE, COARSES = MS.OBJ_K, MS.OBJ_RULE, MS.COARSES


def chosen(ctx, L, Z):
    """-> {coarse: (row, est_lat, est_lon) or None} for the base arm's cached frame Z (thresholded)."""
    U = len(L["pos"])
    acc = np.zeros(U, bool)
    inl = np.full(U, -1.0)
    lat = np.full(U, np.nan)
    lon = np.full(U, np.nan)
    acc[Z["rows"]], inl[Z["rows"]] = Z["accepted"], Z["inliers"]
    lat[Z["rows"]], lon[Z["rows"]] = Z["est_lat"], Z["est_lon"]
    out = {}
    for c in COARSES:
        sel = SC._select(L, c, K)
        j = SC.choose(RULE, sel, acc, inl, np.isfinite(lat))
        out[c] = None if j is None else (int(sel[j]), float(lat[sel[j]]), float(lon[sel[j]]))
    return out


def cache_path(split, arm, margin, setting, thr, rmargin, fid):
    return os.path.join(A.OUT, split, f"{arm}_refine", margin, f"s{setting}_t{thr}_{rmargin}", f"{fid}.npz")


def run(split, arm, margin, setting, thr, rmargin="m0.05", limit=None, log=print):
    import torch
    from cre.vendor import query as vquery
    import live
    import run as R
    fr = MS.frames(split, limit)
    inner, sets, _ = A.ARMS[arm]
    st = sets[setting]
    rst = A.St(ov={**st["ov"], "match_upsample": 1.0}, kw=st["kw"], x=st["x"])       # drone GSD for the refit
    m = A.get_matcher(inner, st["kw"])
    rov = A.margins([rmargin])[rmargin]
    p = MS.paths()
    render = R.Renderer(p["processed_dir"], p["sat_dir"], "s4_512")
    t0, done = time.time(), 0
    for ctx, L in fr:
        out = cache_path(split, arm, margin, setting, thr, rmargin, ctx["frame_id"])
        base = A.cache_file(split, arm, margin, setting, ctx["frame_id"])
        if os.path.exists(out):
            continue
        if not os.path.exists(base):
            log(f"{ctx['frame_id']}: base cache missing ({base}); run the arm first")
            continue
        ch = chosen(ctx, L, A.with_threshold(MS.load_npz(base), thr))
        rec = {"frame_id": ctx["frame_id"]}
        todo = {c: v for c, v in ch.items() if v is not None}
        if todo:
            q = vquery.prepare(ctx["meta"], ctx["image_path"])
            uniq = sorted({(v[1], v[2]) for v in todo.values()})
            lats = np.array([u[0] for u in uniq])
            lons = np.array([u[1] for u in uniq])
            with live.patched(A.arm_patches(m, rst, rov)), torch.inference_mode():
                res, _, _ = R.process_frame(m, ctx, lats, lons, render, None, 2, [False], None, "single", q)
            by = {u: r for u, r in zip(uniq, res)}
            for c, v in todo.items():
                r = by[(v[1], v[2])]
                rec[c] = {"row": v[0], "base_lat": v[1], "base_lon": v[2], "lat": float(r["est_lat"]),
                          "lon": float(r["est_lon"]), "inliers": int(r["inliers"]), "fail": int(r["fail"]),
                          "t_ms": float(r.get("t_total_ms", np.nan))}
        os.makedirs(os.path.dirname(out), exist_ok=True)
        tmp = f"{out}.{os.getpid()}.tmp.npz"
        np.savez(tmp, rec=np.array(json.dumps(rec)))
        os.replace(tmp, out)
        done += 1
        if done % 25 == 0:
            log(f"refine {split} {arm} {margin}: {done} frames, {(time.time() - t0) / done:.2f} s each")
    log(f"refine {split} {arm} {margin} s{setting} t{thr} {rmargin}: {done} new frames")


def accepted_refit(r, thr):
    """The refit passes: every gate except inliers as stored (fail bits without bit 1), and inliers >= thr."""
    if r is None or not np.isfinite(r["lat"]):
        return False
    other = r["fail"] & ~A.FM.B_INLIERS if r["fail"] >= 0 else 1
    return other == 0 and r["inliers"] >= thr


def score(split, arm, margin, setting, thr, rmargin="m0.05", refine_thr=None, log=print):
    import pandas as pd
    refine_thr = thr if refine_thr is None else refine_thr
    rows = []
    for ctx, L in MS.frames(split):
        p = cache_path(split, arm, margin, setting, thr, rmargin, ctx["frame_id"])
        if not os.path.exists(p):
            continue
        rec = json.loads(str(np.load(p)["rec"]))
        sigma = SC.reference_sigma(L["alt"], L["cam_fx"])
        for c in COARSES:
            r = rec.get(c)
            row = {"frame_id": ctx["frame_id"], "group": MS.GROUPS[L["band"]], "coarse": c, "answered": r is not None}
            if r is None:
                rows.append({**row, "points_base": 0, "points_refined": 0, "refit_used": False})
                continue
            eb = float(SC.geodesic_m(np.array([r["base_lat"]]), np.array([r["base_lon"]]), L["lat_gt"], L["lon_gt"])[0])
            use = accepted_refit(r, refine_thr)
            er = float(SC.geodesic_m(np.array([r["lat"]]), np.array([r["lon"]]), L["lat_gt"], L["lon_gt"])[0]) \
                if use else eb
            rows.append({**row, "points_base": SC.points(eb, sigma), "points_refined": SC.points(er, sigma),
                         "err_sigma_base": eb / sigma, "err_sigma_refined": er / sigma, "refit_used": use,
                         "refit_inliers": r["inliers"], "refit_ms": r["t_ms"]})
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("no refinement caches: run first")
    out = os.path.join(A.OUT, f"refine_{split}_{arm}_{margin}_s{setting}_t{thr}_{rmargin}_rt{refine_thr}.csv")
    df.to_csv(out, index=False)
    s = {"frames": int(df.frame_id.nunique()), "points_base": round(df.points_base.mean(), 3),
         "points_refined": round(df.points_refined.mean(), 3),
         "delta": round(df.points_refined.mean() - df.points_base.mean(), 3),
         "refit_used": round(df[df.answered].refit_used.mean(), 3),
         "wrong_base": round((df.points_base == -20).mean(), 4), "wrong_refined": round((df.points_refined == -20).mean(), 4),
         "share_plus10_of_answered_base": round((df[df.answered].points_base == 10).mean(), 3),
         "share_plus10_of_answered_refined": round((df[df.answered].points_refined == 10).mean(), 3)}
    log(json.dumps(s))
    log(f"wrote {out}")
    return df, s


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("run", "score"))
    ap.add_argument("--split", default="tune")
    ap.add_argument("--arm", required=True)
    ap.add_argument("--margin", required=True)
    ap.add_argument("--setting", type=int, default=0)
    ap.add_argument("--thr", type=int, default=30)
    ap.add_argument("--refine-margin", default="m0.05")
    ap.add_argument("--refine-thr", type=int)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--allow-test", action="store_true",
                    help="the test split, once, after refinement on / off was decided on tune")
    a = ap.parse_args(argv)
    if a.split == "test" and not a.allow_test:
        raise SystemExit("decide refinement on tune first; then rerun with --allow-test")
    log = A.Log(f"refine_{a.split}_{a.arm}_{a.margin}")
    if a.cmd == "run":
        run(a.split, a.arm, a.margin, a.setting, a.thr, a.refine_margin, a.limit, log)
    else:
        score(a.split, a.arm, a.margin, a.setting, a.thr, a.refine_margin, a.refine_thr, log)


if __name__ == "__main__":
    main()
