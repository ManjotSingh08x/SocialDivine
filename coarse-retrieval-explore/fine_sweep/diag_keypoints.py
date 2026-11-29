#!/usr/bin/env python3
"""Why is nothing accepted although the true tile is in the list?  Keypoints vs LightGlue vs mask vs RANSAC.

  gpu-run python fine_sweep/diag_keypoints.py [--split test] [--matchers minimalg2048,splg2048]
          [--coarse I_heldout] [--k 32] [--limit N] [--frames id,..] [--sample N] [--out fine_sweep/results]

Per frame and matcher (SP+LG or MINIMA-LG), for the first k entries of the coarse list (unique union rows), each
candidate crop is re-rendered exactly as run.py does (Renderer, --render-impl s4_512, inline; begin_frame over the whole
union of lists/<frame>.npz, so the mosaic and the snapped centres are the sweep's) and matched through the same SuperPoint
and LightGlue objects and fine_matchers.evaluate_pair. Recorded per candidate (arrays of length n in
<out>/<split>/kpstats/<matcher>/<frame>.npz, atomic, existing files are skipped = resume):
  row rank hit skipped crop_valid           union row, 1-based list rank, tile hit, no verdict (< 20 % valid map), valid fraction
  n_kp0 n_kp1 n_kp1_pre                     query / crop keypoints after the validity mask; crop keypoints before it (<= cap)
  n_raw n_masked inliers accepted fail      LightGlue matches, after the mask filter (-> MAGSAC), MAGSAC inliers, verdict
  sc_mean sc_med lg_layers                  LightGlue score of the returned matches, layers run (adaptive depth)
  n_raw_noprune n_raw_lowthr n_raw_both      raw matches with adaptive depth/width off; filter_threshold 0.01; both
  n_masked_both inl_both                    the "both" matches after the mask filter and their MAGSAC inliers
  crop_std crop_grad                        std / mean Sobel gradient of the valid crop pixels (inner, eroded)
  c_n_matches c_inliers c_accepted c_fail c_est_finite   the sweep's cache row (-1 / False if no cache)
scalars: query (q_*) and truth crop (t_*, the union row nearest to the true footprint centre): valid fraction, size,
std, gradient, SuperPoint keypoints above the default threshold 0.0005 without the cap (all / valid), above 0.005,
score median / p90 of the valid ones, `cap` = max keypoints; frame_id, band, alt, matcher, main_loss.
The matches of the run are expected to equal the cache (the cache was made on another GPU: fp16 may differ by a match);
the mismatch rate is printed. CSV: <out>/<split>/kpstats_<matcher>.csv, one row per frame x candidate.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CRE = os.path.dirname(HERE)
for _p in (HERE, CRE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import candidates as C  # noqa: E402
import fine_matchers as FM  # noqa: E402
import run as R  # noqa: E402

geometry, S = FM.geometry, FM.S
DET_THR = 0.0005
HI_THR = 0.005
CAND_INTS = ("row", "rank", "fail", "n_kp0", "n_kp1", "n_kp1_pre", "n_raw", "n_masked", "inliers", "lg_layers", "n_raw_noprune",
             "n_raw_lowthr", "n_raw_both", "n_masked_both", "inl_both", "c_n_matches", "c_inliers", "c_fail")
CAND_FLOATS = ("crop_valid", "sc_mean", "sc_med", "crop_std", "crop_grad", "inl_ratio")
CAND_BOOLS = ("hit", "skipped", "accepted", "c_accepted", "c_est_finite")
FRAME_STATS = ("valid", "w", "h", "std", "grad", "kp_all", "kp_valid", "kp_hi", "score_med", "score_p90", "cap")


def kp_path(split_dir, matcher, fid):
    return os.path.join(split_dir, "kpstats", matcher, f"{fid}.npz")


def texture(img, mask):
    """(std of the valid pixels, mean Sobel gradient magnitude of the valid pixels eroded by 3) in [0, 1] image units."""
    import cv2
    from matchers import fill_invalid
    try:
        f = fill_invalid(img, mask)
    except ValueError:
        return float("nan"), float("nan")
    m = cv2.erode(mask.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    if m.sum() < 16:
        return float("nan"), float("nan")
    gx, gy = cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3, scale=1 / 8), cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3, scale=1 / 8)
    return float(f[mask & np.isfinite(img)].std()), float(np.hypot(gx, gy)[m].mean())


def sp_extract(inner, img, mask):
    """inner._extract for one image, keeping the scores. -> (feature dict, n keypoints before the mask, scores of kept)."""
    import torch
    t = inner._img(img, mask)
    m = torch.from_numpy(np.ascontiguousarray(mask)).to(inner.device)
    with torch.autocast("cuda", dtype=torch.float16, enabled=inner.amp):
        f = inner.sp({"image": t})
    kp, desc, sc = f["keypoints"][0], f["descriptors"][0], f["keypoint_scores"][0]
    keep = inner._keep_valid(kp, m)
    feat = {"keypoints": kp[keep][None].float(), "descriptors": desc[keep][None].float(),
            "image_size": torch.tensor([[img.shape[1], img.shape[0]]], device=inner.device, dtype=torch.float32)}
    return feat, int(kp.shape[0]), sc[keep].float().cpu().numpy()


def sp_uncapped(inner, img, mask):
    """SuperPoint keypoint statistics without the cap (threshold 0.0005): -> dict kp_all, kp_valid, kp_hi, score_*."""
    import torch
    old = inner.sp.conf.max_num_keypoints
    inner.sp.conf.max_num_keypoints = None
    try:
        t = inner._img(img, mask)
        m = torch.from_numpy(np.ascontiguousarray(mask)).to(inner.device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=inner.amp):
            f = inner.sp({"image": t})
        keep = inner._keep_valid(f["keypoints"][0], m)
        sc = f["keypoint_scores"][0][keep].float().cpu().numpy()
        n_all = int(f["keypoints"][0].shape[0])
    finally:
        inner.sp.conf.max_num_keypoints = old
    return {"kp_all": n_all, "kp_valid": int(len(sc)), "kp_hi": int((sc > HI_THR).sum()),
            "score_med": float(np.median(sc)) if len(sc) else float("nan"),
            "score_p90": float(np.percentile(sc, 90)) if len(sc) else float("nan")}


def lg_match(inner, q, s, depth=None, width=None, thr=None):
    """LightGlue on two feature dicts with optional overrides of the confidences / filter threshold (restored after).
    -> (p0, p1, scores, layers)."""
    c = inner.lg.conf
    old = (c.depth_confidence, c.width_confidence, c.filter_threshold)
    if depth is not None:
        c.depth_confidence = depth
    if width is not None:
        c.width_confidence = width
    if thr is not None:
        c.filter_threshold = thr
    try:
        r = inner.lg({"image0": q, "image1": s})
    finally:
        c.depth_confidence, c.width_confidence, c.filter_threshold = old
    mt = r["matches"][0]
    p0 = q["keypoints"][0][mt[:, 0]].cpu().numpy().astype(np.float64)
    p1 = s["keypoints"][0][mt[:, 1]].cpu().numpy().astype(np.float64)
    return p0, p1, r["scores"][0].float().cpu().numpy(), int(r["stop"])


def sel_rows(L, coarse, k):
    """Unique union rows of the first k list entries, in list order, and their 1-based list ranks."""
    idx = L["idx"][coarse][:k]
    seen, rows, ranks = set(), [], []
    for i, u in enumerate(idx):
        if int(u) not in seen:
            seen.add(int(u))
            rows.append(int(u))
            ranks.append(i + 1)
    return rows, ranks


def load_cache(split_dir, matcher, fid):
    p = R.cache_file(split_dir, matcher, fid)
    if not os.path.exists(p):
        return None
    with np.load(p, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def process_frame(*args):
    import torch
    with torch.inference_mode():
        return _process_frame(*args)


def _process_frame(matcher, ctx, L, cache, render, coarse, k):
    from cre.vendor import geo
    from cre.vendor import query as vquery
    inner = matcher.inner
    q = vquery.prepare(ctx["meta"], ctx["image_path"])
    matcher.prepare_query(ctx, q)
    g, spec, qmask = matcher.geo, matcher.render_spec, matcher.qmask
    qimg, _ = geometry.resize_query(q["image"], q["valid"], g["rw"], g["rh"])
    pos = L["pos"]
    lats, lons = (np.atleast_1d(x) for x in geo.local_to_latlon(pos[:, 0], pos[:, 1], ctx["lat_sc"], ctx["lon_sc"]))
    render.begin_frame(ctx, lats, lons, spec)
    rows, ranks = sel_rows(L, coarse, k)
    truth_row = int(np.argmin(np.hypot(pos[:, 0] - ctx["true_e"], pos[:, 1] - ctx["true_n"])))

    qfeat, _, qsc = sp_extract(inner, qimg, qmask)
    out = {key: [] for key in CAND_INTS + CAND_FLOATS + CAND_BOOLS}
    nan = float("nan")
    for u, rank in zip(rows, ranks):
        c = render(float(lats[u]), float(lons[u]), spec)
        d = dict.fromkeys(CAND_INTS, -1)
        d.update(dict.fromkeys(CAND_FLOATS, nan))
        d.update(dict.fromkeys(CAND_BOOLS, False))
        d.update(row=u, rank=rank, hit=bool(L["hit"][u]), skipped=True)
        if cache is not None:
            d.update(c_n_matches=int(cache["n_matches"][u]), c_inliers=int(cache["inliers"][u]),
                     c_accepted=bool(cache["accepted"][u]), c_fail=int(cache["fail"][u]),
                     c_est_finite=bool(np.isfinite(cache["est_lat"][u])))
        if c.img is not None:
            d["crop_valid"] = float(c.mask.mean())
        if c.img is not None and c.mask.mean() >= S.MIN_CROP_VALID:
            d["skipped"] = False
            d["crop_std"], d["crop_grad"] = texture(c.img, c.mask)
            try:
                sfeat, n_pre, _ = sp_extract(inner, c.img, c.mask)
                p0, p1, sc, layers = lg_match(inner, qfeat, sfeat)
            except (ValueError, RuntimeError) as e:
                if "out of memory" in str(e):
                    raise
                d["fail_err"] = repr(e)
                p0 = None
            if p0 is not None:
                hc, wc = c.img.shape[:2]
                res, _ = FM.evaluate_pair(p0, p1, qmask, c.mask, g["quav"], g["g_m"], wc, hc, c.lat, c.lon,
                                          ctx["lat_sc"], ctx["lon_sc"], matcher.min_inliers)
                d.update(n_kp0=int(qfeat["keypoints"].shape[1]), n_kp1=int(sfeat["keypoints"].shape[1]), n_kp1_pre=n_pre,
                         n_raw=len(p0), n_masked=res["n_matches"], inliers=res["inliers"], accepted=bool(res["accepted"]),
                         c_fail=d["c_fail"], lg_layers=layers,
                         sc_mean=float(sc.mean()) if len(sc) else nan, sc_med=float(np.median(sc)) if len(sc) else nan)
                d["inl_ratio"] = res["inliers"] / res["n_matches"] if res["n_matches"] else nan
                d["fail"] = res["fail"]
                d["n_raw_noprune"] = len(lg_match(inner, qfeat, sfeat, depth=-1, width=-1)[0])
                d["n_raw_lowthr"] = len(lg_match(inner, qfeat, sfeat, thr=0.01)[0])
                b0, b1, _, _ = lg_match(inner, qfeat, sfeat, depth=-1, width=-1, thr=0.01)
                d["n_raw_both"] = len(b0)
                d["n_masked_both"], d["inl_both"] = geometry.filter_and_fit(b0, b1, qmask, c.mask)
        for key in out:
            out[key].append(d.get(key, -1 if key == "fail" else None))
    # the cache's `fail` for rows without a verdict is kept under c_fail; `fail` is ours
    arrays = {}
    for key in CAND_INTS:
        arrays[key] = np.array([-1 if v is None else v for v in out[key]], np.int64)
    for key in CAND_FLOATS:
        arrays[key] = np.array([np.nan if v is None else v for v in out[key]], np.float64)
    for key in CAND_BOOLS:
        arrays[key] = np.array([bool(v) for v in out[key]], bool)
    # frame scalars: query and truth crop
    sc = {"q_valid": float(qmask.mean()), "q_w": g["rw"], "q_h": g["rh"]}
    sc["q_std"], sc["q_grad"] = texture(qimg, qmask)
    qs = sp_uncapped(inner, qimg, qmask)
    sc.update({f"q_{a}": b for a, b in qs.items()})
    sc["q_cap"] = inner.max_kp
    tc = render(float(lats[truth_row]), float(lons[truth_row]), spec)
    sc["t_row"] = truth_row
    if tc.img is not None:
        sc["t_valid"] = float(tc.mask.mean())
        sc["t_w"], sc["t_h"] = tc.img.shape[1], tc.img.shape[0]
        sc["t_std"], sc["t_grad"] = texture(tc.img, tc.mask)
        if tc.mask.sum() >= 64:
            sc.update({f"t_{a}": b for a, b in sp_uncapped(inner, tc.img, tc.mask).items()})
    for key in ("valid", "w", "h", "std", "grad", "kp_all", "kp_valid", "kp_hi", "score_med", "score_p90"):
        sc.setdefault(f"t_{key}", np.nan)
    sc["t_cap"] = inner.max_kp
    # main loss: the truth is among the selected candidates and no selected candidate was accepted (sweep cache verdict)
    acc = arrays["c_accepted"] & arrays["c_est_finite"] if cache is not None else arrays["accepted"]
    sc["main_loss"] = bool(arrays["hit"].any() and not acc.any())
    sc["any_hit"] = bool(arrays["hit"].any())
    return arrays, sc


def write_npz(path, arrays, scalars, meta):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        np.savez(f, **arrays, **{f"s_{k}": np.array(v) for k, v in scalars.items()}, **{k: np.array(v) for k, v in meta.items()})
    os.replace(tmp, path)


def stratified(ctxs, n, seed=0):
    """n frames, proportional per band (at least 1 per band), seeded."""
    rng = np.random.default_rng(seed)
    bands = {}
    for c in ctxs:
        bands.setdefault(c["band"], []).append(c)
    out = []
    for b, cs in sorted(bands.items()):
        m = min(len(cs), max(1, round(n * len(cs) / len(ctxs))))
        pick = rng.choice(len(cs), size=m, replace=False)
        out += [cs[i] for i in sorted(pick)]
    return sorted(out, key=lambda c: c["frame_id"])


CSV_COLS = ["frame_id", "band", "alt", "matcher", "main_loss", "rank", "row", "hit", "accepted", "fail", "skipped",
            "crop_valid", "n_kp0", "n_kp1", "n_kp1_pre", "n_raw", "n_masked", "inliers", "inl_ratio", "sc_mean", "sc_med",
            "lg_layers", "n_raw_noprune", "n_raw_lowthr", "n_raw_both", "n_masked_both", "inl_both", "crop_std",
            "crop_grad", "c_n_matches", "c_inliers", "c_accepted", "c_fail", "c_est_finite"]


def write_csv(split_dir, matcher, ctx_by_id, log=print):
    d = os.path.join(split_dir, "kpstats", matcher)
    files = sorted(f for f in os.listdir(d) if f.endswith(".npz")) if os.path.isdir(d) else []
    scal_cols = None
    rows, mism_n, mism_i, nrow = [], 0, 0, 0
    for fn in files:
        fid = fn[:-4]
        with np.load(os.path.join(d, fn), allow_pickle=False) as z:
            z = {k: z[k] for k in z.files}
        sc = {k[2:]: z[k].item() for k in z if k.startswith("s_")}
        scal_cols = scal_cols or [f"q_{s}" for s in FRAME_STATS] + [f"t_{s}" for s in FRAME_STATS]
        ctx = ctx_by_id.get(fid, {})
        for i in range(len(z["row"])):
            r = {"frame_id": fid, "band": ctx.get("band", ""), "alt": ctx.get("alt", ""), "matcher": matcher,
                 "main_loss": int(sc["main_loss"])}
            for c in CSV_COLS[5:]:
                v = z[c][i]
                r[c] = int(v) if v.dtype.kind in "biu" else float(v)
            r["accepted"] = int(r["accepted"])
            r["c_accepted"], r["c_est_finite"], r["hit"], r["skipped"] = (int(r[x]) for x in ("c_accepted", "c_est_finite", "hit", "skipped"))
            r.update({c: sc.get(c, "") for c in scal_cols})
            if not r["skipped"] and r["c_n_matches"] >= 0:
                nrow += 1
                mism_n += r["n_masked"] != r["c_n_matches"]
                mism_i += r["inliers"] != r["c_inliers"]
            rows.append(r)
    path = os.path.join(split_dir, f"kpstats_{matcher}.csv")
    with open(path + ".tmp", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLS + (scal_cols or []))
        w.writeheader()
        w.writerows(rows)
    os.replace(path + ".tmp", path)
    log(f"{matcher}: {len(files)} frames, {len(rows)} rows -> {path}; vs cache (matched candidates {nrow}): "
        f"n_matches differ {mism_n} ({mism_n / max(nrow, 1):.2%}), inliers differ {mism_i} ({mism_i / max(nrow, 1):.2%})")


def parse_args(argv=None):
    from cre import config
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test", choices=["tune", "test"])
    ap.add_argument("--matchers", default="minimalg2048,splg2048")
    ap.add_argument("--coarse", default="I_heldout")
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--frames", default=None)
    ap.add_argument("--sample", type=int, default=0, help="stratified (by altitude band) sample of N frames")
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    ap.add_argument("--device", default="auto")
    ap.add_argument("--render-impl", default="s4_512")
    ap.add_argument("--csv-only", action="store_true")
    ap.add_argument("--processed-dir", default=config.PROCESSED_DIR)
    ap.add_argument("--drone-dir", default=config.DRONE_DIR)
    ap.add_argument("--sat-dir", default=config.SAT_DIR)
    ap.add_argument("--fusion-root", default=C.DEFAULT_FUSION_ROOT)
    a = ap.parse_args(argv)
    a.matchers = [m for m in a.matchers.split(",") if m]
    a.frames = [s for s in a.frames.split(",") if s] if a.frames else None
    for m in a.matchers:
        if not m.startswith(("splg", "minimalg")):
            ap.error(f"{m}: only SP+LG / MINIMA-LG matchers")
    return a


def main(argv=None):
    a = parse_args(argv)
    split_dir = os.path.join(a.out, a.split)
    ctxs = C.frame_contexts(a.split, a.processed_dir, a.drone_dir, a.fusion_root, a.limit, a.frames,
                            results_dir=a.out)
    if a.sample:
        ctxs = stratified(ctxs, a.sample)
    ctx_by_id = {c["frame_id"]: c for c in C.frame_contexts(a.split, a.processed_dir, a.drone_dir, a.fusion_root,
                                                            results_dir=a.out)}
    for name in a.matchers:
        if a.csv_only:
            write_csv(split_dir, name, ctx_by_id)
            continue
        todo = [c for c in ctxs if not os.path.exists(kp_path(split_dir, name, c["frame_id"]))]
        print(f"{name}: {len(ctxs)} frames, {len(ctxs) - len(todo)} done, {len(todo)} to do", flush=True)
        if todo:
            matcher = FM.make_matcher(name, a.device)
            render = R.Renderer(a.processed_dir, a.sat_dir, a.render_impl)
            t0, ncand = time.time(), 0
            for n, ctx in enumerate(todo, 1):
                fid = ctx["frame_id"]
                L = C.load_lists(split_dir, fid)
                try:
                    arrays, sc = process_frame(matcher, ctx, L, load_cache(split_dir, name, fid), render, a.coarse, a.k)
                except Exception as e:  # keep going; a resume retries it
                    import traceback
                    traceback.print_exc()
                    print(f"{name} {fid}: FAILED {e!r}", flush=True)
                    continue
                write_npz(kp_path(split_dir, name, fid), arrays, sc, {"matcher": name, "coarse": a.coarse, "k": a.k})
                ncand += len(arrays["row"])
                if n % 5 == 0 or n == len(todo):
                    el = time.time() - t0
                    print(f"{name}: {n}/{len(todo)} frames, {el / n:.1f} s/frame, {ncand / el:.1f} cand/s, "
                          f"eta {el / n * (len(todo) - n) / 60:.0f} min", flush=True)
            del matcher
        write_csv(split_dir, name, ctx_by_id)


if __name__ == "__main__":
    main()
