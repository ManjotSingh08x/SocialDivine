#!/usr/bin/env python3
"""Fine-stage ablation: swap one component at a time, measure where the true match is lost (README.md has the plan).

  python ablate.py arms                                              list the arms and their settings
  python ablate.py run    --split tune --arms T1,T2 [--margins m0.50,frozen] [--limit N] [--frames id,...]
  python ablate.py select --arm T1 [--margin m0.50] [--force]        tune only -> frozen/ablate_<arm>_<margin>.json
  python ablate.py test   --arm T1 [--margin m0.50] [--force]        frozen settings only, 320 test frames, once
  python ablate.py parity [--frames 5]                               A0 here vs the laptop margin caches (same code)
  python ablate.py report [--split tune]                             -> results/report_<split>_{protocol,funnel}.csv

An arm = production (MINIMA-LG 2048 through fine_sweep/run.process_frame) with one component swapped. Each arm has a
short list of run-level settings (e.g. MNN ratio); min_inliers is applied offline at scoring time (every cache keeps
inliers and the other accept bits), so threshold grids cost nothing. Per (arm, margin) three choices are frozen on tune:
  arm_default  the arm's setting 0 at the production threshold (30). NOT production: for T5/T6 it is already a change.
  best         highest mean tune points over (setting, threshold)
  safe         within SAFE_TOL of best, the most conservative (highest threshold, then earliest setting)
Test scores those three once, next to two shared references at the same margin (same frames, same scorer):
  production        A0 (unchanged MINIMA-LG) at threshold 30
  production_tuned  A0 at its own tune-frozen threshold (frozen/ablate_A0_<margin>.json)
The effect of a swap is read as best - production_tuned (both had the same offline threshold tuning on tune), and
arm_default - production at the fixed threshold; best - production would credit threshold tuning to the swap.

Every frame cache also holds the stage funnel on the true-tile candidate and on an oracle crop centred on the truth
(see funnel_pair): keypoints, repeatability, descriptor-NN precision, mutual-NN, matcher and RANSAC GT consistency.
Cache: results/<split>/<arm>/<margin>/s<setting>/<frame_id>.npz (atomic, resumable; results/ may be a link to Drive).
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CRE = os.path.dirname(HERE)
for _p in (os.path.join(CRE, "fine_match_candidates"), os.path.join(CRE, "fine_sweep"), CRE, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import live  # noqa: E402
import margin_sweep as MS  # noqa: E402
import run as R  # noqa: E402

FM, S, geometry = live.FM, live.S, live.geometry
OUT = os.path.join(HERE, "results")
FROZEN = os.path.join(HERE, "frozen")
PROD_THR = 30
THRESHOLDS = (8, 12, 15, 20, 25, 30, 40, 60)
SAFE_TOL = MS.SAFE_TOL
EPS_PX = (3, 6, 12)              # GT-consistency radii in matching pixels (sigma is ~3-5 px at g_m)
LAPTOP_MARGIN = os.path.join(CRE, "fine_sweep", "results", "margin")


def St(ov=None, kw=None, x=None):
    """One run-level setting: live.py overrides, inner-matcher kwargs, ablation extras (ransac_method, query_pre, fp32)."""
    return {"ov": dict(ov or {}), "kw": dict(kw or {}), "x": dict(x or {})}


# id -> (inner matcher, [settings], what is swapped)
ARMS = {
    "A0": ("minimalg2048", [St()], "nothing (Colab parity)"),
    "T1": ("sp_mnn", [St(kw={"ratio": None}), St(kw={"ratio": 0.95}), St(kw={"ratio": 0.9}), St(kw={"ratio": 0.8})],
           "LightGlue -> mutual nearest neighbour"),
    "T2": ("sp_superglue", [St(kw={"match_threshold": 0.2}), St(kw={"match_threshold": 0.05})],
           "LightGlue -> SuperGlue outdoor"),
    "T2b_official": ("splg2048", [St()], "MINIMA-LG weights -> official SP-LG weights"),
    "T2b_noadapt": ("minimalg2048", [St(ov={"adaptive": False})], "LG adaptive depth/width off"),
    "T2b_filter": ("minimalg2048", [St(ov={"filter_threshold": 0.01})], "LG filter_threshold 0.1 -> 0.01"),
    "T2b_fp32": ("minimalg2048", [St(x={"fp32": True})], "fp16 -> fp32"),
    "T5_px": ("minimalg2048", [St(ov={"ransac_px": 6.0}), St(ov={"ransac_px": 10.0})], "RANSAC threshold 3 -> 6 / 10 px"),
    "T5_method": ("minimalg2048", [St(x={"ransac_method": "ransac"}), St(x={"ransac_method": "affine4"})],
                  "MAGSAC -> RANSAC / 4-DoF partial affine"),
    "T6_up": ("minimalg2048", [St(ov={"match_upsample": 1.0}), St(ov={"match_upsample": 0.75}),
                               St(ov={"match_upsample": 3.0, "long_side": 2048})],
              "query upsample 1.5 -> 1.0 / 0.75 / 3.0 (LG-standard size)"),
    "T9_pre": ("minimalg2048", [St(x={"query_pre": "invert"}), St(x={"query_pre": "clahe"})],
               "query preprocessing: polarity inverted / CLAHE on both"),
    "T7_disk": ("lg_disk", [St()], "SuperPoint -> DISK (with DISK-LightGlue)"),
    "T7_aliked": ("lg_aliked", [St()], "SuperPoint -> ALIKED (with ALIKED-LightGlue)"),
    "T7_sift": ("lg_sift", [St()], "SuperPoint -> SIFT (with SIFT-LightGlue)"),
    "T8_xoftr": ("xoftr", [St()], "sparse SP + LightGlue -> detector-free XoFTR (visible <-> thermal)"),
}
# Full description per arm: title, what changes, what stays as production, the question, how to read the result.
# Printed by `ablate.py arms` and mirrored in README.md ("Arm index").
ARM_DOCS = {
    "A0": ("Production reference",
           "Nothing. MINIMA-LightGlue weights, SuperPoint 2048 keypoints, adaptive LG, MAGSAC 3 px, >= 30 inliers.",
           "Everything.",
           "Do Colab runs reproduce the laptop, and what does production score at each margin?",
           "Every other arm is compared with A0 at the same margin. Its tune-frozen threshold is 'production_tuned'."),
    "T1": ("LightGlue replaced by mutual nearest neighbour",
           "Matcher only: SuperPoint descriptors matched by mutual nearest neighbour on cosine similarity, with no "
           "learned matcher; settings: plain, or + Lowe ratio test 0.95 / 0.9 / 0.8.",
           "Same SuperPoint weights and keypoints, crop, query, RANSAC, acceptance.",
           "Is LightGlue throwing away correspondences that the raw descriptors would find?",
           "MNN finds GT-consistent matches where A0 finds none -> LightGlue is the bottleneck. Conclusive only if the "
           "funnel also shows repeatability above chance and descriptor-NN precision > 0; if MNN also finds none, the "
           "problem is upstream in SuperPoint (detector or descriptor), not LightGlue."),
    "T2": ("LightGlue replaced by SuperGlue",
           "Matcher only: SuperGlue (outdoor weights, magicleap; non-commercial licence, diagnostic only); settings: "
           "match threshold 0.2 (default) / 0.05.",
           "Same SuperPoint, crop, query, RANSAC, acceptance.",
           "Is it LightGlue specifically (architecture, training), or any learned SuperPoint matcher?",
           "SuperGlue works where LightGlue fails -> LightGlue design or weights; both fail -> the features, not the "
           "matcher."),
    "T2b_official": ("Official SuperPoint-LightGlue weights",
                     "LightGlue weights: MINIMA (multimodal fine-tune) -> cvg's original SuperPoint-LightGlue.",
                     "Architecture, SuperPoint, everything else.",
                     "Is the MINIMA fine-tune helping or hurting on thermal <-> optical?",
                     "Higher than A0 -> the MINIMA weights hurt; lower -> MINIMA helps but not enough."),
    "T2b_noadapt": ("LightGlue without early stopping or pruning",
                    "depth_confidence and width_confidence -1: all 9 layers on all keypoints.",
                    "Weights and everything else.",
                    "Does adaptive inference stop or prune too early on hard pairs?",
                    "Gain over A0 -> adaptivity loses matches; equal -> not the cause."),
    "T2b_filter": ("LightGlue match filter loosened",
                   "filter_threshold 0.1 -> 0.01 (keeps low-confidence matches).",
                   "Weights and everything else.",
                   "Does LightGlue find the right correspondences but score them under 0.1?",
                   "More GT-consistent matches and points -> the filter was too strict; more matches but no more "
                   "GT-consistent ones -> only noise was cut."),
    "T2b_fp32": ("Full precision",
                 "fp16 autocast off for SuperPoint and LightGlue.",
                 "Weights and everything else.",
                 "Is half precision costing matches?",
                 "Expected equal to A0; a difference means a numerical problem."),
    "T5_px": ("Looser RANSAC threshold",
              "MAGSAC reprojection threshold 3 px -> 6 / 10 px.",
              "Matches are identical to A0; only the geometric fit changes.",
              "Are correct matches present but rejected by a tight threshold?",
              "Compare with the funnel's oracle count (GT-consistent matches before RANSAC): if that is ~0, no RANSAC "
              "setting can help and RANSAC is ruled out."),
    "T5_method": ("Different robust estimator",
                  "MAGSAC homography -> plain RANSAC homography / 4-DoF partial affine (rotation, uniform scale, "
                  "shift; 2 correct matches determine it).",
                  "Matches identical to A0.",
                  "Does the 8-DoF homography need more correct matches than exist?",
                  "4-DoF gains -> too few correct matches for a homography; also needs false accepts checked (>8 sigma)."),
    "T6_up": ("Matching resolution",
              "Query upsampling 1.5 -> 1.0 / 0.75 (match at or coarser than the 320 px camera) / 3.0 with a 2048 px cap "
              "(close to LightGlue's usual ~1024 px query).",
              "Crop margin, weights, RANSAC, acceptance. The crop's pixel size follows the matching GSD.",
              "Is the upsampled, blurred 320 px thermal query the problem (tune showed finer matching hurts)?",
              "1.0 / 0.75 beat A0 -> stop upsampling; 3.0 beats A0 -> more pixels help after all."),
    "T9_pre": ("Query preprocessing",
               "Query polarity inverted (thermal contrast can be opposite to optical) / CLAHE local contrast on query "
               "and crop.",
               "Everything else.",
               "Is a simple intensity mismatch between thermal and optical blocking matches?",
               "Inversion gains on some frames -> polarity flips (e.g. time of day); CLAHE gains -> contrast."),
    "T7_disk": ("Detector swap: DISK",
                "SuperPoint -> DISK keypoints/descriptors (2048), matched by cvg's DISK-LightGlue weights.",
                "Crop, query, image sizes, masking, RANSAC, acceptance.",
                "Is SuperPoint specifically the weak link on thermal <-> optical, or any sparse detector?",
                "Beats A0 -> swap the detector; all T7 arms near 0 -> sparse keypoints are the limit (see T8)."),
    "T7_aliked": ("Detector swap: ALIKED",
                  "SuperPoint -> ALIKED keypoints/descriptors (2048), matched by cvg's ALIKED-LightGlue weights.",
                  "Crop, query, image sizes, masking, RANSAC, acceptance.",
                  "As T7_disk, with a newer, more repeatable detector.",
                  "As T7_disk."),
    "T7_sift": ("Detector swap: SIFT",
                "SuperPoint -> SIFT (OpenCV, 2048), matched by cvg's SIFT-LightGlue weights.",
                "Crop, query, image sizes, masking, RANSAC, acceptance.",
                "Does a hand-crafted, gradient-based detector transfer across modality better than learned ones?",
                "Beats A0 -> learned features overfit to optical; worse -> expected for cross-modal."),
    "T8_xoftr": ("Detector-free matcher: XoFTR",
                 "SuperPoint + LightGlue -> XoFTR (semi-dense, trained for visible <-> thermal; the 640 checkpoint we "
                 "already ship), at its production threshold of 40 inliers (min_inliers re-tuned on tune).",
                 "Crop, query, renderer, RANSAC, acceptance gates.",
                 "Is keypoint repeatability on low-resolution thermal the root cause?",
                 "Works where sparse arms fail -> move the fine stage to a detector-free matcher. Funnel shows "
                 "matcher / RANSAC stages only (no keypoints)."),
}
FUNNEL_INNERS = ("minimalg2048", "splg2048", "sp_mnn", "sp_superglue")    # SuperPoint-based: full funnel


def margins(names):
    """'m0.50' / any margin_sweep config / 'frozen' (the frozen best margin) -> {name: overrides}."""
    out = {}
    for n in names:
        if n == "frozen":
            fz, _ = MS.load_frozen("minimalg2048")
            n = fz["global_best"]
        if n not in MS.CONFIGS:
            raise SystemExit(f"unknown margin {n}; one of {list(MS.CONFIGS)} or 'frozen'")
        out[n] = MS.CONFIGS[n]
    return out


def cache_file(split, arm, margin, s, fid):
    return os.path.join(OUT, split, arm, margin, f"s{s}", f"{fid}.npz")


def frozen_path(arm, margin):
    return os.path.join(FROZEN, f"ablate_{arm}_{margin}.json")


# ---- matchers ------------------------------------------------------------------------------------------------------

_INNER = {}


def get_matcher(inner, kw):
    """FeatureFineMatcher around the inner matcher (production ones through live.get_matcher; cached per kwargs)."""
    if inner in FM.MATCHERS:
        if kw:
            raise ValueError(f"{inner}: use overrides, not kwargs")
        return live.get_matcher(inner)[0]
    key = (inner, json.dumps(kw, sort_keys=True))
    if key not in _INNER:
        import matchers_extra as X
        from matchers import pick_device
        sp = os.path.join(FM.default_paths()["splg_dir"], "superpoint_v1.pth")
        dev = pick_device("auto")
        if inner.startswith("lg_"):
            core = X.LGPkg(inner[3:], **kw)
        else:
            core = {"sp_mnn": X.SPMNN, "sp_superglue": X.SPSuperGlue}[inner](sp, **kw)
        m = FM.FeatureFineMatcher("minimalg2048", core, dev)   # name only picks MIN_INLIERS (30)
        m.name = inner
        _INNER[key] = m
    return _INNER[key]


# ---- ablation extras (patches on top of live.override_patches) ----------------------------------------------------

def homography_variant(method):
    import cv2

    def fit(p0, p1):
        if len(p0) < 8:
            return None, np.zeros(len(p0), bool)
        cv2.setRNGSeed(0)
        try:
            if method == "ransac":
                H, m = cv2.findHomography(p0, p1, cv2.RANSAC, S.RANSAC_PX, maxIters=S.RANSAC_MAX_ITERS,
                                          confidence=S.RANSAC_CONFIDENCE)
            elif method == "affine4":       # rotation + uniform scale + translation: 2 correct matches determine it
                A, m = cv2.estimateAffinePartial2D(p0, p1, method=cv2.RANSAC, ransacReprojThreshold=S.RANSAC_PX,
                                                   maxIters=S.RANSAC_MAX_ITERS, confidence=S.RANSAC_CONFIDENCE)
                H = None if A is None else np.vstack([A, [0, 0, 1]])
            else:
                raise ValueError(method)
        except cv2.error:
            return None, np.zeros(len(p0), bool)
        if H is None or m is None or not np.isfinite(H).all() or abs(H[2, 2]) < 1e-12:
            return None, np.zeros(len(p0), bool)
        return H / H[2, 2], m.ravel().astype(bool)
    return fit


def preprocess(kind, img, mask):
    import cv2
    out = img.copy()
    if kind == "invert":
        out[mask] = 1.0 - out[mask]
    elif kind == "clahe":
        u8 = np.clip(np.nan_to_num(img) * 255, 0, 255).astype(np.uint8)
        out = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(u8).astype(np.float32) / 255
    else:
        raise ValueError(kind)
    return out


def extra_patches(m, x):
    inner = m.inner
    items = []
    if x.get("fp32"):
        items.append((inner, "amp", False))
    if x.get("ransac_method"):
        items.append((geometry, "homography", homography_variant(x["ransac_method"])))
    pre = x.get("query_pre")
    if pre:
        pq, mc = inner.prepare_query, inner.match_crops
        items.append((inner, "prepare_query", lambda qi, qm: pq(preprocess(pre, qi, qm), qm)))
        if pre == "clahe":       # CLAHE on both sides; inversion is a query-only test
            items.append((inner, "match_crops",
                          lambda sats, ms: mc([preprocess(pre, s, k) for s, k in zip(sats, ms)], ms)))
    return items


def arm_patches(m, setting, margin_ov):
    ov = {**margin_ov, **setting["ov"]}
    bad = sorted(set(ov) - set(live.OVERRIDE_KEYS))
    if bad:
        raise ValueError(f"unknown override(s) {bad}")
    return live.override_patches(m, ov) + extra_patches(m, setting["x"])


# ---- stage funnel --------------------------------------------------------------------------------------------------

def gt_shift(lat_gt, lon_gt, lat_c, lon_c, g_m, wc, hc, quav):
    """GT map query px -> crop px for the north-up query at g_m: a translation (scale 1, rotation 0, as the query is
    warped north-up at the matching GSD). The UAV nadir quav lands on the true position."""
    from cre.vendor import geo
    east, north = (float(v) for v in geo.approx_offsets_m(lat_gt, lon_gt, lat_c, lon_c))
    ux = east / g_m + wc / 2 - 0.5
    uy = hc / 2 - 0.5 - north / g_m
    return np.array([ux - quav[0], uy - quav[1]])


def _inside(pts, mask):
    if len(pts) == 0:
        return np.zeros(0, bool)
    h, w = mask.shape
    x, y = np.round(pts[:, 0]).astype(int), np.round(pts[:, 1]).astype(int)
    ok = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    ok[ok] = mask[y[ok], x[ok]]
    return ok


def apply_gt(gt, pts):
    """gt: (2,) translation or (3, 3) homography, query px -> crop px."""
    pts = np.asarray(pts, float).reshape(-1, 2)
    gt = np.asarray(gt, float)
    if gt.shape == (2,):
        return pts + gt
    u = np.c_[pts, np.ones(len(pts))] @ gt.T
    return u[:, :2] / u[:, 2:3]


def funnel_metrics(kp0, d0, kp1, d1, gt, smask, p0, p1, inl, H, quav, eps=EPS_PX):
    """Pure-numpy funnel for one pair. gt: GT map query px -> crop px ((2,) shift or (3, 3) H). kp*/d*: keypoints (N, 2)
    / L2-normalised descriptors (N, D) or None (detector-free matcher); p0/p1: matches after the mask filter; inl:
    RANSAC inlier mask; H: fitted homography or None; quav: the query point whose mapping is checked (UAV nadir)."""
    out = {}
    p0, p1 = np.asarray(p0, float).reshape(-1, 2), np.asarray(p1, float).reshape(-1, 2)
    gt_err = np.linalg.norm(apply_gt(gt, p0) - p1, axis=1) if len(p0) else np.zeros(0)
    inl = np.asarray(inl, bool).reshape(-1)
    out["n_match"] = int(len(p0))
    out["n_inl"] = int(inl.sum())
    for e in eps:
        out[f"match_gt{e}"] = int((gt_err <= e).sum())          # oracle inlier count (matches consistent with GT)
        out[f"inl_gt{e}"] = int((gt_err[inl] <= e).sum()) if len(inl) == len(gt_err) else -1
    if H is not None:
        u = H @ np.array([quav[0], quav[1], 1.0])
        t = apply_gt(gt, [quav])[0]
        out["h_err_px"] = float(np.hypot(u[0] / u[2] - t[0], u[1] / u[2] - t[1]))
    else:
        out["h_err_px"] = float("nan")
    if kp0 is None or kp1 is None:
        return out
    out["n_kp0"], out["n_kp1"] = int(len(kp0)), int(len(kp1))
    proj = apply_gt(gt, kp0)
    vis = _inside(proj, smask)
    out["n_kp0_vis"] = int(vis.sum())                           # query keypoints whose GT location is on valid map
    if len(kp1) == 0 or not vis.any():
        for e in eps:
            out[f"rep{e}"] = out[f"nnprec{e}"] = out[f"mnn_gt{e}"] = 0.0
        out["n_mnn"] = 0
        return out
    pv = proj[vis]
    dist = np.linalg.norm(pv[:, None, :] - kp1[None, :, :], axis=2)       # (V, M) px
    near = dist.min(1)
    sim = d0 @ d1.T                                                       # (N, M) cosine
    nn01 = sim.argmax(1)
    nn10 = sim.argmax(0)
    mutual = nn10[nn01] == np.arange(len(kp0))
    nn_err = np.linalg.norm(kp1[nn01] - proj, axis=1)                     # descriptor NN vs GT location (all N)
    out["n_mnn"] = int(mutual.sum())
    dens = len(kp1) / max(int(smask.sum()), 1)                            # crop keypoints per valid pixel
    for e in eps:
        rep = near <= e
        out[f"rep{e}"] = float(rep.mean())                                 # detector repeatability
        out[f"rep{e}_chance"] = float(1 - np.exp(-dens * np.pi * e * e))   # same, for randomly placed crop keypoints
        nn_v = nn_err[vis]
        out[f"nnprec{e}"] = float((nn_v[rep] <= e).mean()) if rep.any() else 0.0   # descriptor NN finds the GT partner
        out[f"mnn_gt{e}"] = int((mutual & (nn_err <= e)).sum())           # mutual-NN matches consistent with GT
    return out


def sp_features(inner, img, mask):
    """(keypoints (N, 2), descriptors (N, D)) numpy, from the inner matcher's SuperPoint (same masking)."""
    import torch
    with torch.inference_mode():
        t = inner._img(img, mask)
        mk = torch.from_numpy(np.ascontiguousarray(mask)).to(inner.device)
        f = inner._extract(t, [mk], [(img.shape[1], img.shape[0])])[0]
    return f["keypoints"][0].cpu().numpy().astype(np.float64), f["descriptors"][0].cpu().numpy().astype(np.float64)


def funnel_pair(m, inner_name, qimg, qmask, crop, lat_gt, lon_gt, pre=None):
    """Funnel on one rendered crop with the arm's matcher m (query already prepared on m; qimg already preprocessed).
    pre: the arm's query_pre; "clahe" is applied to the crop too, as in matching."""
    g = m.geo
    hc, wc = crop.img.shape[:2]
    shift = gt_shift(lat_gt, lon_gt, crop.lat, crop.lon, g["g_m"], wc, hc, g["quav"])
    r = m.inner.match_crops([crop.img], [crop.mask])[0]
    detail = {}
    FM.evaluate_pair(r["p0"], r["p1"], m.qmask, crop.mask, g["quav"], g["g_m"], wc, hc, crop.lat, crop.lon,
                     lat_gt, lon_gt, m.min_inliers, detail)
    kp0 = d0 = kp1 = d1 = None
    if inner_name in FUNNEL_INNERS:
        kp0, d0 = sp_features(m.inner, qimg, qmask)
        cimg = preprocess(pre, crop.img, crop.mask) if pre == "clahe" else crop.img
        kp1, d1 = sp_features(m.inner, cimg, crop.mask)
    return funnel_metrics(kp0, d0, kp1, d1, shift, crop.mask, detail["p0"], detail["p1"], detail["inl"], detail["H"],
                          g["quav"])


def truth_row(L, rows):
    """Matched union row that is a tile hit and closest to the true position (None if no hit is matched)."""
    hits = [r for r in rows if L["hit"][r]]
    if not hits:
        return None
    d = [np.hypot(L["pos"][r, 0] - L["true_e"], L["pos"][r, 1] - L["true_n"]) for r in hits]
    return int(hits[int(np.argmin(d))])


# ---- running -------------------------------------------------------------------------------------------------------

def write_npz(path, results, rows, geo, t_query_ms, meta, funnel):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    arrays = {k: np.array([r[k] for r in results], dtype=dt) for k, dt in MS.ARRAYS}
    payload = dict(rows=np.asarray(rows, np.int32), g_m=np.array(float(geo["g_m"])),
                   crop_wh=np.array([geo["wc"], geo["hc"]], np.int32), query_wh=np.array([geo["rw"], geo["rh"]], np.int32),
                   t_query_ms=np.array(float(t_query_ms)), meta=np.array(json.dumps(meta, sort_keys=True)),
                   funnel=np.array(json.dumps(funnel)), overrides=np.array(json.dumps({})), **arrays)
    tmp = f"{path}.{os.getpid()}.tmp"          # unique per process: parallel lanes may write the same A0 test frame
    with open(tmp, "wb") as f:
        np.savez(f, **payload)
        f.flush()
    try:
        os.replace(tmp, path)
    except FileNotFoundError:                  # rclone FUSE mount can lag/fail on rename-after-write
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            np.savez(f, **payload)
            f.flush()


def run(split, arm_names, margin_names, limit=None, frame_ids=None, settings=None, log=print, allow_test=False):
    import torch
    from cre.vendor import geo as vgeo
    from cre.vendor import query as vquery
    if split == "test" and not allow_test:
        raise SystemExit("the test split runs only through `ablate.py test` (frozen settings)")
    mg = margins(margin_names)
    plan = [(a, s) for a in arm_names for s in (settings.get(a) if settings else range(len(ARMS[a][1])))]
    fr = MS.frames(split, limit, frame_ids)
    todo = [(ctx, L, [(a, s, mn) for a, s in plan for mn in mg
                      if not os.path.exists(cache_file(split, a, mn, s, ctx["frame_id"]))]) for ctx, L in fr]
    todo = [t for t in todo if t[2]]
    n_runs = sum(len(t[2]) for t in todo)
    log(f"{split}: {len(fr)} frames x {len(plan)} arm-settings x {len(mg)} margins; {n_runs} to do")
    if not todo:
        return
    p = MS.paths()
    render = R.Renderer(p["processed_dir"], p["sat_dir"], "s4_512")
    t0, done, warm = time.time(), 0, [True]
    for ctx, L, jobs in todo:
        rows = MS.matched_rows(L)
        pos = L["pos"][rows]
        lats, lons = (np.atleast_1d(x) for x in vgeo.local_to_latlon(pos[:, 0], pos[:, 1], ctx["lat_sc"], ctx["lon_sc"]))
        tr = truth_row(L, rows)
        try:
            q = vquery.prepare(ctx["meta"], ctx["image_path"])
        except Exception as e:
            log(f"{ctx['frame_id']}: query FAILED {e!r}")
            continue
        for a, s, mn in jobs:
            inner, sets, _ = ARMS[a]
            st = sets[s]
            try:
                m = get_matcher(inner, st["kw"])
                with live.patched(arm_patches(m, st, mg[mn])), torch.inference_mode():
                    res, tq, _ = R.process_frame(m, ctx, lats, lons, render, None, 2, warm, pos, "single", q)
                    g = dict(m.geo)
                    qimg, qmask = geometry.resize_query(q["image"], q["valid"], g["rw"], g["rh"])
                    pre = st["x"].get("query_pre")
                    if pre:
                        qimg = preprocess(pre, qimg, qmask)
                    funnel = {}
                    spec = m.render_spec
                    if tr is not None:
                        tl, tn = vgeo.local_to_latlon(L["pos"][tr, 0], L["pos"][tr, 1], ctx["lat_sc"], ctx["lon_sc"])
                        c = render(float(tl), float(tn), spec)
                        if c.img is not None:
                            funnel["truth"] = {"row": tr, **funnel_pair(m, inner, qimg, qmask, c, L["lat_gt"], L["lon_gt"], pre)}
                    c = render(float(L["lat_gt"]), float(L["lon_gt"]), spec)        # T4 oracle crop (margin as set)
                    if c.img is not None:
                        funnel["oracle"] = funnel_pair(m, inner, qimg, qmask, c, L["lat_gt"], L["lon_gt"], pre)
            except Exception as e:
                log(f"{ctx['frame_id']} {a} s{s} {mn}: FAILED {e!r}")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue
            meta = {"arm": a, "setting": st, "inner": inner, "margin": mn, "margin_ov": mg[mn], "machine": R.machine_name()}
            write_npz(cache_file(split, a, mn, s, ctx["frame_id"]), res, rows, g, tq, meta, funnel)
            done += 1
            if done % 25 == 0 or done == n_runs:
                el = time.time() - t0
                log(f"{done}/{n_runs}, {el / done:.2f} s each, eta {(n_runs - done) * el / done / 60:.0f} min, "
                    f"{R.gpu_util()}, rss {R.rss_mb():.0f} MB")


# ---- scoring -------------------------------------------------------------------------------------------------------

def with_threshold(Z, thr):
    """Cache arrays with acceptance recomputed at min_inliers = thr (the other accept bits are kept as stored)."""
    Z = dict(Z)
    fail = Z["fail"].astype(np.int64)
    fitted = fail >= 0                                       # a homography was fitted and checked
    other = np.where(fitted, fail & ~FM.B_INLIERS, 1)
    Z["accepted"] = fitted & (other == 0) & (Z["inliers"] >= thr)
    Z["fail"] = np.where(fitted, other | np.where(Z["inliers"] < thr, FM.B_INLIERS, 0), fail).astype(np.int32)
    return Z


def with_gates(Z, thr, scale_range=None):
    """Like with_threshold, and also re-applies the homography scale gate at `scale_range` (lo, hi) from the cached
    per-candidate scale (FIXES.md 9.1 item 3: scale-gate sweep without re-matching). Rotation / inside / prior bits are
    kept as stored. scale_range None = the production gate (= with_threshold)."""
    if scale_range is None:
        return with_threshold(Z, thr)
    Z = dict(Z)
    fail = Z["fail"].astype(np.int64)
    fitted = fail >= 0
    sc = Z["scale"].astype(np.float64)
    scale_bad = ~((sc >= scale_range[0]) & (sc <= scale_range[1]))           # NaN scale counts as out of range
    other = np.where(fitted, fail & ~(FM.B_INLIERS | FM.B_SCALE), 1)
    other = np.where(fitted & scale_bad, other | FM.B_SCALE, other)
    Z["accepted"] = fitted & (other == 0) & (Z["inliers"] >= thr)
    Z["fail"] = np.where(fitted, other | np.where(Z["inliers"] < thr, FM.B_INLIERS, 0), fail).astype(np.int32)
    return Z


def score(split, arm, margin, settings=None, thresholds=THRESHOLDS, frames=None):
    """-> DataFrame of margin_sweep.score_frame rows with columns setting, thr (cfg = 's<setting>_t<thr>')."""
    import pandas as pd
    fr = frames or MS.frames(split)
    rows = []
    for s in (settings if settings is not None else range(len(ARMS[arm][1]))):
        for ctx, L in fr:
            p = cache_file(split, arm, margin, s, ctx["frame_id"])
            if not os.path.exists(p):
                continue
            Z0 = MS.load_npz(p)
            for t in thresholds:
                for r in MS.score_frame(ctx, L, with_threshold(Z0, t), f"s{s}_t{t}", arm):
                    r.update(setting=s, thr=t)
                    rows.append(r)
    return pd.DataFrame(rows)


def funnel_table(split, arm, margin, s=0, frames=None):
    import pandas as pd
    out = []
    for ctx, L in frames or MS.frames(split):
        p = cache_file(split, arm, margin, s, ctx["frame_id"])
        if not os.path.exists(p):
            continue
        fz = json.loads(str(MS.load_npz(p)["funnel"]))
        for kind, f in fz.items():
            out.append({"frame_id": ctx["frame_id"], "group": MS.GROUPS[L["band"]], "arm": arm, "margin": margin,
                        "setting": s, "crop": kind, **f})
    return pd.DataFrame(out)


# ---- selection / test ----------------------------------------------------------------------------------------------

def select(arm, margin, force=False, log=print):
    path = frozen_path(arm, margin)
    if os.path.exists(path) and not force:
        raise SystemExit(f"{path} exists; selection is done once (pass --force to redo it on purpose)")
    fr = MS.frames("tune")
    df = score("tune", arm, margin, frames=fr)
    n = len(fr)
    if df.empty:
        raise SystemExit(f"no tune caches for {arm} {margin}")
    cover = df.groupby("setting").frame_id.nunique()
    sets = [s for s in range(len(ARMS[arm][1])) if cover.get(s, 0) == n]
    if 0 not in sets:
        raise SystemExit(f"{arm} {margin}: setting 0 covers {cover.get(0, 0)} of {n} tune frames; finish the tune run")
    P = MS.per_frame_points(df[df.setting.isin(sets)])
    # conservative first: higher threshold, then earlier setting (ties and "safe" go to the front of this order)
    order = [f"s{s}_t{t}" for t in sorted(THRESHOLDS, reverse=True) for s in sets]
    base = f"s0_t{FM.MIN_INLIERS.get(ARMS[arm][0], PROD_THR)}"     # the matcher's production threshold (XoFTR 40)
    best = MS.pick_global(P, order)
    safe = MS.pick_safe(P, order, best)
    means = P[order].mean()
    variants = {"arm_default": base, "safe": safe, "best": best}
    fz = dict(arm=arm, margin=margin, inner=ARMS[arm][0], settings=ARMS[arm][1], swapped=ARMS[arm][2],
              variants={k: {"cfg": c, "setting": int(c.split("_")[0][1:]), "thr": int(c.split("_t")[1])}
                        for k, c in variants.items()},
              tune_points={c: float(means[c]) for c in order}, tune_frames=n, safe_tol=SAFE_TOL,
              objective=f"mean points, {MS.OBJ_RULE}, H_heldout@{MS.OBJ_K} + I_heldout@{MS.OBJ_K}",
              created=time.strftime("%Y-%m-%d %H:%M:%S"))
    os.makedirs(FROZEN, exist_ok=True)
    with open(path, "w") as f:
        json.dump(fz, f, indent=1)
    log(f"{arm} {margin}: arm_default {base} {means[base]:.3f}, safe {safe} {means[safe]:.3f}, best {best} "
        f"{means[best]:.3f}; wrote {path}")
    return fz


def load_frozen(arm, margin):
    path = frozen_path(arm, margin)
    if not os.path.exists(path):
        raise SystemExit(f"no {path}; run `ablate.py select --arm {arm} --margin {margin}` first")
    raw = open(path, "rb").read()
    fz = json.loads(raw)
    if fz.get("arm") != arm or fz.get("margin") != margin or "variants" not in fz:
        raise SystemExit(f"{path} does not match {arm} {margin}")
    return fz, hashlib.sha256(raw).hexdigest()


def test(arm, margin, force=False, log=print):
    """The arm's three frozen variants + the production references (A0 at 30 and at A0's frozen threshold), on the 320
    test frames, once. A0 must be selected on tune first (its frozen threshold is the tuned reference)."""
    import pandas as pd
    out = os.path.join(OUT, f"test_{arm}_{margin}.csv")
    if os.path.exists(out) and not force:
        raise SystemExit(f"{out} exists; the test split is scored once (pass --force to redo it on purpose)")
    fz, sha = load_frozen(arm, margin)
    a0, a0_sha = load_frozen("A0", margin)              # refuses if A0 was not selected on tune at this margin
    jobs = {arm: sorted({v["setting"] for v in fz["variants"].values()})}
    jobs["A0"] = sorted(set(jobs.get("A0", [])) | {0})
    fr = MS.frames("test")
    for a, sets in jobs.items():
        run("test", [a], [margin], settings={a: sets}, log=log, allow_test=True)
    missing = [(a, s, c["frame_id"]) for a, sets in jobs.items() for s in sets for c, _ in fr
               if not os.path.exists(cache_file("test", a, margin, s, c["frame_id"]))]
    if missing:
        raise SystemExit(f"{len(missing)} test frame-settings missing (e.g. {missing[:3]}); rerun to resume, nothing written")
    refs = {"production": ("A0", 0, PROD_THR), "production_tuned": ("A0", 0, a0["variants"]["best"]["thr"])}
    rows = [(name, arm, v["setting"], v["thr"]) for name, v in fz["variants"].items()]
    rows += [(name, a, s, t) for name, (a, s, t) in refs.items()]
    parts = [score("test", a, margin, settings=[s], thresholds=[t], frames=fr).assign(variant=name, arm_run=a)
             for name, a, s, t in rows]
    df = pd.concat(parts, ignore_index=True).assign(frozen_sha=sha, a0_frozen_sha=a0_sha,
                                                    frozen_choice=lambda d: d.variant == "best")
    df.to_csv(out.replace(".csv", "_frames.csv"), index=False)
    agg = MS.aggregate(df, ["variant", "coarse", "k", "rule"]).assign(frozen_sha=sha, a0_frozen_sha=a0_sha)
    agg.to_csv(out, index=False)
    o = df[(df.rule == MS.OBJ_RULE) & (df.k == MS.OBJ_K)].groupby("variant").points.mean()
    log(f"{arm} {margin} test points: " + ", ".join(f"{k} {v:.3f}" for k, v in o.items())
        + f"; swap effect best - production_tuned = {o['best'] - o['production_tuned']:+.3f}; wrote {out}")
    return agg


# ---- parity / report -----------------------------------------------------------------------------------------------

def parity(n=5, margin="m0.50", log=print):
    """A0 caches here vs the laptop's margin_sweep caches (same code path): accept flips and |d inliers|."""
    fr = MS.frames("tune", n)
    run("tune", ["A0"], [margin], limit=n, log=log)
    flips = total = 0
    dmax = []
    for ctx, _ in fr:
        a = cache_file("tune", "A0", margin, 0, ctx["frame_id"])
        b = os.path.join(LAPTOP_MARGIN, "tune", "minimalg2048", margin, f"{ctx['frame_id']}.npz")
        if not (os.path.exists(a) and os.path.exists(b)):
            log(f"{ctx['frame_id']}: missing {'laptop' if os.path.exists(a) else 'colab'} cache")
            continue
        A, B = MS.load_npz(a), MS.load_npz(b)
        assert (A["rows"] == B["rows"]).all()
        flips += int((A["accepted"] != B["accepted"]).sum())
        total += len(A["rows"])
        dmax.append(int(np.abs(A["inliers"] - B["inliers"]).max()))
    ok = flips == 0 and (max(dmax) if dmax else 99) <= live.NOISE_INLIERS
    log(f"parity {margin}: {len(dmax)} frames, {total} candidates, accept flips {flips}, max |d inliers| per frame {dmax}"
        f" -> {'OK' if ok else 'CHECK'}")
    return ok


def regrid(top=2, margin="m0.50", log=print):
    """Margin grid (every margin_sweep config) on tune for the `top` arms with the highest frozen best tune points at
    `margin` (A0 excluded), each at its frozen best setting. Margin interacts with crop keypoint density, so a new
    matcher may want a different crop. Tune only; the margins are compared in `report`."""
    scored = []
    for arm in ARMS:
        if arm == "A0" or not os.path.exists(frozen_path(arm, margin)):
            continue
        fz, _ = load_frozen(arm, margin)
        b = fz["variants"]["best"]
        scored.append((fz["tune_points"][b["cfg"]], arm, b["setting"]))
    scored.sort(reverse=True)
    pick = scored[:top]
    log(f"regrid: top {top} arms at {margin}: {[(a, s, round(p, 3)) for p, a, s in pick]}")
    for _, arm, s in pick:
        run("tune", [arm], list(MS.CONFIGS), settings={arm: [s]}, log=log)
    return pick


def report(split="tune", log=print):
    import pandas as pd
    base = os.path.join(OUT, split)
    if not os.path.isdir(base):
        raise SystemExit(f"no {base}")
    fr = MS.frames(split)
    prot, fun = [], []
    for arm in sorted(os.listdir(base)):
        if arm not in ARMS:
            continue
        for margin in sorted(os.listdir(os.path.join(base, arm))):
            for sdir in sorted(os.listdir(os.path.join(base, arm, margin))):
                s = int(sdir[1:])
                d = score(split, arm, margin, settings=[s], thresholds=[PROD_THR], frames=fr)
                if d.empty:
                    continue
                o = d[(d.rule == MS.OBJ_RULE) & (d.k == MS.OBJ_K)]
                prot.append({"arm": arm, "margin": margin, "setting": s, "frames": o.frame_id.nunique(),
                             "points": o.points.mean(), "le1": (o.err_sigma <= 1).mean(), "le4": (o.err_sigma <= 4).mean(),
                             "gt8": (o.err_sigma > 8).mean(), "answered": o.answered.mean(),
                             "truth_accepted": o.truth_accepted.mean(), "truth_inliers_med": o.truth_inliers.median()})
                fun.append(funnel_table(split, arm, margin, s, fr))
    P = pd.DataFrame(prot)
    F = pd.concat(fun, ignore_index=True) if fun else pd.DataFrame()
    P.to_csv(os.path.join(OUT, f"report_{split}_protocol.csv"), index=False)
    if len(F):
        num = [c for c in F.columns if c not in ("frame_id", "group", "arm", "margin", "setting", "crop", "row")]
        F.groupby(["arm", "margin", "setting", "crop"])[num].median().reset_index().to_csv(
            os.path.join(OUT, f"report_{split}_funnel.csv"), index=False)
    incomplete = P[P.frames < len(fr)]
    if len(incomplete):
        log(f"incomplete (fewer than {len(fr)} frames): {incomplete[['arm', 'margin', 'setting', 'frames']].values.tolist()}")
    log(P.round(3).to_string(index=False))
    return P, F


# ---- CLI -----------------------------------------------------------------------------------------------------------

class Log:
    def __init__(self, name):
        os.makedirs(os.path.join(OUT, "logs"), exist_ok=True)
        self.f = open(os.path.join(OUT, "logs", f"{name}.log"), "a", buffering=1)

    def __call__(self, msg):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
        print(line, flush=True)
        self.f.write(line + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("arms", "run", "select", "test", "parity", "report", "regrid"))
    ap.add_argument("--top", type=int, default=2)
    ap.add_argument("--settings", help="run: comma-separated setting indices for every listed arm (default all)")
    ap.add_argument("--split", default="tune")
    ap.add_argument("--arms", default="A0")
    ap.add_argument("--arm")
    ap.add_argument("--margins", default="m0.50")
    ap.add_argument("--margin", default="m0.50")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--frames", help="comma-separated frame id prefixes (run) or a count (parity)")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "arms":
        import textwrap
        for k, (inner, sets, what) in ARMS.items():
            title, change, same, question, reading = ARM_DOCS[k]
            print(f"\n{k}: {title}   [inner matcher {inner}]")
            for lab, txt in (("changes", change), ("unchanged", same), ("question", question), ("reading", reading)):
                print(textwrap.fill(txt, 110, initial_indent=f"  {lab:10s} ", subsequent_indent=" " * 13))
            for i, st in enumerate(sets):
                print(f"  {'s%d' % i:10s} {json.dumps({kk: v for kk, v in st.items() if v})}")
        return
    if a.cmd in ("run",) and a.split == "test":
        raise SystemExit("the test split runs only through `ablate.py test` (frozen settings)")
    if a.cmd in ("select", "test") and not a.arm:
        raise SystemExit("--arm is required")
    margin = margins([a.margin]) and next(iter(margins([a.margin])))
    log = Log(f"{a.cmd}_{a.split}_{a.arm or a.arms.replace(',', '+')}")
    if a.cmd == "run":
        arms = a.arms.split(",")
        unknown = [x for x in arms if x not in ARMS]
        if unknown:
            raise SystemExit(f"unknown arm(s) {unknown}; see `ablate.py arms`")
        sets = {x: [int(i) for i in a.settings.split(",")] for x in arms} if a.settings else None
        run(a.split, arms, a.margins.split(","), a.limit, a.frames.split(",") if a.frames else None, settings=sets, log=log)
    elif a.cmd == "select":
        select(a.arm, margin, a.force, log)
    elif a.cmd == "test":
        test(a.arm, margin, a.force, log)
    elif a.cmd == "parity":
        parity(int(a.frames or 5), margin, log)
    elif a.cmd == "regrid":
        regrid(a.top, margin, log)
    elif a.cmd == "report":
        report(a.split, log)


if __name__ == "__main__":
    main()
