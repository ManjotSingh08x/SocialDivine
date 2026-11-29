#!/usr/bin/env python3
"""Live single-query run of the fine-retrieval pipeline (the sweep's code path, one frame, every knob exposed).

  python fine_sweep/live.py <frame_id_or_prefix> [--split test|tune] [--matcher minimalg2048] [--coarse I_heldout]
         [--k 32] [--set key=value ...] [--csv out.csv]       (laptop: prefix with `gpu-run`)

  from fine_sweep import live
  res = live.run_query("011651d8", split="test", matcher="minimalg2048", coarse="I_heldout", k=32,
                       max_kp=4096, adaptive=False)             # -> LiveResult

What is recomputed and what is read.  Steps, exactly as run.py / the scorer do them, with the same functions:
  1. frame context + north-up query (candidates.frame_contexts, cre.vendor.query.prepare)          recomputed
  2. coarse list of the first k entries: "H_heldout" / "I_heldout" = the frozen fusion row's ordering recomputed from
     the pool scores in fusion_sweep/results/<split>/candidates.csv (ensemble.final_order; fusion_kind / fusion_N /
     fusion_weights / fusion_members override the frozen spec); "oracle" = candidates.oracle_list_k.
     NOT recomputed: the retrieval scores themselves (CAEVL, DINO, DSMAC interleave, CFOG, RIFT peaks) are READ from
     candidates.csv, so retrieval-side changes need the original export; only the fusion on top of them is live.
  3. every selected candidate crop is rendered (run.Renderer; default s4_512 inline, as the sweep), matched
     (SuperPoint + LightGlue or XoFTR via fine_matchers), mask-filtered, MAGSAC-fitted and judged (evaluate_pair).
  4. answer rules first_accepted / max_inliers (score.choose), error in m and sigma, points (score.*).
Candidate positions are those of the sweep's union list (results/<split>/lists/<frame>.npz) when a list entry lies within
1 m of a union row (same positions as the cache, hence bit-comparable with it); new positions (changed fusion) are
used as they are (column union_row = -1).

Overrides (run_query keyword arguments / --set key=value; default = the sweep's value; never change module globals
beyond the call: values are patched in and restored afterwards):
  SuperPoint:   max_kp, detection_threshold
  LightGlue:    adaptive (False = depth/width confidence off), depth_confidence, width_confidence, filter_threshold
  verdict:      min_inliers, ransac_px, ransac_iters, ransac_confidence, valid_margin, scale_range=(lo, hi), max_rot,
                prior_m
  crop:         crop_margin (tiles per side), gsd_margin (g_m as if the margin were this; resolution control),
                match_upsample (GSD factor), long_side, min_crop_valid
  run:          render_impl (s4_512 | s0 | ...), crops (single | cluster), device, warm (untimed warm-up match)
  fusion list:  fusion_kind, fusion_N, fusion_weights, fusion_members
  paths:        processed_dir, drone_dir, sat_dir, fusion_root, results_root, oracle_seed
Models are cached per (matcher, device) for the life of the process; the overrides above are runtime attributes of the
loaded models, so changing them never reloads anything.

Timing on the laptop (RTX, 6 GB): see fine_sweep/README.md. GPU nondeterminism (fp16 SuperPoint / LightGlue on another
GPU) can change a match or two against the H100 cache: see README, "live.py parity".
"""
from __future__ import annotations

import argparse
import ast
import contextlib
import dataclasses
import math
import os
import sys
import time
from typing import Any, Optional

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CRE = os.path.dirname(HERE)
for _p in (HERE, CRE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import candidates as C  # noqa: E402
import fine_matchers as FM  # noqa: E402
import run as R  # noqa: E402
import score as SC  # noqa: E402

S, geometry = FM.S, FM.geometry
MATCHERS = tuple(m for m in FM.MATCHERS if m not in ("sthn", "uasthn"))
RULES = SC.RULES
SPLG_ONLY = ("max_kp", "detection_threshold", "adaptive", "depth_confidence", "width_confidence", "filter_threshold")
OVERRIDE_KEYS = SPLG_ONLY + (
    "min_inliers", "ransac_px", "ransac_iters", "ransac_confidence", "valid_margin", "scale_range", "max_rot", "prior_m",
    "crop_margin", "gsd_margin", "match_upsample", "long_side", "min_crop_valid", "render_impl", "crops", "device", "warm",
    "fusion_kind", "fusion_N", "fusion_weights", "fusion_members",
    "processed_dir", "drone_dir", "sat_dir", "fusion_root", "results_root", "oracle_seed")
FAIL_BITS = [(FM.B_INLIERS, "inliers<thr"), (FM.B_SCALE, "scale"), (FM.B_ROT, "rotation"),
             (FM.B_INSIDE, "nadir outside crop"), (FM.B_PRIOR, ">5.5 km from prior")]


def fail_reason(code) -> str:
    """Decode a `fail` code (see fine_matchers): accepted / skipped crop / no homography / error / failed checks."""
    code = int(code)
    if code == 0:
        return "accepted"
    if code == FM.F_SKIPPED:
        return "skipped crop (< 20 % valid map)"
    if code == FM.F_NOFIT:
        return "no homography (< 8 matches after mask, or degenerate)"
    if code == FM.F_ERROR:
        return "matcher error"
    return " + ".join(t for b, t in FAIL_BITS if code & b) or f"bits {code}"


def default_dir(configured: str, *refdata_parts: str) -> str:
    """cre.config path (CRE_DRONE / CRE_SAT, else <repo>/data/...) if it exists, else the laptop copy under
    <repo>/refdata/... (the notebook's F_DRONE / F_SAT rule), so a plain notebook kernel needs no env vars."""
    if os.environ.get("CRE_DRONE" if refdata_parts[0] == "drone" else "CRE_SAT") or os.path.isdir(configured):
        return configured
    alt = os.path.join(os.path.dirname(CRE), "refdata", *refdata_parts)
    return alt if os.path.isdir(alt) else configured


# ---- caches (per process) ------------------------------------------------------------------------------------------

_MODELS: dict = {}
_RENDERERS: dict = {}
_CTXS: dict = {}


def get_matcher(name: str, device: str = "auto"):
    """Loaded matcher, cached per (name, device). -> (matcher, load seconds or 0.0 if cached)."""
    key = (name, device)
    if key in _MODELS:
        return _MODELS[key], 0.0
    t = time.perf_counter()
    m = FM.make_matcher(name, device)
    _MODELS[key] = m
    return m, time.perf_counter() - t


class _RecordingRenderer(R.Renderer):
    """run.Renderer that remembers the crops it returned (in call order) for drawing."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.crops: list = []

    def __call__(self, lat, lon, spec):
        c = super().__call__(lat, lon, spec)
        self.crops.append(c)
        return c


def get_renderer(processed_dir, sat_dir, impl):
    key = (processed_dir, sat_dir, impl)
    if key not in _RENDERERS:
        r = _RecordingRenderer(processed_dir, sat_dir, impl)
        for other in _RENDERERS.values():          # share the MapSet (rasterio handles) between impls
            if other.processed_dir == processed_dir and other.sat_dir == sat_dir:
                r.local = other.local
                break
        _RENDERERS[key] = r
    r = _RENDERERS[key]
    r.crops = []
    return r


def clear_caches():
    _MODELS.clear()
    _RENDERERS.clear()
    _CTXS.clear()


def contexts(split, drone_dir, fusion_root, results_root, processed_dir):
    key = (split, drone_dir, fusion_root, results_root)
    if key not in _CTXS:
        _CTXS[key] = C.frame_contexts(split, processed_dir, drone_dir, fusion_root, results_dir=results_root)
    return _CTXS[key]


def resolve_frame(frame_id: str, ctxs) -> dict:
    ids = [c for c in ctxs if c["frame_id"] == frame_id] or [c for c in ctxs if c["frame_id"].startswith(frame_id)]
    if not ids:
        raise KeyError(f"no frame of this split starts with {frame_id!r}")
    if len(ids) > 1:
        raise KeyError(f"{frame_id!r} is ambiguous: {[c['frame_id'][:12] for c in ids[:6]]}")
    return ids[0]


# ---- patching ------------------------------------------------------------------------------------------------------

@contextlib.contextmanager
def patched(items):
    """items: [(obj, attribute, value)]. Sets them, restores the old values on exit (also on error)."""
    old = []
    try:
        for obj, attr, val in items:
            old.append((obj, attr, getattr(obj, attr)))
            setattr(obj, attr, val)
        yield
    finally:
        for obj, attr, val in reversed(old):
            setattr(obj, attr, val)


def override_patches(matcher, ov: dict):
    """-> [(obj, attr, value)] for the overrides in `ov` (already validated) that act on `matcher` / module constants."""
    items = []
    inner = getattr(matcher, "inner", None)
    sp = getattr(inner, "sp", None)
    lg = getattr(inner, "lg", None)
    if any(k in ov for k in SPLG_ONLY) and sp is None:
        raise ValueError(f"{matcher.name}: {[k for k in SPLG_ONLY if k in ov]} apply to SuperPoint + LightGlue matchers only")
    if "max_kp" in ov:
        items += [(sp.conf, "max_num_keypoints", int(ov["max_kp"])), (inner, "max_kp", int(ov["max_kp"]))]
    if "detection_threshold" in ov:
        items.append((sp.conf, "detection_threshold", float(ov["detection_threshold"])))
    if ov.get("adaptive") is False:
        items += [(lg.conf, "depth_confidence", -1), (lg.conf, "width_confidence", -1)]
    if "depth_confidence" in ov:
        items.append((lg.conf, "depth_confidence", float(ov["depth_confidence"])))
    if "width_confidence" in ov:
        items.append((lg.conf, "width_confidence", float(ov["width_confidence"])))
    if "filter_threshold" in ov:
        items.append((lg.conf, "filter_threshold", float(ov["filter_threshold"])))
    if "min_inliers" in ov:
        items.append((matcher, "min_inliers", int(ov["min_inliers"])))
    for key, obj, attr, cast in (("ransac_px", S, "RANSAC_PX", float), ("ransac_iters", S, "RANSAC_MAX_ITERS", int),
                                 ("ransac_confidence", S, "RANSAC_CONFIDENCE", float),
                                 ("valid_margin", S, "VALID_MARGIN_PX", int), ("max_rot", FM, "MAX_ROT_DEG", float),
                                 ("prior_m", FM, "PRIOR_M", float), ("crop_margin", S, "CROP_MARGIN_TILES", float),
                                 ("match_upsample", S, "MATCH_UPSAMPLE", float), ("long_side", S, "MATCH_LONG_SIDE", float),
                                 ("min_crop_valid", S, "MIN_CROP_VALID", float)):
        if key in ov:
            items.append((obj, attr, cast(ov[key])))
    if "scale_range" in ov:
        lo, hi = ov["scale_range"]
        items.append((FM, "SCALE_RANGE", (float(lo), float(hi))))
    if ov.get("gsd_margin") is not None:
        items.append((geometry, "match_geometry", gsd_margin_geometry(float(ov["gsd_margin"]))))
    return items


def gsd_margin_geometry(gsd_margin: float):
    """match_geometry with the matching GSD g_m computed as if the crop margin were `gsd_margin` tiles, while the crop
    itself is sized with the current S.CROP_MARGIN_TILES. Separates "less map around the candidate" from "finer
    pixels": the serve's g_m = max(q_gsd / MATCH_UPSAMPLE, crop extent / MATCH_LONG_SIDE) shrinks with the margin.
    With gsd_margin == crop_margin it equals geometry.match_geometry exactly."""
    orig = geometry.match_geometry

    def match_geometry(query_info, level_gsd):
        crop_margin = S.CROP_MARGIN_TILES
        with patched([(S, "CROP_MARGIN_TILES", gsd_margin)]):
            g_m = orig(query_info, level_gsd)["g_m"]
        ho, wo = query_info["shape"]
        gq = query_info["gsd"]
        margin_m = crop_margin * S.TILE_PX * level_gsd
        wc_m, hc_m = wo * gq + 2 * margin_m, ho * gq + 2 * margin_m
        wc, hc = int(round(wc_m / g_m)), int(round(hc_m / g_m))
        rw, rh = max(16, int(round(wo * gq / g_m))), max(16, int(round(ho * gq / g_m)))
        ux, uy = query_info["uav_px"]
        quav = ((ux + 0.5) * rw / wo - 0.5, (uy + 0.5) * rh / ho - 0.5)
        return {"g_m": g_m, "wc": wc, "hc": hc, "rw": rw, "rh": rh, "quav": quav}

    match_geometry.orig = orig
    return match_geometry


def check_overrides(ov: dict):
    bad = sorted(set(ov) - set(OVERRIDE_KEYS))
    if bad:
        raise ValueError(f"unknown override(s) {bad}; valid: {list(OVERRIDE_KEYS)}")


# ---- coarse list ---------------------------------------------------------------------------------------------------

def coarse_positions(ctx, coarse, k, fusion_root, split, ov):
    """First k positions (east, north in m from the prior) of the coarse list. -> (e, n) arrays."""
    if coarse in ("H_heldout", "I_heldout"):
        spec_over = {}
        for key, name in (("fusion_kind", "kind"), ("fusion_N", "N"), ("fusion_weights", "weights"),
                          ("fusion_members", "members")):
            if ov.get(key) is not None:
                spec_over[name] = ov[key]
        return C._fusion_list(ctx, fusion_root, coarse, k, split, spec_over)
    if coarse == "oracle":
        return C.oracle_list_k(ctx, k, max(64, k), int(ov.get("oracle_seed", 0)))
    raise ValueError(f"unknown coarse {coarse!r}; one of {C.COARSE_NAMES}")


def select_candidates(e, n, results_dir, split, fid, tol_m=1.0):
    """Unique candidates of a list (first occurrence), snapped to the sweep's union rows when one lies within tol_m.
    -> pos (U, 2), union rows (U,) (-1 = not in the sweep's list file), list ranks (U,) 1-based."""
    pos_u = None
    p = C.lists_path(os.path.join(results_dir, split), fid)
    if os.path.exists(p):
        pos_u = C.load_lists(os.path.join(results_dir, split), fid)["pos"]
    pos, rows, ranks = [], [], []
    for i, (a, b) in enumerate(zip(np.asarray(e, float), np.asarray(n, float))):
        row = -1
        if pos_u is not None and len(pos_u):
            d = np.hypot(pos_u[:, 0] - a, pos_u[:, 1] - b)
            j = int(np.argmin(d))
            if d[j] <= tol_m:
                row, (a, b) = j, (float(pos_u[j, 0]), float(pos_u[j, 1]))
        if row >= 0 and row in rows:
            continue
        if row < 0 and pos and any(r < 0 and math.hypot(p_[0] - a, p_[1] - b) <= tol_m for r, p_ in zip(rows, pos)):
            continue
        pos.append((float(a), float(b)))
        rows.append(row)
        ranks.append(i + 1)
    return np.array(pos).reshape(-1, 2), np.array(rows, int), np.array(ranks, int)


# ---- result --------------------------------------------------------------------------------------------------------

@dataclasses.dataclass
class LiveResult:
    """table: one row per candidate (coarse order); info: frame facts; answers: {rule: dict or None};
    query: drawing data of the query; crops: per candidate dict(img, mask, lat, lon, kp, p_q, p_c, inl, H, scores,
    n_raw_pairs) or None where no crop/matcher ran. All pixel coordinates are in the matching-resolution images."""
    table: pd.DataFrame
    info: dict
    answers: dict
    query: dict
    crops: list
    timings: dict
    overrides: dict
    params: dict

    def chosen(self, rule="max_inliers"):
        """Candidate index (row of `table`) chosen by `rule`, or None."""
        a = self.answers.get(rule)
        return None if a is None else a["i"]

    def summary(self) -> str:
        lines = [f"{self.info['frame_id'][:12]}  {self.params['split']}  band {self.info['band']}  alt {self.info['alt']:.0f} m  "
                 f"sigma {self.info['sigma']:.1f} m  tile {self.info['tile_m']:.0f} m  |  {self.params['coarse']}@{self.params['k']}  "
                 f"{self.params['matcher']}  overrides {self.overrides or 'none'}"]
        for rule, a in self.answers.items():
            lines.append(f"  {rule}: " + ("no answer" if a is None else
                         f"list rank {a['rank']}, {a['inliers']} inliers, err {a['err_m']:.1f} m = {a['err_sigma']:.2f} sigma, "
                         f"points {a['points']}, tile hit {a['hit']}"))
        t = self.timings
        lines.append(f"  {len(self.table)} candidates, {int(self.table.accepted.sum())} accepted; "
                     f"truth in list: {bool(self.table.hit.any())}; time {t['total_s']:.1f} s "
                     f"(model load {t['load_s']:.1f}, query {t['query_ms']:.0f} ms, render {t['render_ms']:.0f} ms, "
                     f"match+ransac {t['match_ms']:.0f} ms)")
        return "\n".join(lines)


def _debug_row(r, crop, qfeat_n):
    """Drawing data of one candidate result (None if the matcher produced no debug dict)."""
    d = r.get("debug")
    if not d or crop is None or crop.img is None:
        return None
    n_pairs = int(len(d["keep"])) if d.get("keep") is not None else 0
    return dict(img=crop.img, mask=crop.mask, lat=crop.lat, lon=crop.lon,
                kp=np.zeros((0, 2)) if d.get("kp1") is None else np.asarray(d["kp1"]),
                p_q=d["p0"], p_c=d["p1"], inl=d["inl"], H=d["H"], scores=d.get("scores"), n_raw_pairs=n_pairs)


def run_query(frame_id: str, split: str = "test", matcher: str = "minimalg2048", coarse: str = "I_heldout", k: int = 32,
              **overrides) -> LiveResult:
    """Run the whole fine pipeline for one frame (see the module docstring). frame_id may be a unique prefix.
    overrides: see OVERRIDE_KEYS; everything not given is the sweep's value."""
    from cre import config
    from cre.vendor import geo
    from cre.vendor import query as vquery
    import torch

    check_overrides(overrides)
    ov = {k_: v for k_, v in overrides.items() if v is not None}
    if matcher not in MATCHERS:
        raise ValueError(f"matcher {matcher!r}: one of {MATCHERS}")
    t_all = time.perf_counter()
    processed_dir = ov.get("processed_dir", config.PROCESSED_DIR)
    drone_dir, sat_dir = ov.get("drone_dir", default_dir(config.DRONE_DIR, "drone", "d1")), \
        ov.get("sat_dir", default_dir(config.SAT_DIR, "satellite", "cartosat3_pan"))
    fusion_root = ov.get("fusion_root", C.DEFAULT_FUSION_ROOT)
    results_root = ov.get("results_root", R.HERE + os.sep + "results")
    impl, crops_mode, device = ov.get("render_impl", "s4_512"), ov.get("crops", "single"), ov.get("device", "auto")
    if impl != "s0" and crops_mode not in ("single", "cluster"):
        raise ValueError("crops: single | cluster")

    t = time.perf_counter()
    ctx = resolve_frame(frame_id, contexts(split, drone_dir, fusion_root, results_root, processed_dir))
    t_ctx = time.perf_counter() - t
    fid = ctx["frame_id"]
    t = time.perf_counter()
    e, n = coarse_positions(ctx, coarse, int(k), fusion_root, split, ov)
    pos, urows, ranks = select_candidates(e, n, results_root, split, fid)
    t_coarse = time.perf_counter() - t
    lats, lons = (np.atleast_1d(x) for x in geo.local_to_latlon(pos[:, 0], pos[:, 1], ctx["lat_sc"], ctx["lon_sc"]))

    m, t_load = get_matcher(matcher, device)
    render = get_renderer(processed_dir, sat_dir, impl)
    old_debug = (m.debug, getattr(getattr(m, "inner", None), "keep_debug", None))
    m.debug = True
    if old_debug[1] is not None:
        m.inner.keep_debug = True
    try:
        with patched(override_patches(m, ov)), torch.inference_mode():
            q = vquery.prepare(ctx["meta"], ctx["image_path"])
            warm = [bool(ov.get("warm", False))]
            results, t_query, labels = R.process_frame(m, ctx, lats, lons, render, None, 2, warm, pos, crops_mode, q)
            recorded = list(render.crops)
            thr = m.min_inliers
            qinner = getattr(m, "inner", None)
            qkp = np.zeros((0, 2))
            if getattr(qinner, "_qfeat", None) is not None:
                qkp = qinner._qfeat["keypoints"][0].cpu().numpy().astype(np.float64)
            qimg, qmask = geometry.resize_query(q["image"], q["valid"], m.geo["rw"], m.geo["rh"])
            g_geo = dict(m.geo)
    finally:
        m.debug = old_debug[0]
        if old_debug[1] is not None:
            m.inner.keep_debug = old_debug[1]

    U = len(pos)
    crop_of = (list(labels) if labels is not None else list(range(U)))
    crop_of = [recorded[j] if j < len(recorded) else None for j in crop_of]
    sigma = SC.reference_sigma(ctx["alt"], ctx["cam_fx"])
    est_lat = np.array([r["est_lat"] for r in results], float)
    est_lon = np.array([r["est_lon"] for r in results], float)
    err = SC.geodesic_m(est_lat, est_lon, ctx["lat_gt"], ctx["lon_gt"])
    accepted = np.array([bool(r["accepted"]) for r in results])
    inliers = np.array([int(r["inliers"]) for r in results])
    est_ok = np.isfinite(err)
    hit = C.hit(pos[:, 0], pos[:, 1], ctx)
    dist_tiles = np.hypot(pos[:, 0] - ctx["true_e"], pos[:, 1] - ctx["true_n"]) / ctx["tile_m"]
    sel = np.arange(U)
    ch = {rule: SC.choose(rule, sel, accepted, inliers.astype(float), est_ok) for rule in RULES}
    rows, draw = [], []
    for i, r in enumerate(results):
        dbg = _debug_row(r, crop_of[i], None)
        draw.append(dbg)
        sc = dbg["scores"] if dbg else None
        nm = int(r["n_matches"])
        rows.append({
            "rank": int(ranks[i]), "union_row": int(urows[i]), "dist_tiles": round(float(dist_tiles[i]), 2),
            "hit": bool(hit[i]), "n_kp_query": int(r["n_kp0"]), "n_kp_crop": int(r["n_kp1"]), "n_raw": int(r["n_raw"]),
            "n_masked": nm, "inliers": int(r["inliers"]), "inlier_ratio": r["inliers"] / nm if nm else np.nan,
            "mean_score": float(np.mean(sc)) if sc is not None and len(sc) else np.nan,
            "lg_layers": int(r["lg_layers"]), "accepted": bool(r["accepted"]), "fail": int(r["fail"]),
            "reason": fail_reason(r["fail"]), "scale": r["scale"], "rot": r["rot_deg"],
            "est_lat": r["est_lat"], "est_lon": r["est_lon"], "err_m": float(err[i]), "err_sigma": float(err[i]) / sigma,
            "points": SC.points(float(err[i]), sigma) if accepted[i] and est_ok[i] else np.nan,
            "chosen_first": ch["first_accepted"] == i, "chosen_max": ch["max_inliers"] == i,
            "e": float(pos[i, 0]), "n": float(pos[i, 1]), "lat": float(lats[i]), "lon": float(lons[i]),
            "t_render_ms": r["t_render_ms"], "t_feat_ms": r["t_feat_ms"], "t_match_ms": r["t_match_ms"],
            "t_ransac_ms": r["t_ransac_ms"]})
    table = pd.DataFrame(rows)
    answers = {}
    for rule, i in ch.items():
        if i is None:
            answers[rule] = None
        else:
            row = table.iloc[i]
            answers[rule] = dict(i=int(i), rank=int(row["rank"]), inliers=int(row["inliers"]), err_m=float(row["err_m"]),
                                 err_sigma=float(row["err_sigma"]), points=int(row["points"]), hit=bool(row["hit"]))
    info = dict(frame_id=fid, filename=ctx["filename"], alt=float(ctx["alt"]), band=ctx["band"], sigma=float(sigma),
                tile_m=float(ctx["tile_m"]), lat_gt=float(ctx["lat_gt"]), lon_gt=float(ctx["lon_gt"]),
                true_e=float(ctx["true_e"]), true_n=float(ctx["true_n"]), lat_sc=float(ctx["lat_sc"]),
                lon_sc=float(ctx["lon_sc"]), min_inliers=int(thr), geo=g_geo, truth_in_list=bool(hit.any()))
    query = dict(image=qimg, mask=qmask, kp=qkp, north_up=q["image"], north_up_valid=q["valid"], gsd=q["info"]["gsd"])
    timings = dict(context_s=t_ctx, coarse_s=t_coarse, load_s=t_load, query_ms=float(t_query),
                   render_ms=float(sum(r["t_render_ms"] for r in results)),
                   match_ms=float(sum(r["t_feat_ms"] + r["t_match_ms"] + r["t_ransac_ms"] for r in results)),
                   total_s=time.perf_counter() - t_all)
    return LiveResult(table, info, answers, query, draw, timings, dict(overrides),
                      dict(split=split, matcher=matcher, coarse=coarse, k=int(k), render_impl=impl, crops=crops_mode))


# ---- laptop baseline comparison ------------------------------------------------------------------------------------
# Compare an override run against a DEFAULT-settings run on the SAME machine, never against the H100 cache: the two
# GPUs already disagree by a few matches / inliers per candidate with identical settings (fp16 rounding), so a
# cache-vs-live difference does not mean the override did anything.

NOISE_INLIERS = 5      # |delta inliers| above this (or an acceptance flip) = material change. The laptop is deterministic
                       # run to run (32/32 identical on 3 frames), so smaller deltas are real too, just minor
_BASE: dict = {}


def baseline(frame_id: str, split: str = "test", matcher: str = "minimalg2048", coarse: str = "I_heldout", k: int = 32,
             refresh: bool = False, **paths) -> LiveResult:
    """Default-settings live run on this machine, cached per (frame, split, matcher, coarse, k) for the process.
    paths: only path / device keys (processed_dir, drone_dir, sat_dir, fusion_root, results_root, device)."""
    bad = set(paths) - {"processed_dir", "drone_dir", "sat_dir", "fusion_root", "results_root", "device"}
    if bad:
        raise ValueError(f"baseline takes path / device keys only, not {sorted(bad)}")
    if not refresh:
        for (fid, s, m, c, kk), r in _BASE.items():
            if fid.startswith(frame_id) and (s, m, c, kk) == (split, matcher, coarse, int(k)):
                return r
    res = run_query(frame_id, split, matcher, coarse, k, **paths)
    _BASE[(res.info["frame_id"], split, matcher, coarse, int(k))] = res
    return res


def remember_baseline(res: LiveResult):
    """Store a default-settings run (no non-path overrides) as the baseline of its frame / matcher / list."""
    path_keys = {"processed_dir", "drone_dir", "sat_dir", "fusion_root", "results_root", "device"}
    if set(res.overrides) - path_keys:
        return False
    p = res.params
    _BASE[(res.info["frame_id"], p["split"], p["matcher"], p["coarse"], p["k"])] = res
    return True


def compare_runs(base: LiveResult, res: LiveResult, noise: int = NOISE_INLIERS) -> pd.DataFrame:
    """Per candidate (matched by position): baseline vs override n_kp_crop / n_raw / n_masked / inliers / accepted, the
    inlier delta, and `real` = accepted flipped or |delta inliers| > noise. Candidates in only one list are kept."""
    b, r = base.table, res.table
    kb = {(round(e, 1), round(n, 1)): i for i, (e, n) in enumerate(zip(b.e, b.n))}
    rows = []
    for j, (e, n) in enumerate(zip(r.e, r.n)):
        i = kb.pop((round(e, 1), round(n, 1)), None)
        rb = b.iloc[i] if i is not None else None
        rr = r.iloc[j]
        row = {"rank": int(rr["rank"]), "hit": bool(rr.hit)}
        for col in ("n_kp_crop", "n_raw", "n_masked", "inliers", "accepted"):
            row[f"base_{col}"] = rb[col] if rb is not None else np.nan
            row[f"new_{col}"] = rr[col]
        d = rr.inliers - rb.inliers if rb is not None else np.nan
        row["d_inliers"] = d
        row["real"] = bool(rb is None or bool(rr.accepted) != bool(rb.accepted) or abs(d) > noise)
        rows.append(row)
    for i in kb.values():   # only in the baseline list (fusion override changed the list)
        rb = b.iloc[i]
        rows.append({"rank": int(rb["rank"]), "hit": bool(rb.hit), **{f"base_{c}": rb[c] for c in
                     ("n_kp_crop", "n_raw", "n_masked", "inliers", "accepted")}, "d_inliers": np.nan, "real": True})
    return pd.DataFrame(rows)


def compare_summary(base: LiveResult, res: LiveResult, rule: str = "max_inliers", noise: int = NOISE_INLIERS) -> str:
    cmp = compare_runs(base, res, noise)
    ab, ar = base.answers[rule], res.answers[rule]
    fmt = lambda a: "none" if a is None else f"rank {a['rank']} ({a['err_sigma']:.2f} s, {a['points']} pts)"
    tr = cmp[cmp.hit]
    return (f"vs laptop DEFAULT run (same GPU, deterministic; material = flip or |d inliers| > {noise}): {int(cmp.real.sum())} of {len(cmp)} candidates "
            f"changed materially; accepted {int(base.table.accepted.sum())} -> {int(res.table.accepted.sum())}; "
            f"max inliers {int(base.table.inliers.max())} -> {int(res.table.inliers.max())}; truth inliers "
            + (", ".join(f"{int(a)} -> {int(b_)}" for a, b_ in zip(tr.base_inliers.fillna(-1), tr.new_inliers.fillna(-1))) or "n/a")
            + f"; answer ({rule}) {fmt(ab)} -> {fmt(ar)}")


# ---- cache comparison ----------------------------------------------------------------------------------------------

def compare_with_cache(res: LiveResult, fine_root: Optional[str] = None) -> Optional[pd.DataFrame]:
    """Cached (sweep) n_matches / inliers / accepted / fail / estimate of the same union rows, next to the live ones.
    None if there is no cache file for this (matcher, frame). Only meaningful for a DEFAULT-settings run (reproduction
    check); to judge an override use compare_runs(baseline(...), res) - the cache is from another GPU."""
    fine_root = fine_root or HERE
    tag = res.params["matcher"] + ("_cl" if res.params["crops"] == "cluster" else "")
    path = SC.cache_path(fine_root, res.params["split"], tag, res.info["frame_id"])
    if not os.path.exists(path):
        return None
    c = SC.load_cache(fine_root, res.params["split"], tag, res.info["frame_id"])
    t = res.table
    ok = t.union_row.values >= 0
    u = t.union_row.values.clip(0)
    out = pd.DataFrame({"rank": t["rank"], "union_row": t.union_row})
    for key, col in (("n_matches", "n_masked"), ("inliers", "inliers"), ("accepted", "accepted"), ("fail", "fail")):
        out[f"cache_{key}"] = np.where(ok, c[key][u], -1 if key != "accepted" else False)
        out[f"live_{key}"] = t[col].values
    out["cache_est_lat"] = np.where(ok, c["est_lat"][u], np.nan)
    out["cache_est_lon"] = np.where(ok, c["est_lon"][u], np.nan)
    out["est_diff_deg"] = np.fmax(np.abs(out.cache_est_lat - t.est_lat.values), np.abs(out.cache_est_lon - t.est_lon.values))
    same = ((out.cache_n_matches == out.live_n_matches) & (out.cache_inliers == out.live_inliers)
            & (out.cache_accepted.astype(bool) == out.live_accepted.astype(bool)) & (out.cache_fail == out.live_fail))
    est_same = (out.est_diff_deg.fillna(0) < 1e-6) | (out.cache_est_lat.isna() & t.est_lat.isna())
    out["same"] = np.where(ok, same & est_same, np.nan)
    return out


# ---- CLI -----------------------------------------------------------------------------------------------------------

def parse_set(items) -> dict:
    out = {}
    for s in items or []:
        if "=" not in s:
            raise SystemExit(f"--set {s!r}: use key=value")
        key, val = s.split("=", 1)
        try:
            out[key] = ast.literal_eval(val)
        except (ValueError, SyntaxError):
            low = val.lower()
            out[key] = {"true": True, "false": False, "none": None}.get(low, val)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("frame", help="frame id or unique prefix")
    ap.add_argument("--split", default="test", choices=["tune", "test"])
    ap.add_argument("--matcher", default="minimalg2048", choices=MATCHERS)
    ap.add_argument("--coarse", default="I_heldout", choices=C.COARSE_NAMES)
    ap.add_argument("--k", type=int, default=32)
    ap.add_argument("--set", action="append", metavar="key=value", help="override (repeatable), e.g. --set max_kp=4096 --set adaptive=false")
    ap.add_argument("--csv", default=None, help="write the per-candidate table here")
    ap.add_argument("--no-cache-compare", action="store_true")
    a = ap.parse_args(argv)
    ov = parse_set(a.set)
    res = run_query(a.frame, a.split, a.matcher, a.coarse, a.k, **ov)
    base = None if remember_baseline(res) else baseline(a.frame, a.split, a.matcher, a.coarse, a.k)
    cols = ["rank", "union_row", "dist_tiles", "hit", "n_kp_query", "n_kp_crop", "n_raw", "n_masked", "inliers",
            "inlier_ratio", "mean_score", "lg_layers", "accepted", "fail", "err_m", "err_sigma", "points",
            "chosen_first", "chosen_max"]
    with pd.option_context("display.width", 250, "display.max_columns", 40, "display.float_format", "{:.2f}".format):
        print(res.table[cols].to_string(index=False))
        print(res.summary())
        if base is not None:   # override run: judge it against a default run on this machine, not the H100 cache
            print(compare_summary(base, res))
            cmp = compare_runs(base, res)
            print(cmp[cmp.real].to_string(index=False))
        elif not a.no_cache_compare:   # default run: reproduction check against the sweep cache
            cmp = compare_with_cache(res)
            if cmp is not None:
                d = cmp[cmp.same == 0]
                print(f"vs H100 sweep cache (reproduction check; other GPU, a few matches differ by fp16 noise): "
                      f"{int((cmp.same == 1).sum())} of {int(cmp.same.notna().sum())} matched rows identical"
                      + ("" if d.empty else f"; differing ranks {d['rank'].tolist()}"))
    if a.csv:
        res.table.to_csv(a.csv, index=False)


if __name__ == "__main__":
    main()
