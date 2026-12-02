"""The six fine matchers of the sweep behind one interface, plus the shared position / acceptance code.

    m = make_matcher(name, device)          name in MATCHERS
    ms = m.prepare_query(ctx, q)            once per frame; q = cre.vendor.query.prepare(...) -> ms
    spec = m.render_spec                    after prepare_query: {"gsd", "w", "h"} of the map crop to render
    out = m.match_candidates(ctx, q, crops) crops: iterable of Crop (in candidate order) -> list of result dicts

Result dict per candidate: n_matches, inliers, accepted, fail, scale, rot_deg, est_lat, est_lon, conf,
n_kp0 / n_kp1 (query / crop keypoints after the validity mask; -1 for XoFTR and STHN), n_raw (matches before the
mask filter; -1 if no matcher ran), lg_layers (LightGlue layers run; -1 n/a), t_feat_ms, t_match_ms, t_ransac_ms (and t_render_ms copied from the Crop, t_total_ms = render + processing).

Fail codes (int): 0 accepted. Negative = no verdict: -1 crop skipped (nothing rendered or < 20 % valid map),
-2 no homography (< 8 matches after mask filtering, or MAGSAC / H degenerate), -3 matcher exception (e.g. no
valid content). Positive = bitmask of failed checks: 1 inliers, 2 scale, 4 rotation, 8 UAV pixel outside the crop,
16 estimate farther than 5500 m from the prior (search centre). STHN never sets bit 1 (no inlier threshold).

Geometry, MAGSAC and the acceptance rules are those of submission/code/sd/localise.py (Localiser.localise,
evaluate_matches), via fine_match_candidates/{geometry,fmc_settings}.py. Paths (env / laptop defaults):
SD_XOFTR_REPO (submission/code/XoFTR), SD_XOFTR_CKPT (refdata/jetson_models/xoftr/weights_xoftr_640.ckpt),
SPLG_DIR (processed_data/models/splg), STHN_WEIGHTS (refdata/models/sthn), STHN_REPO (refdata/third_party/STHN), UASTHN_REPO (refdata/third_party/UASTHN).
"""
from __future__ import annotations

import math
import os
import sys
import time
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CRE = os.path.dirname(HERE)
REPO = os.path.dirname(CRE)
FMC = os.path.join(CRE, "fine_match_candidates")
for _p in (CRE, FMC):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fmc_settings as S  # noqa: E402
import geometry  # noqa: E402  (fine_match_candidates/geometry.py)

TILE_PX = 256
MIN_INLIERS = {"xoftr": 40, "splg2048": 30, "splg4096": 30, "minimalg2048": 30, "minimalg4096": 30, "sthn": 0, "uasthn": 0}
SCALE_RANGE = (0.7, 1.4)
MAX_ROT_DEG = 30.0
PRIOR_M = 5000.0 + 500.0
MATCHERS = ("xoftr", "splg2048", "splg4096", "minimalg2048", "minimalg4096", "sthn", "uasthn")

F_OK, F_SKIPPED, F_NOFIT, F_ERROR = 0, -1, -2, -3
B_INLIERS, B_SCALE, B_ROT, B_INSIDE, B_PRIOR = 1, 2, 4, 8, 16


def env_path(var, default):
    return os.environ.get(var) or default


def default_paths():
    return {
        "xoftr_repo": env_path("SD_XOFTR_REPO", os.path.join(REPO, "submission", "code", "XoFTR")),
        "xoftr_ckpt": env_path("SD_XOFTR_CKPT", os.path.join(REPO, "refdata", "jetson_models", "xoftr",
                                                              "weights_xoftr_640.ckpt")),
        "sthn_repo": os.environ.get("STHN_REPO"), "uasthn_repo": os.environ.get("UASTHN_REPO"),
        "sthn_weights": os.environ.get("STHN_WEIGHTS"),
        "splg_dir": env_path("SPLG_DIR", os.path.join(CRE, "processed_data", "models", "splg")),
    }


@dataclass
class Crop:
    lat: float                       # candidate footprint centre
    lon: float
    img: Optional[np.ndarray]        # float32 [0, 1], None if the render was skipped
    mask: Optional[np.ndarray]
    render_ms: float


# ---- candidate clustering (run.py --crops cluster) -----------------------------------------------------------------

def footprint_overlap(dx, dy, w_m, h_m):
    """Fraction of one axis-aligned w_m x h_m crop footprint covered by another offset by (dx, dy) metres."""
    return max(0.0, 1.0 - abs(dx) / w_m) * max(0.0, 1.0 - abs(dy) / h_m)


def cluster_candidates(pos, w_m, h_m, min_overlap=0.5, cap=2.0):
    """Greedy clustering of candidate positions (east, north in m; union order). A candidate joins the first cluster
    whose current centre (mean of its members) has a crop footprint (w_m x h_m, the single-crop footprint) that overlaps
    its own by > min_overlap, provided the cluster crop - centred on the new mean and covering every member's
    footprint - stays within cap x the single crop side; otherwise it starts a new cluster.
    -> (labels (U,) int, centres (K, 2) mean positions, sizes (K, 2) crop width/height in m)."""
    pos = np.asarray(pos, float).reshape(-1, 2)
    members, centres = [], []

    def extent(idx, c):
        d = np.abs(pos[idx] - c)
        return d[:, 0].max() * 2 + w_m, d[:, 1].max() * 2 + h_m

    for i, p in enumerate(pos):
        for k, c in enumerate(centres):
            if footprint_overlap(p[0] - c[0], p[1] - c[1], w_m, h_m) <= min_overlap:
                continue
            idx = members[k] + [i]
            nc = pos[idx].mean(axis=0)
            ew, eh = extent(idx, nc)
            if ew <= cap * w_m + 1e-6 and eh <= cap * h_m + 1e-6:
                members[k], centres[k] = idx, nc
                break
        else:
            members.append([i])
            centres.append(p.copy())
    labels = np.zeros(len(pos), np.int64)
    sizes = np.zeros((len(members), 2))
    for k, idx in enumerate(members):
        labels[idx] = k
        sizes[k] = extent(idx, centres[k])
    return labels, np.array(centres).reshape(-1, 2), sizes


def spread_cluster_result(res, n):
    """One cluster result -> n member copies; the t_* timings are divided by n (shares sum to the cluster time)."""
    out = []
    for _ in range(n):
        r = dict(res)
        for k in ("t_render_ms", "t_feat_ms", "t_match_ms", "t_ransac_ms", "t_total_ms"):
            r[k] = res[k] / n
        r["t_cluster_ms"] = res["t_total_ms"] / n
        out.append(r)
    return out


# ---- shared position / acceptance ------------------------------------------------------------------------------

def nadir_latlon(H, quav, g_m, wc, hc, lat_c, lon_c):
    """H maps query px -> crop px. Returns (lat, lon, ux, uy) of the UAV nadir, or None if H sends it to infinity."""
    from cre.vendor import geo
    u = H @ np.array([quav[0], quav[1], 1.0])
    if abs(u[2]) < 1e-9:
        return None
    ux, uy = u[0] / u[2], u[1] / u[2]
    east = (ux + 0.5 - wc / 2) * g_m
    north = (hc / 2 - uy - 0.5) * g_m
    lat, lon = geo.local_to_latlon(east, north, lat_c, lon_c)
    return float(lat), float(lon), float(ux), float(uy)


def accept_checks(inliers, scale, rot_deg, ux, uy, wc, hc, dist_prior_m, min_inliers):
    """-> fail bitmask (0 = accepted), same rules as Localiser.evaluate_matches (ratio check is off there)."""
    fail = 0
    if inliers < min_inliers:
        fail |= B_INLIERS
    if not (SCALE_RANGE[0] <= scale <= SCALE_RANGE[1]):
        fail |= B_SCALE
    if abs(rot_deg) > MAX_ROT_DEG:
        fail |= B_ROT
    if not (0 <= ux < wc and 0 <= uy < hc):
        fail |= B_INSIDE
    if not dist_prior_m <= PRIOR_M:
        fail |= B_PRIOR
    return fail


def homography_stats(H):
    A = H[:2, :2]
    return math.sqrt(abs(np.linalg.det(A))), math.degrees(math.atan2(A[1, 0], A[0, 0]))


def empty_result(fail, render_ms=0.0):
    nan = float("nan")
    return {"n_matches": 0, "inliers": 0, "n_kp0": -1, "n_kp1": -1, "n_raw": -1, "lg_layers": -1, "accepted": False, "fail": fail, "scale": nan, "rot_deg": nan,
            "est_lat": nan, "est_lon": nan, "conf": nan, "t_render_ms": render_ms, "t_feat_ms": 0.0,
            "t_match_ms": 0.0, "t_ransac_ms": 0.0, "t_total_ms": render_ms,
            "unc_px_mean": nan, "unc_px_max": nan, "unc_m_mean": nan, "unc_m_max": nan}


def evaluate_pair(p0, p1, qmask, smask, quav, g_m, wc, hc, lat_c, lon_c, lat_sc, lon_sc, min_inliers, detail=None):
    """Mask filter + MAGSAC + position + acceptance for one candidate. -> (result fields, ransac_ms).
    detail (dict, optional): filled with the masked matches p0 / p1, the raw-match keep mask, the MAGSAC inlier mask and H
    (live.py drawing); it changes nothing else."""
    from cre.vendor import geo
    t = time.perf_counter()
    keep = (geometry.valid_points(p0, qmask, S.VALID_MARGIN_PX) & geometry.valid_points(p1, smask, S.VALID_MARGIN_PX))
    n_raw = int(len(keep))
    p0, p1 = p0[keep], p1[keep]
    H, inl = geometry.homography(p0, p1)
    ms = (time.perf_counter() - t) * 1e3
    if detail is not None:
        detail.update(p0=p0, p1=p1, keep=keep, inl=inl, H=H)
    res = empty_result(F_NOFIT)
    res["n_raw"] = n_raw
    res["n_matches"], res["inliers"] = int(len(p0)), int(inl.sum())
    res["conf"] = float(res["inliers"])
    if H is None:
        return res, ms
    scale, rot = homography_stats(H)
    pos = nadir_latlon(H, quav, g_m, wc, hc, lat_c, lon_c)
    if pos is None:
        return res, ms
    lat, lon, ux, uy = pos
    dist = float(geo.haversine_m(lat, lon, lat_sc, lon_sc))
    fail = accept_checks(res["inliers"], scale, rot, ux, uy, wc, hc, dist, min_inliers)
    res.update(scale=scale, rot_deg=rot, est_lat=lat, est_lon=lon, fail=fail, accepted=fail == 0)
    return res, ms


def _oom():
    import torch
    return torch.cuda.OutOfMemoryError


def _sync(device):
    import torch
    if device.type == "cuda":
        torch.cuda.synchronize(device)


# ---- feature matchers (XoFTR, SP+LG, MINIMA-LG) --------------------------------------------------------------------

class FeatureFineMatcher:
    def __init__(self, name, inner, device):
        self.name, self.inner, self.device = name, inner, device
        self.min_inliers = MIN_INLIERS[name]
        self.geo = None
        self.debug = False   # True (live.py): every result gets a "debug" dict (keypoints, matches, inlier mask, H)

    def prepare_query(self, ctx, q):
        t = time.perf_counter()
        level_gsd = ctx["tile_m"] / TILE_PX
        self.geo = geometry.match_geometry(q["info"], level_gsd)
        qimg, self.qmask = geometry.resize_query(q["image"], q["valid"], self.geo["rw"], self.geo["rh"])
        self.render_spec = {"gsd": self.geo["g_m"], "w": self.geo["wc"], "h": self.geo["hc"]}
        _sync(self.device)
        pre_ms = (time.perf_counter() - t) * 1e3
        return pre_ms + self.inner.prepare_query(qimg, self.qmask)

    def match_candidates(self, ctx, q, crops):
        g = self.geo
        out = []
        for c in crops:
            if c.img is None or c.mask.mean() < S.MIN_CROP_VALID:
                out.append(empty_result(F_SKIPPED, c.render_ms))
                continue
            t0 = time.perf_counter()
            try:
                r = self.inner.match_crops([c.img], [c.mask])[0]
            except _oom():
                raise  # the frame is not cached; run_matcher marks it failed and a resume retries it
            except (ValueError, RuntimeError) as e:  # e.g. "no valid content"
                res = empty_result(F_ERROR, c.render_ms)
                res["error"] = repr(e)
                out.append(res)
                continue
            hc_c, wc_c = c.img.shape[:2]  # == g["hc"], g["wc"] (cluster crops use the single size too)
            detail = {} if self.debug else None
            res, ransac_ms = evaluate_pair(r["p0"], r["p1"], self.qmask, c.mask, g["quav"], g["g_m"], wc_c,
                                           hc_c, c.lat, c.lon, ctx["lat_sc"], ctx["lon_sc"], self.min_inliers, detail)
            if detail is not None:
                detail.update(kp1=r.get("kp1"), scores=r.get("scores"))
                res["debug"] = detail
            res["t_render_ms"] = c.render_ms
            res["n_kp0"], res["n_kp1"], res["lg_layers"] = int(r["n_kp0"]), int(r["n_kp1"]), int(r.get("lg_layers", -1))
            res["t_feat_ms"] = float(r["parts_ms"]["feat"])
            res["t_match_ms"] = float(r["parts_ms"]["match"])
            res["t_ransac_ms"] = ransac_ms
            res["t_total_ms"] = c.render_ms + (time.perf_counter() - t0) * 1e3
            out.append(res)
        return out


# ---- STHN ----------------------------------------------------------------------------------------------------------

class STHNFineMatcher:
    """Direct homography, no RANSAC: n_matches = inliers = 0, conf = NaN, t_feat = 0, t_match = network, t_ransac = 0."""
    def __init__(self, device, repo=None, weights=None, name="sthn"):
        import sthn
        self.name = name
        self.device = device
        self.net = sthn.STHN(device, repo=repo, weights=weights, name=name)
        self.sthn = sthn
        self.min_inliers = 0

    def prepare_query(self, ctx, q):
        t = time.perf_counter()
        self.prep = self.sthn.prepare_query(q["image"], q["valid"], q["info"]["gsd"], q["info"]["uav_px"])
        self.render_spec = {"gsd": self.prep["g_s"], "w": self.sthn.DB, "h": self.sthn.DB}
        self.th = self.net.thermal_tensor(self.prep)
        _sync(self.device)
        return (time.perf_counter() - t) * 1e3

    def match_candidates(self, ctx, q, crops):
        from cre.vendor import geo
        out = []
        DB = self.sthn.DB
        for c in crops:
            if c.img is None or c.mask.mean() < S.MIN_CROP_VALID:
                out.append(empty_result(F_SKIPPED, c.render_ms))
                continue
            t0 = time.perf_counter()
            res = empty_result(F_NOFIT, c.render_ms)
            try:
                H, unc = self.net.predict(self.th, c.img, c.mask)
                net_ms = (time.perf_counter() - t0) * 1e3
                nad = self.sthn.nadir_in_sat(H, self.prep)
            except _oom():
                raise
            except (ValueError, RuntimeError) as e:
                res = empty_result(F_ERROR, c.render_ms)
                res["error"] = repr(e)
                out.append(res)
                continue
            res["t_match_ms"] = net_ms
            if unc is not None:  # std of the 4 corners (x, y) in 1536-scale satellite px; x g_s = metres
                g_s = self.prep["g_s"]
                res.update(unc_px_mean=float(unc.mean()), unc_px_max=float(unc.max()),
                           unc_m_mean=float(unc.mean()) * g_s, unc_m_max=float(unc.max()) * g_s)
                res["conf"] = -res["unc_m_mean"]
            res["t_total_ms"] = c.render_ms + (time.perf_counter() - t0) * 1e3
            if nad is not None:
                sx, sy = nad
                g_s = self.prep["g_s"]
                east, north = (sx + 0.5 - DB / 2) * g_s, (DB / 2 - sy - 0.5) * g_s
                lat, lon = geo.local_to_latlon(east, north, c.lat, c.lon)
                scale, rot = self.sthn.scale_rot(H)
                dist = float(geo.haversine_m(lat, lon, ctx["lat_sc"], ctx["lon_sc"]))
                fail = accept_checks(0, scale, rot, sx, sy, DB, DB, dist, 0)
                res.update(scale=scale, rot_deg=rot, est_lat=float(lat), est_lon=float(lon), fail=fail,
                           accepted=fail == 0)
            out.append(res)
        return out


# ---- factory -------------------------------------------------------------------------------------------------------

def make_matcher(name, device="auto", paths=None):
    import torch
    from matchers import pick_device
    dev = pick_device(device)
    if name not in MATCHERS:
        raise ValueError(f"unknown matcher {name}; one of {MATCHERS}")
    p = {**default_paths(), **(paths or {})}
    if name == "sthn":
        return STHNFineMatcher(dev, repo=p.get("sthn_repo"), weights=p.get("sthn_weights"))
    if name == "uasthn":
        return STHNFineMatcher(dev, repo=p.get("uasthn_repo"), weights=p.get("sthn_weights"), name="uasthn")
    from matchers import SPLGMatcher, XoFTRMatcher
    if name == "xoftr":
        inner = XoFTRMatcher(p["xoftr_repo"], p["xoftr_ckpt"], device=dev)
    else:
        kp = int(name[-4:])
        lg = "minima_lightglue.pth" if name.startswith("minima") else "superpoint_lightglue_v0-1_arxiv.pth"
        inner = SPLGMatcher(os.path.join(p["splg_dir"], "superpoint_v1.pth"), os.path.join(p["splg_dir"], lg),
                            max_kp=kp, adaptive=True, device=dev)
    return FeatureFineMatcher(name, inner, dev)
