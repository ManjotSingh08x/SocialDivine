"""Crop geometry and homography of the serve's fine stage, copied from submission/code/sd/localise.py (3ef7cf0).

match_geometry() is the "common matching resolution" block of Localiser.localise(); valid_points() and
homography() are copied unchanged apart from reading fmc_settings.
"""
from __future__ import annotations

import cv2
import numpy as np

import fmc_settings as S


def match_geometry(query_info: dict, level_gsd: float) -> dict:
    """query_info = query.prepare(...)["info"] (shape, gsd, uav_px); level_gsd = the retrieval tile level (m/px).

    Returns the matching GSD g_m, the satellite crop size (wc, hc), the query resize (rw, rh) and quav."""
    ho, wo = query_info["shape"]
    gq = query_info["gsd"]
    margin_m = S.CROP_MARGIN_TILES * S.TILE_PX * level_gsd
    wc_m, hc_m = wo * gq + 2 * margin_m, ho * gq + 2 * margin_m
    g_m = max(gq / S.MATCH_UPSAMPLE, max(wc_m, hc_m) / S.MATCH_LONG_SIDE)
    wc, hc = int(round(wc_m / g_m)), int(round(hc_m / g_m))
    rw, rh = max(16, int(round(wo * gq / g_m))), max(16, int(round(ho * gq / g_m)))
    sx, sy = rw / wo, rh / ho
    ux, uy = query_info["uav_px"]
    quav = ((ux + 0.5) * sx - 0.5, (uy + 0.5) * sy - 0.5)
    return {"g_m": g_m, "wc": wc, "hc": hc, "rw": rw, "rh": rh, "quav": quav}


def resize_query(image: np.ndarray, valid: np.ndarray, rw: int, rh: int):
    wo = image.shape[1]
    qimg = cv2.resize(image, (rw, rh), interpolation=cv2.INTER_AREA if rw <= wo else cv2.INTER_LINEAR)
    qmask = cv2.resize(valid.astype(np.uint8), (rw, rh), interpolation=cv2.INTER_NEAREST) > 0
    return qimg, qmask


def valid_points(points, mask, margin):
    m = cv2.erode(mask.astype(np.uint8), np.ones((2 * margin + 1,) * 2, np.uint8),
                  borderType=cv2.BORDER_CONSTANT, borderValue=0)
    h, w = m.shape
    xy = np.rint(points).astype(int)
    inside = (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
    keep = np.zeros(len(points), bool)
    keep[inside] = m[xy[inside, 1], xy[inside, 0]] > 0
    return keep


def homography(p0, p1):
    if len(p0) < 8:
        return None, np.zeros(len(p0), bool)
    cv2.setRNGSeed(0)
    try:
        H, m = cv2.findHomography(p0, p1, getattr(cv2, "USAC_MAGSAC", cv2.RANSAC), S.RANSAC_PX,
                                  maxIters=S.RANSAC_MAX_ITERS, confidence=S.RANSAC_CONFIDENCE)
    except cv2.error:
        return None, np.zeros(len(p0), bool)
    if H is None or not np.isfinite(H).all() or abs(H[2, 2]) < 1e-12:
        return None, np.zeros(len(p0), bool)
    return H / H[2, 2], m.ravel().astype(bool)


def filter_and_fit(p0, p1, qmask, smask):
    """The part of Localiser.evaluate_matches that costs time: mask filtering + MAGSAC. -> (n_matches, inliers)."""
    keep = valid_points(p0, qmask, S.VALID_MARGIN_PX) & valid_points(p1, smask, S.VALID_MARGIN_PX)
    p0, p1 = p0[keep], p1[keep]
    _, inl = homography(p0, p1)
    return int(len(p0)), int(inl.sum())
