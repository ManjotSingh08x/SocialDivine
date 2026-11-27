"""Offline replay of two handcrafted multimodal rerankers, CFOG and RIFT, over the top-N CLS candidates.

Input: <headroom>/candidates.csv from ref2_rerank_headroom.py (top-N NMS picks per query in CLS-cosine order, with
strict/loose hit flags) plus the cached images of the ref2 run: queries/<stem>/north_up_preview.png (the whole
north-up thermal image stretched to 256 x 256; black = outside the footprint) and tiles/<file> (256 x 256 satellite
RGB at the tile GSD). No network, no training.

Both images are north-up, so the only unknown is a 2-D shift (plus small scale/yaw errors). The thermal preview is
first resampled to the candidate level's metric GSD (separately in x and y, which undoes the square stretch), then:

CFOG   channel features of orientated gradients (Ye et al., IEEE TGRS 57(11), 2019, arXiv 1808.06194):
       per pixel |cos t * gx + sin t * gy| for --cfog-orients directions t in [0, pi), Gaussian smoothing in space
       and [1, 2, 1] across neighbouring directions, per-pixel normalisation. The query map is correlated with the
       tile map over ALL shifts at once by FFT, divided by the overlapping valid area (mean per-pixel feature
       cosine), keeping shifts where >= --min-overlap of the query's valid area lies on valid tile pixels.
       Scores: cfog_peak = best masked NCC (see fft_shift_scores); cfog_z = robust z-score of the peak within its own score map
       (peak - median) / (1.4826 MAD), a peak-sharpness measure. Offset = shift at the peak.
RIFT   radiation-variation insensitive feature transform (Li, Hu, Ai, IEEE TIP 29, 2020, arXiv 1804.09493):
       phase congruency from a log-Gabor bank (--rift-scales x --rift-orients, Kovesi-style noise compensation),
       FAST keypoints on the minimum-moment (corner) map, plus the maximum-moment (edge) map when there are too few,
       maximum index map (MIM: per pixel, the orientation with the largest log-Gabor amplitude summed over scales),
       descriptor = 6 x 6 grid of MIM histograms in a --rift-patch px window (216-d). No rotation invariance:
       both images are north-up. Matching: mutual nearest neighbours, then translation consensus (every match
       proposes a shift; the shift with most matches within --rift-tol px wins). Score: rift_inliers. Offset =
       mean shift of the inliers.
       This is a reimplementation from the paper's description, not the authors' MATLAB code; parameters follow
       the paper/Kovesi defaults where known and are fixed a priori (nothing is tuned on the evaluated queries).

Ties (e.g. rift_inliers = 0) keep the CLS order. "rrf" fuses the CLS rank with a method's rank, 1/(60 + r) each.

Report (summary.txt): recall@K inside the top N (strict and loose hit rules) for CLS and each reranked order, chance
(random order of the same pool, exact), upper bound (any hit in the pool), paired exact McNemar test against CLS,
per altitude band; "refined" recall (tile position + estimated shift within the strict radius of the true footprint
centre); CPU time per query. Pre-specified primary tests: cfog_peak and rift_inliers vs CLS at K=16, strict rule,
all queries (2 tests: Bonferroni p < 0.025). Everything else is exploratory.

    python zero_shot_mean_ranking/tools/dinov3/ref2_handcrafted_rerank_replay.py \
        --source artifacts/ref2-dinov3-l16-patch-concat-top450 \
        --headroom artifacts/ref2-dinov3-l16-patch-concat-top450/rerank_headroom/cls_centred_perturbed \
        --max-n 64 --workers 8
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from pathlib import Path
import time

import cv2
import numpy as np
import pandas as pd

import ref2_patch_rerank_replay as rr

KS = (1, 2, 4, 8, 16, 32, 64, 128)
ALT_BANDS = ((0, 300), (300, 1000), (1000, 2000), (2000, math.inf))
RRF_K = 60.0
SERVE_TOP_K = 16
PRIMARY = ("cfog_peak", "rift_inliers")


# ----------------------------------------------------------------------------------------------- images
def load_gray(path, close_px=7, erode_px=3):
    """Grey float32 image in [0, 1] and validity mask (non-black, small holes closed, border eroded)."""
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(path)
    scale = 65535.0 if img.dtype == np.uint16 else 255.0
    if img.ndim == 3:
        valid = img[..., :3].max(-1) > 0
        gray = img[..., :3].astype(np.float32).mean(-1) / scale
    else:
        valid = img > 0
        gray = img.astype(np.float32) / scale
    return gray, clean_mask(valid, close_px, erode_px)


def clean_mask(valid, close_px=7, erode_px=3):
    """Fill isolated black pixels inside the footprint (clipped stretch) and drop the border band, whose
    synthetic black/valid edge would otherwise dominate the gradients."""
    m = valid.astype(np.uint8)
    if close_px > 1:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((close_px, close_px), np.uint8))
    if erode_px > 0:
        m = cv2.erode(m, np.ones((2 * erode_px + 1, 2 * erode_px + 1), np.uint8))
    return m.astype(bool)


def resample_query(gray, valid, extent_m, target_gsd):
    """Undo the square stretch: resample the preview to target_gsd metres/px in both axes."""
    w = max(8, int(round(extent_m[0] / target_gsd)))
    h = max(8, int(round(extent_m[1] / target_gsd)))
    interp = cv2.INTER_AREA if w < gray.shape[1] else cv2.INTER_LINEAR
    g = cv2.resize(gray, (w, h), interpolation=interp)
    v = cv2.resize(valid.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)
    return g, v


# ------------------------------------------------------------------------------------------------- CFOG
def cfog_features(gray, valid, n_orient=9, sigma=1.5, soft=0.05):
    """((C, H, W) float32 CFOG channels, mask where they are defined): `valid` eroded by the smoothing support.

    soft: per-pixel normalisation uses norm + soft * median(norm over valid), so near-flat pixels stay small
    instead of being blown up to unit noise vectors."""
    k = np.array([[-1.0, 0.0, 1.0]], np.float32)
    g = np.where(valid, gray, float(gray[valid].mean()) if valid.any() else 0.0).astype(np.float32)
    gx = cv2.filter2D(g, -1, k, borderType=cv2.BORDER_REFLECT)
    gy = cv2.filter2D(g, -1, k.T, borderType=cv2.BORDER_REFLECT)
    th = np.arange(n_orient) * np.pi / n_orient
    ch = np.abs(np.cos(th)[:, None, None] * gx[None] + np.sin(th)[:, None, None] * gy[None])
    ch = np.stack([cv2.GaussianBlur(c, (0, 0), sigma) for c in ch])
    ch = 0.25 * np.roll(ch, 1, 0) + 0.5 * ch + 0.25 * np.roll(ch, -1, 0)   # orientation is circular mod pi
    norm = np.sqrt((ch ** 2).sum(0))
    inner = clean_mask(valid, 1, int(math.ceil(2 * sigma)) + 1)  # the smoothed footprint edge is not structure
    ref = float(np.median(norm[inner])) if inner.any() else 1.0
    ch = ch / (norm + soft * ref + 1e-12)
    ch[:, ~inner] = 0.0
    return ch.astype(np.float32), inner


def fft_shift_scores(T, Mt, Q, Mq, min_overlap=0.5, qcache=None):
    """Masked normalised cross-correlation of query map Q (C,h,w) with tile map T (C,H,W) over all integer shifts
    s = (dx, dy) of the query's top-left corner in tile pixels (tile pixel = query pixel + s), computed with FFTs
    (Padfield, "Masked object registration in the Fourier domain", IEEE TIP 21(5), 2012), all channels pooled.

    Zero-mean normalisation over each overlap is a deliberate change from the paper's SSD: CFOG vectors are
    non-negative and unit-norm, so their raw mean cosine is ~0.8 even for unrelated images and the true shift
    barely stands out; NCC puts unrelated content near 0.

    Returns (score, overlap_ok, dxs, dys); score[i, j] is the NCC at s = (dxs[j], dys[i]); overlap_ok marks shifts
    with >= min_overlap of the query's valid pixels on valid tile pixels (others are -inf)."""
    from scipy import fft as sfft
    C, H, W = T.shape
    _, h, w = Q.shape
    Hs, Ws = sfft.next_fast_len(H + h - 1, True), sfft.next_fast_len(W + w - 1, True)  # >= linear size: no wrap
    r = lambda x: sfft.rfft2(x, s=(Hs, Ws), axes=(-2, -1))
    corr = lambda Fa, Fb: sfft.irfft2(Fa * np.conj(Fb), s=(Hs, Ws))
    key = (Hs, Ws)
    qc = qcache.get(key) if qcache is not None else None
    if qc is None:  # query spectra: once per query and FFT size, not once per tile
        Qm = Q * Mq
        qc = dict(FQ=r(Qm), FQs=r(Qm.sum(0)), FQ2=r((Qm * Qm).sum(0)), FMq=r(Mq.astype(np.float32)),
                  nq=max(1, int(Mq.sum())))
        if qcache is not None:
            qcache[key] = qc
    Tm = T * Mt
    FT = r(Tm)
    FMt = r(Mt.astype(np.float32))
    sTQ = sfft.irfft2((FT * np.conj(qc["FQ"])).sum(0), s=(Hs, Ws))
    sT = corr(r(Tm.sum(0)), qc["FMq"])
    sT2 = corr(r((Tm * Tm).sum(0)), qc["FMq"])
    sQ = corr(FMt, qc["FQs"])
    sQ2 = corr(FMt, qc["FQ2"])
    ov = corr(FMt, qc["FMq"])
    dys = np.arange(-(h - 1), H)
    dxs = np.arange(-(w - 1), W)
    ix = np.ix_(dys % Hs, dxs % Ws)
    sTQ, sT, sT2, sQ, sQ2, ov = (x[ix] for x in (sTQ, sT, sT2, sQ, sQ2, ov))
    ov = np.rint(ov)
    n = np.maximum(ov * C, 1.0)
    num = sTQ - sT * sQ / n
    den = np.sqrt(np.maximum(sT2 - sT * sT / n, 0) * np.maximum(sQ2 - sQ * sQ / n, 0))
    ok = (ov >= min_overlap * qc["nq"]) & (den > 1e-9)
    score = np.where(ok, num / np.where(den > 1e-9, den, 1.0), -np.inf)
    return score, ok, dxs, dys


def cfog_match(Qf, Mq, Tf, Mt, min_overlap=0.5, qcache=None):
    """(peak, robust z of the peak, shift (dx, dy) in tile px) of the query in one tile. Pass the same dict as
    qcache for all tiles of one query to reuse the query's spectra."""
    score, ok, dxs, dys = fft_shift_scores(Tf, Mt, Qf, Mq, min_overlap, qcache)
    if not ok.any():
        return float("nan"), float("nan"), (float("nan"), float("nan"))
    i, j = np.unravel_index(np.argmax(score), score.shape)
    peak = float(score[i, j])
    vals = score[ok]
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med))) * 1.4826
    z = (peak - med) / mad if mad > 1e-12 else 0.0
    return peak, z, (float(dxs[j]), float(dys[i]))


# ------------------------------------------------------------------------------------------------- RIFT
_BANKS = {}


def log_gabor_bank(rows, cols, nscale=4, norient=6, min_wl=3.0, mult=1.6, sigma_onf=0.75):
    """Radial (per scale) and one-sided angular (per orientation) log-Gabor filters in the frequency domain
    (Kovesi, phasecong3 conventions)."""
    key = (rows, cols, nscale, norient, min_wl, mult, sigma_onf)
    if key in _BANKS:
        return _BANKS[key]
    u = np.fft.fftfreq(cols)[None, :]
    v = np.fft.fftfreq(rows)[:, None]
    radius = np.sqrt(u ** 2 + v ** 2)
    radius[0, 0] = 1.0
    theta = np.arctan2(-v, u)
    lowpass = 1.0 / (1.0 + (radius / 0.45) ** 30)
    radial = []
    for s in range(nscale):
        fo = 1.0 / (min_wl * mult ** s)
        lg = np.exp(-(np.log(radius / fo)) ** 2 / (2 * np.log(sigma_onf) ** 2)) * lowpass
        lg[0, 0] = 0.0
        radial.append(lg)
    angular = []
    for o in range(norient):
        ang = o * np.pi / norient
        ds = np.sin(theta) * np.cos(ang) - np.cos(theta) * np.sin(ang)
        dc = np.cos(theta) * np.cos(ang) + np.sin(theta) * np.sin(ang)
        dtheta = np.minimum(np.abs(np.arctan2(ds, dc)) * norient / 2, np.pi)
        angular.append((np.cos(dtheta) + 1) / 2)
    _BANKS[key] = (radial, angular)
    return radial, angular


def phase_congruency(gray, valid, nscale=4, norient=6, k=2.0, cutoff=0.5, g=10.0, mult=1.6):
    """Maximum moment M (edges), minimum moment m (corners) of phase congruency, and per-orientation amplitude
    sums A (norient, H, W) for the maximum index map. Kovesi-style noise threshold from the smallest scale."""
    eps = 1e-4
    img = np.where(valid, gray, float(gray[valid].mean()) if valid.any() else 0.0)
    rows, cols = img.shape
    radial, angular = log_gabor_bank(rows, cols, nscale, norient, mult=mult)
    from scipy import fft as sfft
    IM = sfft.fft2(img.astype(np.float32))
    covx = np.zeros_like(img)
    covy = np.zeros_like(img)
    covxy = np.zeros_like(img)
    A = np.zeros((norient, rows, cols))
    for o in range(norient):
        ang = o * np.pi / norient
        sumE = np.zeros_like(img)
        sumO = np.zeros_like(img)
        sumAn = np.zeros_like(img)
        maxAn = None
        eos = []
        tau = None
        for s in range(nscale):
            eo = sfft.ifft2(IM * (radial[s] * angular[o]).astype(np.float32))
            an = np.abs(eo)
            sumAn += an
            sumE += eo.real
            sumO += eo.imag
            maxAn = an if maxAn is None else np.maximum(maxAn, an)
            if s == 0:
                tau = float(np.median(an[valid] if valid.any() else an)) / math.sqrt(math.log(4))
            eos.append(eo)
        A[o] = sumAn
        xe = np.sqrt(sumE ** 2 + sumO ** 2) + eps
        me, mo = sumE / xe, sumO / xe
        energy = np.zeros_like(img)
        for eo in eos:
            e, od = eo.real, eo.imag
            energy += e * me + od * mo - np.abs(e * mo - od * me)
        total_tau = tau * (1 - (1 / mult) ** nscale) / (1 - 1 / mult)
        noise = total_tau * math.sqrt(math.pi / 2) + k * total_tau * math.sqrt((4 - math.pi) / 2)
        energy = np.maximum(energy - noise, 0)
        width = (sumAn / (maxAn + eps) - 1) / (nscale - 1)
        weight = 1.0 / (1.0 + np.exp((cutoff - width) * g))
        pc = weight * energy / (sumAn + eps)
        covx += (pc * math.cos(ang)) ** 2
        covy += (pc * math.sin(ang)) ** 2
        covxy += pc ** 2 * math.cos(ang) * math.sin(ang)
    covx /= norient / 2
    covy /= norient / 2
    covxy *= 4 / norient
    denom = np.sqrt(covxy ** 2 + (covx - covy) ** 2) + eps
    M = (covy + covx + denom) / 2
    m = (covy + covx - denom) / 2
    return M, m, A


def rift_features(gray, valid, nscale=4, norient=6, patch=48, max_kp=300, min_kp=50, grid=6):
    """Keypoints (n, 2) as (x, y) and 216-d MIM-histogram descriptors (n, grid*grid*norient)."""
    M, m, A = phase_congruency(gray, valid, nscale, norient)
    mim = A.argmax(0)
    half = patch // 2
    H, W = gray.shape
    inner = clean_mask(valid, 1, 6)  # keypoints away from the footprint edge (filter ringing at the mask)
    inner[:half, :] = inner[-half:, :] = False
    inner[:, :half] = inner[:, -half:] = False

    def fast(resp):
        u8 = cv2.normalize(resp, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        kps = cv2.FastFeatureDetector_create(threshold=5, nonmaxSuppression=True).detect(u8)
        kps = [kp for kp in kps if inner[int(round(kp.pt[1])), int(round(kp.pt[0]))]]
        return sorted(kps, key=lambda kp: -kp.response)

    kps = fast(m)
    if len(kps) < min_kp:  # corners too few: add edge points (RIFT detects both)
        seen = {(int(round(k.pt[0])), int(round(k.pt[1]))) for k in kps}
        kps += [k for k in fast(M) if (int(round(k.pt[0])), int(round(k.pt[1]))) not in seen]
    kps = kps[:max_kp]
    if not kps:
        return np.zeros((0, 2), np.float32), np.zeros((0, grid * grid * norient), np.float32)
    pts = np.array([kp.pt for kp in kps], np.float32)
    cell = patch / grid
    cy, cx = np.divmod(np.arange(patch * patch), patch)
    cid = (np.minimum(cy // cell, grid - 1) * grid + np.minimum(cx // cell, grid - 1)).astype(int)
    desc = []
    keep = []
    for n, (x, y) in enumerate(pts):
        x0, y0 = int(round(x)) - half, int(round(y)) - half
        win = mim[y0:y0 + patch, x0:x0 + patch]
        vwin = valid[y0:y0 + patch, x0:x0 + patch]
        if win.shape != (patch, patch) or vwin.mean() < 0.5:
            continue
        sel = vwin.ravel()
        h = np.bincount(cid[sel] * norient + win.ravel()[sel], minlength=grid * grid * norient).astype(np.float32)
        nrm = np.linalg.norm(h)
        if nrm > 0:
            desc.append(h / nrm)
            keep.append(n)
    if not keep:
        return np.zeros((0, 2), np.float32), np.zeros((0, grid * grid * norient), np.float32)
    return pts[keep], np.stack(desc)


def rift_match(pq, dq, pt, dt, tol=3.0):
    """Mutual nearest neighbours, then translation consensus. Returns (inliers, matches, shift (dx, dy))."""
    if len(dq) == 0 or len(dt) == 0:
        return 0, 0, (float("nan"), float("nan"))
    d2 = (dq ** 2).sum(1)[:, None] + (dt ** 2).sum(1)[None] - 2 * dq @ dt.T
    a = d2.argmin(1)
    b = d2.argmin(0)
    mutual = np.flatnonzero(b[a] == np.arange(len(dq)))
    if len(mutual) == 0:
        return 0, 0, (float("nan"), float("nan"))
    t = pt[a[mutual]] - pq[mutual]                     # tile px - query px, one shift per match
    dd = np.hypot(t[:, None, 0] - t[None, :, 0], t[:, None, 1] - t[None, :, 1]) <= tol
    counts = dd.sum(1)
    best = int(counts.argmax())
    inl = dd[best]
    shift = t[inl].mean(0)
    return int(counts[best]), int(len(mutual)), (float(shift[0]), float(shift[1]))


# ---------------------------------------------------------------------------------------- per query work
def shift_to_crs(tile_row, gsd, shift, qshape):
    """Query image centre in the tile CRS, given the query's top-left shift (dx, dy) in tile pixels."""
    h, w = qshape
    cx = shift[0] + (w - 1) / 2
    cy = shift[1] + (h - 1) / 2
    return tile_row["left"] + (cx + 0.5) * gsd, tile_row["top"] - (cy + 0.5) * gsd


_TILE_CACHE = {}


def process_query(job):
    """One query: CFOG and RIFT scores for each of its candidates. Returns (rows, timing dict)."""
    a = job["args"]
    t_start = time.perf_counter()
    qgray, qvalid = load_gray(job["preview"])
    tiles = job["tiles"]
    gsd = tiles[0]["tile_ground_w"] / 256.0
    qg, qv = resample_query(qgray, qvalid, job["extent_m"], gsd)
    qv = clean_mask(qv, 1, 0)
    t_q0 = time.perf_counter()
    Qf, qin = cfog_features(qg, qv, a["cfog_orients"], a["cfog_sigma"])
    t_q1 = time.perf_counter()
    pq, dq = rift_features(qg, qv, a["rift_scales"], a["rift_orients"], a["rift_patch"])
    t_q2 = time.perf_counter()
    rows, t_cfog, t_rift, hits = [], 0.0, 0.0, 0
    fc = job["fc"]
    qcache = {}
    for c, tr in zip(job["cands"], tiles):
        tile_path = job["tile_dir"] / tr["file"]
        if not tile_path.is_file() and job.get("restored_tiles") is not None:
            tile_path = job["restored_tiles"] / tr["file"]
        tgray, tvalid = load_gray(tile_path)
        t0 = time.perf_counter()
        Tf, tin = cfog_features(tgray, tvalid, a["cfog_orients"], a["cfog_sigma"])
        peak, z, s_c = cfog_match(Qf, qin, Tf, tin, a["min_overlap"], qcache)
        t1 = time.perf_counter()
        key = (c["tile_index"], a["rift_scales"], a["rift_orients"], a["rift_patch"])
        if key in _TILE_CACHE:
            pt, dt = _TILE_CACHE[key]
            hits += 1
        else:
            pt, dt = rift_features(tgray, tvalid, a["rift_scales"], a["rift_orients"], a["rift_patch"])
            if len(_TILE_CACHE) > 20000:
                _TILE_CACHE.clear()
            _TILE_CACHE[key] = (pt, dt)
        inl, nm, s_r = rift_match(pq, dq, pt, dt, a["rift_tol"])
        t2 = time.perf_counter()
        t_cfog += t1 - t0
        t_rift += t2 - t1
        strict_r = a["strict_tiles"] * tr["tile_ground_w"]
        errs = {}
        for name, s in (("cfog", s_c), ("rift", s_r)):
            if np.isfinite(s[0]):
                x, y = shift_to_crs(tr, gsd, s, qg.shape)
                errs[name] = float(np.hypot(x - fc[0], y - fc[1]))
            else:
                errs[name] = float("nan")
        rows.append(dict(c, cfog_peak=peak, cfog_z=z, rift_inliers=inl, rift_matches=nm,
                         cfog_err_m=round(errs["cfog"], 1), rift_err_m=round(errs["rift"], 1),
                         cfog_hit_refined=bool(errs["cfog"] <= strict_r),
                         rift_hit_refined=bool(inl > 0 and errs["rift"] <= strict_r)))
    timing = dict(filename=job["filename"], n=len(rows), query_cfog_s=t_q1 - t_q0, query_rift_s=t_q2 - t_q1,
                  tiles_cfog_s=t_cfog, tiles_rift_s=t_rift, rift_cache_hits=hits, query_kp=len(pq),
                  total_s=time.perf_counter() - t_start)
    return rows, timing


# ------------------------------------------------------------------------------------------------ report
def method_orders():
    return {"cosine (CLS, as retrieved)": "nms_rank", "CFOG peak": "cfog_peak", "CFOG peak z": "cfog_z",
            "RIFT inliers": "rift_inliers", "rrf(cosine, CFOG peak)": "rrf_cfog", "rrf(cosine, RIFT)": "rrf_rift"}


def ordered_flags(x, col, flag):
    """Hit flags of one query's pool in the order of `col` (descending; nms_rank ascending). Ties and NaN keep
    the CLS order."""
    if col == "nms_rank":
        return x.sort_values("nms_rank")[flag].to_numpy()
    key = x[col].fillna(-np.inf)
    return x.assign(_k=key).sort_values(["_k", "nms_rank"], ascending=[False, True])[flag].to_numpy()


def recall16_report(scored, names, pool_size):
    """Same GT containment rule as coarse retrieval, with empty pools counted as misses."""
    groups = {name: group for name, group in scored.groupby("filename", sort=False)}
    pool_hits = sum(bool(group.contains.any()) for group in groups.values())
    rows = []
    for method, order in (("cls", "nms_rank"), ("cfog", "cfog_peak"), ("rift", "rift_inliers")):
        hits = sum(
            bool(ordered_flags(groups[name], order, "contains")[:SERVE_TOP_K].any())
            for name in names if name in groups
        )
        rows.append(dict(method=method, recall_at_16=hits / len(names), n_hits=hits,
                         n_queries=len(names), n_queries_with_candidates=len(groups),
                         shortlist_size=pool_size, shortlist_recall=pool_hits / len(names)))
    return pd.DataFrame(rows)


def summarise(P, n_pool, header):
    ks = tuple(k for k in KS if k <= n_pool)
    pk = tuple(k for k in (4, 8, 16, 32) if k <= n_pool)
    orders = method_orders()
    lines = [header, ""]
    bands = [("all queries", P)] + [(f"alt {lo}-{hi if math.isfinite(hi) else 'inf'} m",
                                     P[(P.alt >= lo) & (P.alt < hi)]) for lo, hi in ALT_BANDS]
    for rule in ("strict", "loose"):
        flag = f"hit_{rule}"
        lines.append(f"recall@K within the top {n_pool}, {rule.upper()} hit:")
        for bname, B in bands:
            if B.empty:
                continue
            groups = [x for _, x in B.groupby("filename", sort=False)]
            lines.append(f"[{bname}, n={len(groups)}]")
            base_f = [ordered_flags(x, "nms_rank", flag) for x in groups]
            for label, col in orders.items():
                f = [ordered_flags(x, col, flag) for x in groups]
                lines.append(f"  {label:<30} " + "  ".join(f"@{k} {rr.recall_at(f, k):6.1%}" for k in ks))
            ch = [np.mean([rr.chance_at(len(x), int(x[flag].sum()), k) for x in groups]) for k in ks]
            lines.append(f"  {'chance (random order of pool)':<30} " + "  ".join(f"@{k} {v:6.1%}" for k, v in zip(ks, ch)))
            lines.append(f"  {'upper bound (hit in pool)':<30} {np.mean([x[flag].any() for x in groups]):6.1%}")
            for label, col in list(orders.items())[1:]:
                f = [ordered_flags(x, col, flag) for x in groups]
                parts = []
                for k in pk:
                    bh = np.array([q[:k].any() for q in base_f])
                    mh = np.array([q[:k].any() for q in f])
                    b, c = int((mh & ~bh).sum()), int((bh & ~mh).sum())
                    parts.append(f"@{k} +{b}/-{c} p={rr.mcnemar_exact(b, c):.3g}")
                lines.append(f"  {'paired vs CLS: ' + label:<30} " + "  ".join(parts))
        lines.append("")
    groups = [x for _, x in P.groupby("filename", sort=False)]
    for name, col in (("cfog", "cfog_peak"), ("rift", "rift_inliers")):
        f = [ordered_flags(x, col, f"{name}_hit_refined") for x in groups]
        lines.append(f"{name.upper()} refined (method order; tile + estimated shift within the strict radius of the "
                     f"true footprint centre): " + "  ".join(f"@{k} {rr.recall_at(f, k):6.1%}" for k in ks))
    lines += ["", "paired: +b/-c = queries the reranked order hits within K and CLS misses / the reverse; exact "
                  "two-sided McNemar p. Primary (pre-specified): CFOG peak and RIFT inliers at K=16, strict, all "
                  "queries -> Bonferroni p < 0.025. Everything else is exploratory.", ""]
    k0 = SERVE_TOP_K
    if k0 in ks:
        base_f = [ordered_flags(x, "nms_rank", "hit_strict") for x in groups]
        ch = np.mean([rr.chance_at(len(x), int(x.hit_strict.sum()), k0) for x in groups])
        ub = np.mean([x.hit_strict.any() for x in groups])
        for label, col in (("CFOG peak", "cfog_peak"), ("RIFT inliers", "rift_inliers")):
            f = [ordered_flags(x, col, "hit_strict") for x in groups]
            bh = np.array([q[:k0].any() for q in base_f])
            mh = np.array([q[:k0].any() for q in f])
            b, c = int((mh & ~bh).sum()), int((bh & ~mh).sum())
            lines.append(f"PRIMARY K={k0} strict: CLS {bh.mean():.1%} -> {label} {mh.mean():.1%}; chance {ch:.1%}; "
                         f"upper bound {ub:.1%}; paired +{b}/-{c}, exact McNemar p = {rr.mcnemar_exact(b, c):.3g}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=Path, default=Path("artifacts/ref2-dinov3-l16-patch-concat-top450"))
    ap.add_argument("--headroom", type=Path, required=True, help="output folder of ref2_rerank_headroom.py")
    ap.add_argument("--restored-tiles", type=Path, help="Fallback directory for reconstructed tile PNGs")
    ap.add_argument("--results", type=Path, help="default: <headroom>/handcrafted_rerank_top<N>")
    ap.add_argument("--max-n", type=int, default=64, help="rerank the top max-n CLS candidates per query")
    ap.add_argument("--strict-tiles", type=float, default=0.5, help="as ref2_rerank_headroom.py --strict-tiles")
    ap.add_argument("--min-overlap", type=float, default=0.5, help="CFOG: min share of the query's valid area")
    ap.add_argument("--cfog-orients", type=int, default=9)
    ap.add_argument("--cfog-sigma", type=float, default=1.5, help="CFOG spatial Gaussian sigma (px)")
    ap.add_argument("--rift-scales", type=int, default=4)
    ap.add_argument("--rift-orients", type=int, default=6)
    ap.add_argument("--rift-patch", type=int, default=48, help="RIFT descriptor window (px, 6 x 6 cells)")
    ap.add_argument("--rift-tol", type=float, default=3.0, help="RIFT translation consensus tolerance (px)")
    ap.add_argument("--limit", type=int, help="first N queries only (timing / smoke runs)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    a = ap.parse_args()

    source = a.source.resolve()
    out = (a.results or a.headroom / f"handcrafted_rerank_top{a.max_n}").resolve()
    out.mkdir(parents=True, exist_ok=True)
    rows_all = pd.read_csv(source / "selected_frames.csv")
    tiles = pd.read_csv(source / "tiles.csv")
    cands = pd.read_csv(a.headroom / "candidates.csv")
    cands = cands[cands.nms_rank <= a.max_n]
    frames_path = a.headroom / "frames.csv"
    names = pd.read_csv(frames_path).filename.tolist() if frames_path.is_file() else list(dict.fromkeys(cands.filename))
    if a.limit:
        names = names[: a.limit]
    cands = cands[cands.filename.isin(names)]
    if not names or len(set(names)) != len(names):
        raise SystemExit("Expected a nonempty list of unique evaluated queries")
    if "contains" not in cands:
        raise SystemExit("candidates.csv has no GT containment flag; regenerate it with ref2_rerank_headroom.py")
    alt = dict(zip(rows_all.filename, rows_all.alt))
    metas = {f: json.loads((source / "queries" / Path(f).stem / "metadata.json").read_text()) for f in names}
    sub = rows_all.set_index("filename").loc[names].reset_index()
    fc = rr.true_footprint_centres(sub, [metas[f] for f in names], tiles.crs.iat[0])
    if "hit_strict" not in cands:
        raise SystemExit("candidates.csv has no hit_strict column: rerun the current ref2_rerank_headroom.py")
    params = dict(cfog_orients=a.cfog_orients, cfog_sigma=a.cfog_sigma, rift_scales=a.rift_scales,
                  rift_orients=a.rift_orients, rift_patch=a.rift_patch, rift_tol=a.rift_tol,
                  min_overlap=a.min_overlap, strict_tiles=a.strict_tiles)
    tcols = ["file", "left", "top", "tile_ground_w"]
    jobs = []
    for name, g in cands.groupby("filename", sort=False):
        g = g.sort_values("nms_rank")
        keep = ["filename", "cover_gsd", "nms_rank", "tile_index", "cosine", "contains", "hit_strict", "hit_loose"]
        jobs.append(dict(filename=name, preview=source / "queries" / Path(name).stem / "north_up_preview.png",
                         extent_m=metas[name]["north_up_preview"]["ground_extent_m"], fc=fc[name],
                         tile_dir=source / "tiles", restored_tiles=a.restored_tiles, args=params,
                         cands=[dict(r, alt=float(alt[name])) for r in g[keep].to_dict("records")],
                         tiles=tiles.loc[g.tile_index, tcols].to_dict("records")))
    # same-level queries next to each other: a worker's RIFT tile cache gets more hits
    jobs.sort(key=lambda j: (j["cands"][0]["cover_gsd"], j["filename"]))
    if not jobs:
        report = recall16_report(cands, names, a.max_n)
        report.to_csv(out / "recall_at_16.csv", index=False)
        print(f"No eligible candidates. Wrote {out / 'recall_at_16.csv'}")
        return
    print(f"{len(jobs)} queries x top {a.max_n} candidates, {a.workers} workers", flush=True)
    rows, timings = [], []
    t0 = time.perf_counter()
    if a.workers > 1:
        with ProcessPoolExecutor(a.workers) as ex:
            for n, (r, t) in enumerate(ex.map(process_query, jobs, chunksize=4), 1):
                rows += r
                timings.append(t)
                if n % 25 == 0 or n == len(jobs):
                    print(f"  {n}/{len(jobs)} queries ({time.perf_counter() - t0:.0f} s)", flush=True)
    else:
        for n, job in enumerate(jobs, 1):
            r, t = process_query(job)
            rows += r
            timings.append(t)
            if n % 5 == 0 or n == len(jobs):
                print(f"  {n}/{len(jobs)} queries ({time.perf_counter() - t0:.0f} s)", flush=True)

    P = pd.DataFrame(rows)
    for name, col in (("cfog", "cfog_peak"), ("rift", "rift_inliers")):
        r = P.assign(_k=P[col].fillna(-np.inf)).sort_values(["filename", "_k", "nms_rank"],
                                                            ascending=[True, False, True])
        P.loc[r.index, f"rank_{name}"] = r.groupby("filename").cumcount().to_numpy() + 1
        P[f"rrf_{name}"] = 1 / (RRF_K + P.nms_rank) + 1 / (RRF_K + P[f"rank_{name}"])
    P = P.sort_values(["filename", "nms_rank"]).reset_index(drop=True)
    P.to_csv(out / "reranked_candidates.csv", index=False)
    report = recall16_report(P, names, a.max_n)
    report.to_csv(out / "recall_at_16.csv", index=False)
    T = pd.DataFrame(timings)
    T.to_csv(out / "timings.csv", index=False)
    per_tile_c = T.tiles_cfog_s.sum() / max(1, T.n.sum()) * 1000
    per_tile_r = T.tiles_rift_s.sum() / max(1, (T.n - T.rift_cache_hits).sum()) * 1000
    header = (f"{source.name} | handcrafted rerank of {a.headroom.name} | {P.filename.nunique()} queries | top "
              f"{a.max_n} | CFOG {a.cfog_orients} orients, sigma {a.cfog_sigma} px, min overlap {a.min_overlap} | "
              f"RIFT {a.rift_scales} scales x {a.rift_orients} orients, patch {a.rift_patch} px, tol {a.rift_tol} px\n"
              f"CPU time on this machine (one core per worker): CFOG {per_tile_c:.1f} ms/tile + "
              f"{T.query_cfog_s.mean() * 1000:.1f} ms/query; RIFT {per_tile_r:.0f} ms/tile (uncached) + "
              f"{T.query_rift_s.mean() * 1000:.0f} ms/query; median query keypoints {T.query_kp.median():g}; "
              f"wall {time.perf_counter() - t0:.0f} s")
    text = summarise(P, a.max_n, header)
    (out / "summary.txt").write_text(text + "\n")
    print(text)
    print("\nGT containment Recall@16 (all evaluated queries):")
    print(report.to_string(index=False, formatters={"recall_at_16": "{:.2%}".format}))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
