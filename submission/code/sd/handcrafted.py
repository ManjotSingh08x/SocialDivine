"""CFOG and RIFT features for the coarse rerank (sd/rerank.py): fine_tuning/caevl/handcrafted.py (itself copied from
the team's ref2_handcrafted_rerank_replay.py) with scipy.fft replaced by numpy.fft, since scipy is not in the image.
fft_shift_scores is the numpy reference; serve runs the same maths batched in torch (sd/rerank.py).
CFOG: Ye et al., IEEE TGRS 57(11), 2019. RIFT: Li, Hu, Ai, IEEE TIP 29, 2020 (reimplementation from the paper).
"""
import math

import cv2
import numpy as np


def next_fast_len(n):
    """Smallest 2^a 3^b 5^c >= n (as scipy's next_fast_len for real transforms)."""
    best = 1 << max(0, (n - 1).bit_length())
    p5 = 1
    while p5 < best:
        p35 = p5
        while p35 < best:
            m = p35
            while m < n:
                m *= 2
            best = min(best, m)
            p35 *= 3
        p5 *= 5
    return best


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
    C, H, W = T.shape
    _, h, w = Q.shape
    Hs, Ws = next_fast_len(H + h - 1), next_fast_len(W + w - 1)  # >= linear size: no wrap
    r = lambda x: np.fft.rfft2(x, s=(Hs, Ws), axes=(-2, -1))
    corr = lambda Fa, Fb: np.fft.irfft2(Fa * np.conj(Fb), s=(Hs, Ws))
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
    sTQ = np.fft.irfft2((FT * np.conj(qc["FQ"])).sum(0), s=(Hs, Ws))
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
_BANKS = {}   # LRU of 4 shapes: the query's shape changes every frame (unbounded: ~13 MB of RAM per frame)


def log_gabor_bank(rows, cols, nscale=4, norient=6, min_wl=3.0, mult=1.6, sigma_onf=0.75):
    """Radial (per scale) and one-sided angular (per orientation) log-Gabor filters in the frequency domain
    (Kovesi, phasecong3 conventions)."""
    key = (rows, cols, nscale, norient, min_wl, mult, sigma_onf)
    if key in _BANKS:
        _BANKS[key] = _BANKS.pop(key)     # most recent last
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
    while len(_BANKS) > 4:
        del _BANKS[next(iter(_BANKS))]
    return radial, angular


def phase_congruency(gray, valid, nscale=4, norient=6, k=2.0, cutoff=0.5, g=10.0, mult=1.6):
    """Maximum moment M (edges), minimum moment m (corners) of phase congruency, and per-orientation amplitude
    sums A (norient, H, W) for the maximum index map. Kovesi-style noise threshold from the smallest scale."""
    eps = 1e-4
    img = np.where(valid, gray, float(gray[valid].mean()) if valid.any() else 0.0)
    rows, cols = img.shape
    radial, angular = log_gabor_bank(rows, cols, nscale, norient, mult=mult)
    IM = np.fft.fft2(img.astype(np.float32))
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
            eo = np.fft.ifft2(IM * (radial[s] * angular[o]).astype(np.float32))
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
    return rift_from_pc(gray, valid, M, m, A, norient, patch, max_kp, min_kp, grid)


def rift_from_pc(gray, valid, M, m, A, norient=6, patch=48, max_kp=300, min_kp=50, grid=6):
    """rift_features given the phase congruency (M, m, A), e.g. computed batched on the GPU (sd/rerank.py); A may be
    the (H, W) maximum-index map A.argmax(0) instead."""
    mim = A if A.ndim == 2 else A.argmax(0)   # A may already be the index map (rerank.phase_congruency_torch fast)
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
    if patch % grid == 0:
        keep, desc = mim_descriptors(mim, valid, pts, norient, patch, grid)
        if not len(keep):
            return np.zeros((0, 2), np.float32), np.zeros((0, grid * grid * norient), np.float32)
        return pts[keep], desc
    return _mim_descriptors_loop(mim, valid, pts, norient, patch, grid)


def mim_descriptors(mim, valid, pts, norient=6, patch=48, grid=6):
    """MIM-histogram descriptors of all keypoints at once from integral images (patch % grid == 0): the counts of
    _mim_descriptors_loop exactly, ~50x faster. -> (indices kept, (k, grid*grid*norient) float32, unit norm)."""
    H, W = mim.shape
    half, cell = patch // 2, patch // grid
    v = valid.astype(bool)
    onehot = (mim[..., None] == np.arange(norient)) & v[..., None]
    S = np.zeros((H + 1, W + 1, norient), np.int32)
    S[1:, 1:] = onehot.cumsum(0, dtype=np.int32).cumsum(1, dtype=np.int32)
    V = np.zeros((H + 1, W + 1), np.int32)
    V[1:, 1:] = v.cumsum(0, dtype=np.int32).cumsum(1, dtype=np.int32)
    x0 = np.rint(pts[:, 0]).astype(np.int64) - half
    y0 = np.rint(pts[:, 1]).astype(np.int64) - half
    ok = (x0 >= 0) & (y0 >= 0) & (x0 + patch <= W) & (y0 + patch <= H)
    idx = np.flatnonzero(ok)
    x0, y0 = x0[idx], y0[idx]
    vs = V[y0 + patch, x0 + patch] - V[y0, x0 + patch] - V[y0 + patch, x0] + V[y0, x0]
    sel = vs / float(patch * patch) >= 0.5
    idx, x0, y0 = idx[sel], x0[sel], y0[sel]
    off = cell * np.arange(grid)
    Y0 = y0[:, None, None] + off[None, :, None]
    X0 = x0[:, None, None] + off[None, None, :]
    Y1, X1 = Y0 + cell, X0 + cell
    h = (S[Y1, X1] - S[Y0, X1] - S[Y1, X0] + S[Y0, X0]).reshape(len(idx), grid * grid * norient).astype(np.float32)
    nrm = np.sqrt((h * h).sum(1))
    good = nrm > 0
    return idx[good], h[good] / nrm[good, None]


def _mim_descriptors_loop(mim, valid, pts, norient, patch, grid):
    """The original per-keypoint descriptor loop (any patch / grid)."""
    half = patch // 2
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
