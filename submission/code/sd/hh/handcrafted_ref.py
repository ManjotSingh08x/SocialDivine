"""Subset of coarse-retrieval-explore/fusion_sweep/handcrafted_ref.py (a verbatim copy of branch goku,
fine_tuning/caevl/handcrafted.py, 258f597) used by the GPU path: clean_mask, log_gabor_bank, rift_match.
COPIED verbatim; the CPU CFOG / phase-congruency functions are not needed (sd/hh/handcrafted_gpu.py does them).
CFOG: Ye et al., IEEE TGRS 57(11), 2019. RIFT: Li, Hu, Ai, IEEE TIP 29, 2020 (reimplementation from the paper).
"""
import cv2
import numpy as np


def clean_mask(valid, close_px=7, erode_px=3):
    """Fill isolated black pixels inside the footprint (clipped stretch) and drop the border band, whose
    synthetic black/valid edge would otherwise dominate the gradients."""
    m = valid.astype(np.uint8)
    if close_px > 1:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((close_px, close_px), np.uint8))
    if erode_px > 0:
        m = cv2.erode(m, np.ones((2 * erode_px + 1, 2 * erode_px + 1), np.uint8))
    return m.astype(bool)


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
