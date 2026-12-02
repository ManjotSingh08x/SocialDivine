# Vendored verbatim from fine_ret_cascade_integration/thermal_preproc.py (Manjot, 0f1532d, sha256 775c2c56...).
# No change (tests/test_ttiers.py checks the body against the original).
#!/usr/bin/env python3
"""Zero-training, altitude-agnostic LWIR thermal restoration (T8/T9/T10).

Implements:
  1. Single-frame Huber 2D quartic polynomial radial lens-glow (vignetting) removal (<1 ms CPU)
  2. Halo-free edge-preserving Bilateral Digital Detail Enhancement (ff_dde) & CLAHE (ff_clahe)
"""
from __future__ import annotations

import cv2
import numpy as np


def huber_flatfield_2d(raw: np.ndarray, valid: np.ndarray, n_irls: int = 4) -> np.ndarray:
    """Single-frame robust Huber 2D quartic vignetting/narcissus background removal on valid pixels.

    Fits P(x, y) = c0 + c1*x + c2*y + c3*x^2 + c4*x*y + c5*y^2 + c6*(x^2+y^2)^2 on 4x-downsampled
    valid pixels via IRLS Huber regression, then subtracts (P - median(P)) from `raw`.
    100% single-frame (zero cross-frame or split leakage), ~0.6 ms CPU.
    """
    h, w = raw.shape[:2]
    hs, ws = max(16, h // 4), max(16, w // 4)
    rs = cv2.resize(raw.astype(np.float32), (ws, hs), interpolation=cv2.INTER_AREA)
    vs = cv2.resize(valid.astype(np.uint8), (ws, hs), interpolation=cv2.INTER_NEAREST) > 0
    if vs.sum() < 20:
        return raw.astype(np.float32)

    ys, xs = np.meshgrid(np.linspace(-1.0, 1.0, hs), np.linspace(-1.0, 1.0, ws), indexing="ij")
    xv, yv = xs[vs].astype(np.float64), ys[vs].astype(np.float64)
    r2v = xv * xv + yv * yv
    A = np.column_stack([np.ones_like(xv), xv, yv, xv * xv, xv * yv, yv * yv, r2v * r2v])
    b = rs[vs].astype(np.float64)

    w_irls = np.ones_like(b)
    coef = np.zeros(7, dtype=np.float64)
    for _ in range(n_irls):
        Aw = A * w_irls[:, None]
        coef, *_ = np.linalg.lstsq(Aw, b * w_irls, rcond=None)
        res = b - A @ coef
        mad = float(np.median(np.abs(res))) + 1e-6
        delta = 1.345 * 1.4826 * mad
        abs_r = np.abs(res)
        w_irls = np.where(abs_r <= delta, 1.0, delta / np.maximum(abs_r, 1e-9))

    yf, xf = np.meshgrid(np.linspace(-1.0, 1.0, h), np.linspace(-1.0, 1.0, w), indexing="ij")
    r2f = xf * xf + yf * yf
    bg = (
        coef[0] + coef[1] * xf + coef[2] * yf
        + coef[3] * xf * xf + coef[4] * xf * yf + coef[5] * yf * yf
        + coef[6] * r2f * r2f
    ).astype(np.float32)
    med_bg = float(np.median(bg[valid]))
    return raw.astype(np.float32) - (bg - med_bg)


def restore_thermal_frame(
    raw: np.ndarray,
    valid: np.ndarray,
    mode: str = "flatfield_dde",
    p_lo: float = 2.0,
    p_hi: float = 98.0,
) -> np.ndarray:
    """Restore raw undistorted 16-bit LWIR thermal image -> float32 [0, 1] on valid pixels.

    Modes:
      - 'raw'             : standard 2-98% percentile stretch
      - 'flatfield'       : Huber 2D quartic vignetting removal + 2-98% stretch
      - 'flatfield_dde'   : Huber 2D flat-field + edge-preserving Bilateral DDE (halo-free)
      - 'flatfield_clahe' : Huber 2D flat-field + CLAHE (clip=2.0)
    """
    img = raw.astype(np.float32)
    if not valid.any():
        return np.zeros_like(img, dtype=np.float32)

    if mode in ("flatfield", "flatfield_dde", "flatfield_clahe"):
        img = huber_flatfield_2d(img, valid)

    lo, hi = np.percentile(img[valid], (p_lo, p_hi))
    norm = np.zeros_like(img, dtype=np.float32)
    if hi <= lo:
        return norm
    norm[valid] = np.clip((img[valid] - lo) / (hi - lo), 0.0, 1.0)

    if mode == "flatfield_dde":
        fill = np.where(valid, norm, float(np.median(norm[valid])))
        base = cv2.bilateralFilter(fill, d=9, sigmaColor=0.12, sigmaSpace=9.0)
        detail = fill - base
        enh = 0.65 * base + 1.65 * detail
        lo2, hi2 = np.percentile(enh[valid], (1.0, 99.0))
        if hi2 > lo2:
            norm[valid] = np.clip((enh[valid] - lo2) / (hi2 - lo2), 0.0, 1.0)
    elif mode == "flatfield_clahe":
        u8 = np.rint(norm * 255.0).astype(np.uint8)
        cl = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(u8)
        norm[valid] = cl[valid].astype(np.float32) / 255.0

    norm[~valid] = 0.0
    return norm
