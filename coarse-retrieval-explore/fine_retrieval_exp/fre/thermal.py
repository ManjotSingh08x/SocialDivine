"""MINIMA-style modality synthesis without a generative model: optical (Cartosat pan) -> thermal-looking image.

MINIMA (Ren et al., CVPR 2025) renders RGB matching data into other modalities with generative translators and keeps
the ground truth. We have no satellite->thermal translator trained on legal data yet, so the default here is the
"no translator" route of FIXES.md 9.2(b): random intensity remapping that breaks the optical gradient statistics a
descriptor would otherwise memorise, plus the degradations of our 320 x 256 thermal camera. A translator (e.g. a
TGM-style satellite->thermal network, STGL / Xiao et al. 2023) can be plugged in through `translator=`; it is applied
before the degradations.

All functions take / return float32 images in [0, 1] (H, W) and a numpy Generator, so a pair is reproducible from its
seed. Nothing here is tuned on drone frames; the parameter ranges are guesses to be judged by the tune-split gate
(descriptor-NN precision on the true tile), never by the test split.
"""
from __future__ import annotations

import cv2
import numpy as np

# default ranges (documented in README.md); every draw is independent per pair
DEFAULTS = dict(
    p_invert=0.5,            # global polarity flip (roads dark in pan can be bright in LWIR, and the reverse)
    p_curve=0.9,             # random tone curve
    p_nonmono=0.4,           # ...of which non-monotone (material-dependent emissivity: two grey levels swap order)
    curve_knots=6,
    p_local_flip=0.35,       # smooth spatial blend of img and 1-img (polarity that changes across the scene)
    local_sigma_frac=(0.08, 0.3),
    p_heat=0.6,              # additive low-frequency "temperature" field
    heat_amp=(0.05, 0.35),
    blur_sigma=(0.4, 1.8),   # thermal optics are softer than the pan sensor at the same GSD
    down=(1.0, 2.2),         # downsample-upsample factor (sensor resolution below the matching GSD)
    noise_std=(0.0, 0.035),
    band_amp=(0.0, 0.03),    # fixed-pattern column / row banding of uncooled microbolometers
    vignette=(0.0, 0.25),
    stretch_pct=(2.0, 98.0), # production query stretch (cre.config.QUERY_PERCENTILES)
)


def _smooth_field(h, w, sigma_px, rng):
    f = rng.standard_normal((h, w)).astype(np.float32)
    f = cv2.GaussianBlur(f, (0, 0), sigmaX=max(sigma_px, 1.0), borderType=cv2.BORDER_REFLECT)
    f -= f.mean()
    s = f.std()
    return f / s if s > 1e-8 else f


def tone_curve(img, rng, knots=6, nonmono=False):
    x = np.linspace(0, 1, knots)
    y = rng.uniform(0, 1, knots)
    if not nonmono:
        y = np.sort(y)
        if rng.random() < 0.5:
            y = y[::-1]
    return np.interp(img, x, y).astype(np.float32)


def stretch(img, mask=None, pct=(2.0, 98.0)):
    v = img[mask] if mask is not None and mask.any() else img.ravel()
    lo, hi = np.percentile(v, pct)
    if hi - lo < 1e-6:
        return np.clip(img, 0, 1).astype(np.float32)
    return np.clip((img - lo) / (hi - lo), 0, 1).astype(np.float32)


def degrade(img, rng, cfg):
    """Camera-side degradations only (blur, resolution, noise, banding, vignetting)."""
    h, w = img.shape
    out = cv2.GaussianBlur(img, (0, 0), sigmaX=rng.uniform(*cfg["blur_sigma"]), borderType=cv2.BORDER_REFLECT)
    f = rng.uniform(*cfg["down"])
    if f > 1.05:
        small = cv2.resize(out, (max(8, int(round(w / f))), max(8, int(round(h / f)))), interpolation=cv2.INTER_AREA)
        out = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    a = rng.uniform(*cfg["band_amp"])
    if a > 0:
        out = out + a * rng.standard_normal((1, w)).astype(np.float32)
        out = out + 0.5 * a * rng.standard_normal((h, 1)).astype(np.float32)
    v = rng.uniform(*cfg["vignette"])
    if v > 0:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        r2 = ((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2
        out = out * (1 - v * r2 / 2)
    out = out + rng.uniform(*cfg["noise_std"]) * rng.standard_normal((h, w)).astype(np.float32)
    return out.astype(np.float32)


def to_thermal(img, mask, rng, cfg=None, translator=None):
    """Optical [0,1] -> thermal-looking [0,1], re-stretched over the valid pixels like the production query."""
    cfg = {**DEFAULTS, **(cfg or {})}
    h, w = img.shape
    out = np.array(img, np.float32, copy=True)
    if translator is not None:
        out = np.asarray(translator(out), np.float32)
    else:
        if rng.random() < cfg["p_curve"]:
            out = tone_curve(out, rng, cfg["curve_knots"], rng.random() < cfg["p_nonmono"])
        if rng.random() < cfg["p_invert"]:
            out = 1.0 - out
        if rng.random() < cfg["p_local_flip"]:
            wgt = 1 / (1 + np.exp(-3 * _smooth_field(h, w, rng.uniform(*cfg["local_sigma_frac"]) * max(h, w), rng)))
            out = wgt * out + (1 - wgt) * (1 - out)
        if rng.random() < cfg["p_heat"]:
            out = out + rng.uniform(*cfg["heat_amp"]) * _smooth_field(h, w, 0.25 * max(h, w), rng)
    out = degrade(out, rng, cfg)
    return stretch(out, mask, cfg["stretch_pct"])


def optical_jitter(img, mask, rng):
    """Mild photometric jitter for the satellite side (gain, gamma, noise); keeps it optical."""
    out = np.clip(img, 0, 1) ** rng.uniform(0.75, 1.33)
    out = out * rng.uniform(0.85, 1.15) + rng.uniform(-0.05, 0.05)
    out = out + rng.uniform(0, 0.01) * rng.standard_normal(img.shape).astype(np.float32)
    return stretch(out.astype(np.float32), mask)


def load_translator(path, device="cpu"):
    """Optional TorchScript satellite->thermal translator: (1,1,H,W) [0,1] -> (1,1,H,W) [0,1]. None if no path."""
    if not path:
        return None
    import torch
    net = torch.jit.load(path, map_location=device).eval()

    def run(x):
        with torch.inference_mode():
            t = torch.from_numpy(np.ascontiguousarray(x))[None, None].float().to(device)
            return net(t)[0, 0].clamp(0, 1).cpu().numpy()
    return run
