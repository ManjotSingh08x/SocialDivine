"""Satellite PAN (rendered in the UAV camera) -> synthetic 16-bit LWIR frame.

Parameters come from calibrate.py: the camera's fixed pattern F and a table of per-frame fits of the real
frames. A synthetic frame borrows the fitted parameters of a real frame at a similar altitude (so the
contrast, blur, noise, count range and their correlations with altitude follow the real camera).
"""
import csv
import os

import cv2
import numpy as np


KNOTS = np.arange(-3.0, 3.01, 0.5)
COL_SCALE = 0.5  # the measured column pattern still holds some scene; use half of it


def monotone(curve):
    """Isotonic (pool-adjacent-violators) fit of the curve in its overall direction (least-squares slope)."""
    sgn = 1.0 if np.polyfit(KNOTS, curve, 1)[0] >= 0 else -1.0
    y = list(sgn * np.asarray(curve, float))
    blocks = [[v, 1] for v in y]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] > blocks[i + 1][0]:
            v = (blocks[i][0] * blocks[i][1] + blocks[i + 1][0] * blocks[i + 1][1]) / (blocks[i][1] + blocks[i + 1][1])
            blocks[i] = [v, blocks[i][1] + blocks[i + 1][1]]
            del blocks[i + 1]
            i = max(i - 1, 0)
        else:
            i += 1
    # PAV gives flat steps; flat steps posterise the image (a range of PAN values -> one thermal value).
    # Interpolate through the step centres instead: monotone and without plateaus.
    centres, vals, i0 = [], [], 0
    for v, n in blocks:
        centres.append(KNOTS[i0:i0 + n].mean())
        vals.append(v)
        i0 += n
    if len(centres) < 2:
        return sgn * np.asarray(KNOTS) * 0.05
    out = np.interp(KNOTS, centres, vals,)
    # extrapolate the end segments linearly instead of clamping (clamping is a plateau too)
    lo = (vals[1] - vals[0]) / (centres[1] - centres[0])
    hi = (vals[-1] - vals[-2]) / (centres[-1] - centres[-2])
    out = np.where(KNOTS < centres[0], vals[0] + lo * (KNOTS - centres[0]), out)
    out = np.where(KNOTS > centres[-1], vals[-1] + hi * (KNOTS - centres[-1]), out)
    return sgn * out


class ThermalModel:
    # thermal PSF (px, Gaussian sigma) on top of the detector box filter, by altitude; tuned on twin stats
    PSF_ALT = [(100, 0.7), (300, 0.9), (1000, 1.05), (2000, 1.4), (3000, 1.6)]  # scripts/tune_psf.sh
    lf_scale = 1.0

    def psf_px(self, alt):
        a, s = zip(*self.PSF_ALT)
        return float(np.interp(alt, a, s))

    def __init__(self, calib_dir):
        if os.environ.get("ST_PSF"):  # e.g. "100:0.6,300:0.8,1000:1.0" (tuning)
            self.PSF_ALT = [tuple(float(x) for x in kv.split(":")) for kv in os.environ["ST_PSF"].split(",")]
        self.F = np.load(os.path.join(calib_dir, "fixed_pattern.npy"))
        self.col = np.load(os.path.join(calib_dir, "column_pattern.npy"))
        self.rows = [{k: (float(v) if k not in ("filename", "shift_used_px", "curve") else v) for k, v in r.items()}
                     for r in csv.DictReader(open(os.path.join(calib_dir, "frames.csv")))]
        for r in self.rows:
            c = np.array([float(x) for x in r["curve"].split()])
            r["curve_mono"] = monotone(c)
            r["curve_slope"] = float(np.polyfit(KNOTS, c, 1)[0])
        # donors: frames with a clear satellite->thermal trend (weak trends = registration failures)
        self.pool = [r for r in self.rows if abs(r["curve_slope"]) > 0.04]
        self.log_alt = np.log([r["alt"] for r in self.pool])

    def donor(self, alt, rng, k=12, exclude=None):
        d = np.abs(self.log_alt - np.log(max(alt, 1.0)))
        order = [i for i in np.argsort(d) if self.pool[i]["filename"] != exclude][:k]
        return self.pool[int(rng.choice(order))]

    @staticmethod
    def smooth_field(shape, rng, scale_px, beta=3.0):
        """Gaussian random field with 1/f^beta spectrum, low-passed at scale_px, unit std."""
        h, w = shape
        fy = np.fft.fftfreq(h)[:, None]
        fx = np.fft.fftfreq(w)[None, :]
        f = np.hypot(fx, fy)
        f[0, 0] = 1
        amp = f ** (-beta / 2) * np.exp(-(f * scale_px) ** 2)
        amp[0, 0] = 0
        x = np.real(np.fft.ifft2(np.fft.fft2(rng.standard_normal(shape)) * amp))
        return ((x - x.mean()) / (x.std() + 1e-9)).astype(np.float32)

    def render(self, sat_dn, valid, alt, rng, polarity=+1, exclude=None, donor=None):
        """sat_dn: (h, w) float32 PAN DN in the camera grid. Returns (uint16 frame, params dict)."""
        p = donor or self.donor(alt, rng, exclude=exclude)
        h, w = sat_dn.shape
        S = np.zeros_like(sat_dn)
        if valid.sum() > 100:
            m, s = sat_dn[valid].mean(), sat_dn[valid].std() + 1e-6
            S[valid] = (sat_dn[valid] - m) / s
        # scene: satellite through the thermal PSF, then the donor's tone curve (sets polarity and shape),
        # scaled so the scene carries the donor's flattened variance minus its noise and smooth residual
        Sb = cv2.GaussianBlur(S, (0, 0), self.psf_px(alt)) if self.psf_px(alt) > 0 else S
        curve = p["curve_mono"] * polarity
        tone = np.interp(Sb, KNOTS, curve)
        tone = np.where(Sb < KNOTS[0], curve[0] + (curve[1] - curve[0]) / 0.5 * (Sb - KNOTS[0]), tone)
        tone = np.where(Sb > KNOTS[-1], curve[-1] + (curve[-1] - curve[-2]) / 0.5 * (Sb - KNOTS[-1]), tone)
        tone = tone.astype(np.float32)
        tone = (tone - tone[valid].mean()) / (tone[valid].std() + 1e-6) * valid
        noise_z = p["noise_counts"] / p["t_std"]
        lf = min(p["lf_std"], 0.5 * np.sqrt(p["flat_var"])) * self.lf_scale
        k = np.sqrt(max(p["flat_var"] - noise_z ** 2 - lf ** 2, 0.02))
        zz = p["a_fixed"] * self.F + k * tone
        y, x = np.mgrid[0:h, 0:w].astype(np.float32)
        x, y = (x - w / 2) / (w / 2), (y - h / 2) / (h / 2)
        for pk, bb in zip(("px", "py", "pxx", "pyy", "pxy"), (x, y, x * x, y * y, x * y)):
            zz += p.get(pk, 0.0) * (bb - bb.mean()) / bb.std()
        zz += lf * self.smooth_field((h, w), rng, scale_px=8.0)
        zz += noise_z * rng.standard_normal((h, w)).astype(np.float32)
        col = self.col * (COL_SCALE * p["col_std"] / (self.col.std() + 1e-9))
        zz += col[None, :]
        t = p["t_mean"] + p["t_std"] * (zz - zz.mean()) / (zz.std() + 1e-9)
        frame = np.clip(np.rint(t), 0, 65535).astype(np.uint16)
        return frame, {"donor": p["filename"], "donor_alt": p["alt"], "a_fixed": p["a_fixed"], "polarity_curve": float(np.sign(curve[-1] - curve[0])),
                       "psf_px": self.psf_px(alt), "scene_k": float(k), "lf": float(lf), "noise_counts": p["noise_counts"],
                       "t_mean": p["t_mean"], "t_std": p["t_std"]}
