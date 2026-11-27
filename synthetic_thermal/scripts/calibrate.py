"""Fit the thermal appearance model to the real frames (needs the output of diag_real.py).

Model of one real frame, in per-frame z-scored counts z = (t - mean_t) / std_t:

    z = a * F  +  b * G_sigma(S)  +  c  +  r_lf  +  r_hf  +  col
        F        fixed pattern of the camera: vignetting, the bottom-left obstruction (mean over all frames)
        S        satellite PAN rendered at the frame pose (render_camera_dn), z-scored
        G_sigma  Gaussian blur (optics + atmosphere + residual mis-registration)
        r_lf     smooth thermal field the satellite does not explain (soil moisture, sun/shade, wind)
        r_hf     temporal noise (NETD)
        col      column fixed-pattern noise (microbolometer readout)

Writes calib/fixed_pattern.npy and calib/frames.csv (one row of fitted parameters per frame).
"""
import argparse
import csv
import os
from multiprocessing import Pool

import cv2
import numpy as np

SIGMAS = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 11.0]
KNOTS = np.arange(-3.0, 3.01, 0.5)
POLY = ["px", "py", "pxx", "pyy", "pxy"]


def poly_basis(h, w):
    """Low-order shading terms (per-frame vignetting / gradient changes), unit std each."""
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    x, y = (x - w / 2) / (w / 2), (y - h / 2) / (h / 2)
    B = [x, y, x * x, y * y, x * y]
    return [(b - b.mean()) / b.std() for b in B]


def z(x, m=None):
    m = np.ones(x.shape, bool) if m is None else m
    mu, sd = x[m].mean(), x[m].std() + 1e-6
    return (x - mu) / sd


G = {}


def _fit(y, nuis, g, valid):
    X = np.stack(nuis + [g[valid]], 1)
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ coef
    return 1 - res.var() / y.var(), coef, res


def fit_frame(r):
    F, PB, diag = G["F"], G["PB"], G["diag"]
    t = G["frames"][r["filename"]]
    s = np.load(os.path.join(diag, r["filename"][:-4] + "_sat.npy"))
    valid = cv2.erode((s > 0).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    zt = z(t)
    sz = z(s, valid) * valid
    # mis-registration of the metadata pose: search around 0 and around the measured shift (at blur 2),
    # then the blur at the best shift
    shifts = {(dx, dy) for dx in (-2, 0, 2) for dy in (-2, 0, 2)}
    if float(r["peak"]) > 6:
        mx, my = int(float(r["dx"])), int(float(r["dy"]))
        for sgn in (1, -1):
            shifts |= {(sgn * mx + dx, sgn * my + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)}
    y = zt[valid]
    nuis = [F[valid]] + [b[valid] for b in PB] + [np.ones(valid.sum())]
    X0 = np.stack(nuis, 1)
    c0, *_ = np.linalg.lstsq(X0, y, rcond=None)
    r2_f = 1 - (y - X0 @ c0).var() / y.var()   # camera pattern + shading only
    best_shift = max(shifts, key=lambda d: _fit(y, nuis, cv2.GaussianBlur(np.roll(sz, (d[1], d[0]), (0, 1)),
                                                                         (0, 0), 2.0), valid)[0])
    ssh = np.roll(sz, (best_shift[1], best_shift[0]), (0, 1))
    r2, coef, res, sg = max(((*_fit(y, nuis, cv2.GaussianBlur(ssh, (0, 0), sg), valid), sg) for sg in SIGMAS),
                            key=lambda x: x[0])
    dx, dy = best_shift
    ca, cb, cc = coef[0], coef[-1], coef[-2]
    resid = np.zeros_like(zt)
    resid[valid] = res
    lf = cv2.GaussianBlur(resid, (0, 0), 8.0)
    hf = resid - cv2.GaussianBlur(resid, (0, 0), 1.0)
    mf = resid - lf - hf
    # --- v2 quantities, robust to small mis-registration -------------------------------------------
    shade = np.zeros_like(zt)
    shade[valid] = np.stack(nuis, 1) @ coef[:-1]
    flat = (zt - shade)
    # tone curve: median flattened thermal per bin of satellite z (both blurred 1.5 px), on fixed knots
    sb = cv2.GaussianBlur(ssh, (0, 0), 1.5)[valid]
    fb = cv2.GaussianBlur(flat, (0, 0), 1.5)[valid]
    curve = []
    for k in KNOTS:
        m = np.abs(sb - k) < 0.25
        curve.append(float(np.median(fb[m])) if m.sum() > 30 else np.nan)
    curve = np.array(curve)
    ok = np.isfinite(curve)
    curve = np.interp(KNOTS, KNOTS[ok], curve[ok]) if ok.sum() >= 2 else np.zeros(len(KNOTS))
    # sensor noise from the raw frame (MAD of a second difference, insensitive to scene edges)
    d2 = (t[:, 2:] - 2 * t[:, 1:-1] + t[:, :-2])[valid[:, 1:-1]]
    noise_counts = float(1.4826 * np.median(np.abs(d2 - np.median(d2))) / np.sqrt(6))
    cm = zt.mean(0)
    return {
        "curve": " ".join(f"{c:.4f}" for c in curve), "flat_var": float(flat[valid].var()),
        "noise_counts": noise_counts,
        "filename": r["filename"], "alt": float(r["alt"]), "a_fixed": ca, "b_scene": cb, "c": cc,
        "blur_px": sg, "r2": r2, "r2_fixed_only": r2_f, "shift_used_px": f"{dx},{dy}",
        "lf_std": float(lf[valid].std()), "mf_std": float(mf[valid].std()), "hf_std": float(hf[valid].std()),
        "col_std": float((cm - cv2.GaussianBlur(cm[None], (0, 0), 4).ravel()).std()),
        **{k: float(v) for k, v in zip(POLY, coef[1:6])}, "t_mean": float(t.mean()), "t_std": float(t.std()),
        "t_p2": float(np.percentile(t, 2)), "t_p98": float(np.percentile(t, 98)),
        "shift_m": float(r["shift_m"]), "peak": float(r["peak"]),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drone", default=os.path.expanduser("~/SocialDivine/refdata/drone/d1"))
    ap.add_argument("--diag", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = [r for r in csv.DictReader(open(os.path.join(a.diag, "diag.csv"))) if r.get("corr")]
    frames = {r["filename"]: cv2.imread(os.path.join(a.drone, "frames", r["filename"]), cv2.IMREAD_UNCHANGED)
              .astype(np.float32) for r in rows}

    # 1. fixed pattern: mean z-scored frame (scene content averages out over 500 frames / random headings)
    F = np.mean([z(t) for t in frames.values()], 0)
    F = z(cv2.GaussianBlur(F, (0, 0), 1.0))
    np.save(os.path.join(a.out, "fixed_pattern.npy"), F.astype(np.float32))
    # static column pattern: mean of per-frame column residuals
    cols = []
    for t in frames.values():
        zt = z(t)
        cm = zt.mean(0)
        cols.append(cm - cv2.GaussianBlur(cm[None], (0, 0), 4).ravel())
    cols = np.array(cols)
    np.save(os.path.join(a.out, "column_pattern.npy"), cols.mean(0).astype(np.float32))

    G.update(F=F, PB=poly_basis(*F.shape), frames=frames, diag=a.diag)
    with Pool(16) as pool:
        out = pool.map(fit_frame, rows, chunksize=4)
    with open(os.path.join(a.out, "frames.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)

    # summary by altitude band
    alts = np.array([o["alt"] for o in out])
    for lo, hi in [(0, 300), (300, 1000), (1000, 2000), (2000, 1e9)]:
        sel = [o for o, al in zip(out, alts) if lo <= al < hi]
        if not sel:
            continue
        g = lambda k: np.median([o[k] for o in sel])
        pos = np.mean([o["b_scene"] > 0 for o in sel])
        print(f"{lo}-{hi} m n={len(sel)} r2={g('r2'):.2f} (fixed only {g('r2_fixed_only'):.2f}) a={g('a_fixed'):.2f} "
              f"b={g('b_scene'):.2f} b>0={pos:.0%} blur={g('blur_px')} lf={g('lf_std'):.2f} hf={g('hf_std'):.3f} "
              f"t_std={g('t_std'):.0f}")


if __name__ == "__main__":
    main()
