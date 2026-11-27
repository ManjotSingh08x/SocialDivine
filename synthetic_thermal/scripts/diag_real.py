"""Render the satellite at the pose of each real frame and measure how the two relate.

Writes, per frame: real thermal (raw, uint16), satellite DN rendered in the camera (float32 .npy) and
a row in diag.csv with alignment shift (orientation phase correlation) and intensity correlation.
"""
import argparse
import csv
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from st.core import Camera, SatMosaic, render_camera_dn, sigma_m, gsd_score, alt_band, stretch  # noqa


def orient(img, sig=1.0):
    img = cv2.GaussianBlur(img, (0, 0), sig)
    gx, gy = cv2.Sobel(img, cv2.CV_32F, 1, 0), cv2.Sobel(img, cv2.CV_32F, 0, 1)
    z = (gx + 1j * gy) ** 2
    z = z / (np.abs(z) ** 0.5 + 1e-6)
    return z


def phase_shift(a, b, mask):
    """Shift (dx, dy) of b relative to a from doubled-angle orientation correlation, plus peak strength."""
    za, zb = orient(a) * mask, orient(b) * mask
    F = np.fft.fft2(za) * np.conj(np.fft.fft2(zb))
    c = np.abs(np.fft.ifft2(F))
    c = np.fft.fftshift(c)
    iy, ix = np.unravel_index(np.argmax(c), c.shape)
    h, w = c.shape
    peak = c[iy, ix] / (np.median(c) + 1e-9)
    return ix - w // 2, iy - h // 2, peak


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--drone", default=os.path.expanduser("~/SocialDivine/refdata/drone/d1"))
    ap.add_argument("--sat", default=os.path.expanduser("~/SocialDivine/refdata/satellite/cartosat3_pan"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=500)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    mos = SatMosaic(a.sat)
    rows = list(csv.DictReader(open(os.path.join(a.drone, "metadata.csv"))))
    rows.sort(key=lambda r: float(r["alt"]))
    if a.n < len(rows):
        rows = [rows[i] for i in np.linspace(0, len(rows) - 1, a.n).round().astype(int)]
    out = []
    for i, m in enumerate(rows):
        raw = cv2.imread(os.path.join(a.drone, "frames", m["filename"]), cv2.IMREAD_UNCHANGED)
        cam = Camera.from_meta(m, raw.shape[1], raw.shape[0])
        alt = float(m["alt"])
        dn, valid, used, _ = render_camera_dn(mos, cam, float(m["lat_gtruth"]), float(m["lon_gtruth"]), alt,
                                              float(m["yaw"]), float(m["pitch"]), float(m["roll"]))
        stem = os.path.splitext(m["filename"])[0]
        np.save(os.path.join(a.out, stem + "_sat.npy"), dn)
        rec = {"filename": m["filename"], "alt": alt, "band": alt_band(alt), "sigma_m": sigma_m(alt, cam.fx),
               "valid_frac": float(valid.mean()), "scenes": "|".join(used)}
        if valid.mean() > 0.9:
            t = raw.astype(np.float32)
            ts, ss_ = stretch(t, valid), stretch(dn, valid)
            dx, dy, pk = phase_shift(ts, ss_, valid.astype(np.float32))
            rec.update(dx=dx, dy=dy, shift_m=float(np.hypot(dx, dy) * gsd_score(alt, cam.fx)), peak=float(pk))
            # intensity relation on low-passed images (thermal blur, mis-registration tolerant)
            k = 2.0
            tb, sb = cv2.GaussianBlur(ts, (0, 0), k), cv2.GaussianBlur(ss_, (0, 0), k)
            rec["corr"] = float(np.corrcoef(tb[valid], sb[valid])[0, 1])
            rec["t_lo"], rec["t_med"], rec["t_hi"] = [float(x) for x in np.percentile(t, [2, 50, 98])]
            rec["t_noise"] = float(np.std(t - cv2.GaussianBlur(t, (0, 0), 1.0)))
            rec["t_colstd"] = float(np.std(t.mean(0) - cv2.GaussianBlur(t.mean(0)[None], (0, 0), 3).ravel()))
        out.append(rec)
        if i % 25 == 0:
            print(i, rec, flush=True)
    keys = sorted({k for r in out for k in r}, key=lambda k: list(out[-1].keys()).index(k) if k in out[-1] else 99)
    with open(os.path.join(a.out, "diag.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        wr.writerows(out)


if __name__ == "__main__":
    main()
