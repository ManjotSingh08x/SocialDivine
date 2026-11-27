"""Comparison figures + a local HTML page.

  twin_<band>.png   rows of: real frame | synthetic twin (same pose) | EO crop with the thermal footprint
  gallery_<band>.png  new random samples: synthetic thermal | EO crop with footprint
  stats.csv         realism statistics per altitude band (real vs twin vs random synthetic)
  index.html        all of the above (local file, not published)
"""
import argparse
import csv
import html
import os

import cv2
import numpy as np
import rasterio

BANDS = ["0-300", "300-1000", "1000-2000", ">=2000"]


def s8(x, valid=None):
    x = x.astype(np.float32)
    v = x[valid] if valid is not None else x.ravel()
    lo, hi = np.percentile(v, [2, 98])
    return (np.clip((x - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)


def eo_panel(path_tif, corr, size=256):
    with rasterio.open(path_tif) as ds:
        eo = ds.read(1)
    img = cv2.cvtColor(s8(eo, eo > 0), cv2.COLOR_GRAY2BGR)
    # footprint outline = border pixels of the thermal frame mapped into the EO crop
    h, w = corr.shape[:2]
    border = np.concatenate([corr[0, :], corr[:, -1], corr[-1, ::-1], corr[::-1, 0]])
    border = border[np.isfinite(border).all(1)]
    sc = size / max(img.shape[:2])
    img = cv2.resize(img, (round(img.shape[1] * sc), round(img.shape[0] * sc)), interpolation=cv2.INTER_AREA)
    cv2.polylines(img, [np.round((border + 0.5) * sc - 0.5).astype(np.int32)], True, (0, 200, 255), 1, cv2.LINE_AA)
    # top-left thermal pixel marker: shows heading
    tl = corr[8, 8]
    if np.isfinite(tl).all():
        cv2.circle(img, tuple(np.round((tl + 0.5) * sc - 0.5).astype(int)), 4, (0, 0, 255), -1)
    canvas = np.full((size, size, 3), 30, np.uint8)
    canvas[:img.shape[0], :img.shape[1]] = img
    return canvas


def label(img, text):
    img = cv2.copyMakeBorder(img, 20, 4, 4, 4, cv2.BORDER_CONSTANT, value=(40, 40, 40))
    cv2.putText(img, text, (6, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def bgr(x):
    return cv2.cvtColor(x, cv2.COLOR_GRAY2BGR)


def frame_stats(t):
    t = t.astype(np.float32)
    g = np.hypot(cv2.Sobel(t, cv2.CV_32F, 1, 0), cv2.Sobel(t, cv2.CV_32F, 0, 1))
    hf = t - cv2.GaussianBlur(t, (0, 0), 1.0)
    F = np.abs(np.fft.fftshift(np.fft.fft2(t - t.mean()))) ** 2
    h, w = F.shape
    yy, xx = np.indices(F.shape)
    r = np.hypot((yy - h / 2) / h, (xx - w / 2) / w)
    hi_band = F[(r > 0.15) & (r < 0.45)].sum() / F[(r > 0.01)].sum()
    return {"count_std": t.std(), "p2_p98_span": np.subtract(*np.percentile(t, [98, 2])), "mean": t.mean(),
            "grad_med_rel": np.median(g) / (t.std() + 1e-6), "noise_std": hf.std(), "hf_power_frac": hi_band}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--twin", required=True, help="generate.py --twin output")
    ap.add_argument("--syn", required=True, help="generate.py random output")
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-band", type=int, default=5)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(0)
    tw = list(csv.DictReader(open(os.path.join(a.twin, "pairs.csv"))))
    sy = list(csv.DictReader(open(os.path.join(a.syn, "pairs.csv"))))
    figs = []
    for band in BANDS:
        rows = [r for r in tw if r["alt_band"] == band]
        if rows:
            pick = [rows[i] for i in np.linspace(0, len(rows) - 1, min(a.per_band, len(rows))).round().astype(int)]
            lines = []
            for r in pick:
                real = cv2.imread(os.path.join(a.twin, "real", r["id"] + ".png"), cv2.IMREAD_UNCHANGED)
                syn = cv2.imread(os.path.join(a.twin, "thermal", r["id"] + ".png"), cv2.IMREAD_UNCHANGED)
                corr = np.load(os.path.join(a.twin, "corr", r["id"] + ".npy"))
                eo = eo_panel(os.path.join(a.twin, "eo", r["id"] + ".tif"), corr)
                lines.append(np.hstack([
                    label(bgr(s8(real)), f"REAL  alt {float(r['alt']):.0f} m  sigma {float(r['sigma_m']):.1f} m"),
                    label(bgr(s8(syn)), f"SYNTHETIC twin (donor {float(r['tm_donor_alt']):.0f} m)"),
                    label(cv2.resize(eo, (320, 256)) if False else np.pad(eo, ((0, 0), (32, 32), (0, 0))),
                          f"EO PAN  {float(r['eo_gsd_m']):.2f} m/px"),
                ]))
            p = f"twin_{band.replace('>=', 'ge')}.png"
            cv2.imwrite(os.path.join(a.out, p), np.vstack(lines))
            figs.append((f"Real vs synthetic twin, {band} m", p))
        rows = [r for r in sy if r["alt_band"] == band]
        if rows:
            pick = list(rng.choice(rows, min(a.per_band, len(rows)), replace=False))
            lines = []
            for r in pick:
                syn = cv2.imread(os.path.join(a.syn, "thermal", r["id"] + ".png"), cv2.IMREAD_UNCHANGED)
                corr = np.load(os.path.join(a.syn, "corr", r["id"] + ".npy"))
                eo = eo_panel(os.path.join(a.syn, "eo", r["id"] + ".tif"), corr)
                lines.append(np.hstack([
                    label(bgr(s8(syn)), f"{r['id']} alt {float(r['alt']):.0f} m {r['polarity']} {r['split']}"),
                    label(np.pad(eo, ((0, 0), (32, 32), (0, 0))),
                          f"EO {float(r['eo_gsd_m']):.2f} m/px  sigma {float(r['sigma_m']):.1f} m"),
                ]))
            p = f"gallery_{band.replace('>=', 'ge')}.png"
            cv2.imwrite(os.path.join(a.out, p), np.vstack(lines))
            figs.append((f"New random pairs, {band} m", p))

    # statistics
    stats = []
    for name, root, rows, sub in (("real", a.twin, tw, "real"), ("twin", a.twin, tw, "thermal"),
                                  ("synthetic", a.syn, sy, "thermal")):
        for band in BANDS:
            sel = [r for r in rows if r["alt_band"] == band]
            if not sel:
                continue
            st = [frame_stats(cv2.imread(os.path.join(root, sub, r["id"] + ".png"), cv2.IMREAD_UNCHANGED))
                  for r in sel]
            row = {"set": name, "band": band, "n": len(sel)}
            for k in st[0]:
                row[k] = round(float(np.median([s[k] for s in st])), 4)
            stats.append(row)
    with open(os.path.join(a.out, "stats.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(stats[0]))
        w.writeheader()
        w.writerows(stats)

    # pose / sigma distribution of the random set
    dist = {b: sum(r["alt_band"] == b for r in sy) for b in BANDS}
    split = {s: sum(r["split"] == s for r in sy) for s in ("train", "val", "test")}
    th = "".join(f"<th>{html.escape(k)}</th>" for k in stats[0])
    trs = "".join("<tr>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in r.values()) + "</tr>" for r in stats)
    body = "".join(f"<h2>{html.escape(t)}</h2><img src='{p}'>" for t, p in figs)
    page = f"""<!doctype html><html><head><meta charset="utf-8"><title>Synthetic thermal pairs</title>
<style>:root{{--bg:#111;--fg:#ddd;--mut:#888}}body{{background:var(--bg);color:var(--fg);font:14px system-ui;
margin:16px}}img{{max-width:100%;display:block;margin:8px 0 24px}}table{{border-collapse:collapse}}
td,th{{border:1px solid #333;padding:3px 8px;text-align:right}}</style></head><body>
<h1>Synthetic LWIR frames vs real (Pokhran d1)</h1>
<p>Altitude bands of the random set: {dist} · splits: {split}</p>
<p>Orange outline = thermal frame footprint on the EO crop; red dot = thermal pixel (8, 8), i.e. the top-left
corner, so it shows the heading.</p>
<h2>Realism statistics (medians)</h2><table><tr>{th}</tr>{trs}</table>{body}</body></html>"""
    open(os.path.join(a.out, "index.html"), "w").write(page)
    print("\n".join(",".join(str(v) for v in r.values()) for r in stats))


if __name__ == "__main__":
    main()
