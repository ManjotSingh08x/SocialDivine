"""Side-by-side sheets for visual comparison.

Set A (real drone frames): REAL thermal | satellite crop (north-up, footprint outlined) | satellite seen from the
drone (EO warped through corr) | GENERATED thermal at the same pose.
Set B (satellite only, no drone frame): satellite crop | satellite seen from the drone | GENERATED thermal.
Rows are spread over the four altitude bands and, inside a band, over terrain (farthest-point on EO statistics).
"""
import argparse
import csv
import html
import os

import cv2
import numpy as np
import rasterio

BANDS = ["0-300", "300-1000", "1000-2000", ">=2000"]
SC = 1.5          # display scale of the 320x256 frames
TW, TH = int(320 * SC), int(256 * SC)


def s8(x, m=None):
    x = x.astype(np.float32)
    v = x[m] if m is not None and m.any() else x.ravel()
    lo, hi = np.percentile(v, [1, 99])
    out = (np.clip((x - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)
    if m is not None:
        out[~m] = 0
    return out


def tile(img, title, sub=""):
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    canvas = np.full((TH, TW, 3), 25, np.uint8)
    s = min(TW / img.shape[1], TH / img.shape[0])
    im = cv2.resize(img, (round(img.shape[1] * s), round(img.shape[0] * s)),
                    interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    y0, x0 = (TH - im.shape[0]) // 2, (TW - im.shape[1]) // 2
    canvas[y0:y0 + im.shape[0], x0:x0 + im.shape[1]] = im
    head = np.full((44, TW, 3), 45, np.uint8)
    cv2.putText(head, title, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(head, sub, (8, 37), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (190, 190, 190), 1, cv2.LINE_AA)
    return cv2.copyMakeBorder(np.vstack([head, canvas]), 3, 3, 3, 3, cv2.BORDER_CONSTANT, value=(10, 10, 10))


def load(root, r):
    corr = np.load(os.path.join(root, "corr", r["id"] + ".npy"))
    with rasterio.open(os.path.join(root, "eo", r["id"] + ".tif")) as ds:
        eo = ds.read(1).astype(np.float32)
    syn = cv2.imread(os.path.join(root, "thermal", r["id"] + ".png"), cv2.IMREAD_UNCHANGED)
    m = np.isfinite(corr).all(-1)
    view = cv2.remap(eo, np.nan_to_num(corr[..., 0], nan=-1), np.nan_to_num(corr[..., 1], nan=-1), cv2.INTER_AREA
                     if False else cv2.INTER_LINEAR)
    m &= view > 0
    # north-up crop with the frame footprint and the frame's top-left corner (shows heading)
    crop = cv2.cvtColor(s8(eo, eo > 0), cv2.COLOR_GRAY2BGR)
    s = min(TW / crop.shape[1], TH / crop.shape[0])
    crop = cv2.resize(crop, (round(crop.shape[1] * s), round(crop.shape[0] * s)), interpolation=cv2.INTER_AREA)
    h, w = corr.shape[:2]
    border = np.concatenate([corr[0, :], corr[:, -1], corr[-1, ::-1], corr[::-1, 0]])
    border = border[np.isfinite(border).all(1)]
    cv2.polylines(crop, [np.round((border + 0.5) * s - 0.5).astype(np.int32)], True, (0, 200, 255), 2, cv2.LINE_AA)
    tl = corr[6, 6]
    if np.isfinite(tl).all():
        cv2.circle(crop, tuple(np.round((tl + 0.5) * s - 0.5).astype(int)), 6, (0, 0, 255), -1)
    return eo, crop, s8(view, m), syn


def pick(rows, root, n_per_band):
    """Farthest-point sampling on (log alt, EO mean, EO std, EO edge density) inside each band."""
    out = []
    for band, n in zip(BANDS, n_per_band):
        sel = [r for r in rows if r["alt_band"] == band]
        if not sel:
            continue
        feats = []
        for r in sel:
            with rasterio.open(os.path.join(root, "eo", r["id"] + ".tif")) as ds:
                e = ds.read(1, out_shape=(256, 256)).astype(np.float32)
            v = e[e > 0]
            g = np.hypot(*np.gradient(e))[e > 0]
            feats.append([np.log(float(r["alt"])), v.mean(), v.std(), np.median(g) / (v.std() + 1e-6)])
        f = np.array(feats)
        f = (f - f.mean(0)) / (f.std(0) + 1e-9)
        chosen = [int(np.argmin(f[:, 0]))]
        while len(chosen) < min(n, len(sel)):
            d = np.min(((f[:, None, :] - f[None, chosen, :]) ** 2).sum(-1), 1)
            chosen.append(int(np.argmax(d)))
        out += sorted([sel[i] for i in chosen], key=lambda r: float(r["alt"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--twin", required=True)
    ap.add_argument("--syn", required=True)
    ap.add_argument("--meta", default=os.path.expanduser("~/SocialDivine/refdata/drone/d1/metadata.csv"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-sheet", type=int, default=5)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    meta = {r["filename"][:-4]: r for r in csv.DictReader(open(a.meta))}
    per_band = [4, 4, 4, 3]
    sheets = {"A": [], "B": []}

    tw = pick(list(csv.DictReader(open(os.path.join(a.twin, "pairs.csv")))), a.twin, per_band)
    rows = []
    for i, r in enumerate(tw, 1):
        eo, crop, view, syn = load(a.twin, r)
        real = cv2.imread(os.path.join(a.twin, "real", r["id"] + ".png"), cv2.IMREAD_UNCHANGED)
        m = meta[r["id"]]
        info = f"alt {float(r['alt']):.0f} m  yaw {float(m['yaw']):.0f}  sigma {float(r['sigma_m']):.1f} m"
        rows.append(np.hstack([
            tile(s8(real), f"A{i}  REAL drone thermal", info),
            tile(crop, "SATELLITE (north-up crop)", f"Cartosat PAN {float(r['eo_gsd_m']):.2f} m/px  {r['sat_scene_dates']}"),
            tile(view, "satellite as the drone sees it", "same pixels as the thermal frame"),
            tile(s8(syn), "GENERATED thermal", f"same pose; style donor at {float(r['tm_donor_alt']):.0f} m"),
        ]))
    sheets["A"] = rows

    sy = pick(list(csv.DictReader(open(os.path.join(a.syn, "pairs.csv")))), a.syn, per_band)
    rows = []
    for i, r in enumerate(sy, 1):
        eo, crop, view, syn = load(a.syn, r)
        info = f"{float(r['footprint_lat']):.4f}N {float(r['footprint_lon']):.4f}E  {r['split']}"
        rows.append(np.hstack([
            tile(crop, f"B{i}  SATELLITE only (no drone frame)", f"Cartosat PAN {float(r['eo_gsd_m']):.2f} m/px  {info}"),
            tile(view, "satellite as the drone would see it", f"alt {float(r['alt']):.0f} m  sigma {float(r['sigma_m']):.1f} m"),
            tile(s8(syn), "GENERATED thermal", f"style donor at {float(r['tm_donor_alt']):.0f} m  {r['polarity']}"),
        ]))
    sheets["B"] = rows

    files = []
    for k, rows in sheets.items():
        for j in range(0, len(rows), a.per_sheet):
            p = f"set{k}_{j // a.per_sheet + 1}.png"
            cv2.imwrite(os.path.join(a.out, p), np.vstack(rows[j:j + a.per_sheet]))
            files.append((k, p))
    secA = "".join(f"<img src='{p}'>" for k, p in files if k == "A")
    secB = "".join(f"<img src='{p}'>" for k, p in files if k == "B")
    page = f"""<!doctype html><html><head><meta charset="utf-8"><title>Thermal comparison sheets</title>
<style>:root{{color-scheme:dark}}body{{background:#111;color:#ddd;font:15px system-ui;margin:16px}}
img{{max-width:100%;display:block;margin:6px 0 18px}}p{{max-width:70em;color:#aaa}}</style></head><body>
<h1>Real vs generated thermal, Pokhran</h1>
<p>Orange outline = where the thermal frame lands on the satellite crop; red dot = the frame's top-left corner
(shows the heading). "Satellite as the drone sees it" is the satellite resampled through the exact pixel
correspondence that is stored with every pair, so it lines up pixel-for-pixel with the generated thermal frame.</p>
<h2>A. 15 real drone frames: real | satellite | generated at the same pose</h2>{secA}
<h2>B. 15 satellite-only locations (no drone frame): satellite | generated</h2>{secB}</body></html>"""
    open(os.path.join(a.out, "index.html"), "w").write(page)
    print("\n".join(html.escape(p) for _, p in files))


if __name__ == "__main__":
    main()
