"""Independent check that thermal/<id>.png and eo/<id>.tif are pixel-aligned through corr/<id>.npy.

Warps the EO crop into the thermal camera with corr, then measures the residual shift between that warp
and the synthetic thermal frame by doubled-angle orientation phase correlation (polarity invariant).
Also re-projects the thermal centre pixel through the GeoTIFF transform and compares it with the footprint
centre in pairs.csv. Prints per-band medians and the worst cases.
"""
import csv, os, sys
import cv2, numpy as np, rasterio
from pyproj import Transformer
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from st.core import haversine_m  # noqa


def orient(img):
    img = cv2.GaussianBlur(img, (0, 0), 1.5)
    z = (cv2.Sobel(img, cv2.CV_32F, 1, 0) + 1j * cv2.Sobel(img, cv2.CV_32F, 0, 1)) ** 2
    return z / (np.abs(z) ** 0.5 + 1e-6)


def shift(a, b, m):
    c = np.abs(np.fft.fftshift(np.fft.ifft2(np.fft.fft2(orient(a) * m) * np.conj(np.fft.fft2(orient(b) * m)))))
    iy, ix = np.unravel_index(np.argmax(c), c.shape)
    return ix - c.shape[1] // 2, iy - c.shape[0] // 2, c.max() / (np.median(c) + 1e-9)


root = sys.argv[1]
rows = list(csv.DictReader(open(os.path.join(root, "pairs.csv"))))
res = []
for r in rows:
    t = cv2.imread(os.path.join(root, "thermal", r["id"] + ".png"), cv2.IMREAD_UNCHANGED).astype(np.float32)
    corr = np.load(os.path.join(root, "corr", r["id"] + ".npy"))
    with rasterio.open(os.path.join(root, "eo", r["id"] + ".tif")) as ds:
        eo = ds.read(1).astype(np.float32)
        h, w = corr.shape[:2]
        c, rr = corr[h // 2, w // 2]
        x, y = ds.transform * (c + 0.5, rr + 0.5)
        lon, lat = Transformer.from_crs(ds.crs, "EPSG:4326", always_xy=True).transform(x, y)
    centre_err = float(haversine_m(lat, lon, float(r["footprint_lat"]), float(r["footprint_lon"])))
    m = np.isfinite(corr).all(-1)
    warp = cv2.remap(eo, np.nan_to_num(corr[..., 0], nan=-1), np.nan_to_num(corr[..., 1], nan=-1), cv2.INTER_LINEAR)
    m &= warp > 0
    tz = (t - t[m].mean()) / t[m].std() * m
    wz = (warp - warp[m].mean()) / (warp[m].std() + 1e-6) * m
    dx, dy, pk = shift(tz, wz, m.astype(np.float32))
    res.append((r["alt_band"], np.hypot(dx, dy), pk, centre_err, r["id"]))
for band in sorted({x[0] for x in res}):
    s = [x for x in res if x[0] == band]
    print(f"{band:>10} n={len(s):4d}  shift px: median {np.median([x[1] for x in s]):.2f}  "
          f"share 0 px {np.mean([x[1] == 0 for x in s]):.0%}  <=1 px {np.mean([x[1] <= 1.5 for x in s]):.0%}  "
          f"centre reproj err m: max {max(x[3] for x in s):.3f}")
bad = sorted(res, key=lambda x: -x[1])[:5]
print("largest shifts (id, px, peak):", [(x[4], round(float(x[1]), 1), round(float(x[2]), 1)) for x in bad])
