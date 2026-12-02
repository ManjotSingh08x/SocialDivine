"""Lossless copy of one Cartosat BAND.tif: tiled 256, DEFLATE, horizontal predictor (same pixels, georef, nodata)."""
import sys, time, rasterio
from rasterio.windows import Window
src, dst = sys.argv[1], sys.argv[2]
t = time.time()
with rasterio.open(src) as s:
    p = s.profile.copy(); p.update(tiled=True, blockxsize=256, blockysize=256, compress="deflate", predictor=2, zlevel=6, BIGTIFF="YES")
    with rasterio.open(dst, "w", **p) as d:
        for r in range(0, s.height, 4096):
            w = Window(0, r, s.width, min(4096, s.height - r)); d.write(s.read(window=w), window=w)
print("done", src, round(time.time() - t), "s", flush=True)
