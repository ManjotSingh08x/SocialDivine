"""Raw-DN (uint16) average-decimated copies of every Cartosat scene, so renders from high altitude do not
read every native pixel. Written next to nothing in refdata: <out>/<product_id>_x<f>.tif, same CRS,
transform scaled by f, nodata pixels excluded from the average (block valid if >= 50 % valid)."""
import argparse, csv, os, sys
from multiprocessing import Pool
import numpy as np, rasterio
from rasterio.windows import Window

def build(args):
    src, dst, f = args
    if os.path.exists(dst):
        return dst
    with rasterio.open(src) as ds:
        nod = ds.nodata if ds.nodata is not None else 0
        W, H = ds.width // f, ds.height // f
        prof = dict(driver="GTiff", width=W, height=H, count=1, dtype="uint16", crs=ds.crs, nodata=0,
                    transform=ds.transform * ds.transform.scale(f, f), tiled=True, compress="deflate", predictor=2)
        tmp = dst + ".part"
        with rasterio.open(tmp, "w", **prof) as out:
            step = max(1, 4096 // f) * f
            for r0 in range(0, H * f, step):
                rows = min(step, H * f - r0)
                a = ds.read(1, window=Window(0, r0, W * f, rows)).astype(np.float32)
                v = (a != nod).astype(np.float32)
                a = a.reshape(rows // f, f, W, f).sum((1, 3))
                v = v.reshape(rows // f, f, W, f).sum((1, 3))
                o = np.where(v >= 0.5 * f * f, np.rint(a / np.maximum(v, 1)), 0).astype(np.uint16)
                out.write(o, 1, window=Window(0, r0 // f, W, rows // f))
        os.replace(tmp, dst)
    return dst

if __name__ == "__main__":
    root, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    jobs = []
    for r in csv.DictReader(open(os.path.join(root, "scenes_index.csv"))):
        src = os.path.join(root, r["folder"], r["product_id"], "BAND.tif")
        jobs.append((src, os.path.join(out, f"{r['product_id']}_x4.tif"), 4))
    with Pool(4) as p:
        for d in p.imap_unordered(build, jobs):
            print(d, flush=True)
    # x16 from x4 (cheap)
    jobs = [(j[1], j[1].replace("_x4.tif", "_x16.tif"), 4) for j in jobs]
    with Pool(4) as p:
        for d in p.imap_unordered(build, jobs):
            print(d, flush=True)
