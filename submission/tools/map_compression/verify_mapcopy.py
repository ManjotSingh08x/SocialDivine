"""Full-map lossless check of sd.build.copy_rasters: copy every Cartosat scene, then compare EVERY pixel, the
transform, CRS and nodata against the original, and time random 1024x1024 window reads from both (decode cost).

python verify_mapcopy.py RAW_DIR OUT_DIR CODE_DIR
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, sys.argv[3])
import rasterio  # noqa: E402
from rasterio.windows import Window  # noqa: E402

from sd import build  # noqa: E402



def main():
    raw, out = sys.argv[1], sys.argv[2]
    t = time.time()
    build.copy_rasters(raw, out, log=print)
    print(f"copy total {time.time() - t:.0f} s", flush=True)
    tot_a = tot_b = 0
    rng = np.random.default_rng(0)
    for rel in build.find_maps(raw):
        a_p, b_p = os.path.join(raw, rel), os.path.join(out, os.path.splitext(rel)[0] + ".tif")
        sa, sb = os.path.getsize(a_p), os.path.getsize(b_p)
        tot_a += sa
        tot_b += sb
        diff = 0
        with rasterio.open(a_p) as A, rasterio.open(b_p) as B:
            assert A.shape == B.shape and A.count == B.count and A.dtypes == B.dtypes
            assert A.transform == B.transform and A.crs == B.crs and A.nodata == B.nodata
            for r in range(0, A.height, 4096):
                w = Window(0, r, A.width, min(4096, A.height - r))
                diff += int(np.count_nonzero(A.read(window=w) != B.read(window=w)))
            ta = tb = 0.0
            for _ in range(20):
                c, rr = int(rng.integers(0, A.width - 1024)), int(rng.integers(0, A.height - 1024))
                w = Window(c, rr, 1024, 1024)
                t0 = time.perf_counter(); A.read(1, window=w); ta += time.perf_counter() - t0
                t0 = time.perf_counter(); B.read(1, window=w); tb += time.perf_counter() - t0
        print(f"{rel}: {A.width}x{A.height} {sa / 2**30:.2f} -> {sb / 2**30:.2f} GiB ({sa / sb:.2f}x), differing pixels "
              f"{diff}, 1024px window read {1e3 * ta / 20:.1f} ms raw vs {1e3 * tb / 20:.1f} ms compressed", flush=True)
    print(f"TOTAL {tot_a / 2**30:.1f} -> {tot_b / 2**30:.1f} GiB ({tot_a / tot_b:.2f}x)")


if __name__ == "__main__":
    main()
