#!/usr/bin/env python3
"""torch.compile of XoFTR's static part across the REAL input sizes of the dev set: does a new size recompile?

    SD_MAP=... SD_MODELS=... SD_PREPROCESS=... python3 4-2_table_6_compile_shapes.py DEV_METADATA_DIR [--n 60] [--bf16] [--backend inductor]

The query and crop sizes are computed with the solution's own sizing code (localise.localise), padded to multiples
of 8 like XoFTRMatcher._tensor (500 dev frames give ~270 distinct pairs). Compiles once (dynamic=True), then feeds
--n distinct sizes, each for the first time, and reports the first call (compile) and the slowest later first
call. A later call far above the median would be a recompile inside a timed image.
"""
import argparse
import csv
import math
import os
import random
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.environ.get("SD_CODE") or os.path.join(HERE, "..", "..", "code")))
from sd import settings  # noqa: E402
from sd.query import prepare  # noqa: E402


def real_shapes(ds):
    tiles = np.load(os.path.join(settings.PREPROCESS_DIR, "tiles.npy"))
    levels = sorted(set(float(g) for g in tiles[:, 0]))
    pad = lambda v: -(-v // 8) * 8  # noqa: E731
    mp = os.path.join(ds, "metadata.csv")
    rows = list(csv.DictReader(open(mp if os.path.isfile(mp) else os.path.join(ds, "images", "metadata.csv"))))
    out = []
    for r in rows:
        q = prepare(r, os.path.join(ds, "images", r["filename"]))
        g = min(levels, key=lambda L: abs(math.log(q["preview_gsd"] / L)))
        qi = q["info"]; ho, wo = qi["shape"]
        m = settings.CROP_MARGIN_TILES * settings.TILE_PX * g
        wc_m, hc_m = wo * qi["gsd"] + 2 * m, ho * qi["gsd"] + 2 * m
        g_m = max(qi["gsd"] / settings.MATCH_UPSAMPLE, max(wc_m, hc_m) / settings.MATCH_LONG_SIDE)
        out.append(((pad(max(16, round(ho * qi["gsd"] / g_m))), pad(max(16, round(wo * qi["gsd"] / g_m)))),
                    (pad(round(hc_m / g_m)), pad(round(wc_m / g_m)))))
    return out, len(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--backend", default="inductor")
    a = ap.parse_args()
    shapes, nframes = real_shapes(a.dataset)
    uniq = list(dict.fromkeys(shapes))
    print(f"{nframes} frames -> {len(uniq)} distinct (query, crop) sizes; query H {min(s[0][0] for s in uniq)}-"
          f"{max(s[0][0] for s in uniq)}, crop H {min(s[1][0] for s in uniq)}-{max(s[1][0] for s in uniq)}", flush=True)
    random.Random(0).shuffle(uniq)
    uniq = uniq[: a.n]
    from torch._dynamo.utils import counters
    from sd.models import XoFTRMatcher

    settings.XOFTR_BACKEND = "torch"
    m = XoFTRMatcher().model
    m.backbone = torch.compile(m.backbone, backend=a.backend, dynamic=True)
    m.loftr_coarse = torch.compile(m.loftr_coarse, backend=a.backend, dynamic=True)
    firsts = []
    for (h0, w0), (h1, w1) in uniq:
        b = {"image0": torch.rand(1, 1, h0, w0, device="cuda"), "image1": torch.rand(1, 1, h1, w1, device="cuda")}
        torch.cuda.synchronize()
        t = time.perf_counter()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.bf16):
            m(b)
        torch.cuda.synchronize()
        firsts.append(time.perf_counter() - t)
        print(f"  {h0}x{w0} | {h1}x{w1}: {firsts[-1] * 1000:.0f} ms", flush=True)
    later = firsts[1:]
    print(f"\n{a.backend}{' + bf16' if a.bf16 else ''} on {torch.cuda.get_device_name(0)}: {len(uniq)} new sizes")
    print(f"  first call (compile): {firsts[0]:.1f} s | later first calls: median {np.median(later) * 1000:.0f} ms, "
          f"max {max(later) * 1000:.0f} ms, > 3x median: {sum(x > 3 * np.median(later) for x in later)}")
    print(f"  dynamo: {dict(counters['stats'])}")


if __name__ == "__main__":
    main()
