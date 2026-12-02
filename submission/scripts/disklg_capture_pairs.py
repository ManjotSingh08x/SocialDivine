"""Capture real (query, satellite crop) pairs exactly as the pipeline hands them to MATCHER2, for parity tests.

SD_MAP=... SD_MODELS=... SD_PREPROCESS=... SD_MATCHER2=disk_lg python capture_pairs.py DATASET OUT.npz [n_frames] [per_frame]
"""
import csv
import os
import sys
import time

import numpy as np

code = os.path.expanduser("~/SocialDivine-disk/submission/code")
sys.path.insert(0, code)
from sd import settings  # noqa: E402
from sd.localise import Localiser  # noqa: E402
from sd import disklg  # noqa: E402

ds, out = sys.argv[1], sys.argv[2]
nf = int(sys.argv[3]) if len(sys.argv) > 3 else 8
per = int(sys.argv[4]) if len(sys.argv) > 4 else 3
settings.DEADLINE_S = 1e9
rows = list(csv.DictReader(open(os.path.join(ds, "metadata.csv"))))
step = max(1, len(rows) // nf)
rows = rows[::step][:nf]
loc = Localiser()
pairs = []
orig = disklg.DiskLG.__call__
count = {"n": 0}


def cap(self, a, ma, b, mb):
    if count["n"] < per:
        pairs.append((a.copy(), ma.copy(), b.copy(), mb.copy()))
    count["n"] += 1
    return orig(self, a, ma, b, mb)


disklg.DiskLG.__call__ = cap
for r in rows:
    count["n"] = 0
    img = os.path.join(ds, "images", r.get("image_name") or r.get("filename") or r[list(r)[0]])
    t = time.time()
    st = loc.localise(img, r)
    print(os.path.basename(img), st[0], round(time.time() - t, 1), "s", flush=True)
np.savez_compressed(out, **{f"{k}_{i}": v for i, p in enumerate(pairs) for k, v in zip(("q", "qm", "s", "sm"), p)},
                    n=len(pairs))
print("pairs", len(pairs), "->", out)
