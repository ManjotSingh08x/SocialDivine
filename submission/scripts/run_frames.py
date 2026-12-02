"""Run the production Localiser on a dataset (images/ + metadata.csv) and score each answer with the competition rule.
One JSON line per frame (resumable). Env: SD_CODE (code dir), SD_MAP / SD_MODELS / SD_PREPROCESS / SD_XOFTR_REPO.

python run_frames.py DATASET OUT.jsonl [limit] [--set NAME=PYVALUE ...]
"""
import ast
import csv
import json
import math
import os
import sys
import time

args = [a for a in sys.argv[1:] if not a.startswith("--set")]
sets = [sys.argv[i + 1] for i, a in enumerate(sys.argv) if a == "--set"]
args = [a for a in args if a not in sets]
ds, out = args[0], args[1]
limit = int(args[2]) if len(args) > 2 else 10 ** 9
sys.path.insert(0, os.path.expanduser(os.environ.get("SD_CODE", "~/SocialDivine-disk/submission/code")))
from sd import settings  # noqa: E402

for kv in sets:
    k, v = kv.split("=", 1)
    setattr(settings, k, ast.literal_eval(v))
from sd.localise import Localiser  # noqa: E402


def hav(a, b, c, d):
    R = 6371008.8
    p1, p2 = math.radians(a), math.radians(c)
    dp, dl = p2 - p1, math.radians(d - b)
    return 2 * R * math.asin(math.sqrt(math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2))


def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, float) and o != o:
        return None
    if hasattr(o, "item"):
        return o.item()
    return o


loc = Localiser()
rows = list(csv.DictReader(open(os.path.join(ds, "metadata.csv"))))[:limit]
done = set()
if os.path.exists(out):
    done = {json.loads(l)["frame"] for l in open(out)}
with open(out, "a") as fo:
    for i, m in enumerate(rows):
        f = m["filename"]
        if f in done:
            continue
        t0 = time.time()
        st, lat, lon, conf, info = loc.localise(os.path.join(ds, "images", f), m, t0)
        dt = time.time() - t0
        alt = float(m["alt"])
        sig = math.sqrt(64 + (3 * max(alt, 100) / float(m["cam_fx"])) ** 2)
        e = hav(lat, lon, float(m["lat_gtruth"]), float(m["lon_gtruth"])) if st == "match" else None
        es = None if e is None else e / sig
        pts = 0 if es is None else (10 if es <= 1 else 6 if es <= 2 else 3 if es <= 4 else 0 if es <= 8 else -20)
        info.pop("tl", None)
        rec = {"frame": f, "alt": alt, "status": st, "pts": pts, "err_m": e, "err_sigma": es, "t": round(dt, 2),
               "by": info.get("by"), "info": clean(info)}
        fo.write(json.dumps(rec) + "\n")
        fo.flush()
        print(f"{i:4d} {f[:12]} alt {alt:6.0f} {st:8s} pts {pts:4d} by {info.get('by')} t {dt:5.1f}s", flush=True)
