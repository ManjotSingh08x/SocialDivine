#!/usr/bin/env python3
"""Mean query descriptor of the tuning frames: the centring constant for the retrieval encoder.

    SD_MODELS=<models> python3 tools/query_mean.py DATASET OUT_JSON --frames TUNE.txt [--encoder caevl] [--weights W]

DATASET holds images/ and metadata.csv. --frames lists the tuning frames (one filename or frame stem per line); only
those are read, so the mean never sees an evaluated frame (SPEC section 6). The solution's own query preparation
and encoder (query=True, preview validity mask) are used, exactly as serve encodes a query.

Output: the JSON read by sd/centring.load_thermal_mean, with "encoder" set so a DINOv3 mean can never centre CAEVL
queries (both are 1024-d). Default OUT for CAEVL: code/sd/caevl_query_mean.json (settings.CAEVL_QUERY_MEAN).
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code"))
from sd import centring, settings  # noqa: E402
from sd.models import make_encoder, seed_all  # noqa: E402
from sd.query import prepare  # noqa: E402


def read_frames(path):
    with open(path) as f:
        names = [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]
    return {os.path.splitext(os.path.basename(n))[0] for n in names}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset")
    ap.add_argument("out")
    ap.add_argument("--frames", required=True, help="tuning frames (filenames or stems), one per line")
    ap.add_argument("--encoder", default=None, help="default: settings.RETRIEVAL_ENCODER")
    ap.add_argument("--weights", default=None, help="CAEVL/MixVPR checkpoint (default settings.CAEVL_WEIGHTS / MIXVPR_WEIGHTS)")
    a = ap.parse_args()
    kind = a.encoder or settings.RETRIEVAL_ENCODER
    seed_all(settings.SEED)
    enc = make_encoder(kind, weights=a.weights) if (kind in ("caevl", "mixvpr") and a.weights) else make_encoder(kind)
    default_weights = {
        "caevl": settings.CAEVL_WEIGHTS,
        "mixvpr": settings.MIXVPR_WEIGHTS,
    }.get(kind, settings.DINOV3_DIR)
    weights_path = a.weights or default_weights
    weights_sha256 = centring.file_sha256(weights_path) if (weights_path and os.path.isfile(weights_path)) else None
    want = read_frames(a.frames)
    rows = [r for r in csv.DictReader(open(os.path.join(a.dataset, "metadata.csv"), newline=""))
            if os.path.splitext(r["filename"])[0] in want]
    missing = want - {os.path.splitext(r["filename"])[0] for r in rows}
    if missing:
        raise SystemExit(f"{len(missing)} tuning frames not in {a.dataset}/metadata.csv, e.g. {sorted(missing)[:3]}")
    toks = []
    for r in rows:
        meta = {k: v for k, v in r.items() if "gtruth" not in k}
        q = prepare(meta, os.path.join(a.dataset, "images", r["filename"]))
        toks.append(np.asarray(enc(q["preview"], q["preview_valid"], query=True), np.float32)[0])
    mu = np.mean(np.stack(toks), axis=0)
    out = {
        "what": f"mean {kind} query descriptor (L2-normalised, as the encoder returns it) of the query previews of "
                f"the {len(toks)} tuning frames listed in {os.path.basename(a.frames)}; subtracted from every query "
                "descriptor before the cosine (sd/centring.py)",
        "encoder": kind, "frames": len(toks), "frames_file": os.path.basename(a.frames),
        "weights": weights_path,
        "weights_sha256": weights_sha256,
        "computed_on": "submission/tools/query_mean.py",
        "dim": int(mu.shape[0]), "mean": [float(v) for v in mu],
    }
    with open(a.out, "w") as f:
        json.dump(out, f)
    print(f"{kind}: {len(toks)} frames, |mean| {np.linalg.norm(mu):.4f} -> {a.out}")


if __name__ == "__main__":
    main()
