#!/usr/bin/env python3
"""Mean query descriptor of a set of frames (the centring constant code/sd/thermal_mean.json).

    SD_MODELS=<models dir> python3 thermal_mean.py DATASET OUT_JSON [--compare EXISTING_JSON]

DATASET holds images/ and metadata.csv (the 60 tuning frames). Uses the solution's own query preparation and
DinoEncoder (query=True), so the fine-tuned preprocessing applies when <models>/dinov3/finetune.json exists.
--compare prints the cosine to another thermal_mean.json (to check that DATASET is the tuning set).
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "code"))
from sd import settings  # noqa: E402
from sd.models import DinoEncoder, seed_all  # noqa: E402
from sd.query import prepare  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset")
    ap.add_argument("out")
    ap.add_argument("--compare")
    a = ap.parse_args()
    seed_all(settings.SEED)
    enc = DinoEncoder()
    rows = list(csv.DictReader(open(os.path.join(a.dataset, "metadata.csv"), newline="")))
    toks = []
    for r in rows:
        meta = {k: v for k, v in r.items() if "gtruth" not in k}
        q = prepare(meta, os.path.join(a.dataset, "images", r["filename"]))
        toks.append(enc(q["preview"], query=True)[0])
    mu = np.mean(np.stack(toks), axis=0)
    ft = enc.ft is not None
    out = {
        "what": ("mean fine-tuned DINOv3 (LoRA merged, finetune.json preprocessing)" if ft else
                 "mean DINOv3 ViT-L/16 (LVD-1689M)") + " CLS token (L2-normalised, as DinoEncoder returns it) of "
                "the query previews of the 60 tuning frames; subtracted from every query descriptor before the "
                "cosine (sd/centring.py)",
        "frames": len(toks), "encoder_dtype": str(enc.dtype).replace("torch.", ""),
        "computed_on": "Jetson Orin NX, submission/scripts/ft_e2e/thermal_mean.py",
        "dim": int(mu.shape[0]), "mean": [float(v) for v in mu],
    }
    with open(a.out, "w") as f:
        json.dump(out, f)
    print(f"{len(toks)} frames, finetuned={ft}, |mean| {np.linalg.norm(mu):.4f} -> {a.out}")
    if a.compare:
        ref = np.array(json.load(open(a.compare))["mean"], np.float32)
        cos = float(mu @ ref / (np.linalg.norm(mu) * np.linalg.norm(ref)))
        print(f"cosine to {a.compare}: {cos:.6f}")


if __name__ == "__main__":
    main()
