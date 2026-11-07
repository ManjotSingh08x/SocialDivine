#!/usr/bin/env python3
"""DINOv3 precision probe: query CLS tokens in fp32 vs bf16 vs fp16 (non-finite rate, cosine to fp32, time).

    SD_MODELS=... SD_MAP=... python3 dino_precision.py DATASET_DIR [--n 440] [--out dino_precision.csv]

Uses the solution's query previews (sd.query.prepare) and DinoEncoder's preprocessing, one query at a time as in
serve. fp16 non-finite tokens are counted, not raised. Writes one row per query and prints a summary.
"""
import argparse
import csv
import os
import statistics
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code"))
from sd.models import DinoEncoder  # noqa: E402
from sd.query import prepare  # noqa: E402


def embed(enc, tile_u8, torch):
    with torch.inference_mode():
        x = torch.from_numpy(np.ascontiguousarray(tile_u8)).to(enc.device)[None]
        x = x.float().div_(255).unsqueeze(1).expand(-1, 3, -1, -1)
        x = ((x - enc.mean) / enc.std).to(enc.dtype)
        cls = enc.model(pixel_values=x).last_hidden_state[:, 0].float()
        if enc.device.type == "cuda":
            torch.cuda.synchronize()
    v = cls[0].cpu().numpy()
    return v / np.linalg.norm(v) if np.isfinite(v).all() else None


def main():
    import torch
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dataset")
    ap.add_argument("--n", type=int, default=440)
    ap.add_argument("--out", default="dino_precision.csv")
    a = ap.parse_args()
    meta = os.path.join(a.dataset, "metadata.csv")
    rows = list(csv.DictReader(open(meta)))[: a.n]
    previews = [prepare(r, os.path.join(a.dataset, "images", r["filename"]))["preview"] for r in rows]
    toks, times = {}, {}
    for name, dt in (("fp32", torch.float32), ("bf16", torch.bfloat16), ("fp16", torch.float16)):
        enc = DinoEncoder(dtype=dt)
        embed(enc, previews[0], torch)  # warm-up
        t, out = [], []
        for p in previews:
            t0 = time.perf_counter(); out.append(embed(enc, p, torch)); t.append(time.perf_counter() - t0)
        toks[name], times[name] = out, t
        del enc
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    res = []
    for i, r in enumerate(rows):
        row = {"filename": r["filename"]}
        for name in ("bf16", "fp16"):
            v, ref = toks[name][i], toks["fp32"][i]
            row[f"cos_{name}"] = "" if v is None or ref is None else round(float(v @ ref), 6)
        res.append(row)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(res[0])); w.writeheader(); w.writerows(res)
    print(f"{len(rows)} queries -> {a.out}")
    for name in ("fp32", "bf16", "fp16"):
        bad = sum(v is None for v in toks[name])
        cos = [x[f"cos_{name}"] for x in res if name != "fp32" and x[f"cos_{name}"] != ""]
        cs = f"cos to fp32 min {min(cos):.5f} median {statistics.median(cos):.6f}" if cos else ""
        print(f"{name}: non-finite {bad}/{len(rows)}  {cs}  time median {1000 * statistics.median(times[name]):.1f} ms")


if __name__ == "__main__":
    main()
