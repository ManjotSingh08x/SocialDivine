#!/usr/bin/env python3
"""N5: DINOv3 ViT-L/16 class tokens in fp32 vs bf16 vs fp16 (does fp16 overflow? is bf16 close to fp32?)

Inputs, all 256 x 256 as in the pipeline:
  queries  the north-up previews of the 440 held-out frames (sd.query.prepare)
  tiles    a fixed random sample of the deployed tiles (preprocess/tiles.npy), rendered as build.py does
  random   uniform noise images (what the latency sweep fed the encoder)
For each precision: share of non-finite class tokens, and cosine to the fp32 token (finite rows only).

    python3 3-3_text_dino_precision.py DATASET OUT_DIR [--tiles 500] [--random 20]   (env SD_MAP, SD_MODELS, SD_PREPROCESS)
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))  # repo root
WORK = os.environ.get("FI_WORK", os.path.join(ROOT, "refdata", "final_ironing"))  # data + results (git-ignored)
sys.path.insert(0, os.path.join(ROOT, "submission", "code"))
from sd import settings  # noqa: E402
from sd.mapsrc import MapSet, load_index  # noqa: E402
from sd.models import DinoEncoder  # noqa: E402
from sd.query import prepare  # noqa: E402

DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}


@torch.inference_mode()
def cls_tokens(enc, u8, batch=16):
    """Same maths as DinoEncoder.__call__, without its non-finite guard (we want to count them)."""
    out = []
    for i in range(0, len(u8), batch):
        x = torch.from_numpy(np.ascontiguousarray(u8[i:i + batch])).to(enc.device).float().div_(255)
        x = x.unsqueeze(1).expand(-1, 3, -1, -1)
        x = ((x - enc.mean) / enc.std).to(enc.dtype)
        out.append(enc.model(pixel_values=x).last_hidden_state[:, 0].float().cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("out")
    ap.add_argument("--tiles", type=int, default=500)
    ap.add_argument("--random", type=int, default=20)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    with open(os.path.join(a.dataset, "metadata.csv"), newline="") as f:
        rows = list(csv.DictReader(f))
    q = np.stack([prepare({k: v for k, v in r.items() if "gtruth" not in k},
                          os.path.join(a.dataset, "images", r["filename"]))["preview"] for r in rows])
    tiles = np.load(os.path.join(os.environ["SD_PREPROCESS"], "tiles.npy"))
    pick = np.random.default_rng(0).choice(len(tiles), min(a.tiles, len(tiles)), replace=False)
    maps = MapSet.from_index(load_index())
    t = np.stack([np.rint(np.clip(maps.render(la, lo, g, settings.TILE_PX, settings.TILE_PX)[0], 0, 1) * 255)
                  .astype(np.uint8) for g, la, lo, _ in tiles[pick]])
    r = np.random.default_rng(1).integers(0, 256, (a.random, settings.TILE_PX, settings.TILE_PX), dtype=np.uint8)
    groups = {"queries": q, "tiles": t, "random": r}

    toks = {}
    for name, dt in DTYPES.items():
        enc = DinoEncoder(dtype=dt)
        toks[name] = {g: cls_tokens(enc, x) for g, x in groups.items()}
        del enc
        torch.cuda.empty_cache()
        print(f"{name} done", flush=True)

    res, L = {}, ["# N5: DINOv3 ViT-L/16 class token by precision (RTX 3050 GPU)", "",
                  "| input | n | precision | non-finite tokens | cosine to fp32: min | median |", "|---|---|---|---|---|---|"]
    for g in groups:
        ref = toks["fp32"][g]
        for name in DTYPES:
            x = toks[name][g]
            fin = np.isfinite(x).all(1) & np.isfinite(ref).all(1)
            cos = (x[fin] * ref[fin]).sum(1) / (np.linalg.norm(x[fin], axis=1) * np.linalg.norm(ref[fin], axis=1))
            nf = int((~np.isfinite(x).all(1)).sum())
            res[f"{g}/{name}"] = {"n": len(x), "nonfinite": nf,
                                  "cos_min": float(cos.min()) if len(cos) else None,
                                  "cos_median": float(np.median(cos)) if len(cos) else None,
                                  "max_abs_token": float(np.nanmax(np.abs(np.where(np.isfinite(x), x, np.nan))))}
            L.append(f"| {g} | {len(x)} | {name} | {nf} ({100 * nf / len(x):.1f} %) | "
                     + (f"{cos.min():.5f} | {np.median(cos):.5f} |" if len(cos) else "- | - |"))
    with open(os.path.join(a.out, "precision.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    with open(os.path.join(a.out, "precision.json"), "w") as f:
        json.dump(res, f, indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()
