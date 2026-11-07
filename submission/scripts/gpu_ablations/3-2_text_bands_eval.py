#!/usr/bin/env python3
"""Rank the right tile for the 440 held-out queries with each band variant's tile tokens (from 3-2_text_tile_bands.py).

    python3 3-2_text_bands_eval.py BANDS_DIR EMB_HELDOUT.npz EMB_TUNE.npz OUT_DIR
Writes OUT_DIR/bands.md, bands.json, bands_frames.csv. Uncentred = as deployed; centred = thermal mean from the
60 tuning frames, satellite mean per level from that variant's own tokens (4-4_table_8_descriptor_centring.py recipe).
"""
import csv
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from sibling import load  # noqa: E402
centring = load("4-4_table_8_descriptor_centring.py", "centring")
VARIANTS = load("3-2_text_tile_bands.py", "bands").VARIANTS

LABEL = {"grey_rgb": "grey = mean(R,G,B) (deployed)", "rgb": "RGB colour", "b456": "bands 4,5,6 colour",
         "nir": "band 4 (NIR?) grey", "pan_like": "grey = mean(R,G,B,band 4)"}


def sign_p(win, loss):
    n, k = win + loss, min(win, loss)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


def main():
    bdir, emb_p, tune_p, out = sys.argv[1:5]
    os.makedirs(out, exist_ok=True)
    emb = np.load(emb_p, allow_pickle=True)
    tune = np.load(tune_p, allow_pickle=True)
    tiles, _ = centring.load_index()
    levels = sorted(set(float(g) for g in tiles[:, 0]))
    thermal = tune["qt"].mean(0)
    res, R = {}, {}
    for name in VARIANTS:
        p = os.path.join(bdir, f"tokens_{name}.npy")
        if not os.path.isfile(p):
            continue
        tok = np.load(p).astype(np.float32)
        sat = {g: tok[np.isclose(tiles[:, 0], g)].mean(0) for g in levels}
        R[(name, "uncentred")] = centring.ranks(emb, tok, tiles)
        R[(name, "centred")] = centring.ranks(emb, tok, tiles, thermal, lambda g: sat[g])
    alt = emb["alt"]
    bands = {"<150 m": alt < 150, "150-300 m": (alt >= 150) & (alt < 300), ">=300 m": alt >= 300}
    ks = (1, 8, 12, 32)
    L = [f"# Satellite bands for the retrieval tiles ({len(alt)} held-out frames, RTX 3050 GPU)", "",
         "Same tiles, queries and search disc as the deployed pipeline; only the tile rendering changes.", "",
         "| tiles | cosine | " + " | ".join(f"R@{k}" for k in ks) + " | median rank | R@8 <150 m | R@8 150-300 m | R@8 >=300 m "
         "| vs deployed grey, same cosine: top-8 gained / lost (sign p) |",
         "|---|---|" + "---|" * (len(ks) + 5)]
    for (name, mode), r in R.items():
        base = R[("grey_rgb", mode)]
        gain, loss = int(((r <= 8) & (base > 8)).sum()), int(((r > 8) & (base <= 8)).sum())
        res[f"{name}/{mode}"] = {"recall": {k: float((r <= k).mean()) for k in ks}, "median_rank": float(np.median(r)),
                                 "recall8_by_band": {b: float((r[s] <= 8).mean()) for b, s in bands.items()},
                                 "gain": gain, "loss": loss, "sign_p": sign_p(gain, loss)}
        cmp = "reference" if name == "grey_rgb" else f"{gain} / {loss} (p = {sign_p(gain, loss):.2g})"
        L.append(f"| {LABEL[name]} | {mode} | " + " | ".join(f"{100 * (r <= k).mean():.1f}" for k in ks)
                 + f" | {np.median(r):g} | " + " | ".join(f"{100 * (r[s] <= 8).mean():.1f}" for s in bands.values())
                 + f" | {cmp} |")
    with open(os.path.join(out, "bands.md"), "w") as f:
        f.write("\n".join(L) + "\n")
    with open(os.path.join(out, "bands.json"), "w") as f:
        json.dump(res, f, indent=1)
    with open(os.path.join(out, "bands_frames.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["filename", "alt"] + [f"{n}/{m}" for n, m in R])
        for i in range(len(alt)):
            w.writerow([emb["filename"][i], alt[i]] + [int(r[i]) for r in R.values()])
    print("\n".join(L))


if __name__ == "__main__":
    main()
