"""Paired comparison of two evaluation runs (CONTRACTS.md section 8).

usage: compare.py A_DIR B_DIR [--out PATH]

A_DIR / B_DIR are results/<split>/<pipeline_id> directories holding frames.csv. Delta = B - A in hit fractions.
Paired bootstrap over frames present in both (10 000 resamples, numpy default_rng seed 0). gained / lost are the
frames that hit@16 newly by B / lost relative to A.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from typing import Dict, List, Optional

import numpy as np

HIT_KS = (1, 4, 8, 16)
RESAMPLES = 10000
SEED = 0


def load_hits(run_dir: str) -> Dict[str, Dict[int, int]]:
    """frame_id -> {K: 0/1} for K in HIT_KS, from frames.csv."""
    path = os.path.join(run_dir, "frames.csv")
    out: Dict[str, Dict[int, int]] = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            out[r["frame_id"]] = {k: int(float(r[f"hit_at_{k}"])) for k in HIT_KS}
    return out


def compare_runs(a_dir: str, b_dir: str, resamples: int = RESAMPLES, seed: int = SEED) -> dict:
    a_name = os.path.basename(os.path.normpath(a_dir))
    b_name = os.path.basename(os.path.normpath(b_dir))
    split = os.path.basename(os.path.dirname(os.path.normpath(a_dir)))
    a = load_hits(a_dir)
    b = load_hits(b_dir)
    common = sorted(set(a) & set(b))
    n = len(common)
    if n == 0:
        raise ValueError(f"no frames in common between {a_dir} and {b_dir}")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(resamples, n))          # same resamples for every K (paired)
    delta: Dict[str, dict] = {}
    for k in HIT_KS:
        A = np.array([a[f][k] for f in common], np.float64)
        B = np.array([b[f][k] for f in common], np.float64)
        d = B - A
        boots = d[idx].mean(axis=1)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        delta[str(k)] = {"delta": float(d.mean()), "ci95": [float(lo), float(hi)]}
    A16 = np.array([a[f][16] for f in common])
    B16 = np.array([b[f][16] for f in common])
    gained = [f for f, x, y in zip(common, A16, B16) if x == 0 and y == 1]
    lost = [f for f, x, y in zip(common, A16, B16) if x == 1 and y == 0]
    return {
        "a": a_name, "b": b_name, "split": split, "n_frames": n,
        "resamples": resamples, "seed": seed,
        "delta": delta,
        "gained": gained, "lost": lost,
        "n_gained": len(gained), "n_lost": len(lost),
    }


def default_out(a_dir: str, b_dir: str) -> str:
    a_name = os.path.basename(os.path.normpath(a_dir))
    b_name = os.path.basename(os.path.normpath(b_dir))
    parent = os.path.dirname(os.path.normpath(a_dir))       # results/<split>
    return os.path.join(parent, f"compare_{a_name}__{b_name}.json")


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a_dir")
    ap.add_argument("b_dir")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)
    res = compare_runs(args.a_dir, args.b_dir)
    out = args.out or default_out(args.a_dir, args.b_dir)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as f:
        json.dump(res, f, indent=1, sort_keys=True)
        f.write("\n")
    d16 = res["delta"]["16"]
    print(f"{res['b']} - {res['a']} [{res['split']}, n={res['n_frames']}]: "
          f"d hit@16={d16['delta']:+.3f} CI95 [{d16['ci95'][0]:+.3f}, {d16['ci95'][1]:+.3f}] "
          f"gained={res['n_gained']} lost={res['n_lost']} -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
