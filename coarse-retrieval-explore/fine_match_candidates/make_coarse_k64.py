#!/usr/bin/env python3
"""Baseline coarse candidates with 64 per frame instead of 16 (laptop; needs the p0_cls store + query cache).

    python make_coarse_k64.py [--config p0_cls] [--split test] [--top-n 64] [--out results/coarse_k64]

Runs scripts/evaluate.py unchanged except for TOP_N_CANDS, the number of candidates it writes per frame
(the retriever already ranks EVAL_MAX_K = 200). Writes <out>/<split>/<config>/{frames,candidates,summary}.
Ranks 1..16 must equal results/<split>/<config>/candidates.csv; this is checked when that file exists.
Frames whose search disc holds fewer distinct tiles (high altitude, coarse levels) get fewer than 64.
"""
import argparse
import csv
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CRE_ROOT = os.path.dirname(HERE)
sys.path[:0] = [CRE_ROOT, os.path.join(CRE_ROOT, "scripts")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="p0_cls")
    ap.add_argument("--split", default="test")
    ap.add_argument("--top-n", type=int, default=64)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "coarse_k64"))
    a = ap.parse_args()
    import evaluate
    evaluate.TOP_N_CANDS = a.top_n
    evaluate.main([os.path.join(CRE_ROOT, "configs", a.config + ".json"), "--split", a.split, "--reports-dir", a.out])

    new = os.path.join(a.out, a.split, a.config, "candidates.csv")
    old = os.path.join(CRE_ROOT, "results", a.split, a.config, "candidates.csv")
    rows = list(csv.DictReader(open(new)))
    per = {}
    for r in rows:
        per[r["frame_id"]] = per.get(r["frame_id"], 0) + 1
    print(f"{len(per)} frames, {sum(v == a.top_n for v in per.values())} with {a.top_n} candidates, "
          f"min {min(per.values())}")
    if os.path.exists(old):
        ref = {(r["frame_id"], r["rank"]): (r["lat"], r["lon"]) for r in csv.DictReader(open(old))}
        got = {(r["frame_id"], r["rank"]): (r["lat"], r["lon"]) for r in rows}
        bad = [k for k, v in ref.items() if got.get(k) != v]
        print(f"top ranks identical to {old}: {not bad}" + (f" ({len(bad)} differ)" if bad else ""))
        if bad:
            sys.exit(1)


if __name__ == "__main__":
    main()
