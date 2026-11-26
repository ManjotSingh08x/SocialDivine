#!/usr/bin/env python3
"""Retrieval comparison table from retrieval_eval.py --ranks files.

    python report.py --tune frames_tune.txt --test frames_test.txt --base VARIANT ranks1.csv [ranks2.csv ...]

Per variant and split: recall@1/8/16/32 of the right tile (16 = what fine matching receives) and median
rank, by altitude band; paired sign test of rank against --base on the same frames (two-sided, ties dropped). --col funnel_rank scores the funnel rule instead.
"""
import argparse
import csv
import math
from collections import defaultdict

BANDS = (("0-300", 0, 300), ("300-1000", 300, 1000), ("1000-2000", 1000, 2000), (">=2000", 2000, 1e9), ("all", 0, 1e9))


def sign_p(wins, losses):
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ranks", nargs="+")
    ap.add_argument("--tune", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--base", required=True)
    ap.add_argument("--col", default="rank", choices=["rank", "funnel_rank"],
                    help="funnel_rank: the pipeline's NMS top-K rule (misses beyond FUNNEL_K = inf)")
    a = ap.parse_args()
    split = {}
    for name, path in (("tune", a.tune), ("test", a.test)):
        split.update({f: name for f in open(path).read().split()})
    rank = defaultdict(dict)  # variant -> filename -> rank (inf if the right tile was not searchable)
    alt = {}
    for p in a.ranks:
        for r in csv.DictReader(open(p)):
            rank[r["variant"]][r["filename"]] = int(r[a.col]) if r[a.col] else math.inf
            alt[r["filename"]] = float(r["alt"])
    print("| variant | split | band | n | R@1 | R@8 | R@16 | R@32 | median rank | wins/losses vs base | sign p |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for v in rank:
        for sp in ("tune", "test"):
            for band, lo, hi in BANDS:
                fs = [f for f in rank[v] if split.get(f) == sp and lo <= alt[f] < hi]
                if not fs:
                    continue
                rs = sorted(rank[v][f] for f in fs)
                rec = " | ".join(f"{sum(x <= k for x in rs) / len(rs):.3f}" for k in (1, 8, 16, 32))
                med = rs[len(rs) // 2]
                cmp = ""
                if v != a.base and a.base in rank:
                    both = [f for f in fs if f in rank[a.base]]
                    w = sum(rank[v][f] < rank[a.base][f] for f in both)
                    lo_ = sum(rank[v][f] > rank[a.base][f] for f in both)
                    cmp = f"{w}/{lo_} | {sign_p(w, lo_):.3g}"
                else:
                    cmp = "- | -"
                print(f"| {v} | {sp} | {band} | {len(fs)} | {rec} | {med} | {cmp} |")


if __name__ == "__main__":
    main()
