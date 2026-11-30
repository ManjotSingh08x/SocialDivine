#!/usr/bin/env python3
"""Dev only: fuse cosine, CFOG peak and RIFT inliers to rerank the pool written by rerank_handcrafted.py.

    python ensemble_rerank.py RERANK_DIR --tune frames_tune.txt --test frames_test.txt

Reads RERANK_DIR/candidates.csv (every pool candidate with its cosine, cfog_peak, rift_inliers and hit flag).
For each pair and the triple of {cosine, CFOG, RIFT}, three fusions:
  rrf   sum of 1 / (60 + rank) over the members' orders (rank fusion, no weights)
  z     sum of per-frame z-scores of the members' scores, equal weights (score fusion, no weights)
  zw    weighted z sum, weights picked on the tuning frames only (grid step 0.1 on the simplex, objective R@16 +
        R@32), then applied unchanged to the test frames
Missing CFOG peaks (no valid overlap) count as the pool's lowest peak; ties keep the cosine order.
Writes RERANK_DIR/ensemble_summary.txt, ensemble_ranks.csv (retrieval_eval format) and ensemble_bands_test.md.
"""
import argparse
import csv
import itertools
import math
import os
import statistics
from collections import defaultdict

KS = (1, 4, 8, 16, 32, 64, 128)
RRF_K = 60.0
SIG = {"cos": "cosine", "cfog": "cfog_peak", "rift": "rift_inliers"}
BANDS = [(0, 150), (150, 300), (300, 500), (500, 700), (700, 1000), (1000, 1500), (1500, 2000), (2000, math.inf)]


def load(path):
    pools = defaultdict(list)
    for r in csv.DictReader(open(path)):
        pools[r["filename"]].append(r)
    out = {}
    for f, rows in pools.items():
        rows.sort(key=lambda r: int(r["pool_rank"]))
        sig = {}
        for s, col in SIG.items():
            v = [float(r[col]) if r[col] not in ("", "nan") and not math.isnan(float(r[col])) else None for r in rows]
            lo = min((x for x in v if x is not None), default=0.0)
            sig[s] = [lo if x is None else x for x in v]
        out[f] = dict(alt=float(rows[0]["alt"]), hit=[r["hit"] == "True" for r in rows], sig=sig)
    return out


def zscores(v):
    m, sd = statistics.fmean(v), statistics.pstdev(v)
    return [(x - m) / sd if sd > 0 else 0.0 for x in v]


def order(score):
    """Indices by descending score, ties in pool (cosine) order."""
    return sorted(range(len(score)), key=lambda i: (-score[i], i))


def fused(P, members, kind, w=None):
    n = len(P["hit"])
    if kind == "rrf":
        s = [0.0] * n
        for m in members:
            for pos, i in enumerate(order(P["sig"][m]), 1):
                s[i] += 1 / (RRF_K + pos)
        return s
    w = w or [1.0] * len(members)
    zs = [zscores(P["sig"][m]) for m in members]
    return [sum(wk * z[i] for wk, z in zip(w, zs)) for i in range(n)]


def first_hit(P, score):
    return next((pos for pos, i in enumerate(order(score), 1) if P["hit"][i]), math.inf)


def recall(fr, K):
    return sum(x <= K for x in fr) / len(fr)


def mcnemar(b, c):
    n = b + c
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n) if n else 1.0


def paired(a, base, K):
    b = sum(x <= K < y for x, y in zip(a, base))
    c = sum(y <= K < x for x, y in zip(a, base))
    return f"+{b}/-{c} p={mcnemar(b, c):.2g}"


def tune_weights(pools, frames, members):
    grid = [w for w in itertools.product(range(11), repeat=len(members)) if sum(w) == 10 and all(w)]
    best = None
    for w in grid:
        fr = [first_hit(pools[f], fused(pools[f], members, "z", [x / 10 for x in w])) for f in frames]
        obj = (recall(fr, 16) + recall(fr, 32), recall(fr, 8))
        if best is None or obj > best[0]:
            best = (obj, [x / 10 for x in w])
    return best[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir")
    ap.add_argument("--tune", required=True)
    ap.add_argument("--test", required=True)
    a = ap.parse_args()
    pools = load(os.path.join(a.dir, "candidates.csv"))
    tune = [f for f in open(a.tune).read().split() if f in pools]
    test = [f for f in open(a.test).read().split() if f in pools]
    combos = [("cos",), ("cfog",), ("rift",), ("cfog", "rift"), ("cos", "cfog"), ("cos", "rift"), ("cos", "cfog", "rift")]
    orders = []  # (name, frame -> score)
    for c in combos:
        tag = "+".join(c)
        if len(c) == 1:
            orders.append((tag, {f: P["sig"][c[0]] for f, P in pools.items()}))
            continue
        for kind in ("rrf", "z"):
            orders.append((f"{kind}({tag})", {f: fused(P, c, kind) for f, P in pools.items()}))
        w = tune_weights(pools, tune, c)
        orders.append((f"zw({tag}) w={w}", {f: fused(P, c, "z", w) for f, P in pools.items()}))
    first = {name: {f: first_hit(pools[f], s[f]) for f in pools} for name, s in orders}
    n_pool = max(len(P["hit"]) for P in pools.values())  # small discs (high altitude) give smaller pools
    ks = [K for K in KS if K <= n_pool]
    lines = [f"Score fusion over the top-{n_pool} pool of {a.dir} (R@K = first hit in the top K; paired = exact "
             "McNemar vs cosine and vs RIFT alone; zw weights fitted on the tuning frames only).", ""]
    for label, fs in (("test", test), ("tune", tune), ("all", list(pools))):
        lines.append(f"[{label}, n={len(fs)}]  upper bound {sum(any(pools[f]['hit']) for f in fs) / len(fs):.1%}")
        base, rift = [first["cos"][f] for f in fs], [first["rift"][f] for f in fs]
        for name, _ in orders:
            fr = [first[name][f] for f in fs]
            lines.append(f"  {name:<44} " + " ".join(f"@{K} {recall(fr, K):5.1%}" for K in ks)
                         + f" | vs cos @16 {paired(fr, base, 16)} @32 {paired(fr, base, 32)}"
                         + f" | vs rift @16 {paired(fr, rift, 16)} @32 {paired(fr, rift, 32)}")
        lines.append("")
    text = "\n".join(lines)
    open(os.path.join(a.dir, "ensemble_summary.txt"), "w").write(text + "\n")
    print(text)
    with open(os.path.join(a.dir, "ensemble_ranks.csv"), "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["filename", "variant", "rank", "funnel_rank", "alt", "preview_gsd"])
        for name, _ in orders:
            for fn in pools:
                x = first[name][fn]
                wr.writerow([fn, name, "", "" if x == math.inf else x, pools[fn]["alt"], ""])
    rows = ["| m AGL | n | " + " | ".join(n for n, _ in orders) + " |", "|---|---|" + "---|" * len(orders)]
    for lo, hi in BANDS + [(0, math.inf)]:
        fs = [f for f in test if lo <= pools[f]["alt"] < hi]
        lab = "all" if (lo, hi) == (0, math.inf) else (f"{lo}+" if hi == math.inf else f"{lo}-{hi}")
        rows.append(f"| {lab} | {len(fs)} | " + " | ".join(
            f"{recall([first[n][f] for f in fs], 16):.2f} / {recall([first[n][f] for f in fs], 32):.2f}"
            for n, _ in orders) + " |")
    open(os.path.join(a.dir, "ensemble_bands_test.md"), "w").write("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
