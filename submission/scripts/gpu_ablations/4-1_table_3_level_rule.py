#!/usr/bin/env python3
"""Tile level rule: nearest level (deployed: |log(preview GSD / level)| smallest) vs "cover" (the finest level whose
GSD is >= the preview's, gsd_ladder.py's rule), on our protocol. CPU only (deployed tokens, no model run).

440 held-out frames of the offset dev set, the deployed 11-level index (preprocess/tiles.npy + tokens.npy), the
deployed search disc per level, the right tile = nearest to the true footprint centre; raw and centred cosine
(WORK/means.npz: thermal mean of the 60 tuning frames, satellite mean per level). The nearest-rule rows must equal
WORK/results/retrieval.md (anchor). "rank / chance" divides by (candidates + 1) / 2, since cover searches fewer,
larger tiles. Single-tile rank misjudges overlapping tiles, so the decisive table is the second one: the funnel rule
(NMS at half a tile, top K, a hit is any candidate within half a tile of the footprint centre), as the pipeline uses
its candidates.

    python3 4-1_table_3_level_rule.py          (env SD_PREPROCESS; FI_WORK)
"""
import csv, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))  # repo root
sys.path.insert(0, f"{ROOT}/submission/code")
from sd import geo, settings
from sd.query import prepare
W = os.environ.get("FI_WORK", f"{ROOT}/refdata/final_ironing")  # data (git-ignored)
pre = os.environ["SD_PREPROCESS"]
tiles = np.load(f"{pre}/tiles.npy"); tokens = np.load(f"{pre}/tokens.npy").astype(np.float32)
emb = np.load(f"{W}/emb_heldout.npz", allow_pickle=True); m = np.load(f"{W}/means.npz")
lv = [float(x) for x in m["sat_levels"]]
unit = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True)
rows = {r["filename"]: r for r in csv.DictReader(open(f"{W}/ds_heldout/metadata.csv"))}
def sign_p(w, l):
    n, k = w + l, min(w, l)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
out = {(rule, v): [] for rule in ("nearest", "cover") for v in ("raw", "centred")}
funnel = {(rule, v): [] for rule in ("nearest", "cover") for v in ("raw", "centred")}


def funnel_rank(s, e, n, fd, tile_m, kmax=32):
    """The pipeline's rule (Localiser.candidates + diagnose_stages coarse_rank_topk): greedy NMS at
    NMS_RADIUS_TILES tile sizes over the ranking, then the first candidate within half a tile of the footprint
    centre; None if none of the first kmax candidates is."""
    picked, nms = [], settings.NMS_RADIUS_TILES * tile_m
    for j in np.argsort(-s):
        if all((e[j] - e[k]) ** 2 + (n[j] - n[k]) ** 2 > nms * nms for k in picked):
            picked.append(j)
            if fd[j] <= tile_m / 2:
                return len(picked)
            if len(picked) >= kmax:
                return None
    return None
cnt = {"nearest": [], "cover": []}; coarser = 0
for i, name in enumerate(emb["filename"]):
    r = rows[name]; meta = {k: v for k, v in r.items() if "gtruth" not in k}
    q = prepare(meta, f"{W}/ds_heldout/images/{name}")
    pg = q["preview_gsd"]; ce, cn = q["centre_offset_m"]
    fc = geo.local_to_latlon(ce, cn, float(r["lat_gtruth"]), float(r["lon_gtruth"]))
    gn = min(lv, key=lambda L: abs(math.log(pg / L)))
    gc = next((L for L in lv if L >= pg), lv[-1])
    assert abs(gn - float(emb["level"][i])) < 1e-9
    coarser += gc > gn
    qt = emb["qt"][i]
    for rule, g in (("nearest", gn), ("cover", gc)):
        sel = np.flatnonzero(np.isclose(tiles[:, 0], g))
        e, n = geo.approx_offsets_m(tiles[sel, 1], tiles[sel, 2], float(r["lat_sc"]), float(r["lon_sc"]))
        rad = settings.SEARCH_RADIUS_M + settings.SEARCH_MARGIN_M + math.hypot(ce, cn) + settings.TILE_PX * g / 2
        inside = e * e + n * n <= rad * rad
        near, en, nn = sel[inside], e[inside], n[inside]
        fe, fn = geo.approx_offsets_m(tiles[near, 1], tiles[near, 2], fc[0], fc[1])
        t = int(np.argmin(np.hypot(fe, fn)))
        cnt[rule].append(len(near))
        for v in ("raw", "centred"):
            if v == "raw":
                s = tokens[near] @ qt
            else:
                s = unit(tokens[near] - m["sat"][lv.index(g)]) @ unit(qt - m["thermal"])
            out[(rule, v)].append((int((s > s[t]).sum()) + 1, len(near)))
            funnel[(rule, v)].append(funnel_rank(s, en, nn, np.hypot(fe, fn), settings.TILE_PX * g))
n = len(emb["filename"])
print(f"{n} held-out frames; cover picks a coarser level than nearest for {coarser}; median candidates nearest {np.median(cnt['nearest']):g}, cover {np.median(cnt['cover']):g}")
print("| variant | K | nearest R@K | cover R@K | cover only / nearest only | sign p | median rank nearest -> cover | rank / chance nearest -> cover |")
for v in ("raw", "centred"):
    a = np.array(out[("nearest", v)]); c = np.array(out[("cover", v)])
    for K in (8, 16, 32):
        ha, hc = a[:, 0] <= K, c[:, 0] <= K
        w, l = int((hc & ~ha).sum()), int((ha & ~hc).sum())
        print(f"| {v} | {K} | {100*ha.mean():.1f} | {100*hc.mean():.1f} | {w} / {l} | {sign_p(w,l):.3g} | {np.median(a[:,0]):g} -> {np.median(c[:,0]):g} | "
              f"{np.mean(a[:,0]/((a[:,1]+1)/2)):.3f} -> {np.mean(c[:,0]/((c[:,1]+1)/2)):.3f} |")
print()
print("Funnel rule (what the pipeline passes on: NMS at half a tile, top K, any candidate within half a tile of the footprint centre)")
print("| variant | K | nearest R@K | cover R@K | cover only / nearest only | sign p |")
for v in ("raw", "centred"):
    a, c = funnel[("nearest", v)], funnel[("cover", v)]
    for K in (8, 16):
        ha = np.array([x is not None and x <= K for x in a]); hc = np.array([x is not None and x <= K for x in c])
        w, l = int((hc & ~ha).sum()), int((ha & ~hc).sum())
        print(f"| {v} | {K} | {100*ha.mean():.1f} | {100*hc.mean():.1f} | {w} / {l} | {sign_p(w,l):.3g} |")
