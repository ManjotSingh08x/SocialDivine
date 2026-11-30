#!/usr/bin/env python3
"""Fine-tuned DINOv3 on our retrieval protocol: why it looked better in the CSV setup, retrieval as serve, and an
end-to-end estimate. CPU only, from saved embeddings (no model run).

Inputs (WORK = env FI_WORK, default <repo>/refdata/final_ironing):
  WORK/emb_heldout.npz, emb_tune.npz, means.npz       base DINOv3 query tokens (4-4_table_8_descriptor_centring.py embed)
  WORK/results/finetune_eval/ft_embeddings.npz         fine-tuned query + tile embeddings (A-2_appendix_finetune_retrieval.py)
  WORK/work_bands/tokens_rgb.npy                       base tokens of colour tiles (3-2_text_tile_bands.py)
  WORK/ds_heldout/                                     the 440 held-out frames (metadata.csv + images/), for the serve geometry
  WORK/results/n15_centred_fp16_k16/frames.csv         the frozen pipeline's per-frame run (run_variant.sh n15_centred_fp16_k16)
  submission/preprocess/{tiles,tokens}.npy             the deployed index

The search disc, the true footprint centre of each frame and the hit rule come from
4-1_text_similarity_calibration.py (geometry, pipeline_hit), which matches the frozen pipeline's coarse_rank_topk on
440 / 440 frames. Three parts, printed in order:
  1. why: switch one difference at a time between our protocol and the CSV setup (refdata "finetuneresults .csv")
  2. retrieval as serve: rank, greedy NMS at half a tile, top K, a hit is a kept candidate within half a tile of the
     true footprint centre
  3. end-to-end estimate from the frozen pipeline's per-frame run.
The numbers to quote are those of 4-1_text_similarity_calibration.py (fine_tuning/finetune.md 6.2).

    python3 A-2_appendix_finetune_funnel.py
"""
import csv
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))  # repo root
FI = os.environ.get("FI_WORK", os.path.join(ROOT, "refdata", "final_ironing")) + "/"  # data (git-ignored)
R = ROOT + "/"

# ---- part 1: why (CSV setup vs ours) ----
tiles = np.load(R + "submission/preprocess/tiles.npy")
emb = np.load(FI + "emb_heldout.npz", allow_pickle=True)
tune = np.load(FI + "emb_tune.npz", allow_pickle=True)
ft = np.load(FI + "results/finetune_eval/ft_embeddings.npz")
m = np.load(FI + "means.npz")
lv = [float(x) for x in m["sat_levels"]]
D = {  # descriptor sets: (query heldout, query tune, tiles)
    "base grey": (emb["qt"], tune["qt"], np.load(R + "submission/preprocess/tokens.npy").astype(np.float32)),
    "base rgb": (emb["qt"], tune["qt"], np.load(FI + "work_bands/tokens_rgb.npy").astype(np.float32)),
    "ft cls grey": (ft["q_cls"], ft["t_cls"], ft["grey_cls"]),
    "ft cls rgb": (ft["q_cls"], ft["t_cls"], ft["rgb_cls"]),
    "ft head grey": (ft["q_head"], ft["t_head"], ft["grey_head"]),
    "ft head rgb": (ft["q_head"], ft["t_head"], ft["rgb_head"]),
}
n = len(emb["qt"])
alt, level, tgt = emb["alt"], emb["level"], emb["tgt"]
lvl_rows = {g: np.flatnonzero(np.isclose(tiles[:, 0], g)) for g in lv}

# The exact serve geometry (4-1_text_similarity_calibration.py, validated against the frozen pipeline's
# coarse_rank_topk on 440 / 440 frames): the deployed search disc around the offset prior, and the TRUE footprint
# centre of every frame (truth + the preview's centre offset). Every hit below is measured from that centre.
import sys  # noqa: E402
sys.path.insert(0, os.path.join(ROOT, "submission", "code"))
sys.path.insert(0, HERE)
from sibling import load  # noqa: E402
SC = load("4-1_text_similarity_calibration.py", "simcal")
SC.TILES = tiles
_fr = {f["filename"]: f for f in SC.read_frames(FI + "ds_heldout", None, None)}
GEO = SC.geometry([_fr[f] for f in emb["filename"]], tiles, lv)  # in emb_heldout's frame order
assert all(g["status"] == "ok" and tgt[i] in set(g["rows"].tolist()) for i, g in enumerate(GEO))
near_off = [g["rows"] for g in GEO]  # the deployed search disc
FC = [g["fc"] for g in GEO]          # true footprint centre (lat, lon)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def en(i, rows):  # east/north metres of tiles `rows` from tile i
    la0, lo0 = tiles[i, 1], tiles[i, 2]
    return ((tiles[rows, 2] - lo0) * 111320 * math.cos(math.radians(la0)), (tiles[rows, 1] - la0) * 110574)


def en_fc(i, rows):  # east/north metres of tiles `rows` from frame i's true footprint centre
    la0, lo0 = FC[i]
    return ((tiles[rows, 2] - lo0) * 111320 * math.cos(math.radians(la0)), (tiles[rows, 1] - la0) * 110574)


# candidate sets
near_truth = []  # CSV-style: 5 km disc centred on the truth (prior = truth), here the true footprint centre
for i in range(n):
    rows = lvl_rows[float(level[i])]
    e, no = en_fc(i, rows)
    near_truth.append(rows[e * e + no * no <= 5000 ** 2])


def thin(cands):  # keep the non-overlapping sub-grid (step = one tile) that contains the right tile
    out = []
    for i, c in enumerate(cands):
        step = 128 * float(level[i])
        e, no = en(tgt[i], c)
        k = (np.rint(e / step) % 2 == 0) & (np.rint(no / step) % 2 == 0)
        out.append(c[k])
    return out


def contains(i, c):  # tiles of c whose square covers the true footprint centre (any of them is a good candidate)
    e, no = en_fc(i, c)
    h = 128 * float(level[i])
    return (np.abs(e) < h) & (np.abs(no) < h)


def ranks(name, cands, centre="tune", any_cover=False, sub=None):
    q, qt, t = D[name]
    if centre:
        qm = qt.mean(0) if centre == "tune" else None
        sat = {g: t[r].mean(0) for g, r in lvl_rows.items()}
    out = np.empty(n, int)
    fold = np.arange(n) % 2
    for i in range(n):
        c = cands[i]
        if centre:
            mu = qm if centre == "tune" else q[fold != fold[i]].mean(0)  # 2-fold inside the evaluated frames
            qi, ti = unit(q[i] - mu), unit(t[c] - sat[float(level[i])])
        else:
            qi, ti = unit(q[i]), unit(t[c])
        s = ti @ qi
        if any_cover:
            out[i] = int((s > s[contains(i, c)].max()).sum()) + 1
        else:
            out[i] = int((s > s[list(c).index(tgt[i])]).sum()) + 1
    return out


def sign_p(w, l):
    k, N = min(w, l), w + l
    return min(1.0, 2 * sum(math.comb(N, j) for j in range(k + 1)) / 2 ** N) if N else 1.0


def cmp(a, b, K=16, mask=None):
    mask = np.ones(n, bool) if mask is None else mask
    ha, hb = (a <= K)[mask], (b <= K)[mask]
    w, l = int((hb & ~ha).sum()), int((ha & ~hb).sum())
    rng = np.random.default_rng(0)
    idx = rng.integers(0, mask.sum(), (2000, mask.sum()))
    d = (hb[idx].mean(1) - ha[idx].mean(1)) * 100
    return f"{100 * ha.mean():5.1f} -> {100 * hb.mean():5.1f}  ({100 * (hb.mean() - ha.mean()):+5.1f}, 95% [{np.percentile(d, 2.5):+.1f}, {np.percentile(d, 97.5):+.1f}], {w}/{l}, p={sign_p(w, l):.2g})"


setups = {
    "A ours: offset disc, 50% overlap, tune mean": (near_off, "tune", False),
    "B + any tile covering the footprint centre counts": (near_off, "tune", True),
    "C + truth-centred 5 km disc": (near_truth, "tune", True),
    "D + no overlap (thinned grid)": (thin(near_truth), "tune", True),
    "E + query mean 2-fold in-sample (= CSV setup)": (thin(near_truth), "2fold", True),
}
print(f"mean candidates: offset disc {np.mean([len(c) for c in near_off]):.0f}, truth disc "
      f"{np.mean([len(c) for c in near_truth]):.0f}, thinned {np.mean([len(c) for c in thin(near_truth)]):.0f}\n")
for tl in ("grey", "rgb"):
    print(f"=== R@16, base -> fine-tuned CLS, both on {tl} tiles (centred) ===")
    for s, (c, cen, anyc) in setups.items():
        print(f"{s:48s} {cmp(ranks('base ' + tl, c, cen, anyc), ranks('ft cls ' + tl, c, cen, anyc))}")
print("\n=== the CSV comparison: base on grey vs fine-tuned CLS on colour ===")
for s, (c, cen, anyc) in setups.items():
    print(f"{s:48s} {cmp(ranks('base grey', c, cen, anyc), ranks('ft cls rgb', c, cen, anyc))}")
print("\n=== raw (uncentred), base grey -> ft head grey and ft cls rgb, setup A and E ===")
for s in ("A ours: offset disc, 50% overlap, tune mean", "E + query mean 2-fold in-sample (= CSV setup)"):
    c, _, anyc = setups[s]
    b = ranks("base grey", c, None, anyc)
    print(f"{s[:2]} ft head grey {cmp(b, ranks('ft head grey', c, None, anyc))}")
    print(f"{s[:2]} ft cls rgb   {cmp(b, ranks('ft cls rgb', c, None, anyc))}")

print("\n=== by altitude, setup A, base grey -> ft cls rgb (centred) ===")
a0, a1 = ranks("base grey", near_off), ranks("ft cls rgb", near_off)
b0, b1 = ranks("base rgb", near_off), ranks("ft cls rgb", near_off)
for b, mk in (("<150", alt < 150), ("150-300", (alt >= 150) & (alt < 300)), (">=300", alt >= 300)):
    print(f"{b:8s} n={mk.sum():3d}  vs base grey {cmp(a0, a1, mask=mk)}")
    print(f"{'':8s}         vs base rgb  {cmp(b0, b1, mask=mk)}")

# margin diagnostics: does fine-tuning close the modality gap, or separate the right tile from its neighbours?
print("\n=== similarity structure, setup A, centred ===")
for name in ("base grey", "base rgb", "ft cls grey", "ft cls rgb", "ft head rgb"):
    q, qt, t = D[name]
    sat = {g: t[r].mean(0) for g, r in lvl_rows.items()}
    qm = qt.mean(0)
    pos, negfar, negnb, rawpos, rawneg = [], [], [], [], []
    for i in range(n):
        c = near_off[i]
        qi, ti = unit(q[i] - qm), unit(t[c] - sat[float(level[i])])
        s = ti @ qi
        e, no = en(tgt[i], c)
        d = np.hypot(e, no) / (256 * float(level[i]))
        j = list(c).index(tgt[i])
        pos.append(s[j])
        negnb.append(np.mean(s[(d > 0.1) & (d < 1.1)]) if ((d > 0.1) & (d < 1.1)).any() else np.nan)
        negfar.append(np.mean(s[d > 3]))
        r = unit(t[c]) @ unit(q[i])
        rawpos.append(r[j]); rawneg.append(np.median(r))
    pos, negnb, negfar = map(np.array, (pos, negnb, negfar))
    sd = np.std(np.concatenate([pos - negfar]))
    print(f"{name:12s} raw cos: right {np.mean(rawpos):.3f} median cand {np.mean(rawneg):.3f} | centred: right {pos.mean():.3f} "
          f"neighbours {np.nanmean(negnb):.3f} far {negfar.mean():.3f} | (right-far)/sd {np.mean(pos - negfar) / sd:.2f} "
          f"(right-neighbour)/sd {np.nanmean(pos - negnb) / sd:.2f}")


# ---- part 2: retrieval as serve ----
# Greedy NMS at half a tile, top K, a hit is a kept candidate within half a tile of the true footprint centre
# (SC.pipeline_hit, the serve rule).


def nms_hits(name, Ks=(8, 16), centre=True):
    """{K: hit within the top K} and the hit rank per frame (999 = not in the top max(Ks)), as serve."""
    q, qt, t = D[name]
    if centre:  # thermal mean of the tuning queries, satellite mean per level (as serve)
        q = unit(q - qt.mean(0))
        t = t.copy()
        for g, r in lvl_rows.items():
            t[r] = unit(t[r] - t[r].mean(0))
    first = np.full(n, 999)
    for i, gr in enumerate(GEO):
        r = SC.pipeline_hit(t[gr["rows"]] @ q[i], gr)
        if r is not None:
            first[i] = r
    return {K: first <= K for K in Ks}, first


base, fb = nms_hits("base grey")
print(f"base grey centred: NMS hit@8 {100*base[8].mean():.1f}  hit@16 {100*base[16].mean():.1f}  ({base[16].sum()} / {n})")
braw, _ = nms_hits("base grey", centre=False)
print(f"base grey raw:     NMS hit@8 {100*braw[8].mean():.1f}  hit@16 {100*braw[16].mean():.1f}")
for name in ("base rgb", "ft cls grey", "ft cls rgb", "ft head grey", "ft head rgb"):
    h, f = nms_hits(name)
    for K in (8, 16):
        a, b = base[K], h[K]
        w, l = int((b & ~a).sum()), int((a & ~b).sum())
        rng = np.random.default_rng(0); idx = rng.integers(0, n, (2000, n))
        d = (b[idx].mean(1) - a[idx].mean(1)) * 100
        print(f"{name:12s} K={K:2d} {100*a.mean():5.1f} -> {100*b.mean():5.1f} ({100*(b.mean()-a.mean()):+.1f}, 95% [{np.percentile(d,2.5):+.1f}, {np.percentile(d,97.5):+.1f}], {w}/{l}, p={sign_p(w,l):.2g})")
    for bn, mk in (("<150", alt < 150), ("150-300", (alt >= 150) & (alt < 300)), (">=300", alt >= 300)):
        a, b = base[16][mk], h[16][mk]
        print(f"   {bn:8s} n={mk.sum():3d} {100*a.mean():5.1f} -> {100*b.mean():5.1f}  {int((b&~a).sum())}/{int((a&~b).sum())} p={sign_p(int((b&~a).sum()), int((a&~b).sum())):.2g}")


# ---- part 3: end-to-end estimate ----
print()
fr = {r["filename"]: r for r in csv.DictReader(open(FI + "results/n15_centred_fp16_k16/frames.csv"))}
names = list(emb["filename"])
dep = np.array([fr[f]["coarse_rank_topk"] not in ("", "None") and int(float(fr[f]["coarse_rank_topk"])) <= 16 for f in names])
ans = np.array([fr[f]["status"] for f in names]); pts = np.array([float(fr[f]["points"] or 0) for f in names])
good = np.array([int(float(fr[f]["fine_good_passing"] or 0)) > 0 for f in names])
print("status counts", {s: int((ans == s).sum()) for s in set(ans)})
b, _ = nms_hits("base grey"); f, _ = nms_hits("ft cls grey")
b, f = b[16], f[16]
print(f"deployed run retrieved {dep.sum()}, this replay {b.sum()}, same on {int((dep == b).sum())}/{n} frames")
for bn, mk in (("<150", alt < 150), ("150-300", (alt >= 150) & (alt < 300)), (">=300", alt >= 300), ("all", alt > 0)):
    r = dep & mk
    print(f"{bn:8s} retrieved {r.sum():3d}: some candidate passes and is right {good[r].mean():.2f}; mean points when retrieved {pts[r].mean():.1f}")
gain, lost = f & ~b, b & ~f
print("gained by alt", [int((gain & m).sum()) for m in (alt < 150, (alt >= 150) & (alt < 300), alt >= 300)],
      "lost", [int((lost & m).sum()) for m in (alt < 150, (alt >= 150) & (alt < 300), alt >= 300)])
print("lost frames that the deployed run answered:", int((lost & (pts > 0)).sum()), "points", pts[lost].sum())
