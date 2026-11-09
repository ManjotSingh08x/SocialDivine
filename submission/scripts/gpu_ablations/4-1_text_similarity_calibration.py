#!/usr/bin/env python3
"""Drone vs satellite tile similarity and its calibration, base and fine-tuned DINOv3 (experiment, not part of serve).

The Kaggle notebook refdata/threshold-calibration-of-drone-satellite-embedding.ipynb, redone the way the pipeline
retrieves (sd/localise.py, Localiser.candidates), whatever the notebook did:
  queries  sd.query.prepare: 16-bit frame, undistorted, percentile stretch, north-up on flat ground at AGL = alt
           (no DEM), whole image stretched to 256 x 256, ground truth never read. Base model: the deployed 2-98 %
           stretch and DinoEncoder (bf16, 256 px, CLS). Fine-tuned model: the same preprocessing with the stretch it
           was trained with (checkpoint p_low/p_high, 1-99 %), one stretch only, then its training input:
           /255, (x - mean) / std of the checkpoint, 3 channels, 224 px.
  tiles    the deployed index (preprocess/tiles.npy: 11 levels, 256 px, 50 % overlap), rendered grey as
           code/preprocess does: mean of the R, G, B bands (global 2-98 % stretch), repeated to 3 channels,
           ImageNet mean/std. Base descriptors = preprocess/tokens.npy (the deployed ones).
  search   the deployed rule: level nearest the preview GSD; tiles within 5 km + 500 m + footprint offset + half a
           tile of the offset prior (lat_sc, lon_sc); centred descriptors as serve (thermal mean of the tuning
           queries, satellite mean per level; base: the deployed means in thermal_mean.json and sat_means.npz).
  metrics  (1) similarity: cosine to the right tile (the search-disc tile containing the true footprint centre with
           the nearest centre) and its rank among the disc tiles that do not overlap it, so the 50 % overlap does
           not count neighbours as misses; (2) retrieval as serve: greedy NMS at half a tile, top K, a hit is a kept
           candidate within half a tile of the true footprint centre (diagnose_stages.py coarse_rank_topk).
  variants base CLS, fine-tuned head (512-d, the notebook's), fine-tuned CLS (1024-d); each raw and centred.
Calibration follows the protocol: cosine thresholds are chosen on the 60 tuning frames (non-matching pass rate 1 %
and 5 %) and scored on the 440 held-out frames. Paired retrieval tests are against the deployed base CLS, centred.

    python3 4-1_text_similarity_calibration.py [--n N] [--ft-weights PATH] [--out DIR] [--no-plots]
Env: SD_MAP, SD_MODELS, SD_PREPROCESS as for the solution (run_all.sh sets them); FI_WORK.
Writes OUT/summary.md, per_frame.csv, negative_samples.csv, similarity_*.png; embeddings cached in OUT.
"""
import argparse
import csv
import hashlib
import math
import os
import sys
import time

import cv2
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))  # repo root
WORK = os.environ.get("FI_WORK", os.path.join(ROOT, "refdata", "final_ironing"))  # data + results (git-ignored)
sys.path.insert(0, os.path.join(ROOT, "submission", "code"))
sys.path.insert(0, HERE)
from sd import centring, geo, settings  # noqa: E402
from sd.mapsrc import MapSet, load_index  # noqa: E402
from sd.query import prepare  # noqa: E402
from sibling import load  # noqa: E402

# Fine-tuned DINOv3 (LoRA + head): .safetensors from tools/convert_finetuned.py, fine_tuning/'s best.pt(.zip), or
# that checkpoint unzipped into a folder. Swap this path for new weights; a missing path skips the fine-tuned part.
FT_WEIGHTS = os.path.join(ROOT, "fine_tuning", "weights", "best")

SETS = {"tune": "ds_tune", "heldout": "ds_heldout"}
REFERENCE = "base cls, centred"      # the deployed retrieval
KS = (1, 5, 10, 50)                  # similarity rank among non-overlapping disc tiles
HIT_KS = (8, settings.TOP_K)         # retrieval as serve
NEG_SAMPLES = 200
NEG_RATES = (0.01, 0.05)
ALT_BANDS = (("<150 m", 0, 150), ("150-300 m", 150, 300), (">=300 m", 300, 1e9))
SEED = 0


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def sign_p(w, l):
    n, k = w + l, min(w, l)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0


# ---- frames ---------------------------------------------------------------------------------------------------
def prepare_at(meta, path, percentiles):
    """sd.query.prepare with another query stretch (settings is read at call time); restored afterwards."""
    keep = settings.QUERY_PERCENTILES
    settings.QUERY_PERCENTILES = tuple(percentiles)
    try:
        return prepare(meta, path)
    finally:
        settings.QUERY_PERCENTILES = keep


def read_frames(dataset, n, ft_pct):
    rows = list(csv.DictReader(open(os.path.join(dataset, "metadata.csv"), newline="")))[:n]
    out = []
    for r in rows:
        meta = {k: v for k, v in r.items() if "gtruth" not in k}  # the solution never sees the truth
        path = os.path.join(dataset, "images", r["filename"])
        q = prepare(meta, path)
        out.append({"filename": r["filename"], "alt": float(r["alt"]), "preview": q["preview"],
                    "preview_gsd": q["preview_gsd"], "centre_offset_m": q["centre_offset_m"],
                    "lat_sc": float(r["lat_sc"]), "lon_sc": float(r["lon_sc"]),
                    "lat_gt": float(r["lat_gtruth"]), "lon_gt": float(r["lon_gtruth"]),
                    "preview_ft": prepare_at(meta, path, ft_pct)["preview"] if ft_pct else None})
    return out


# ---- encoders -------------------------------------------------------------------------------------------------
def ft_query_input(preview, size, th):
    """8-bit north-up preview -> size x size, /255, standardised with the checkpoint's thermal mean/std, 3 ch."""
    g = preview if preview.shape == (size, size) else cv2.resize(preview, (size, size), interpolation=cv2.INTER_AREA)
    g = (g.astype(np.float32) / 255.0 - th["mean"]) / th["std"]
    return np.repeat(g[None], 3, 0)


def batched(n, make, fn, batch=32):
    return np.concatenate([fn(np.stack([make(j) for j in range(i, min(i + batch, n))])) for i in range(0, n, batch)])


def sha_of(path):
    """sha256 of a weights file, or of an unzipped checkpoint folder (relative names and contents, sorted)."""
    h = hashlib.sha256()
    files = [path] if os.path.isfile(path) else sorted(os.path.join(d, f) for d, _, fs in os.walk(path) for f in fs)
    for p in files:
        if p != path:
            h.update(os.path.relpath(p, path).encode())
        with open(p, "rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""):
                h.update(b)
    return h.hexdigest()


def cached(path, names, fn):
    """fn() -> dict of arrays, saved with the frame names; reused while the names match."""
    if os.path.isfile(path):
        z = np.load(path, allow_pickle=False)
        if all(f"names_{s}" in z.files and np.array_equal(z[f"names_{s}"], np.array(v)) for s, v in names.items()):
            print(f"embeddings from cache {path}", flush=True)
            return {k: z[k] for k in z.files}
    out = fn()
    np.savez(path, **out, **{f"names_{s}": np.array(v) for s, v in names.items()})
    return out


# ---- search geometry (as Localiser.candidates) and metrics ------------------------------------------------------
def geometry(frames, tiles, levels):
    """Per frame: level, disc tile rows and their east/north from the prior, true footprint centre, right tile,
    negatives (disc tiles not overlapping the right tile)."""
    rows_of = {g: np.flatnonzero(np.isclose(tiles[:, 0], g)) for g in levels}
    out = []
    for f in frames:
        g = min(levels, key=lambda L: abs(math.log(f["preview_gsd"] / L)))
        tile_m = settings.TILE_PX * g
        ce, cn = f["centre_offset_m"]
        rows = rows_of[g]
        e, n = geo.approx_offsets_m(tiles[rows, 1], tiles[rows, 2], f["lat_sc"], f["lon_sc"])
        radius = settings.SEARCH_RADIUS_M + settings.SEARCH_MARGIN_M + math.hypot(ce, cn) + tile_m / 2
        disc = e * e + n * n <= radius * radius
        rows, e, n = rows[disc], e[disc], n[disc]
        fc = geo.local_to_latlon(ce, cn, f["lat_gt"], f["lon_gt"])  # true footprint centre
        fe, fn = geo.approx_offsets_m(tiles[rows, 1], tiles[rows, 2], *fc)
        half = tile_m / 2
        inside = (np.abs(fe) < half) & (np.abs(fn) < half)
        rec = {"level": g, "tile_m": tile_m, "rows": rows, "e": e, "n": n, "fc": fc, "status": "ok",
               "n_disc": int(len(rows)), "n_containing": int(inside.sum())}
        if not inside.any():
            rec["status"] = "right_tile_not_in_disc"
        else:
            k = np.flatnonzero(inside)[np.argmin(np.hypot(fe, fn)[inside])]
            # tiles sit on a half-tile grid: an overlapping neighbour is at most half a tile away per axis, one that
            # only touches is a whole tile away; 1.5 half-tiles separates them without rounding trouble
            overlap = (np.abs(fe - fe[k]) < 1.5 * half) & (np.abs(fn - fn[k]) < 1.5 * half)
            rec.update(right=int(k), neg=np.flatnonzero(~(overlap | inside)), n_excluded=int((overlap | inside).sum()))
        out.append(rec)
    return out


def pipeline_hit(s, gr):
    """Rank among the NMS-kept candidates of the first one within half a tile of the footprint centre, or None."""
    e, n, nms = gr["e"], gr["n"], settings.NMS_RADIUS_TILES * gr["tile_m"]
    picked = []
    for i in np.argsort(-s):
        if all((e[i] - e[j]) ** 2 + (n[i] - n[j]) ** 2 > nms * nms for j in picked):
            picked.append(i)
            r = gr["rows"][i]
            if geo.haversine_m(TILES[r, 1], TILES[r, 2], *gr["fc"]) <= gr["tile_m"] / 2:
                return len(picked)
            if len(picked) >= max(HIT_KS):
                return None
    return None


def score(q, T, geo_rows, rng):
    """Per frame: cosine to the right tile, rank among the negatives, negatives' mean/max, retrieval hit rank;
    and a sample of the negatives' cosines."""
    res, samples = [], []
    for qi, gr in zip(q, geo_rows):
        s = T[gr["rows"]] @ qi
        rec = {"hit": pipeline_hit(s, gr)}
        if gr["status"] == "ok":
            pos, neg = float(s[gr["right"]]), s[gr["neg"]]
            rec.update(cos=pos, rank=int((neg > pos).sum()) + 1, n_neg=len(neg), neg_mean=float(neg.mean()),
                       neg_max=float(neg.max()))
            samples.append(rng.choice(neg, size=min(NEG_SAMPLES, len(neg)), replace=False))
        else:
            samples.append(np.empty(0, np.float32))
        res.append(rec)
    return res, samples


def auc(pos, neg):
    """P(right-tile cosine > non-matching cosine), ties count half (Mann-Whitney)."""
    from scipy.stats import rankdata
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


TILES = None


# ---- main -----------------------------------------------------------------------------------------------------
def main():
    global TILES
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=None, help="first N frames of each set (smoke runs)")
    ap.add_argument("--ft-weights", default=FT_WEIGHTS)
    ap.add_argument("--out", default=os.path.join(WORK, "results", "similarity_calibration"))
    ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    pre, map_dir = settings.PREPROCESS_DIR, settings.MAP_DIR
    tiles = TILES = np.load(os.path.join(pre, "tiles.npy"))
    levels = sorted(set(float(g) for g in tiles[:, 0]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    F = None
    if os.path.exists(a.ft_weights):
        F = load("4-1_text_finetune_retrieval.py", "finetune_retrieval")  # LoRA merge, head, encode, prep_tile
        ck = F.read_checkpoint(a.ft_weights)
        ft_tag = sha_of(a.ft_weights)[:12]
        th = ck["config"]["data"]["thermal"]
        print(f"fine-tuned weights {a.ft_weights} (sha256 {ft_tag}..., epoch {ck.get('epoch')})", flush=True)
    else:
        print(f"fine-tuned weights not found ({a.ft_weights}): fine-tuned part skipped", flush=True)

    frames = {s: read_frames(os.path.join(WORK, d), a.n, (th["p_low"], th["p_high"]) if F else None)
              for s, d in SETS.items()}
    names = {s: [f["filename"] for f in fr] for s, fr in frames.items()}
    print("frames: " + ", ".join(f"{s} {len(v)}" for s, v in frames.items()) + f" ({time.time() - t0:.0f} s)", flush=True)

    # ---- base: DinoEncoder for the queries (as serve), deployed tokens for the tiles
    from sd.models import DinoEncoder
    def base_run():
        enc = DinoEncoder(device=device.type)
        out = {f"q_{s}": batched(len(fr), lambda j, fr=fr: fr[j]["preview"], enc) for s, fr in frames.items()}
        out["tiles"] = np.load(os.path.join(pre, "tokens.npy")).astype(np.float32)
        del enc
        torch.cuda.empty_cache()
        return out
    base = cached(os.path.join(a.out, "emb_base_grey.npz"), names, base_run)
    print(f"base embeddings ready ({time.time() - t0:.0f} s)", flush=True)
    variants = {"base cls": base}

    if F:
        maps = MapSet.from_index(load_index(pre), map_dir, pre)
        def tile_u8(j):  # exactly as code/preprocess renders the index tiles (grey = mean of R, G, B)
            g, la, lo, _ = tiles[j]
            return np.rint(maps.render(la, lo, g, settings.TILE_PX, settings.TILE_PX)[0] * 255).astype(np.uint8)
        def ft_run():
            dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
            bb, head, dcfg = F.load_finetuned(a.ft_weights, settings.DINOV3_DIR, device, dtype)
            size = int(dcfg.get("image_size", 224))
            out = {}
            for s, fr in frames.items():
                out[f"q_{s}_cls"], out[f"q_{s}_head"] = F.encode(
                    bb, head, len(fr), lambda j, fr=fr: ft_query_input(fr[j]["preview_ft"], size, th), device, dtype)
            # prep_tile: grey u8 repeated to 3 channels, [0, 1], ImageNet mean/std, resized to the trained size
            out["tiles_cls"], out["tiles_head"] = F.encode(bb, head, len(tiles), lambda j: F.prep_tile(tile_u8(j), size),
                                                           device, dtype)
            del bb, head
            torch.cuda.empty_cache()
            return out
        ft = cached(os.path.join(a.out, f"emb_ft_{ft_tag}_grey.npz"), names, ft_run)
        print(f"fine-tuned embeddings ready ({time.time() - t0:.0f} s)", flush=True)
        for d in ("head", "cls"):
            variants[f"fine-tuned {d}"] = {f"q_{s}": ft[f"q_{s}_{d}"] for s in SETS} | {"tiles": ft[f"tiles_{d}"]}

    for name, v in variants.items():  # every descriptor must be finite and unit length
        for k, x in v.items():
            if k.startswith(("q_", "tiles")):
                nrm = np.linalg.norm(x, axis=1)
                assert np.isfinite(x).all() and np.allclose(nrm, 1, atol=1e-3), (name, k, nrm.min(), nrm.max())

    # ---- centred copies: thermal mean of the tuning queries, satellite mean per level (as serve)
    lvl_rows = {g: np.flatnonzero(np.isclose(tiles[:, 0], g)) for g in levels}
    for name in list(variants):
        v = variants[name]
        if name == "base cls":  # the deployed means (sd/centring.py: thermal_mean.json, preprocess/sat_means.npz)
            mu_t = centring.load_thermal_mean(settings.THERMAL_MEAN, v["tiles"].shape[1])
            sat = centring.load_sat_means(pre, tiles, v["tiles"])
        else:
            mu_t = v["q_tune"].mean(0)
            sat = {g: v["tiles"][r].mean(0) for g, r in lvl_rows.items()}
        T = v["tiles"].copy()
        for g, r in lvl_rows.items():
            T[r] = unit(T[r] - sat[g])
        variants[name + ", centred"] = {f"q_{s}": unit(v[f"q_{s}"] - mu_t) for s in SETS} | {"tiles": T}
    variants = {k: variants[k] for k in sorted(variants, key=lambda k: (k.replace(", centred", ""), "centred" in k))}

    # ---- score
    geo_rows = {s: geometry(fr, tiles, levels) for s, fr in frames.items()}
    results, negs = {}, {}
    for name, v in variants.items():
        rng = np.random.default_rng(SEED)
        for s in SETS:
            results[name, s], negs[name, s] = score(v[f"q_{s}"], v["tiles"], geo_rows[s], rng)

    write_outputs(a, frames, geo_rows, variants, results, negs, levels, time.time() - t0)


# ---- outputs --------------------------------------------------------------------------------------------------
def write_outputs(a, frames, geo_rows, variants, results, negs, levels, seconds):
    out = a.out
    cols = ("hit", "cos", "rank", "n_neg", "neg_mean", "neg_max")
    with open(os.path.join(out, "per_frame.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["set", "filename", "alt", "preview_gsd", "level", "status", "n_disc", "n_containing", "n_excluded"]
                   + [f"{v} {m}" for v in variants for m in cols])
        for s, fr in frames.items():
            for i, (fm, gr) in enumerate(zip(fr, geo_rows[s])):
                row = [s, fm["filename"], fm["alt"], round(fm["preview_gsd"], 4), gr["level"], gr["status"],
                       gr["n_disc"], gr["n_containing"], gr.get("n_excluded", "")]
                for v in variants:
                    r = results[v, s][i]
                    row += [("" if r.get(m) is None else round(r[m], 5) if isinstance(r[m], float) else r[m]) for m in cols]
                w.writerow(row)
    with open(os.path.join(out, "negative_samples.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["variant", "set", "level", "cos"])
        for (v, s), smp in negs.items():
            for gr, x in zip(geo_rows[s], smp):
                w.writerows([v, s, gr["level"], round(float(c), 5)] for c in x)

    L = [f"# Drone vs satellite tile similarity ({', '.join(f'{s} {len(fr)}' for s, fr in frames.items())} frames)", "",
         "Searched as serve: deployed grey tile index, level nearest the preview GSD, the search disc around the offset "
         f"prior. Fine-tuned weights: {os.path.relpath(a.ft_weights, ROOT) if os.path.exists(a.ft_weights) else 'not found (skipped)'}. "
         f"Run time {seconds:.0f} s.", ""]

    # retrieval as serve
    def hits(v, s, K):
        return np.array([r["hit"] is not None and r["hit"] <= K for r in results[v, s]])
    alt = {s: np.array([f["alt"] for f in fr]) for s, fr in frames.items()}
    L += ["## Retrieval as serve (held-out frames)", "",
          f"A frame is retrieved when one of the top K candidates kept after NMS lies within half a tile of the true "
          f"footprint centre. Paired against {REFERENCE} (the deployed retrieval): frames gained / lost, sign test.", "",
          "| variant | " + " | ".join(f"hit@{K}" for K in HIT_KS) + f" | vs deployed @{HIT_KS[-1]} | "
          + " | ".join(f"hit@{HIT_KS[-1]} {b}" for b, _, _ in ALT_BANDS) + " |",
          "|---|" + "---|" * (len(HIT_KS) + 1 + len(ALT_BANDS))]
    K = HIT_KS[-1]
    ref = hits(REFERENCE, "heldout", K) if (REFERENCE, "heldout") in results else None
    for v in variants:
        h = hits(v, "heldout", K)
        cmp_s = "-"
        if ref is not None and v != REFERENCE:
            gw, gl = int((h & ~ref).sum()), int((ref & ~h).sum())
            cmp_s = f"{gw} / {gl}, p = {sign_p(gw, gl):.2g}"
        bands = [h[(alt["heldout"] >= lo) & (alt["heldout"] < hi)] for _, lo, hi in ALT_BANDS]
        L.append(f"| {v} | " + " | ".join(f"{100 * hits(v, 'heldout', k).mean():.1f}" for k in HIT_KS) + f" | {cmp_s} | "
                 + " | ".join(f"{100 * b.mean():.1f} (n {len(b)})" if len(b) else "-" for b in bands) + " |")

    # calibration
    L += ["", "## Calibration (thresholds chosen on the tuning frames, scored on the held-out frames)", "",
          "Right tile vs non-matching tiles of the search disc (tiles overlapping the right tile excluded).", "",
          "| variant | AUC tune | AUC held-out | " + " | ".join(
              f"thr @ {100 * r:g} % non-matching (tune) | right tiles passing (held-out) | non-matching passing (held-out)"
              for r in NEG_RATES) + " |", "|---|---|---|" + "---|---|---|" * len(NEG_RATES)]
    pos_neg = {}
    for v in variants:
        for s in SETS:
            pos = np.array([r["cos"] for r in results[v, s] if "cos" in r])
            neg = np.concatenate(negs[v, s]) if negs[v, s] else np.empty(0)
            pos_neg[v, s] = (pos, neg)
    for v in variants:
        (pt, nt), (ph, nh) = pos_neg[v, "tune"], pos_neg[v, "heldout"]
        cells = [f"{auc(pt, nt):.3f}" if len(pt) and len(nt) else "-", f"{auc(ph, nh):.3f}" if len(ph) and len(nh) else "-"]
        for r in NEG_RATES:
            if len(nt) and len(ph):
                thr = float(np.quantile(nt, 1 - r))
                cells += [f"{thr:.3f}", f"{100 * (ph >= thr).mean():.1f} %", f"{100 * (nh >= thr).mean():.1f} %"]
            else:
                cells += ["-"] * 3
        L.append(f"| {v} | " + " | ".join(cells) + " |")

    for s in SETS:
        L += ["", f"## Similarity, {s} frames", ""]
        for v in variants:
            ok = [(r, gr) for r, gr in zip(results[v, s], geo_rows[s]) if "cos" in r]
            pos, neg = pos_neg[v, s]
            L += [f"### {v}", "", f"Frames {len(results[v, s])}, with the right tile in the search disc {len(ok)}."]
            if not ok:
                continue
            ranks = np.array([r["rank"] for r, _ in ok])
            q = np.quantile(pos, [0.05, 0.25, 0.5, 0.75, 0.95])
            L += [f"Cosine to the right tile: mean {pos.mean():.4f}, std {pos.std():.4f}, min {pos.min():.4f}, "
                  f"max {pos.max():.4f}, percentiles 5/25/50/75/95 " + " / ".join(f"{x:.4f}" for x in q) + ".",
                  f"Non-matching disc tiles (sampled): mean {neg.mean():.4f}, std {neg.std():.4f}. Right tile above "
                  f"every non-matching tile: {np.mean([r['cos'] > r['neg_max'] for r, _ in ok]):.3f}.",
                  "Rank among the non-matching disc tiles: " + ", ".join(f"R@{k} {(ranks <= k).mean():.3f}" for k in KS) + ".",
                  "", "| level (m/px) | n | cos mean | cos median | non-matching mean | median rank | R@10 | chance R@10 |",
                  "|---|---|---|---|---|---|---|---|"]
            for g in levels:
                sel = [r for r, gr in ok if gr["level"] == g]
                if not sel:
                    continue
                c, rk = np.array([r["cos"] for r in sel]), np.array([r["rank"] for r in sel])
                L.append(f"| {g:g} | {len(sel)} | {c.mean():.4f} | {np.median(c):.4f} | "
                         f"{np.mean([r['neg_mean'] for r in sel]):.4f} | {np.median(rk):g} | {(rk <= 10).mean():.3f} | "
                         f"{np.mean([min(1.0, 10 / r['n_neg']) for r in sel]):.3f} |")
            L.append("")
    open(os.path.join(out, "summary.md"), "w").write("\n".join(L) + "\n")
    if not a.no_plots:
        plots(out, variants, pos_neg, results, negs, geo_rows, levels)
    end = next(i for i, x in enumerate(L) if x.startswith("## Similarity"))
    print("\n".join(L[:end]))
    print(f"wrote {out}/summary.md, per_frame.csv, negative_samples.csv" + ("" if a.no_plots else ", similarity_*.png"))


def plots(out, variants, pos_neg, results, negs, geo_rows, levels):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    POS, NEG = "#eb6834", "#2a78d6"
    for v in variants:
        pos, neg = pos_neg[v, "heldout"]
        if not len(pos):
            continue
        tag = v.replace(" ", "_").replace(",", "")
        fig, ax = plt.subplots(figsize=(6, 3.6))
        bins = np.linspace(min(pos.min(), neg.min()), max(pos.max(), neg.max()), 50)
        ax.hist(neg, bins=bins, density=True, alpha=0.55, color=NEG, label=f"non-matching (n={len(neg)})")
        ax.hist(pos, bins=bins, density=True, alpha=0.65, color=POS, label=f"right tile (n={len(pos)})")
        ax.set_xlabel("cosine similarity"); ax.set_ylabel("density"); ax.legend(fontsize=8)
        ax.set_title(f"{v}, held-out frames")
        fig.tight_layout(); fig.savefig(os.path.join(out, f"similarity_{tag}.png"), dpi=150); plt.close(fig)
        idx_of = {}
        for i, (r, gr) in enumerate(zip(results[v, "heldout"], geo_rows["heldout"])):
            if "cos" in r:
                idx_of.setdefault(gr["level"], []).append(i)
        used = [g for g in levels if g in idx_of]
        ncol = min(3, len(used)); nrow = math.ceil(len(used) / ncol)
        fig, axs = plt.subplots(nrow, ncol, figsize=(5 * ncol, 3.4 * nrow), squeeze=False)
        for k, g in enumerate(used):
            ax = axs[k // ncol][k % ncol]
            p = np.array([results[v, "heldout"][i]["cos"] for i in idx_of[g]])
            nn = np.concatenate([negs[v, "heldout"][i] for i in idx_of[g]])
            b = np.linspace(min(p.min(), nn.min()), max(p.max(), nn.max()), 30)
            ax.hist(nn, bins=b, density=True, alpha=0.55, color=NEG, label="non-matching")
            ax.hist(p, bins=b, density=True, alpha=0.65, color=POS, label=f"right tile (n={len(p)})")
            ax.set_title(f"level {g:g} m/px", fontsize=9); ax.legend(fontsize=7)
            if len(p) < 20:
                ax.text(0.5, 0.5, f"only {len(p)} frames", transform=ax.transAxes, ha="center", color="#9c3f12")
        for k in range(len(used), nrow * ncol):
            axs[k // ncol][k % ncol].axis("off")
        fig.suptitle(f"{v}, held-out frames, per tile level"); fig.tight_layout()
        fig.savefig(os.path.join(out, f"similarity_{tag}_per_level.png"), dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
