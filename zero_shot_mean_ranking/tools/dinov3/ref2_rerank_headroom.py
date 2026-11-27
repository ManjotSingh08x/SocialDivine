"""Reranker headroom on the saved ref2 DINOv3-L/16 cache: recall@N of a true tile in the top-N candidates.

A reranker between coarse retrieval and fine matching can only promote a true tile that is already in the pool it
reranks. This scores the saved query/tile embeddings (no encoder run) and reports recall@N for N up to --max-n,
next to the recall of a RANDOM order of the same candidates (the chance baseline: with few, large tiles, 16 NMS
picks can cover much of the disc whatever the order).

Protocol (same loaders and labels as ref2_gt5km_retrieval.py / ref2_patch_retrieval.py):
  * each query searches ONE covering GSD (base.geometry cover_gsd);
  * search centre: --centre perturbed (default) moves the prior uniformly in area up to --perturb-max-m from the
    truth, seeded, as submission/tools/perturb_sc.py; --centre gt reproduces the GT-centred disc of the old runs
    (optimistic: the disc is centred on the answer);
  * candidates: tile centres within 5 km + --margin-m + half the tile diagonal of the search centre, so a tile
    holding the truth is always inside the disc when the truth is within 5 km of the prior;
  * NMS: greedy, radius --nms-tiles x tile ground size (serve's NMS_RADIUS_TILES); the NMS list is what a reranker
    over the top N would see.

Two hit rules:
  strict  the tile centre is within --strict-tiles x tile size of the TRUE FOOTPRINT CENTRE (ground-truth UAV
          position minus the nadir-to-image-centre offset), as submission/scripts/diagnose_stages.py. This is what
          the fine-matching crop (query extent + 0.5 tile margin around the candidate) reliably covers. Headline.
  loose   the tile footprint contains the ground-truth UAV position (base.geometry "contains"); in the NMS list a
          pick also counts when a containing tile lies within the NMS radius of it. Comparable with the old runs'
          "rank" (rank_raw_loose with --centre gt), but generous: the UAV can be ~1.2 tiles from the pick.

Outputs in --results: summary.txt, frames.csv (per query: ranks under both rules, chance recall@K) and
candidates.csv (top --max-n NMS picks per query with the global tile index = row of tiles.csv and of the embedding
arrays, cosine, hits), so cheap rerankers (CSLS, neighbour smoothing, score fusion) can be replayed later.

    python zero_shot_mean_ranking/tools/dinov3/ref2_rerank_headroom.py \
        --source artifacts/ref2-dinov3-l16-patch-concat-top450 --embedding cls --variant centred \
        --frames <...>/train100_val400_jointpca/validation_frames.csv \
        --query-mean <...>/calibration/cls_mean.npy --device cuda
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

import ref2_patch_retrieval as base
import ref2_gt5km_retrieval as protocol

KS = (1, 2, 4, 8, 16, 32, 64, 128)
ALT_BANDS = [(0, 300), (300, 1000), (1000, 2000), (2000, math.inf)]  # submission/evidence/dev_eval.py
M_PER_DEG_LAT = 111320.0
SERVE_TOP_K = 16  # submission/code/sd/settings.py TOP_K (reference line only: a different dataset and tiling)


def perturbed_priors(rows, max_m, seed):
    """Prior moved from the truth uniformly in area within max_m (submission/tools/perturb_sc.py recipe)."""
    rng = np.random.default_rng(seed)
    n = len(rows)
    r = max_m * np.sqrt(rng.random(n))
    th = 2 * np.pi * rng.random(n)
    lat_gt, lon_gt = rows.lat_gtruth.to_numpy(float), rows.lon_gtruth.to_numpy(float)
    lat = lat_gt + r * np.cos(th) / M_PER_DEG_LAT
    lon = lon_gt + r * np.sin(th) / (M_PER_DEG_LAT * np.cos(np.radians(lat_gt)))
    return lat, lon, r


def nms_pick(order, x, y, radius_m, max_n):
    """Greedy NMS over `order` (indices into x/y, best first); same rule as Localiser.candidates."""
    if radius_m <= 0:
        return [int(i) for i in order[:max_n]]
    picked, px, py = [], [], []
    r2 = radius_m * radius_m * (1 + 1e-9)
    for i in order:
        if px:
            dx, dy = np.asarray(px) - x[i], np.asarray(py) - y[i]
            if (dx * dx + dy * dy <= r2).any():
                continue
        picked.append(int(i))
        px.append(x[i])
        py.append(y[i])
        if len(picked) >= max_n:
            break
    return picked


def pick_hits(picked, true_ids, x, y, radius_m):
    """Loose rule: a pick is a hit when it is a true tile or a true tile lies within the NMS radius of it."""
    picked = np.asarray(picked, dtype=int)
    hit = np.isin(picked, true_ids)
    if radius_m > 0 and len(true_ids) and len(picked):
        d2 = (x[picked, None] - x[None, true_ids]) ** 2 + (y[picked, None] - y[None, true_ids]) ** 2
        hit |= (d2 <= radius_m * radius_m * (1 + 1e-9)).any(1)
    return hit


def strict_hits(idx, x, y, fc_xy, radius_m):
    """Strict rule: the tile centre is within radius_m of the true footprint centre."""
    idx = np.asarray(idx, dtype=int)
    return np.hypot(x[idx] - fc_xy[0], y[idx] - fc_xy[1]) <= radius_m


def first_rank(flags):
    idx = np.flatnonzero(flags)
    return int(idx[0]) + 1 if idx.size else None


def evaluate_order(order, sx, sy, nms_r, max_n, true_local, fc_xy, strict_r):
    """NMS list of one ordering and its hits under both rules."""
    picked = nms_pick(order, sx, sy, nms_r, max_n)
    loose = pick_hits(picked, true_local, sx, sy, nms_r)
    strict = strict_hits(picked, sx, sy, fc_xy, strict_r)
    return picked, loose, strict


def chance_recall(local, sx, sy, nms_r, max_n, true_local, fc_xy, strict_r, ks, n_seeds, rng):
    """Mean recall@K over n_seeds random orders of the same candidates: {'strict': [..], 'loose': [..]}."""
    acc = {"strict": np.zeros(len(ks)), "loose": np.zeros(len(ks))}
    for _ in range(n_seeds):
        _, loose, strict = evaluate_order(rng.permutation(local), sx, sy, nms_r, max_n, true_local, fc_xy, strict_r)
        for rule, flags in (("strict", strict), ("loose", loose)):
            r = first_rank(flags)
            acc[rule] += [r is not None and r <= k for k in ks]
    return {k: v / max(1, n_seeds) for k, v in acc.items()}


def recall_vals(ranks, ks):
    n = len(ranks)
    return [sum(r is not None and not pd.isna(r) and r <= k for r in ranks) / n for k in ks] if n else []


def fmt_line(name, n, vals, ks):
    return f"{name:<26} n={n:4d} | " + "  ".join(f"@{k} {v:6.1%}" for k, v in zip(ks, vals))


def summarise(recs, ks, header, n_seeds):
    df = pd.DataFrame(recs)
    bands = [("all queries", df)] + [
        (f"alt {lo}-{hi if math.isfinite(hi) else 'inf'} m", df[(df.alt >= lo) & (df.alt < hi)])
        for lo, hi in ALT_BANDS]
    lines = [header, f"reachable (a true tile in the disc): strict {int(df.reachable_strict.sum())}/{len(df)}, "
                     f"loose {int(df.reachable.sum())}/{len(df)}", ""]
    for rule, title in (("strict", "STRICT hit (tile centre within the strict radius of the true footprint centre)"),
                        ("loose", "LOOSE hit (tile contains the UAV; NMS picks also count suppressed true tiles)")):
        lines.append(f"recall@N, NMS list, {title}; 'chance' = random order, {n_seeds} seeds:")
        for name, band in bands:
            if not len(band):
                continue
            real = recall_vals(band[f"rank_nms_{rule}"].tolist(), ks)
            chance = [band[f"chance_{rule}_at_{k}"].mean() for k in ks]
            lines += [fmt_line(name, len(band), real, ks),
                      fmt_line("  chance", len(band), chance, ks),
                      fmt_line("  real - chance", len(band), [a - b for a, b in zip(real, chance)], ks)]
        lines.append("")
    lines.append("recall@N, plain cosine order (no NMS):")
    for rule in ("strict", "loose"):
        lines.append(fmt_line(f"all queries, {rule}", len(df), recall_vals(df[f"rank_raw_{rule}"].tolist(), ks), ks))
    r = df.rank_raw_loose.dropna()
    if len(r):
        lines.append(f"rank_raw_loose (old per_frame 'rank' with --centre gt): median {r.median():g}, "
                     f"mean {r.mean():.1f}, worst {r.max():g}; candidates per query: median {df.n_candidates.median():g}")
    k0, big = SERVE_TOP_K, max(ks)
    if k0 in ks:
        at = lambda k: (df.rank_nms_strict.notna() & (df.rank_nms_strict <= k)).mean()
        ch = lambda k: df[f"chance_strict_at_{k}"].mean()
        lines += ["", f"HEADROOM (strict) at the serve budget K={k0}: real recall@{k0} {at(k0):.1%} "
                      f"(chance {ch(k0):.1%}); a perfect reranker over the top {big} could reach {at(big):.1%} "
                      f"(chance {ch(big):.1%}) with the same {k0} fine-matching calls: +{at(big) - at(k0):.1%} of "
                      f"queries. Treat a band as informative only where real recall is clearly above chance."]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=Path, default=Path("artifacts/ref2-dinov3-l16-patch-concat-top450"))
    ap.add_argument("--results", type=Path, help="default: <source>/rerank_headroom/<embedding>_<variant>_<centre>")
    ap.add_argument("--embedding", choices=("cls", "patch_concat"), default="cls")
    ap.add_argument("--variant", choices=("raw", "centred"), default="centred")
    ap.add_argument("--query-mean", type=Path,
                    help="centred: query mean (.npy, D) fitted on calibration frames only, e.g. the train-100 "
                         "cls_mean.npy of ref2_train100_val400.py. Without it the opposite-fold mean over all "
                         "450 queries is used (as ref2_patch_retrieval), which includes the evaluated queries.")
    ap.add_argument("--frames", type=Path, help="CSV with a filename column: evaluate only these (held-out split)")
    ap.add_argument("--centre", choices=("perturbed", "gt", "metadata"), default="perturbed")
    ap.add_argument("--prior-metadata", type=Path, help="CSV with filename, lat_sc and lon_sc for --centre metadata")
    ap.add_argument("--perturb-max-m", type=float, default=5000.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--radius-m", type=float, default=5000.0)
    ap.add_argument("--margin-m", type=float, default=500.0)
    ap.add_argument("--exact-radius", action="store_true",
                    help="Filter tile centres by --radius-m alone, without margin or tile-diagonal padding")
    ap.add_argument("--nms-tiles", type=float, default=0.5, help="0 disables NMS")
    ap.add_argument("--strict-tiles", type=float, default=0.5,
                    help="strict hit radius around the true footprint centre, in tile sizes")
    ap.add_argument("--chance-seeds", type=int, default=20, help="random orders per query for the chance baseline")
    ap.add_argument("--max-n", type=int, default=max(KS))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tile-chunk", type=int, default=256)
    ap.add_argument("--query-chunk", type=int, default=450)
    a = ap.parse_args()

    source = a.source.resolve()
    out = (a.results or source / "rerank_headroom" / f"{a.embedding}_{a.variant}_{a.centre}").resolve()
    if out == source or out in source.parents:
        ap.error("--results must be separate from the source directory")
    out.mkdir(parents=True, exist_ok=True)

    rows_all = pd.read_csv(source / "selected_frames.csv")
    tiles = pd.read_csv(source / "tiles.csv")
    levels = sorted(json.loads((source / "levels.json").read_text())["gsd_m"])
    if tiles.crs.nunique() != 1:
        ap.error("tiles.csv spans several CRSs; NMS needs one metric grid")
    sel = np.arange(len(rows_all))
    if a.frames:
        keep = set(pd.read_csv(a.frames).filename)
        sel = np.flatnonzero(rows_all.filename.isin(keep).to_numpy())
        missing = keep - set(rows_all.filename)
        if missing:
            print(f"WARNING: {len(missing)} --frames entries are not in the cache and are skipped", flush=True)
    if not len(sel):
        ap.error("no queries selected")
    rows = rows_all.iloc[sel].reset_index(drop=True).copy()
    metas = [json.loads((source / "queries" / Path(f).stem / "metadata.json").read_text()) for f in rows.filename]

    if a.centre == "metadata":
        if a.prior_metadata is None:
            ap.error("--centre metadata requires --prior-metadata")
        priors = pd.read_csv(a.prior_metadata).set_index("filename", verify_integrity=True)
        xy = priors.reindex(rows.filename)[["lat_sc", "lon_sc"]].to_numpy(float)
        if not np.isfinite(xy).all():
            ap.error("--prior-metadata must contain finite search coordinates for every selected query")
        rows["lat_sc"], rows["lon_sc"] = xy.T
        prior_off = base.center_distance_m(rows.lat_sc, rows.lon_sc, rows.lat_gtruth, rows.lon_gtruth)
    elif a.centre == "perturbed":
        rows["lat_sc"], rows["lon_sc"], prior_off = perturbed_priors(rows, a.perturb_max_m, a.seed)
    else:
        rows["lat_sc"], rows["lon_sc"], prior_off = rows.lat_gtruth, rows.lon_gtruth, np.zeros(len(rows))

    import ir_eo_tile_retrieval as old
    import torch
    from pyproj import Transformer
    if torch.device(a.device).type == "cuda" and not torch.cuda.is_available():
        ap.error("CUDA unavailable; pass --device cpu explicitly")
    # radius 0 -> cand = all tiles; the disc is applied below with a per-level radius
    frames = base.geometry(rows, metas, tiles, levels, 0, old, search_center="prior")
    # true footprint centre in the tile CRS: UAV truth minus the UAV's offset from the north-up image centre
    to_crs = Transformer.from_crs("EPSG:4326", tiles.crs.iat[0], always_xy=True)
    ux, uy = to_crs.transform(rows.lon_gtruth.to_numpy(float), rows.lat_gtruth.to_numpy(float))
    fc = np.stack([np.asarray(ux) - [f["east_off_m"] for f in frames],
                   np.asarray(uy) - [f["north_off_m"] for f in frames]], 1)

    queries, tile_emb = protocol.load_pair(source, a.embedding, len(rows_all), len(tiles))
    offsets = None
    if a.variant == "centred":
        if a.query_mean:
            mu = np.load(a.query_mean).astype(np.float32)
            if mu.shape != (queries.shape[1],):
                ap.error(f"--query-mean has shape {mu.shape}, expected ({queries.shape[1]},)")
            offsets = np.broadcast_to(mu, queries.shape)
        else:
            offsets = base.query_centres(queries)

    ks = tuple(k for k in KS if k <= a.max_n)
    rng = np.random.default_rng(a.seed + 1)
    gsd_col = tiles.gsd.round(6).to_numpy()
    cx, cy = tiles.center_x.to_numpy(float), tiles.center_y.to_numpy(float)
    recs, cands = [], []
    for g in levels:
        ids = [i for i, f in enumerate(frames) if f["cover_gsd"] == g]
        if not ids:
            continue
        level_idx = np.flatnonzero(np.isclose(gsd_col, g))
        tile_w = float(tiles.tile_ground_w.iloc[level_idx[0]])
        radius = a.radius_m if a.exact_radius else a.radius_m + a.margin_m + tile_w * math.sqrt(2) / 2
        lat_t, lon_t = tiles.center_lat.to_numpy()[level_idx], tiles.center_lon.to_numpy()[level_idx]
        cand = {i: old.haversine_m(rows.lat_sc.iat[i], rows.lon_sc.iat[i], lat_t, lon_t) <= radius for i in ids}
        union = np.zeros(len(level_idx), dtype=bool)
        for m in cand.values():
            union |= m
        subset = level_idx[union]
        print(f"GSD {g:g}: {len(ids)} queries, {len(subset)}/{len(level_idx)} candidate tiles, "
              f"disc radius {radius:.0f} m", flush=True)
        tile_offset = base.reference_centre(tile_emb, level_idx) if a.variant == "centred" else None
        scores = base.cosine_scores(queries, tile_emb, subset, a.device, a.tile_chunk, a.query_chunk,
                                    query_indices=sel[ids], query_offsets=offsets, tile_offset=tile_offset)
        nms_r, strict_r = a.nms_tiles * tile_w, a.strict_tiles * tile_w
        sx, sy = cx[subset], cy[subset]
        for row_s, i in zip(scores, ids):
            f = frames[i]
            local = np.flatnonzero(cand[i][union])
            contains = f["contains"][subset]
            in_disc = np.zeros(len(subset), dtype=bool)
            in_disc[local] = True
            true_local = np.flatnonzero(contains & in_disc)
            strict_all = strict_hits(np.arange(len(subset)), sx, sy, fc[i], strict_r) & in_disc
            order = local[np.argsort(-row_s[local], kind="stable")]
            picked, loose, strict = evaluate_order(order, sx, sy, nms_r, a.max_n, true_local, fc[i], strict_r)
            chance = chance_recall(local, sx, sy, nms_r, a.max_n, true_local, fc[i], strict_r, ks,
                                   a.chance_seeds, rng)
            rec = dict(filename=f["filename"], alt=f["alt"], cover_gsd=g, tile_ground_m=tile_w,
                       prior_offset_m=round(float(prior_off[i]), 1), n_candidates=int(local.size),
                       n_true_tiles=int(true_local.size), reachable=bool(true_local.size),
                       reachable_strict=bool(strict_all.any()),
                       rank_nms_strict=first_rank(strict), rank_nms_loose=first_rank(loose),
                       rank_raw_strict=first_rank(strict_all[order]), rank_raw_loose=first_rank(contains[order]),
                       top_cosine=float(row_s[order[0]]) if order.size else np.nan,
                       true_best_cosine=float(row_s[true_local].max()) if true_local.size else np.nan)
            for rule in ("strict", "loose"):
                rec.update({f"chance_{rule}_at_{k}": round(float(v), 4) for k, v in zip(ks, chance[rule])})
            recs.append(rec)
            for k, (j, hl, hs) in enumerate(zip(picked, loose, strict), 1):
                cands.append(dict(filename=f["filename"], cover_gsd=g, nms_rank=k, tile_index=int(subset[j]),
                                  file=tiles.file.iat[subset[j]], cosine=round(float(row_s[j]), 6),
                                  contains=bool(contains[j]), hit_loose=bool(hl), hit_strict=bool(hs)))
        del scores

    pd.DataFrame(recs).to_csv(out / "frames.csv", index=False)
    pd.DataFrame(cands, columns=["filename", "cover_gsd", "nms_rank", "tile_index", "file",
                                "cosine", "contains", "hit_loose", "hit_strict"]).to_csv(
        out / "candidates.csv", index=False)
    radius_label = (f"disc {a.radius_m:.0f} m, exact tile-centre radius" if a.exact_radius
                    else f"disc {a.radius_m:.0f}+{a.margin_m:.0f} m + half tile diagonal")
    header = (f"{source.name} | {a.embedding} {a.variant}"
              f"{' (query mean ' + a.query_mean.name + ')' if a.query_mean else (' (opposite-fold query mean, in-sample)' if a.variant == 'centred' else '')}"
              f" | {len(recs)} queries{' from ' + a.frames.name if a.frames else ''} | centre {a.centre}"
              f"{f' (<= {a.perturb_max_m:.0f} m, seed {a.seed})' if a.centre == 'perturbed' else ''}"
              f" | {radius_label} | NMS {a.nms_tiles} tiles"
              f" | strict {a.strict_tiles} tiles")
    text = summarise(recs, ks, header, a.chance_seeds)
    (out / "summary.txt").write_text(text + "\n")
    print(text)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
