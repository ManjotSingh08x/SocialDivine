"""Offline replay of a patch-token reranker over the top-N candidates of ref2_rerank_headroom.py.

Reads <headroom>/candidates.csv (top-N NMS picks per query, CLS-cosine order, strict/loose hit flags) and the saved
DINOv3-L/16 patch tokens (embeddings/dinov3_l16/{queries,tiles}.npy: 256 patches x 1024, row-major 16 x 16, the
concatenation globally L2-normalised; here each patch is re-normalised). No encoder run.

Per query and candidate tile:
  1. patch cosine matrix S (256 query patches x 256 tile patches); invalid (black) patches are masked;
  2. mutual nearest neighbours (MNN) with cosine >= --min-sim                       -> score "mnn" (count);
  3. each MNN pair votes for the metric offset of the query centre relative to the tile centre (query patch
     centres use the preview's own x/y GSD, tile patches the tile's GSD, so different scales still vote
     consistently); votes binned at one tile patch, 3 x 3 box sum                 -> score "vote" (peak count).
     Both images are north-up, so the true pair should vote for one offset (translation-only verification);
  4. "rrf": reciprocal-rank fusion of the CLS-cosine rank and the vote rank, 1/(60 + r) each (Cormack et al.,
     SIGIR 2009; k = 60 fixed, nothing is fitted on the evaluated queries).

Reported (summary.txt): recall@K within the top-N under the strict and loose hit rules for the CLS-cosine order and
each reranked order, the chance recall of a random order of the same N (exact: 1 - C(N-h,K)/C(N,K), h = hits in
the pool), and the upper bound (any hit in the pool = headroom recall@N). Also "vote_refined": a pick counts when
tile centre + voted offset lands within the strict radius of the true footprint centre (does the vote also
localise inside the tile?). Per-query timings of the GPU matching are logged (this machine, not the Orin).

    python zero_shot_mean_ranking/tools/dinov3/ref2_patch_rerank_replay.py \
        --source artifacts/ref2-dinov3-l16-patch-concat-top450 \
        --headroom artifacts/ref2-dinov3-l16-patch-concat-top450/rerank_headroom/cls_centred_perturbed --device cuda
"""
import argparse
import json
import math
from pathlib import Path
import time

import numpy as np
import pandas as pd

import ref2_patch_retrieval as base
import ref2_gt5km_retrieval as protocol

KS = (1, 2, 4, 8, 16, 32, 64, 128)
GRID = 16          # 256 px / 16 px patches
RRF_K = 60.0
SERVE_TOP_K = 16
PAIRED_KS = (4, 8, 16, 32)


def patch_offsets(width_m, height_m):
    """Metric (east, north) of each patch centre relative to the image centre, row-major 16 x 16."""
    c = (np.arange(GRID) + 0.5) / GRID - 0.5
    east = np.tile(c * width_m, GRID)
    north = np.repeat(-c * height_m, GRID)
    return east, north


def patch_valid(png_path, min_fraction=0.5):
    """(256,) bool: patch has >= min_fraction non-zero pixels in the 256 x 256 image; None if no image."""
    if png_path is None or not Path(png_path).is_file():
        return None
    from PIL import Image
    a = np.asarray(Image.open(png_path))
    if a.ndim == 3:
        a = a[..., :3].max(-1)
    if a.shape[:2] != (256, 256):
        a = np.asarray(Image.fromarray(a).resize((256, 256), Image.NEAREST))
    nz = (a > 0).reshape(GRID, 16, GRID, 16).mean((1, 3))
    return (nz >= min_fraction).ravel()


def match_scores(q, t, q_valid, t_valid, q_east, q_north, t_east, t_north, bin_m, min_sim, torch):
    """q (256, d), t (N, 256, d) unit patches on one device. Returns mnn (N,), vote (N,), offset (N, 2) metres."""
    S = torch.einsum("id,njd->nij", q, t)                                   # (N, 256q, 256t)
    neg = torch.tensor(-4.0, device=S.device, dtype=S.dtype)
    S = torch.where(q_valid[None, :, None] & t_valid[:, None, :], S, neg)
    a = S.argmax(2)                                                         # query patch -> tile patch
    b = S.argmax(1)                                                         # tile patch -> query patch
    qi = torch.arange(S.shape[1], device=S.device)[None].expand_as(a)
    mutual = (torch.gather(b, 1, a) == qi) & (torch.gather(S, 2, a[..., None])[..., 0] >= min_sim)
    mnn = mutual.sum(1)
    # votes: (tile patch position) - (query patch position) = query centre relative to tile centre
    dx = torch.gather(t_east, 1, a) - q_east[None]                          # (N, 256)
    dy = torch.gather(t_north, 1, a) - q_north[None]
    off = int(math.ceil(float(max(dx.abs().max(), dy.abs().max())) / bin_m)) + 2
    G = 2 * off + 1
    bx = torch.clamp(torch.round(dx / bin_m).long() + off, 0, G - 1)
    by = torch.clamp(torch.round(dy / bin_m).long() + off, 0, G - 1)
    idx = (by * G + bx).masked_fill(~mutual, 0)
    hist = torch.zeros(S.shape[0], G * G, device=S.device).scatter_add_(1, idx, mutual.float())
    box = torch.nn.functional.conv2d(hist.view(-1, 1, G, G), torch.ones(1, 1, 3, 3, device=S.device), padding=1)
    box = box.view(S.shape[0], -1)
    # the box sum is flat around a single-bin peak: break ties by the bin's own count (< 1 vote, so the
    # reported vote is still the box sum)
    _, arg = (box + hist * 1e-3).max(1)
    vote = torch.gather(box, 1, arg[:, None])[:, 0]
    off_e = ((arg % G) - off).float() * bin_m
    off_n = ((arg // G) - off).float() * bin_m
    return mnn, vote, torch.stack([off_e, off_n], 1)


def chance_at(n, h, k):
    """P(at least one of h hits among k picks drawn without replacement from n)."""
    if h <= 0 or n <= 0:
        return 0.0
    k = min(k, n)
    if n - h < k:
        return 1.0
    return 1.0 - math.exp(math.lgamma(n - h + 1) - math.lgamma(n - h - k + 1)
                          - math.lgamma(n + 1) + math.lgamma(n - k + 1))


def mcnemar_exact(b, c):
    """Exact two-sided McNemar p-value: b, c = discordant pairs (method-only hits, baseline-only hits)."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired_lines(groups, rule, method_col, ks):
    """Per K: queries where the method hits and CLS misses (b), the reverse (c), exact McNemar p."""
    base_f = [x.sort_values("nms_rank")[f"hit_{rule}"].to_numpy() for x in groups]
    meth_f = [x.sort_values(method_col, ascending=False, kind="stable")[f"hit_{rule}"].to_numpy() for x in groups]
    parts = []
    for k in ks:
        bh = np.array([f[:k].any() for f in base_f])
        mh = np.array([f[:k].any() for f in meth_f])
        b, c = int((mh & ~bh).sum()), int((bh & ~mh).sum())
        parts.append(f"@{k} +{b}/-{c} p={mcnemar_exact(b, c):.3g}")
    return "  ".join(parts)


def recall_at(flags_by_query, k):
    return float(np.mean([bool(np.asarray(f[:k]).any()) for f in flags_by_query])) if flags_by_query else float("nan")


def true_footprint_centres(rows, metas, crs):
    """Ground-truth UAV in the tile CRS minus its offset from the north-up image centre (= footprint centre)."""
    from pyproj import Transformer
    ux, uy = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(
        rows.lon_gtruth.to_numpy(float), rows.lat_gtruth.to_numpy(float))
    out = {}
    for f, x, y, m in zip(rows.filename, np.asarray(ux), np.asarray(uy), metas):
        nu = m["north_up"]
        h, w = nu["shape"]
        px, py = nu["uav_pixel_xy"]
        g = nu["gsd_m_per_px"]
        out[f] = (x - (px - (w - 1) / 2) * g, y - ((h - 1) / 2 - py) * g)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=Path, default=Path("artifacts/ref2-dinov3-l16-patch-concat-top450"))
    ap.add_argument("--headroom", type=Path, required=True, help="output folder of ref2_rerank_headroom.py")
    ap.add_argument("--results", type=Path, help="default: <headroom>/patch_rerank")
    ap.add_argument("--max-n", type=int, default=128, help="rerank only the top max-n CLS candidates per query")
    ap.add_argument("--min-sim", type=float, default=0.0, help="minimum patch cosine of an MNN pair (fixed a priori)")
    ap.add_argument("--strict-tiles", type=float, default=0.5, help="as ref2_rerank_headroom.py --strict-tiles")
    ap.add_argument("--no-mask", action="store_true", help="do not mask black patches from the preview/tile PNGs")
    ap.add_argument("--limit", type=int, help="first N queries only (timing / smoke runs)")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    import torch
    if torch.device(a.device).type == "cuda" and not torch.cuda.is_available():
        ap.error("CUDA unavailable; pass --device cpu explicitly")
    source = a.source.resolve()
    out = (a.results or a.headroom / "patch_rerank").resolve()
    out.mkdir(parents=True, exist_ok=True)

    rows_all = pd.read_csv(source / "selected_frames.csv")
    tiles = pd.read_csv(source / "tiles.csv")
    cands = pd.read_csv(a.headroom / "candidates.csv")
    cands = cands[cands.nms_rank <= a.max_n]
    names = list(dict.fromkeys(cands.filename))[: a.limit] if a.limit else list(dict.fromkeys(cands.filename))
    q_index = {f: i for i, f in enumerate(rows_all.filename)}
    rows = rows_all.set_index("filename").loc[names].reset_index()
    metas = {f: json.loads((source / "queries" / Path(f).stem / "metadata.json").read_text()) for f in names}
    fc = true_footprint_centres(rows, [metas[f] for f in names], tiles.crs.iat[0])
    queries, tile_emb = protocol.load_pair(source, "patch_concat", len(rows_all), len(tiles))
    d = queries.shape[1] // (GRID * GRID)
    dev = torch.device(a.device)
    tile_mask_cache = {}

    def unit_patches(x):
        x = torch.from_numpy(np.array(x, dtype=np.float32, copy=True)).to(dev).view(*x.shape[:-1], GRID * GRID, d)
        return torch.nn.functional.normalize(x, dim=-1)

    def tile_valid(j):
        if a.no_mask or float(tiles.valid_fraction.iat[j]) >= 0.999:
            return None
        if j not in tile_mask_cache:
            tile_mask_cache[j] = patch_valid(source / "tiles" / tiles.file.iat[j])
        return tile_mask_cache[j]

    per_pick, t_io, t_gpu = [], 0.0, 0.0
    for qn, (name, g) in enumerate(cands[cands.filename.isin(names)].groupby("filename", sort=False)):
        g = g.sort_values("nms_rank")
        meta = metas[name]
        pv = meta["north_up_preview"]
        w_m, h_m = pv["ground_extent_m"]
        qe, qnn = patch_offsets(w_m, h_m)
        qv = None if a.no_mask else patch_valid(source / "queries" / Path(name).stem / "north_up_preview.png")
        tidx = g.tile_index.to_numpy()
        tw = tiles.tile_ground_w.to_numpy(float)[tidx]
        th = tiles.tile_ground_h.to_numpy(float)[tidx] if "tile_ground_h" in tiles else tw
        t0 = time.perf_counter()
        order = np.argsort(tidx)                         # sorted reads from the memmap
        T = np.empty((len(tidx), tile_emb.shape[1]), np.float32)
        T[order] = tile_emb[tidx[order]]
        Q = np.asarray(queries[q_index[name]], np.float32)
        t1 = time.perf_counter()
        te = np.stack([patch_offsets(x, y)[0] for x, y in zip(tw, th)])
        tn = np.stack([patch_offsets(x, y)[1] for x, y in zip(tw, th)])
        tv = np.stack([v if v is not None else np.ones(GRID * GRID, bool) for v in map(tile_valid, tidx)])
        with torch.inference_mode():
            mnn, vote, offs = match_scores(
                unit_patches(Q), unit_patches(T),
                torch.from_numpy(qv if qv is not None else np.ones(GRID * GRID, bool)).to(dev),
                torch.from_numpy(tv).to(dev),
                torch.from_numpy(qe).float().to(dev), torch.from_numpy(qnn).float().to(dev),
                torch.from_numpy(te).float().to(dev), torch.from_numpy(tn).float().to(dev),
                float(tw[0]) / GRID, a.min_sim, torch)
            if dev.type == "cuda":
                torch.cuda.synchronize()
        t2 = time.perf_counter()
        t_io, t_gpu = t_io + (t1 - t0), t_gpu + (t2 - t1)
        cx, cy = tiles.center_x.to_numpy(float)[tidx], tiles.center_y.to_numpy(float)[tidx]
        offs = offs.cpu().numpy()
        ref_err = np.hypot(cx + offs[:, 0] - fc[name][0], cy + offs[:, 1] - fc[name][1])
        for k, row in enumerate(g.itertuples(index=False)):
            per_pick.append(dict(filename=name, alt=float(rows_all.alt.iat[q_index[name]]), cover_gsd=row.cover_gsd,
                                 nms_rank=row.nms_rank, tile_index=row.tile_index, cosine=row.cosine,
                                 mnn=int(mnn[k]), vote=float(vote[k]), off_e_m=float(offs[k, 0]),
                                 off_n_m=float(offs[k, 1]), refined_err_m=round(float(ref_err[k]), 1),
                                 hit_strict=bool(row.hit_strict), hit_loose=bool(row.hit_loose),
                                 hit_refined=bool(ref_err[k] <= a.strict_tiles * tw[k])))
        if (qn + 1) % 25 == 0 or qn + 1 == len(names):
            print(f"{qn + 1}/{len(names)} queries | read {t_io / (qn + 1):.2f} s/query | "
                  f"match {t_gpu / (qn + 1) * 1000:.0f} ms/query ({len(g)} tiles)", flush=True)

    P = pd.DataFrame(per_pick)
    P["rank_vote"] = P.groupby("filename").vote.rank(ascending=False, method="first")
    P["rank_cos"] = P.nms_rank.astype(float)
    P["rrf"] = 1 / (RRF_K + P.rank_cos) + 1 / (RRF_K + P.rank_vote)
    P.to_csv(out / "reranked_candidates.csv", index=False)

    n_pool = a.max_n
    ks = tuple(k for k in KS if k <= n_pool)
    orders = {"cosine (CLS, as retrieved)": ("nms_rank", True), "mnn count": ("mnn", False),
              "vote peak": ("vote", False), "rrf(cosine, vote)": ("rrf", False)}
    lines = [f"{source.name} | patch rerank of {a.headroom.name} | {P.filename.nunique()} queries | top {n_pool} "
             f"| min_sim {a.min_sim} | mask {'off' if a.no_mask else 'on'} | match {t_gpu / max(1, len(names)) * 1000:.0f} "
             f"ms/query, read {t_io / max(1, len(names)):.2f} s/query on this machine", ""]
    bands = [("all queries", P)] + [(f"alt {lo}-{hi if math.isfinite(hi) else 'inf'} m",
                                     P[(P.alt >= lo) & (P.alt < hi)])
                                    for lo, hi in ((0, 300), (300, 1000), (1000, 2000), (2000, math.inf))]
    for rule in ("strict", "loose"):
        lines.append(f"recall@K within the top {n_pool}, {rule.upper()} hit:")
        for bname, B in bands:
            if B.empty:
                continue
            groups = [x for _, x in B.groupby("filename")]
            lines.append(f"[{bname}, n={len(groups)}]")
            for label, (col, asc) in orders.items():
                flags = [x.sort_values(col, ascending=asc, kind="stable")[f"hit_{rule}"].to_numpy() for x in groups]
                lines.append(f"  {label:<28} " + "  ".join(f"@{k} {recall_at(flags, k):6.1%}" for k in ks))
            ch = [np.mean([chance_at(len(x), int(x[f'hit_{rule}'].sum()), k) for x in groups]) for k in ks]
            lines.append(f"  {'chance (random order of pool)':<28} " + "  ".join(f"@{k} {v:6.1%}" for k, v in zip(ks, ch)))
            ub = np.mean([x[f"hit_{rule}"].any() for x in groups])
            lines.append(f"  {'upper bound (hit in pool)':<28} {ub:6.1%}")
            for label, col in (("paired vs CLS: vote", "vote"), ("paired vs CLS: mnn", "mnn"),
                               ("paired vs CLS: rrf", "rrf")):
                lines.append(f"  {label:<28} {paired_lines(groups, rule, col, PAIRED_KS)}")
        lines.append("")
    lines += ["paired: +b/-c = queries the reranked order hits within K and CLS misses / the reverse; p = exact "
              "two-sided McNemar test. Several methods, K and bands are tested, so treat single p < 0.05 with care "
              "(e.g. Bonferroni over the 3 methods x 4 K = 12 tests of one row: p < 0.004).", ""]
    groups = [x for _, x in P.groupby("filename")]
    flags = [x.sort_values("vote", ascending=False, kind="stable").hit_refined.to_numpy() for x in groups]
    lines.append("vote_refined (vote order; tile centre + voted offset within the strict radius of the truth): "
                 + "  ".join(f"@{k} {recall_at(flags, k):6.1%}" for k in ks))
    k0 = SERVE_TOP_K
    if k0 in ks:
        base_f = [x.sort_values("nms_rank").hit_strict.to_numpy() for x in groups]
        vote_f = [x.sort_values("vote", ascending=False, kind="stable").hit_strict.to_numpy() for x in groups]
        bh = np.array([f[:k0].any() for f in base_f])
        vh = np.array([f[:k0].any() for f in vote_f])
        b, c = int((vh & ~bh).sum()), int((bh & ~vh).sum())
        lines += ["", f"AT THE SERVE BUDGET K={k0} (strict): CLS {recall_at(base_f, k0):.1%} -> vote rerank "
                      f"{recall_at(vote_f, k0):.1%}; chance {np.mean([chance_at(len(x), int(x.hit_strict.sum()), k0) for x in groups]):.1%}; "
                      f"upper bound {np.mean([x.hit_strict.any() for x in groups]):.1%}; paired +{b}/-{c}, "
                      f"exact McNemar p = {mcnemar_exact(b, c):.3g}."]
    text = "\n".join(lines)
    (out / "summary.txt").write_text(text + "\n")
    print(text)
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
