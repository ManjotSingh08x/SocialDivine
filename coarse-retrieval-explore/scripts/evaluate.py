"""Evaluate coarse-retrieval pipelines on a dev-set split (CONTRACTS.md section 8).

usage: evaluate.py CONFIG [CONFIG ...] --split tune|test [--limit N] [--frames id1,id2]
                   [--processed-dir DIR] [--reports-dir DIR] [--device cpu|cuda]

Ground truth (lat_gt, lon_gt, centre offsets) is read only here, never by the retriever.
Writes results/<split>/<pipeline id>/{frames.csv, candidates.csv, summary.json, debug/<frame_id>.npz}.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import os
import sys
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

_CRE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _CRE_ROOT not in sys.path:
    sys.path.insert(0, _CRE_ROOT)

from cre import config  # noqa: E402
from cre import resources  # noqa: E402
from cre.index import TileIndex  # noqa: E402
from cre.pca import PCAModel, project_patches, project_valid  # noqa: E402
from cre.qcache import load_frames, load_query  # noqa: E402
from cre.registry import build_retriever, load_cfg_query, load_config  # noqa: E402
from cre.retriever import CoarseRetriever  # noqa: E402
from cre.types import Frame, Query, RetrievalResult, TokenBundle  # noqa: E402
from cre.vendor.geo import haversine_m, local_to_latlon  # noqa: E402

LOSS_CAUSES = ("hit", "outside_index", "nms_drop", "shortlist_miss", "rerank_drop", "global_miss")
HIT_KS = (1, 2, 4, 8, 16)
BAND_KS = (1, 2, 4, 8, 16, 32, 64, 100, 200)
SHORTLIST_NS = (16, 32, 50, 100, 200, 400, 1000)
TOP_N_CANDS = 16

FRAME_COLUMNS = [
    "frame_id", "split", "band", "alt", "aspect", "level", "tile_m", "n_disc", "prior_offset_m",
    "true_row", "true_dist_m", "best_hit_global_rank", "in_shortlist", "best_hit_order_rank", "first_hit_rank",
    "hit_at_1", "hit_at_2", "hit_at_4", "hit_at_8", "hit_at_16", "loss_cause", "offset_err_m",
    "t_global_ms", "t_rerank_ms", "t_nms_ms", "t_total_ms",
]
CAND_COLUMNS = [
    "frame_id", "rank", "row", "lat", "lon", "tile_lat", "tile_lon", "global_score", "rerank_score",
    "fused_score", "off_e", "off_n", "dist_m", "hit",
]


# ---- ground truth ----------------------------------------------------------------------------------------------

def footprint(frame: Frame) -> Tuple[float, float]:
    """Footprint centre: local_to_latlon(centre_off_e, centre_off_n, lat_gt, lon_gt)."""
    lat, lon = local_to_latlon(frame.centre_off_e, frame.centre_off_n, frame.lat_gt, frame.lon_gt)
    return float(lat), float(lon)


def _true_tile(result: RetrievalResult, index: TileIndex, fp: Tuple[float, float]):
    """(disc position, row, distance m) of the disc tile whose centre is nearest the footprint centre."""
    rows = result.disc_rows
    if rows.size == 0:
        return -1, -1, float("nan")
    d = haversine_m(index.lat[rows], index.lon[rows], fp[0], fp[1])
    p = int(np.argmin(d))
    return p, int(rows[p]), float(d[p])


def _opt(v):
    """None for NaN / None, else the value (used so CSV cells stay empty)."""
    if v is None:
        return None
    if isinstance(v, float) and not np.isfinite(v):
        return None
    return v


# ---- per-frame metrics -----------------------------------------------------------------------------------------

def frame_metrics(result: RetrievalResult, frame: Frame, index: TileIndex, aspect: str,
                  has_reranker: bool, max_k: int = config.EVAL_MAX_K) -> dict:
    """All frames.csv columns (CONTRACTS.md section 8) for one frame. Uses the ground truth."""
    fp = footprint(frame)
    half = result.tile_m / 2.0
    rows = result.disc_rows
    n = int(rows.size)

    # tiles whose centre is within tile_m/2 of the footprint centre
    if n:
        d_disc = haversine_m(index.lat[rows], index.lon[rows], fp[0], fp[1])
        hit_pos = np.flatnonzero(d_disc <= half)
    else:
        hit_pos = np.zeros(0, np.int64)
    _, true_row, true_dist = _true_tile(result, index, fp)
    hit_rows = rows[hit_pos] if hit_pos.size else np.zeros(0, np.int64)
    outside = hit_pos.size == 0

    # global rank of the best hit tile (1-based, np.argsort(-disc_scores) as in the retriever)
    best_global = None
    if not outside:
        gorder = np.argsort(-result.disc_scores)
        grank = np.empty(n, np.int64)
        grank[gorder] = np.arange(1, n + 1)
        best_global = int(grank[hit_pos].min())

    order_rows = result.order_rows
    ord_index = {int(r): i for i, r in enumerate(order_rows.tolist())}
    best_order = None
    if not outside:
        best_order = min(ord_index[int(r)] for r in hit_rows.tolist()) + 1

    in_sl = None
    if has_reranker:
        sl = set(result.shortlist_rows.tolist())
        in_sl = int(any(int(r) in sl for r in hit_rows.tolist()))

    cands = result.candidates
    cand_dist = [float(haversine_m(c.lat, c.lon, fp[0], fp[1])) for c in cands]
    first = None
    for c, dd in zip(cands, cand_dist):
        if dd <= half:
            first = int(c.rank)
            break

    # loss cause, in the order of CONTRACTS.md section 8
    top = cands[:TOP_N_CANDS]
    if first is not None and first <= TOP_N_CANDS:
        cause = "hit"
    elif outside:
        cause = "outside_index"
    else:
        if len(top) >= TOP_N_CANDS:
            pos16 = ord_index[int(top[TOP_N_CANDS - 1].row)]
        else:
            pos16 = len(order_rows)
        if any(ord_index[int(r)] < pos16 for r in hit_rows.tolist()):
            cause = "nms_drop"
        elif has_reranker and not in_sl:
            cause = "shortlist_miss"
        elif has_reranker:
            cause = "rerank_drop"
        else:
            cause = "global_miss"

    offset_err = None
    if first is not None and any(c.offset_m is not None for c in cands):
        offset_err = cand_dist[[int(c.rank) for c in cands].index(first)]

    tm = result.timings_ms
    return {
        "frame_id": frame.frame_id,
        "split": frame.split,
        "band": frame.band,
        "alt": frame.alt,
        "aspect": aspect,
        "level": float(result.level),
        "tile_m": float(result.tile_m),
        "n_disc": n,
        "prior_offset_m": float(haversine_m(frame.lat_sc, frame.lon_sc, frame.lat_gt, frame.lon_gt)),
        "true_row": true_row,
        "true_dist_m": true_dist,
        "best_hit_global_rank": best_global,
        "in_shortlist": in_sl,
        "best_hit_order_rank": best_order,
        "first_hit_rank": first,
        **{f"hit_at_{k}": int(first is not None and first <= k) for k in HIT_KS},
        "loss_cause": cause,
        "offset_err_m": _opt(offset_err),
        "t_global_ms": float(tm.get("global", 0.0)),
        "t_rerank_ms": float(tm.get("shortlist", 0.0) + tm.get("rerank", 0.0)),
        "t_nms_ms": float(tm.get("nms", 0.0)),
        "t_total_ms": float(tm.get("total", 0.0)),
    }


def candidate_rows(result: RetrievalResult, frame: Frame, index: TileIndex) -> List[dict]:
    """candidates.csv rows (top TOP_N_CANDS) for one frame. off_e/off_n are 0 when there is no reranker offset."""
    fp = footprint(frame)
    half = result.tile_m / 2.0
    out = []
    for c in result.candidates[:TOP_N_CANDS]:
        dist = float(haversine_m(c.lat, c.lon, fp[0], fp[1]))
        off_e, off_n = c.offset_m if c.offset_m is not None else (0.0, 0.0)
        out.append({
            "frame_id": frame.frame_id, "rank": c.rank, "row": c.row,
            "lat": c.lat, "lon": c.lon, "tile_lat": c.tile_lat, "tile_lon": c.tile_lon,
            "global_score": c.global_score,
            "rerank_score": _opt(c.rerank_score), "fused_score": _opt(c.fused_score),
            "off_e": off_e, "off_n": off_n, "dist_m": dist, "hit": int(dist <= half),
        })
    return out


# ---- summary ---------------------------------------------------------------------------------------------------

def _frac(vals: Sequence[bool]) -> Optional[float]:
    vals = list(vals)
    return float(np.mean(vals)) if vals else None


def summarise(rows: List[dict], cfg: dict, split: str, stores: Optional[dict] = None,
              created: Optional[str] = None) -> dict:
    """summary.json content (CONTRACTS.md section 8) from the per-frame metric dicts of frame_metrics()."""
    bands = sorted({r["band"] for r in rows})
    first = [r["first_hit_rank"] for r in rows]
    best = [r["best_hit_global_rank"] for r in rows]

    def hit_curve(subset, ks):
        return {str(k): _frac([f is not None and f <= k for f in [r["first_hit_rank"] for r in subset]])
                for k in ks}

    def causes(subset):
        out = {c: 0 for c in LOSS_CAUSES}
        for r in subset:
            out[r["loss_cause"]] += 1
        return out

    le16 = [f for f in first if f is not None and f <= TOP_N_CANDS]
    medians = {}
    for key in ("global", "rerank", "nms", "total"):
        vals = [r[f"t_{key}_ms"] for r in rows]
        medians[key] = float(np.median(vals)) if vals else None

    return {
        "pipeline": cfg,
        "split": split,
        "n_frames": len(rows),
        "created": created or datetime.datetime.now().isoformat(timespec="seconds"),
        "hit_at": hit_curve(rows, range(1, config.EVAL_MAX_K + 1)),
        "hit_at_by_band": {b: hit_curve([r for r in rows if r["band"] == b], BAND_KS) for b in bands},
        "shortlist_recall": {str(N): _frac([x is not None and x <= N for x in best]) for N in SHORTLIST_NS},
        "loss_causes": causes(rows),
        "loss_causes_by_band": {b: causes([r for r in rows if r["band"] == b]) for b in bands},
        "mean_first_hit_rank_le16": float(np.mean(le16)) if le16 else None,
        "timings_ms_median": medians,
        "stores": stores or {},
    }


# ---- debug dumps -----------------------------------------------------------------------------------------------

def save_debug(path: str, result: RetrievalResult, frame: Frame, index: TileIndex, query: Query,
               bundle: TokenBundle, retriever: CoarseRetriever, processed_dir: str) -> None:
    """debug/<frame_id>.npz (CONTRACTS.md section 8). Tile thumbnails come from tiles_u8.npy when it exists.

    q_pca3 is the query through pca_L{layer} (k=3, not whitened, min-max to [0, 1]).
    t_pca3 is omitted: tile patches are not stored, so the tile side cannot be projected here.
    rr_* arrays are the reranker's debug for the 6 tiles (cand_rows[:5] + true_row), computed again on their
    patch rows.
    """
    fp = footprint(frame)
    p_true, true_row, _ = _true_tile(result, index, fp)
    cands = result.candidates[:TOP_N_CANDS]
    cand_rows = np.array([c.row for c in cands], np.int64)
    cand_lat = np.array([c.lat for c in cands], np.float64)
    cand_lon = np.array([c.lon for c in cands], np.float64)
    half = result.tile_m / 2.0
    cand_hit = np.array([haversine_m(c.lat, c.lon, fp[0], fp[1]) <= half for c in cands], np.int8)
    six = np.concatenate([cand_rows[:5], np.array([true_row], np.int64)]) if true_row >= 0 else cand_rows[:5]

    arrays: Dict[str, np.ndarray] = {
        "disc_rows": result.disc_rows,
        "disc_lat": index.lat[result.disc_rows],
        "disc_lon": index.lon[result.disc_rows],
        "disc_scores": result.disc_scores,
        "order_rows": result.order_rows,
        "order_fused": result.order_fused,
        "shortlist_rows": result.shortlist_rows,
        "true_row": np.int64(true_row),
        "fp_lat": np.float64(fp[0]),
        "fp_lon": np.float64(fp[1]),
        "lat_sc": np.float64(frame.lat_sc),
        "lon_sc": np.float64(frame.lon_sc),
        "tile_m": np.float64(result.tile_m),
        "level": np.float64(result.level),
        "preview": query.preview,
        "preview_valid": query.preview_valid,
        "cand_rows": cand_rows,
        "cand_lat": cand_lat,
        "cand_lon": cand_lon,
        "cand_hit": cand_hit,
    }

    tiles_path = os.path.join(processed_dir, "tiles_u8.npy")
    if os.path.exists(tiles_path) and six.size:
        tiles_u8 = np.load(tiles_path, mmap_mode="r")
        arrays["tile_u8"] = np.asarray(tiles_u8[six])

    layer = retriever.scorer.layer
    pca_path = os.path.join(processed_dir, config.MODELS_SUBDIR, f"pca_L{layer}.npz")
    if os.path.exists(pca_path):
        pca = PCAModel.load(pca_path)
        qp = np.asarray(pca.transform(bundle.patches[layer], 3, whiten=False), np.float64)
        lo = qp.min(axis=(0, 1), keepdims=True)
        hi = qp.max(axis=(0, 1), keepdims=True)
        span = np.where(hi > lo, hi - lo, 1.0)
        arrays["q_pca3"] = ((qp - lo) / span).astype(np.float32)

    if retriever.reranker is not None and six.size:
        pm = retriever.patch_store.manifest
        pl = int(pm.get("layer") or layer)
        k = int(pm["pca"]["k"])
        pool = int(pm.get("pool") or 1)
        qp_proj = project_patches(bundle.patches[pl], retriever.pca, k, pool)
        qv = project_valid(bundle.patch_valid, pool)
        tiles = retriever.patch_store.rows(six)
        rr = retriever.reranker.rerank(qp_proj, qv, tiles, config.DINO_PATCH * pool * result.level, debug=True)
        for key, val in rr.debug.items():
            if key == "pairs":
                for i, pr in enumerate(val):
                    arrays[f"rr_pairs_{i}"] = np.asarray(pr)
            else:
                arrays[f"rr_{key}"] = np.asarray(val)

    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path, **arrays)


# ---- CLI -------------------------------------------------------------------------------------------------------

def _write_csv(path: str, columns: List[str], rows: List[dict]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        for r in rows:
            w.writerow({c: ("" if r.get(c) is None else r.get(c)) for c in columns})


def evaluate_config(cfg_path: str, split: str, frames_all: List[Frame], processed_dir: str, reports_dir: str,
                    device: str = "cpu", limit: Optional[int] = None, frame_ids: Optional[Sequence[str]] = None,
                    ) -> dict:
    cfg = load_config(cfg_path)
    resources.reset_gpu_peak()
    t_build = time.perf_counter()
    retriever, info = build_retriever(cfg, processed_dir, device)
    t_build = time.perf_counter() - t_build
    t_run = time.perf_counter()
    frames = [f for f in frames_all if f.split == split]
    if frame_ids:
        keep = set(frame_ids)
        missing = keep - {f.frame_id for f in frames}
        if missing:
            raise ValueError(f"frames not in split {split}: {sorted(missing)}")
        frames = [f for f in frames if f.frame_id in keep]
    if limit is not None:
        frames = frames[:limit]

    out_dir = os.path.join(reports_dir, split, cfg["id"])
    os.makedirs(out_dir, exist_ok=True)
    rows, cand_out = [], []
    has_rr = cfg["reranker"] is not None
    for fr in frames:
        query, bundle = load_cfg_query(processed_dir, cfg, fr.frame_id, retriever.index.levels)
        result = retriever.retrieve(query, bundle, max_k=config.EVAL_MAX_K, debug=fr.debug)
        rows.append(frame_metrics(result, fr, retriever.index, cfg["aspect"], has_rr))
        cand_out.extend(candidate_rows(result, fr, retriever.index))
        if fr.debug:
            save_debug(os.path.join(out_dir, "debug", fr.frame_id + ".npz"), result, fr, retriever.index,
                       query, bundle, retriever, processed_dir)

    summary = summarise(rows, cfg, split, stores=info["stores"])
    fh = np.array([r["first_hit_rank"] if r["first_hit_rank"] is not None else 10 ** 9 for r in rows])
    summary["recall_at"] = {str(k): float(np.mean(fh <= k)) for k in (1, 2, 4, 8, 16, 32, 64, 128, 200)}
    sb = resources.store_bytes(processed_dir, info["stores"])
    summary["resources"] = {
        "machine": os.uname().nodename, "device": device, "n_frames": len(rows),
        "build_s": round(t_build, 2), "run_s": round(time.perf_counter() - t_run, 2),
        "t_total_ms": resources.pct([r["t_total_ms"] for r in rows]),
        "t_global_ms": resources.pct([r["t_global_ms"] for r in rows]),
        "t_rerank_ms": resources.pct([r["t_rerank_ms"] for r in rows]),
        "rss_peak_mb": resources.rss_peak_mb(), "gpu_peak_mb": resources.gpu_peak_mb(),
        "store_bytes": sb, "store_gb_total": round(sum(sb.values()) / 1e9, 3),
    }
    _write_csv(os.path.join(out_dir, "frames.csv"), FRAME_COLUMNS, rows)
    _write_csv(os.path.join(out_dir, "candidates.csv"), CAND_COLUMNS, cand_out)
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    return summary


def one_line(summary: dict) -> str:
    h = summary["hit_at"]
    sr = summary["shortlist_recall"]["100"]
    lc = ",".join(f"{k}={v}" for k, v in summary["loss_causes"].items())
    fmt = lambda x: "na" if x is None else f"{x:.3f}"  # noqa: E731
    return (f"{summary['pipeline']['id']} [{summary['split']}] n={summary['n_frames']} "
            f"hit@1={fmt(h['1'])} hit@4={fmt(h['4'])} hit@8={fmt(h['8'])} hit@16={fmt(h['16'])} "
            f"hit@32={fmt(h['32'])} "
            f"shortlist_recall@100={fmt(sr)} loss: {lc}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("configs", nargs="+", help="pipeline config JSON files")
    ap.add_argument("--split", required=True, choices=["tune", "test"])
    ap.add_argument("--limit", type=int, default=None, help="first N frames of the split")
    ap.add_argument("--frames", default=None, help="comma-separated frame ids")
    ap.add_argument("--processed-dir", default=config.PROCESSED_DIR)
    ap.add_argument("--reports-dir", default=config.REPORTS_DIR)
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    args = ap.parse_args(argv)
    frame_ids = [s for s in args.frames.split(",") if s] if args.frames else None
    frames_all = load_frames(args.processed_dir)
    for cfg_path in args.configs:
        summary = evaluate_config(cfg_path, args.split, frames_all, args.processed_dir, args.reports_dir,
                                  device=args.device, limit=args.limit, frame_ids=frame_ids)
        print(one_line(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
