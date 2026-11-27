"""Re-score raw CLS, centred CLS and patch-concat with GT as the 5 km search centre.

Uses completed saved embeddings; no encoder/tiler rerun. Each query searches only
its covering GSD. Each query contributes exactly one rank per method. Candidate
counts and GSD summaries include only queries assigned to that GSD.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

import ref2_patch_retrieval as base


CASES = (("cls_raw", "cls", "raw"), ("cls_centred", "cls", "centred"),
         ("patch_concat", "patch_concat", "raw"))


def gt_geometry(rows, metas, tiles, levels, old):
    """Choose one GSD first; compute each query's geometry only at that GSD.

    Uses the original base API for compatibility with older remote copies.
    Local tile masks are expanded to global indices for the saved embedding bank.
    """
    if len(rows) != len(metas) or rows.filename.duplicated().any():
        raise ValueError("Require one saved metadata record per unique query")
    levels = np.asarray(sorted(levels), dtype=float)
    needs = np.array([m["north_up_preview"]["gsd_m_per_px"] for m in metas])
    if not len(levels) or not np.isfinite(needs).all() or (needs <= 0).any():
        raise ValueError("Require positive finite thermal GSDs and reference levels")
    # Same 1e-4 relative rounding allowance as the saved GSD ladder.
    if (needs > levels[-1] / (1 - 1e-4)).any():
        raise ValueError("A thermal query has no covering GSD in the saved reference bank")
    selected = levels[np.minimum(np.searchsorted(levels, needs * (1 - 1e-4)), len(levels) - 1)]
    frames = [None] * len(rows)
    for g in levels:
        query_ids = np.flatnonzero(selected == g)
        if not len(query_ids):
            continue
        tile_ids = np.flatnonzero(tiles.gsd.round(6).to_numpy() == g)
        if not len(tile_ids):
            raise ValueError(f"No saved reference tiles at selected GSD {g:g}")
        search_rows = rows.iloc[query_ids].copy()
        search_rows["lat_sc"] = search_rows["lat_gtruth"]
        search_rows["lon_sc"] = search_rows["lon_gtruth"]
        local = base.geometry(search_rows, [metas[i] for i in query_ids],
                              tiles.iloc[tile_ids].reset_index(drop=True), [g], 5.0, old)
        for query_id, frame in zip(query_ids, local):
            cand, contains = np.zeros(len(tiles), dtype=bool), np.zeros(len(tiles), dtype=bool)
            cand[tile_ids], contains[tile_ids] = frame["cand"], frame["contains"]
            row = rows.iloc[query_id]
            frame.update(cand=cand, contains=contains, cover_gsd=float(g), preview_gsd=float(needs[query_id]),
                         search_center="gt", search_lat=float(row.lat_gtruth),
                         search_lon=float(row.lon_gtruth), search_radius_km=5.0)
            frames[query_id] = frame
    if any(frame is None for frame in frames):
        raise ValueError("Some queries were not assigned exactly one reference GSD")
    return frames


def candidate_reports(tiles, frames, levels, output):
    """Exactly one count row per query, only at its selected covering GSD."""
    records, summaries = [], []
    for g in levels:
        group = tiles[tiles.gsd.round(6) == g]
        indices = group.index.to_numpy()
        counts, truths, assigned_counts = [], [], []
        union = np.zeros(len(group), dtype=bool)
        for frame in frames:
            if frame["cover_gsd"] != g:
                continue
            cand = frame["cand"][indices]
            n, correct = int(cand.sum()), int((cand & frame["contains"][indices]).sum())
            counts.append(n)
            truths.append(correct)
            assigned_counts.append(n)
            union |= cand
            records.append(dict(filename=frame["filename"], alt=frame["alt"], selected_gsd=g,
                                thermal_preview_gsd=frame.get("preview_gsd", np.nan),
                                search_lat=frame["search_lat"], search_lon=frame["search_lon"],
                                search_center="gt", radius_km=5.0, covering_gsd=frame["cover_gsd"],
                                n_reference_tiles=len(group),
                                n_candidates_within_5km=n, n_true_tiles_within_5km=correct,
                                n_candidates_checked=n))
        summaries.append(dict(gsd=g, n_reference_tiles=len(group), n_queries=len(counts),
                              min_candidates_within_5km=min(counts) if counts else np.nan,
                              mean_candidates_within_5km=float(np.mean(counts)) if counts else np.nan,
                              median_candidates_within_5km=float(np.median(counts)) if counts else np.nan,
                              max_candidates_within_5km=max(counts) if counts else np.nan,
                              n_queries_with_truth_in_candidates=sum(t > 0 for t in truths),
                              n_queries_assigned=len(assigned_counts),
                              min_candidates_checked=min(assigned_counts) if assigned_counts else np.nan,
                              mean_candidates_checked=float(np.mean(assigned_counts)) if assigned_counts else np.nan,
                              max_candidates_checked=max(assigned_counts) if assigned_counts else np.nan,
                              total_eligible_query_tile_pairs=sum(assigned_counts),
                              total_scored_query_tile_pairs=len(assigned_counts) * int(union.sum()),
                              unique_tiles_checked=int(union.sum())))
    plan = pd.DataFrame(records)
    if len(plan) != len(frames) or plan.filename.duplicated().any():
        raise ValueError("Candidate plan must have exactly one row per query")
    plan.to_csv(output / "candidate_counts_per_query.csv", index=False)
    summary = pd.DataFrame(summaries)
    summary.to_csv(output / "candidate_counts_by_gsd.csv", index=False)
    return summary


def load_pair(source, embedding, n_queries, n_tiles):
    folder = source / "embeddings" / base.MODEL_KEY
    if embedding == "cls":
        folder /= "cls"
    dim = 1024 if embedding == "cls" else base.DIM
    pair = []
    for name, count in (("queries", n_queries), ("tiles", n_tiles)):
        path = folder / f"{name}.npy"
        stamp = path.with_suffix(".json")
        if not path.exists() or not stamp.exists():
            raise FileNotFoundError(f"Completed {embedding} cache missing: {path} / {stamp}. "
                                    "Finish encoding with ref2_patch_retrieval.py first.")
        info = json.loads(stamp.read_text())
        array = np.load(path, mmap_mode="r")
        if (array.shape != (count, dim) or array.dtype != np.float32
                or info.get("shape") != [count, dim] or not info.get("signature")):
            raise ValueError(f"Cache alignment/dtype/completion mismatch: {path}")
        pair.append(array)
    return pair


def run_experiments(source, output, tiles, frames, levels, args, old):
    # Validate both inputs before scoring. CLS is shared by its two variants.
    cls = load_pair(source, "cls", len(frames), len(tiles))
    patch = load_pair(source, "patch_concat", len(frames), len(tiles))
    comparisons, gsd_summaries = [], []
    audit = pd.DataFrame({"filename": [f["filename"] for f in frames],
                          "selected_gsd": [f["cover_gsd"] for f in frames]}).set_index("filename")
    for case, embedding, variant in CASES:
        print(f"\n=== GT-centred 5 km: {case} ===", flush=True)
        opts = SimpleNamespace(output=output, embedding=embedding, variant=variant,
                               device=args.device, tile_chunk=args.tile_chunk, query_chunk=args.query_chunk)
        queries, references = cls if embedding == "cls" else patch
        base.run_cover_scoring(queries, references, tiles, frames, levels, opts, old)
        summary = pd.read_csv(base.results_dir(opts) / "summary.csv")
        per_frame = pd.read_csv(base.results_dir(opts) / "per_frame_dinov3_l16.csv")
        if (len(per_frame) != len(frames) or per_frame.filename.duplicated().any()
                or set(per_frame.filename) != set(audit.index)
                or not per_frame.level.eq("auto_cover").all()):
            raise ValueError(f"{case}: expected exactly one covering-GSD result per query; copy the updated base runner")
        aligned = per_frame.set_index("filename").reindex(audit.index)
        if not np.allclose(aligned.selected_gsd, audit.selected_gsd):
            raise ValueError(f"{case}: query was evaluated at the wrong GSD")
        if not np.array_equal(aligned.n_candidates.to_numpy(), [int(f["cand"].sum()) for f in frames]):
            raise ValueError(f"{case}: candidate set differs from its selected-GSD, 5 km plan")
        audit[f"n_results_{case}"] = 1
        audit.to_csv(output / "assignment_audit.csv")
        by_gsd = summary[summary.level.str.startswith("gsd_")].copy()
        if "n_frames" in by_gsd and int(by_gsd.n_frames.sum()) != len(frames):
            raise ValueError(f"{case}: GSD summaries must partition the queries")
        by_gsd.insert(0, "experiment", case)
        by_gsd["gsd"] = by_gsd.level.str.removeprefix("gsd_").astype(float)
        gsd_summaries.append(by_gsd)
        pd.concat(gsd_summaries, ignore_index=True).to_csv(output / "results_by_gsd.csv", index=False)
        overall = summary[summary.level == "auto_cover"].copy()
        overall.insert(0, "experiment", case)
        overall["search_center"], overall["search_radius_km"] = "gt", 5.0
        overall["gsd_policy"], overall["n_results_per_query"] = "single_covering_level", 1
        comparisons.append(overall)
        comparison = pd.concat(comparisons, ignore_index=True)
        comparison["n_experiments_completed"] = len(comparisons)
        comparison["all_experiments_complete"] = len(comparisons) == len(CASES)
        path = output / "comparison.csv"
        temp = path.with_suffix(".csv.tmp")
        comparison.to_csv(temp, index=False)
        temp.replace(path)
    print(f"\nCompleted all three experiments: {output / 'comparison.csv'}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, default=Path("artifacts/ref2-dinov3-l16-patch-concat-top450"))
    ap.add_argument("--results", type=Path, help="Default: <source>/final_gt5km_cover")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tile-chunk", type=int, default=256)
    ap.add_argument("--query-chunk", type=int, default=450)
    ap.add_argument("--counts-only", action="store_true", help="Write candidate-count CSVs without loading embeddings")
    args = ap.parse_args()
    if min(args.tile_chunk, args.query_chunk) < 1:
        ap.error("Chunk sizes must be positive")
    source = args.source.resolve()
    output = (args.results or source / "final_gt5km_cover").resolve()
    if output == source or output in source.parents:
        ap.error("--results must be separate from the source experiment directory")
    rows = pd.read_csv(source / "selected_frames.csv")
    if len(rows) != 450 or rows.filename.duplicated().any() or not rows.alt.is_monotonic_decreasing:
        ap.error("Expected the saved selection of 450 unique queries sorted by descending altitude")
    tiles = pd.read_csv(source / "tiles.csv")
    levels = sorted(json.loads((source / "levels.json").read_text())["gsd_m"])
    metas = [json.loads((source / "queries" / Path(f).stem / "metadata.json").read_text())
             for f in rows.filename]
    settings = {"protocol_version": 2, "source": str(source), "search_center": "gt", "radius_km": 5.0,
                "selection_rule": "cover_only", "n_queries": len(rows),
                "source_files": [base.identity(source / f) for f in ("selected_frames.csv", "tiles.csv", "levels.json")]}
    manifest = output / "gt5km_experiment.json"
    output.mkdir(parents=True, exist_ok=True)
    if manifest.exists():
        if json.loads(manifest.read_text()) != settings:
            ap.error("Results folder describes different source inputs; choose a fresh --results directory")
    elif list(output.glob("**/per_frame_*.csv")):
        ap.error("Results folder contains another experiment; choose a fresh --results directory")
    base.write_json(manifest, settings)
    import ir_eo_tile_retrieval as old
    frames = gt_geometry(rows, metas, tiles, levels, old)
    counts = candidate_reports(tiles, frames, levels, output)
    print(counts[["gsd", "n_reference_tiles", "min_candidates_within_5km",
                  "mean_candidates_within_5km", "max_candidates_within_5km",
                  "n_queries_assigned", "mean_candidates_checked", "unique_tiles_checked"]].to_string(index=False), flush=True)
    print(f"Candidate reports: {output}", flush=True)
    if args.counts_only:
        return
    import torch
    if torch.device(args.device).type == "cuda":
        if not torch.cuda.is_available():
            ap.error("CUDA unavailable; use your CUDA environment or explicitly pass --device cpu")
        torch.backends.cuda.matmul.allow_tf32 = False
    run_experiments(source, output, tiles, frames, levels, args, old)


if __name__ == "__main__":
    main()
