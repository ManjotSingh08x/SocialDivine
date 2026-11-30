"""Lowest-altitude 100 for CLS calibration; remaining 400 for fixed-GSD retrieval.

Methods: raw CLS, CLS minus the common train-100 mean, and
PCA_1024(concat(unit_patch_concat, unit_CLS)). PCA fits reference tiles only.
Queries search one covering GSD and the GT-centred 5 km candidate circle.
"""
import argparse
import json
from pathlib import Path
import shutil
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

import ref2_patch_retrieval as base
import ref2_gt5km_retrieval as protocol
import ref2_pca_cls_retrieval as pca


COMPONENTS = 1024
CASES = ("cls_raw", "cls_centred", "joint_pca1024")


def split_rows(rows):
    rows = rows.copy()
    rows["alt"] = pd.to_numeric(rows.alt, errors="raise")
    if len(rows) != 500 or rows.filename.duplicated().any() or not np.isfinite(rows.alt).all():
        raise ValueError("Require exactly 500 unique images with finite altitudes")
    train = rows.sort_values("alt", kind="stable").head(100).reset_index(drop=True)
    val = rows[~rows.filename.isin(train.filename)].sort_values("alt", ascending=False, kind="stable").reset_index(drop=True)
    if len(val) != 400 or set(train.filename) & set(val.filename):
        raise ValueError("Calibration/evaluation split is not disjoint 100/400")
    return train, val


def cached_indices(rows, cached_rows):
    if cached_rows.filename.duplicated().any():
        raise ValueError("Source embedding filenames must be unique")
    lookup = {f: i for i, f in enumerate(cached_rows.filename)}
    return np.array([lookup.get(f, -1) for f in rows.filename], dtype=int)


def calibration_mean(train_cls):
    x = np.asarray(train_cls, dtype=np.float32)
    if x.ndim != 2 or not np.isfinite(x).all():
        raise ValueError("Calibration CLS vectors must be a finite matrix")
    return x.mean(0, dtype=np.float64).astype(np.float32)


class JointRows:
    """Lazy concatenation before PCA; never materialize the full reference bank."""
    def __init__(self, patches, cls, indices=None):
        if len(patches) != len(cls):
            raise ValueError("Patch/CLS rows are not aligned")
        self.patches, self.cls, self.indices = patches, cls, indices
        self.shape = (len(patches) if indices is None else len(indices), patches.shape[1] + cls.shape[1])

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, item):
        ids = item if self.indices is None else self.indices[item]
        # Both source blocks were already L2-normalized; 1/sqrt(2) normalizes their concatenation.
        return np.concatenate((self.patches[ids], self.cls[ids]), axis=-1).astype(np.float32) * np.float32(2**-0.5)


def prepare_calibration(train, cached_rows, cached_cls, args, old):
    ids = cached_indices(train, cached_rows)
    missing = np.flatnonzero(ids < 0)
    inputs = [base.identity(args.source / "selected_frames.csv"),
              base.identity(args.source / "embeddings/dinov3_l16/cls/queries.npy"),
              base.identity(args.source / "embeddings/dinov3_l16/cls/queries.json")]
    settings = {"recipe": "mean_of_100_unit_cls_common_query_reference_v1",
                "train_rows": json.loads(train.to_json(orient="records")), "source": inputs,
                "missing_images": [base.identity(args.images / train.filename.iloc[i]) for i in missing],
                "model": base.MODEL_ID, "weights_root": str(args.weights_root),
                "device_type": torch.device(args.device).type}
    if args.weights_root:
        local = args.weights_root / base.MODEL_KEY
        if not local.is_dir():
            raise FileNotFoundError(f"Missing local encoder: {local}")
        settings["weight_files"] = [base.identity(p) for p in sorted(local.rglob("*")) if p.is_file()]
    signature = base.digest(settings)
    folder = args.output / "calibration"
    folder.mkdir(parents=True, exist_ok=True)
    stamp = folder / "centre.json"
    cls_path, mean_path = folder / "train100_cls.npy", folder / "cls_mean.npy"
    if stamp.exists() and cls_path.exists() and mean_path.exists() and json.loads(stamp.read_text()).get("signature") == signature:
        values = np.load(cls_path)
        mean = np.load(mean_path)
        if values.shape == (100, COMPONENTS) and mean.shape == (COMPONENTS,):
            print("Reusing the saved train-100 CLS centre", flush=True)
            return mean
    if stamp.exists():
        stamp.unlink()
    values = np.empty((100, COMPONENTS), dtype=np.float32)
    present = ids >= 0
    values[present] = cached_cls[ids[present]]
    print(f"Calibration CLS: reuse {present.sum()}/100; encode {len(missing)} missing images", flush=True)
    if len(missing):
        prep = SimpleNamespace(images=args.images, queries_dir=folder / f"previews_{signature[:12]}",
                               dem=None, percentiles=[2, 98])
        new_rows = train.iloc[missing]
        old.build_queries(new_rows, prep)
        paths = [prep.queries_dir / Path(f).stem / "north_up_preview.png" for f in new_rows.filename]
        from transformers import AutoImageProcessor, AutoModel
        device = torch.device(args.device)
        dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if device.type == "cuda" else torch.float32
        src = str(args.weights_root / base.MODEL_KEY) if args.weights_root else base.MODEL_ID
        processor = AutoImageProcessor.from_pretrained(src, local_files_only=bool(args.weights_root))
        model = AutoModel.from_pretrained(src, dtype=dtype, local_files_only=bool(args.weights_root)).to(device).eval()
        model_signature = {"source": src, "dtype": str(dtype), "commit": getattr(model.config, "_commit_hash", None)}
        encoded = base.embed(paths, folder / "missing_train_cls.npy", model, processor,
                             device, dtype, args.batch_size, model_signature, embedding="cls")
        values[missing] = encoded
        del encoded, model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    mean = calibration_mean(values)
    np.save(cls_path, values)
    np.save(mean_path, mean)
    base.write_json(stamp, {**settings, "signature": signature, "n_calibration": 100,
                           "applied_to": "queries_and_references", "n_validation_in_fit": 0})
    return mean


@torch.inference_mode()
def project_joint(data, mean, components, path, signature, args):
    stamp = path.with_suffix(".json")
    if stamp.exists():
        stamp.unlink()
    arr = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32,
                                   shape=(len(data), components.shape[0]))
    last_print = time.perf_counter()
    for start, x in pca.batches(data, args.pca_batch_size, args.device):
        y = (x - mean) @ components.T
        if not torch.isfinite(y).all() or (y.norm(dim=1) <= 1e-12).any():
            raise ValueError("Zero/non-finite projected joint descriptor")
        arr[start:start + len(x)] = torch.nn.functional.normalize(y, dim=1).cpu().numpy()
        now = time.perf_counter()
        if now - last_print >= 5 or start + len(x) == len(data):
            print(f"Joint PCA {path.stem}: {start + len(x)}/{len(data)} descriptors", flush=True)
            last_print = now
    arr.flush()
    base.write_json(stamp, {"signature": signature, "shape": list(arr.shape), "dtype": "float32"})
    return arr


def joint_pca_cached(queries, references, folder, fit_signature, query_signature, args):
    folder.mkdir(parents=True, exist_ok=True)
    q = pca.derived_cache(folder / "queries.npy", len(queries), COMPONENTS, query_signature)
    t = pca.derived_cache(folder / "tiles.npy", len(references), COMPONENTS, fit_signature)
    if q is not None and t is not None:
        print("Reusing joint-concat → PCA-1024 caches", flush=True)
        return q, t
    needed = (references.shape[1] * COMPONENTS + (len(queries) + len(references)) * COMPONENTS) * 4
    if shutil.disk_usage(folder).free < needed:
        raise OSError(f"Allow at least {needed / 1e9:.2f} GB free for joint PCA and projected descriptors")
    stamp = folder / "pca.json"
    mean_path, components_path = folder / "mean.npy", folder / "components.npy"
    if (stamp.exists() and mean_path.exists() and components_path.exists()
            and json.loads(stamp.read_text()).get("signature") == fit_signature):
        mean = torch.from_numpy(np.load(mean_path)).to(args.device)
        components = torch.from_numpy(np.load(components_path)).to(args.device)
        if mean.shape != (references.shape[1],) or components.shape != (COMPONENTS, references.shape[1]):
            raise ValueError("Unexpected saved joint PCA dimensions")
    else:
        if stamp.exists():
            stamp.unlink()
        mean, components, explained = pca.fit_pca(references, COMPONENTS, args.device, args.pca_batch_size,
                                                  args.pca_oversamples, args.pca_power_iterations, args.seed)
        np.save(mean_path, mean.cpu().numpy())
        np.save(components_path, components.cpu().numpy())
        base.write_json(stamp, {"signature": fit_signature, "fit_scope": "reference_tiles_only",
                               "operation_order": "concat_patch_and_cls_then_pca", "n_components": COMPONENTS,
                               "whiten": False, "estimated_explained_variance_ratio": explained,
                               "n_validation_in_fit": 0})
    if q is None:
        q = project_joint(queries, mean, components, folder / "queries.npy", query_signature, args)
    if t is None:
        t = project_joint(references, mean, components, folder / "tiles.npy", fit_signature, args)
    return q, t


def score_method(case, queries, references, frames, tiles, levels, args, old, centre=None):
    folder = args.output / case
    folder.mkdir(parents=True, exist_ok=True)
    embedding = "joint_concat_pca1024" if case == "joint_pca1024" else "cls"
    variant = "centred" if centre is not None else "raw"
    offsets = np.repeat(centre[None], len(frames), axis=0) if centre is not None else None
    records = []
    for g in levels:
        ids = [i for i, f in enumerate(frames) if f["cover_gsd"] == g]
        if not ids:
            continue
        assigned = [frames[i] for i in ids]
        bank = tiles[tiles.gsd.round(6) == g]
        union = np.zeros(len(bank), dtype=bool)
        for frame in assigned:
            union |= frame["cand"][bank.index]
        candidates = bank[union]
        print(f"{case}: GSD {g:g}, {len(ids)} assigned validation queries, {len(candidates)} unique candidate tiles", flush=True)
        scores = base.cosine_scores(queries, references, candidates.index.to_numpy(), args.device,
                                    args.tile_chunk, args.query_chunk, query_indices=ids,
                                    query_offsets=offsets, tile_offset=centre)
        results = base.evaluate_scores(scores, candidates, assigned, old)
        records.extend({**r, "query_index": i, "selected_gsd": g, "thermal_preview_gsd": f["preview_gsd"],
                        "centering_policy": "train100_common_mean" if centre is not None else "none"}
                       for i, f, r in zip(ids, assigned, results))
        records.sort(key=lambda r: r["query_index"])
        base.save_cover_results(folder, records, len(frames), old, embedding, variant)
        base.write_json(folder / "scoring_status.json", {"n_completed": len(records), "n_expected": len(frames),
                        "complete": len(records) == len(frames), "selection_rule": "single_covering_gsd"})
        del scores
    if len(records) != len(frames) or len({r["filename"] for r in records}) != len(frames):
        raise ValueError("Require exactly one validation result per query")
    if any(r["selected_gsd"] != frames[r["query_index"]]["cover_gsd"] for r in records):
        raise ValueError("Validation query scored at the wrong GSD")
    if any(r["n_candidates"] != int(frames[r["query_index"]]["cand"].sum()) for r in records):
        raise ValueError("Validation candidate counts differ from the covering-GSD, 5 km plan")


def report_completed(args, frames, cases):
    overall, grouped = [], []
    audit = pd.DataFrame({"filename": [f["filename"] for f in frames],
                          "selected_gsd": [f["cover_gsd"] for f in frames]}).set_index("filename")
    for case in cases:
        summary = pd.read_csv(args.output / case / "summary.csv")
        per_frame = pd.read_csv(args.output / case / "per_frame_dinov3_l16.csv").set_index("filename")
        if not per_frame.index.is_unique or set(per_frame.index) != set(audit.index):
            raise ValueError("Invalid validation assignments")
        per_frame = per_frame.reindex(audit.index)
        if not np.allclose(per_frame.selected_gsd, audit.selected_gsd):
            raise ValueError("Validation GSD mismatch")
        audit[f"n_results_{case}"] = 1
        summary.insert(0, "experiment", case)
        summary["n_calibration"], summary["n_validation"] = 100, len(frames)
        summary["descriptor_dim"] = COMPONENTS
        summary["pca_fit_scope"] = "reference_tiles_only" if case == "joint_pca1024" else ""
        summary["centering_policy"] = "train100_common_mean" if case == "cls_centred" else "none"
        overall.append(summary[summary.level == "auto_cover"])
        by_gsd = summary[summary.level.str.startswith("gsd_")].copy()
        by_gsd["gsd"] = by_gsd.level.str.removeprefix("gsd_").astype(float)
        if int(by_gsd.n_frames.sum()) != len(frames):
            raise ValueError("GSD summaries must partition the validation set")
        grouped.append(by_gsd)
    comparison = pd.concat(overall, ignore_index=True)
    comparison["all_experiments_complete"] = len(cases) == len(CASES)
    comparison.to_csv(args.output / "comparison.csv", index=False)
    pd.concat(grouped, ignore_index=True).to_csv(args.output / "results_by_gsd.csv", index=False)
    audit.to_csv(args.output / "assignment_audit.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, default=Path("artifacts/ref2-dinov3-l16-patch-concat-top450"))
    ap.add_argument("--data-root", type=Path, default=Path("data-ref2"))
    ap.add_argument("--images", type=Path)
    ap.add_argument("--metadata", type=Path)
    ap.add_argument("--output", type=Path)
    ap.add_argument("--weights-root", type=Path)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--pca-batch-size", type=int, default=64)
    ap.add_argument("--pca-oversamples", type=int, default=16)
    ap.add_argument("--pca-power-iterations", type=int, default=1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--tile-chunk", type=int, default=256)
    ap.add_argument("--query-chunk", type=int, default=400)
    ap.add_argument("--split-only", action="store_true")
    ap.add_argument("--prepare-only", action="store_true", help="Prepare calibration centre and joint PCA caches, then stop")
    args = ap.parse_args()
    if min(args.batch_size, args.pca_batch_size, args.tile_chunk, args.query_chunk) < 1 or min(args.pca_oversamples, args.pca_power_iterations) < 0:
        ap.error("Batch sizes must be positive; PCA oversamples/iterations cannot be negative")
    args.source = args.source.resolve()
    args.output = (args.output or args.source / "train100_val400_jointpca").resolve()
    if args.output == args.source or args.output in args.source.parents:
        ap.error("Use an output directory separate from the source experiment")
    args.images = args.images or args.data_root / "images"
    if not args.images.exists():
        args.images = args.data_root / "d1/images"
    metadata = args.metadata or args.images / "metadata.csv"
    train, val = split_rows(pd.read_csv(metadata))
    args.output.mkdir(parents=True, exist_ok=True)
    settings = {"recipe": "lowest100_calibration_remaining400_common_cls_jointconcat_pca1024_v1",
                "source": str(args.source), "metadata": base.identity(metadata),
                "calibration": train.filename.tolist(), "validation": val.filename.tolist(),
                "centre_scope": "same_train100_unit_cls_mean_for_queries_and_references",
                "pca_fit_scope": "reference_tiles_only", "pca_components": COMPONENTS,
                "radius_km": 5, "search_center": "gt", "gsd_policy": "single_covering_level"}
    manifest = args.output / "experiment.json"
    if manifest.exists() and json.loads(manifest.read_text()) != settings:
        ap.error("Output belongs to a different split/input experiment; choose a fresh --output")
    base.write_json(manifest, settings)
    train.to_csv(args.output / "calibration_frames.csv", index=False)
    val.to_csv(args.output / "validation_frames.csv", index=False)
    print(f"Calibration: {len(train)} images, alt {train.alt.min():.3f}..{train.alt.max():.3f}; "
          f"validation: {len(val)}, alt {val.alt.min():.3f}..{val.alt.max():.3f}", flush=True)
    if args.split_only:
        return
    if torch.device(args.device).type == "cuda":
        if not torch.cuda.is_available():
            ap.error("CUDA unavailable; use your CUDA environment or pass --device cpu")
        torch.backends.cuda.matmul.allow_tf32 = False
    cached_rows = pd.read_csv(args.source / "selected_frames.csv")
    val_ids = cached_indices(val, cached_rows)
    if (val_ids < 0).any():
        ap.error("Some validation images are absent from the source embedding bank; supply a cache containing all validation images")
    tiles = pd.read_csv(args.source / "tiles.csv")
    cls_queries, cls_tiles = protocol.load_pair(args.source, "cls", len(cached_rows), len(tiles))
    patch_queries, patch_tiles = protocol.load_pair(args.source, "patch_concat", len(cached_rows), len(tiles))
    import ir_eo_tile_retrieval as old
    centre = prepare_calibration(train, cached_rows, cls_queries, args, old)
    val_cls = np.array(cls_queries[val_ids], copy=True)
    levels = sorted(json.loads((args.source / "levels.json").read_text())["gsd_m"])
    metas = [json.loads((args.source / "queries" / Path(f).stem / "metadata.json").read_text()) for f in val.filename]
    frames = protocol.gt_geometry(val, metas, tiles, levels, old)
    protocol.candidate_reports(tiles, frames, levels, args.output)
    completed = []
    if not args.prepare_only:
        for case, mean in (("cls_raw", None), ("cls_centred", centre)):
            score_method(case, val_cls, cls_tiles, frames, tiles, levels, args, old, mean)
            completed.append(case)
            report_completed(args, frames, completed)
    joint_queries, joint_tiles = JointRows(patch_queries, cls_queries, val_ids), JointRows(patch_tiles, cls_tiles)
    emb = args.source / "embeddings/dinov3_l16"
    fit_settings = {"recipe": "concat_unit_patch_unit_cls_then_reference_pca_v1", "components": COMPONENTS,
                    "oversamples": args.pca_oversamples, "power_iterations": args.pca_power_iterations,
                    "seed": args.seed, "torch": str(torch.__version__), "device_type": torch.device(args.device).type,
                    "references": [base.identity(p) for name in ("tiles", "cls/tiles")
                                   for p in (emb / f"{name}.npy", emb / f"{name}.json")],
                    "tile_table": base.identity(args.source / "tiles.csv")}
    fit_signature = base.digest(fit_settings)
    query_signature = base.digest({"pca": fit_signature, "validation": val.filename.tolist(),
                                  "source_rows": base.identity(args.source / "selected_frames.csv"),
                                  "queries": [base.identity(p) for name in ("queries", "cls/queries")
                                              for p in (emb / f"{name}.npy", emb / f"{name}.json")]})
    pca_folder = args.output / "embeddings/joint_pca1024"
    q, t = joint_pca_cached(joint_queries, joint_tiles, pca_folder, fit_signature, query_signature, args)
    base.write_json(pca_folder / "fit_settings.json", fit_settings)
    if args.prepare_only:
        return
    if torch.device(args.device).type == "cuda":
        torch.cuda.empty_cache()
    score_method("joint_pca1024", q, t, frames, tiles, levels, args, old)
    completed.append("joint_pca1024")
    report_completed(args, frames, completed)
    print(f"Finished all three methods: {args.output / 'comparison.csv'}", flush=True)


if __name__ == "__main__":
    main()
