"""Extend a completed Ref2 CLS cache to all 500 queries, keeping existing tile embeddings."""

import argparse
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import numpy as np
import pandas as pd

import ref2_patch_retrieval as base
from ref2_gt5km_retrieval import load_pair


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("artifacts/ref2-dinov3-l16-patch-concat-top450"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/ref2-dinov3-l16-cls-all500"))
    parser.add_argument("--data-root", type=Path, default=Path("data-ref2"))
    parser.add_argument("--weights-root", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--existing-levels-only", action="store_true",
                        help="Keep the original GSD bank and encode only missing thermal queries")
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    if output == source or output in source.parents or args.batch_size < 1:
        parser.error("Use a separate output directory and a positive batch size")
    if (output / "selected_frames.csv").exists():
        parser.error(f"{output} already has a selection. Use the completed cache or choose a new --output.")

    import ir_eo_tile_retrieval as old
    import torch

    images = args.data_root / "images"
    if not (images / "metadata.csv").is_file():
        images = args.data_root / "d1/images"
    rows = base.select_frames(images / "metadata.csv", images, 500)
    old_rows = pd.read_csv(source / "selected_frames.csv")
    tiles = pd.read_csv(source / "tiles.csv")
    queries, tile_emb = load_pair(source, "cls", len(old_rows), len(tiles))
    old_ids = pd.Series(np.arange(len(old_rows)), index=old_rows.filename)
    if not old_ids.index.is_unique or not old_ids.index.isin(rows.filename).all():
        parser.error("Source CLS query filenames must be unique and belong to the original dataset")
    reuse = rows.filename.map(old_ids)
    common = rows[reuse.notna()].set_index("filename")
    cached = old_rows.set_index("filename").loc[common.index, common.columns]
    if not cached.equals(common):
        parser.error("Source query metadata differs from the original dataset")
    missing = rows[reuse.isna()]
    source_settings = json.loads((source / "experiment.json").read_text())
    overlap = int(source_settings["overlap"])
    old_levels = json.loads((source / "levels.json").read_text())
    former = set(old_levels["gsd_m"])
    if set(tiles.gsd.round(6)) != former:
        parser.error("Source tile table does not match levels.json")

    prep = SimpleNamespace(images=images, queries_dir=output / "queries", dem=None, percentiles=[2, 98])
    output.mkdir(parents=True, exist_ok=True)
    for filename in common.index:
        name = Path(filename).stem
        dest = prep.queries_dir / name
        dest.mkdir(parents=True, exist_ok=True)
        for file in ("metadata.json", "north_up_preview.png"):
            shutil.copy2(source / "queries" / name / file, dest / file)
    old.build_queries(missing, prep)
    metas = [json.loads((prep.queries_dir / Path(f).stem / "metadata.json").read_text()) for f in rows.filename]
    needs = np.array([m["north_up_preview"]["gsd_m_per_px"] for m in metas])
    added_levels = []
    if args.existing_levels_only:
        if (needs * (1 - 1e-4) > max(former)).any():
            parser.error("An existing level cannot cover every query. Run without --existing-levels-only.")
    else:
        ladder = old.level_ladder(needs, old_levels["step"], old_levels["anchor_m_per_px"])
        covering = ladder[old.choose_level(ladder, needs, "cover")]
        added_levels = sorted(set(covering) - former)
    levels = sorted(former | set(added_levels))
    print(f"Reusing {len(tiles)} satellite CLS vectors and {len(common)} thermal CLS vectors. "
          f"New thermal images: {len(missing)}. Missing covering GSD levels: {added_levels}.", flush=True)

    device = torch.device(args.device)
    if (len(missing) or added_levels) and device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable")
    tile_dir = output / "tiles"
    tile_dir.mkdir(exist_ok=True)
    link = tile_dir / "reused"
    if (source / "tiles").is_dir() and not link.is_symlink():
        link.symlink_to(source / "tiles", target_is_directory=True)
    if link.is_symlink() and link.resolve() != source / "tiles":
        parser.error(f"{link} points to a different tile bank")
    tiles["file"] = "reused/" + tiles.file

    extra = []
    if added_levels:
        sources = base.discover_maps(args.data_root)
        if [[product, base.identity(path), member] for product, path, member in sources] != source_settings["maps"]:
            parser.error("Source map inputs changed. Use the same PAN maps as the reused CLS cache.")
        for product, path, member in sources:
            # Reuse the original run's extracted map when available.
            raster = base.materialize_map(product, path, member, source / "maps")
            args_tiles = SimpleNamespace(tiles_dir=tile_dir / product, tif=raster, gsd=added_levels,
                                         overlap=overlap, min_valid=0.0)
            group = old.build_tiles(args_tiles)
            group = group[group.gsd.round(6).isin(added_levels)].copy()
            group["product"] = product
            group["file"] = product + "/" + group.file
            extra.append(group)
    new_tiles = pd.concat(extra, ignore_index=True) if extra else tiles.iloc[:0]
    emb = output / "embeddings/dinov3_l16/cls"
    if len(missing) or len(new_tiles):
        from transformers import AutoImageProcessor, AutoModel, __version__

        dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if device.type == "cuda" else torch.float32
        local = args.weights_root / base.MODEL_KEY if args.weights_root else None
        src = str(local) if local else base.MODEL_ID
        processor = AutoImageProcessor.from_pretrained(src, local_files_only=bool(local))
        model = AutoModel.from_pretrained(src, dtype=dtype, local_files_only=bool(local)).to(device).eval()
        signature = {"source": src, "dtype": str(dtype), "transformers": __version__,
                     "commit": getattr(model.config, "_commit_hash", None)}
        if local:
            signature["files"] = [base.identity(p) for p in sorted(local.rglob("*")) if p.is_file()]
        encode = lambda paths, name: base.embed(paths, emb / f"{name}.npy", model, processor, device,
                                                dtype, args.batch_size, signature, embedding="cls")
        if len(missing):
            new_queries = encode([prep.queries_dir / Path(f).stem / "north_up_preview.png"
                                  for f in missing.filename], "new_queries")
        if len(new_tiles):
            new_refs = encode([tile_dir / f for f in new_tiles.file], "new_tiles")
    combined = np.empty((len(rows), 1024), dtype=np.float32)
    combined[reuse.notna()] = queries[reuse.dropna().to_numpy(dtype=int)]
    if len(missing):
        combined[reuse.isna()] = new_queries
    references = np.concatenate([tile_emb, new_refs]) if len(new_tiles) else tile_emb
    emb.mkdir(parents=True, exist_ok=True)
    for name, array in (("queries", combined), ("tiles", references)):
        np.save(emb / f"{name}.npy", array)
        base.write_json(emb / f"{name}.json", {"signature": base.digest({"source": str(source),
                        "added_levels": added_levels, "name": name}), "shape": list(array.shape), "dtype": "float32"})
    pd.concat([tiles, new_tiles], ignore_index=True).to_csv(output / "tiles.csv", index=False)
    base.write_json(output / "levels.json", {**old_levels, "gsd_m": levels, "n_frames": len(rows),
                    "existing_levels_only": args.existing_levels_only})
    base.write_json(output / "reference_source.json", {"source": str(source), "overlap": overlap})
    rows.to_csv(output / "selected_frames.csv", index=False)
    print(f"Finished CLS cache: {output}", flush=True)


if __name__ == "__main__":
    main()
