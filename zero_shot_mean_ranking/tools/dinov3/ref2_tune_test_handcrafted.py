"""Select CFOG and RIFT on the canonical 180 Pokhran frames, then score the 320 test frames."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import shlex
import subprocess
import sys

import pandas as pd


HERE = Path(__file__).resolve().parent
SPLITS = {
    "tune": (180, "a42f38964865dc3f5bb63b032c61bd0e"),
    "test": (320, "6ced7456a66d29b358583e859967d88f"),
}
# Default first so ties retain the established settings. Each method is selected independently.
GRID = (
    {"cfog_sigma": 1.5, "min_overlap": 0.5, "rift_patch": 48, "rift_tol": 3.0},
    {"cfog_sigma": 1.0, "min_overlap": 0.5, "rift_patch": 36, "rift_tol": 2.0},
    {"cfog_sigma": 2.0, "min_overlap": 0.5, "rift_patch": 60, "rift_tol": 4.0},
)


def canonical_split(metadata, perturb):
    """Reproduce perturb_sc.py and make_split.py from the original metadata order."""
    with metadata.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 500 or len({row["filename"] for row in rows}) != 500:
        raise ValueError(f"Expected 500 unique filenames in {metadata}")
    rng = random.Random(0)
    rng.shuffle(rows)
    names = {}
    for split, (count, checksum) in SPLITS.items():
        filenames = [row["filename"] for i, row in enumerate(rows)
                     if ((i // 30) % 3 == 0) == (split == "tune")]
        content = "".join(f"{name}\n" for name in filenames).encode("utf-8")
        if hashlib.md5(content).hexdigest() != checksum or len(filenames) != count:
            raise ValueError(f"{metadata} does not reproduce the canonical {split} checksum. "
                             "Use the original data-ref2 metadata.csv in its original row order.")
        names[split] = filenames
    if perturb:
        for row in rows:
            lat, lon = float(row["lat_gtruth"]), float(row["lon_gtruth"])
            distance = 5000 * math.sqrt(rng.random())
            angle = rng.uniform(0, 2 * math.pi)
            row["lat_sc"] = f"{lat + distance * math.cos(angle) / 111320.0:.6f}"
            row["lon_sc"] = f"{lon + distance * math.sin(angle) / (111320.0 * math.cos(math.radians(lat))):.6f}"
    return names, rows


def run(script, *args):
    subprocess.run([sys.executable, str(HERE / script), *map(str, args)], check=True)


def shortlist(args, name, frames):
    out = args.output / name / "shortlist"
    prior = ("--prior-metadata", args.prior_metadata) if args.centre == "metadata" else ()
    run("ref2_rerank_headroom.py", "--source", args.source, "--results", out,
        "--frames", frames, "--embedding", "cls", "--variant", "raw",
        "--centre", args.centre, *prior, "--radius-m", "5000", "--exact-radius",
        "--nms-tiles", "0", "--max-n", "128", "--device", args.device)
    saved = pd.read_csv(out / "frames.csv").filename
    expected = pd.read_csv(frames).filename
    if len(saved) != len(expected) or set(saved) != set(expected):
        raise ValueError(f"Shortlist generator did not evaluate every {name} frame")
    return out


def replay(args, pool, out, settings, expected_count):
    flags = [arg for key, value in settings.items() for arg in (f"--{key.replace('_', '-')}", str(value))]
    run("ref2_handcrafted_rerank_replay.py", "--source", args.source, "--headroom", pool,
        "--results", out, "--max-n", "128", "--workers", args.workers,
        "--restored-tiles", args.output / "restored_tiles", *flags)
    result = pd.read_csv(out / "recall_at_16.csv")
    if set(result.method) != {"cls", "cfog", "rift"} or not result.n_queries.eq(expected_count).all():
        raise ValueError(f"Incomplete Recall@16 report in {out}")
    return result


def select_settings(tune):
    chosen = {}
    for method, keys in (("cfog", ("cfog_sigma", "min_overlap")), ("rift", ("rift_patch", "rift_tol"))):
        best = tune[tune.method.eq(method)].sort_values(["n_hits", "config"], ascending=[False, True]).iloc[0]
        chosen.update({key: GRID[int(best.config)][key] for key in keys})
    return chosen


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", type=Path, default=Path("artifacts/ref2-dinov3-l16-cls-all500"))
    ap.add_argument("--output", type=Path, default=Path("artifacts/ref2-cfog-rift-tune180-test320"))
    ap.add_argument("--data-root", type=Path, default=Path("data-ref2"))
    ap.add_argument("--metadata", type=Path, help="Original, unshuffled Pokhran metadata.csv")
    ap.add_argument("--centre", choices=("metadata", "gt"), default="metadata",
                    help="Use the generated seed-0 perturbed coordinates, or opt into a GT-centred search")
    ap.add_argument("--split-only", action="store_true", help="Generate and verify the split without running retrieval")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    if args.workers < 1:
        ap.error("--workers must be positive")
    metadata = args.metadata or args.data_root / "images/metadata.csv"
    if args.metadata is None and not metadata.is_file():
        metadata = args.data_root / "d1/images/metadata.csv"
    try:
        names, rows = canonical_split(metadata, perturb=args.centre == "metadata")
    except (OSError, ValueError, KeyError) as exc:
        ap.error(str(exc))

    args.output.mkdir(parents=True, exist_ok=True)
    if args.centre == "metadata":
        args.prior_metadata = args.output / "perturbed_metadata.csv"
        pd.DataFrame(rows).to_csv(args.prior_metadata, index=False, lineterminator="\n")
    frame_csvs = {}
    for split, filenames in names.items():
        path = args.output / f"frames_{split}.csv"
        pd.DataFrame({"filename": filenames}).to_csv(path, index=False)
        frame_csvs[split] = path
        print(f"Verified canonical {split} split: {len(filenames)} images -> {path}", flush=True)
    if args.split_only:
        return
    cache_files = [
        args.source / name for name in ("selected_frames.csv", "tiles.csv", "levels.json")
    ]
    cls_cache = args.source / "embeddings/dinov3_l16/cls"
    cache_files.extend(cls_cache / name for name in ("queries.npy", "queries.json", "tiles.npy", "tiles.json"))
    missing = [path for path in cache_files if not path.is_file()]
    if missing:
        rebuild = shlex.join([
            "python", str(HERE / "ref2_patch_retrieval.py"), "--data-root", str(args.data_root),
            "--n", "500", "--embedding", "cls", "--device", args.device, "--output", str(args.source),
        ])
        ap.error(f"500-image CLS cache is missing or incomplete: {missing[0]}\n"
                 f"Build it first with:\n  {rebuild}\n"
                 "If you already built it elsewhere, pass --source with that directory.")
    bank = pd.read_csv(cache_files[0]).filename
    expected = set(names["tune"]) | set(names["test"])
    if len(bank) != 500 or set(bank) != expected:
        ap.error("Source cache must contain all 500 canonical frames. Rebuild CLS with --n 500.")

    tune_pool = shortlist(args, "tune", frame_csvs["tune"])
    from ref2_restore_shortlist_tiles import restore_tiles
    restore_tiles(args.source, tune_pool / "candidates.csv", args.data_root, args.output / "restored_tiles")
    reports = []
    for i, config in enumerate(GRID):
        scores = replay(args, tune_pool, args.output / "tune" / f"config_{i}", config, 180)
        reports.append(scores.assign(config=i, **config))
    tune = pd.concat(reports, ignore_index=True)
    tune.to_csv(args.output / "tune_recall_at_16.csv", index=False)
    chosen = select_settings(tune)
    (args.output / "selected_settings.json").write_text(
        json.dumps({"selection_metric": "tune Recall@16 by GT containment",
                    "search_centre": args.centre, "settings": chosen}, indent=2) + "\n", encoding="utf-8")

    test_pool = shortlist(args, "test", frame_csvs["test"])
    restore_tiles(args.source, test_pool / "candidates.csv", args.data_root, args.output / "restored_tiles")
    test = replay(args, test_pool, args.output / "test" / "selected", chosen, 320)
    test.to_csv(args.output / "test_recall_at_16.csv", index=False)
    print(test.to_string(index=False, formatters={"recall_at_16": "{:.2%}".format}))


if __name__ == "__main__":
    main()
