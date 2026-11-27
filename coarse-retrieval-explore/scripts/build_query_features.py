#!/usr/bin/env python3
"""Query token cache (CONTRACTS.md sections 3 and 7): processed/queries/<aspect>/<frame_id>.npz for every frame.

    python scripts/build_query_features.py [--processed-dir DIR] [--aspects squash pad native]
                                           [--split tune|test|all] [--limit N] [--device auto|cuda|cpu] [--force]

For each frame: prepared = querying.prepare_frame(frame) once; per aspect, query = querying.make_query(prepared,
frame, aspect, Nearest(levels)) with levels = the tile table's levels when tiles.npy exists, else
config.TILE_GSD_LEVELS; bundle = DinoExtractor.bundle(...); qcache.save_query. Complete files are skipped unless
--force.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from cre import config  # noqa: E402
from cre import qcache  # noqa: E402
from cre.extract import DinoExtractor  # noqa: E402
from cre.index import TileIndex  # noqa: E402
from cre.levels import make_policy  # noqa: E402
from cre.querying import make_query, prepare_frame  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--processed-dir", default=config.PROCESSED_DIR)
    ap.add_argument("--aspects", nargs="+", default=list(config.ASPECTS), choices=list(config.ASPECTS))
    ap.add_argument("--split", default="all", choices=["tune", "test", "all"])
    ap.add_argument("--limit", type=int, default=0, help="at most this many frames (0 = all)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--force", action="store_true", help="overwrite existing query files")
    ap.add_argument("--level-policy", default="nearest", choices=["nearest", "cover"],
                    help="tile-level rule; non-nearest caches go to queries/<aspect>@<policy>/")
    args = ap.parse_args(argv)
    processed = args.processed_dir

    frames = [f for f in qcache.load_frames(processed) if args.split == "all" or f.split == args.split]
    if args.limit:
        frames = frames[:args.limit]
    if not frames:
        raise SystemExit("no frames selected")

    if os.path.isfile(os.path.join(processed, "tiles.npy")):
        levels = TileIndex(processed).levels
    else:
        levels = list(config.TILE_GSD_LEVELS)
    policy = make_policy(args.level_policy, levels)
    print(f"{len(frames)} frames, aspects {args.aspects}, levels {levels}", flush=True)

    cache_names = {a: qcache.cache_dir_name(a, args.level_policy) for a in args.aspects}
    pending = []
    for frame in frames:
        aspects = [a for a, name in cache_names.items()
                   if args.force or not qcache.has_complete_query(processed, name, frame.frame_id, config.CACHE_LAYERS)]
        if aspects:
            pending.append((frame, aspects))
    print(f"{len(pending)} frames need work", flush=True)
    if not pending:
        return 0

    extractor = DinoExtractor(device=args.device)
    t0 = time.time()
    for k, (frame, aspects) in enumerate(pending, 1):
        prepared = prepare_frame(frame)
        for aspect in aspects:
            query = make_query(prepared, frame, aspect, policy)
            bundle = extractor.bundle(query.preview, query.preview_valid, layers=config.CACHE_LAYERS)
            qcache.save_query(processed, query, bundle, cache_names[aspect])
        if k % 25 == 0 or k == len(pending):
            print(f"  {k}/{len(pending)} frames, {time.time() - t0:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
