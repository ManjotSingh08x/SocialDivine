"""Synthetic storage/retrieval smoke test; never a thermal accuracy benchmark."""

import argparse
from dataclasses import asdict
import json
import logging
from pathlib import Path
import time

import numpy as np

from .config import Config, seed_runtime
from .geometry import MapGrid
from .retrieve import rank_candidates
from .store import DescriptorStore
from .synthetic import make_map, save_map
from .tiling import iter_tiles


def run(config_path, output):
    config = Config.load(config_path)
    rng = seed_runtime(config.seed)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    level = config.choose_level(100, 100)  # Synthetic 1 m/px request, not real intrinsics.
    gsd = config.levels_gsd_m[level]
    grid = MapGrid(1008, 840, 499700, 2000300, gsd, "EPSG:32643")
    image, mask = make_map(grid, config.seed)
    save_map(output / "synthetic_map.npz", grid, image, mask)
    tiles = list(iter_tiles(grid, level, config.tile_size_px, config.stride_px))
    desc = rng.normal(size=(len(tiles), config.descriptor_dim)).astype(np.float32)
    contract = {"encoder": "random-stub-NOT-A-MODEL", "projection": "none", "preprocessing": "synthetic-no-image",
                "grid": asdict(grid), "config": config.as_dict()}
    contract = json.loads(json.dumps(contract))
    start = time.perf_counter()
    index_path = output / "index"
    if index_path.exists():
        store = DescriptorStore(index_path, contract)
    else:
        batches = ((tiles[i:i+8], desc[i:i+8]) for i in range(0, len(tiles), 8))
        store = DescriptorStore.build(index_path, batches, descriptor_dim=config.descriptor_dim,
                                      cell_size_m=config.cell_size_m, contract=contract)
    build_s = time.perf_counter() - start
    truth = tiles[len(tiles) // 2]
    loaded, meta, stats = store.query_radius(level, truth.centre_E, truth.centre_N, config.load_radius_m(level))
    start = time.perf_counter()
    candidates = rank_candidates(loaded, meta, desc[len(tiles) // 2], top_k=config.top_k,
                                 nms_radius_m=config.nms_radius_m(level), stride_m=config.stride_px * gsd,
                                 refinement_margin_m=config.refinement_margin_m(level))
    result = {"warning": "Random descriptors; query reuses its tile vector. Tests plumbing only.",
              "synthetic_map": "synthetic_map.npz + synthetic_map.json",
              "tiles": len(tiles), "build_or_open_s": build_s, "load": stats,
              "retrieval_s": time.perf_counter() - start,
              "top_tile": [int(meta[candidates[0][0]][k]) for k in ("level", "row", "col")],
              "expected_tile": [truth.level, truth.row, truth.col],
              "candidates": len(candidates)}
    if result["top_tile"] != result["expected_tile"]:
        raise RuntimeError("synthetic round-trip failed")
    (output / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    logging.info("synthetic smoke test: %s", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--output", default="artifacts/demo")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    run(args.config, args.output)

