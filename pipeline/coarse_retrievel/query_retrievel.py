#!/usr/bin/env python3
"""Coarse retrieval: match one preprocessed UAV query frame against satellite tile CLS tokens.

Steps:
  1. read the m/px of the 256 x 256 north_up_preview.png from <query_dir>/metadata.json
     (block "north_up_preview", written by the query preprocessor)
  2. pick the tile GSD (among the token files present) closest to that scale
  3. embed north_up_preview.png with DinoV3CLSExtractor (inference.py)
  4. rank the tile tokens of that GSD by cosine similarity and save the top-K with coordinates


  python query_retrieval.py
  python query_retrieval.py /home/box/dataset/post_processed_query --top-k 20
  python query_retrieval.py --gsd 0.6          # force a tile GSD
"""
import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

from inference import DinoV3CLSExtractor

TOKEN_RE = re.compile(r"^gsd_(?P<gsd>[0-9.]+)_tile_r(?P<r>\d+)_c(?P<c>\d+)$")
RESULT_COLUMNS = ["rank", "score", "tile", "gsd", "row", "col", "center_lon", "center_lat",
                  "center_x", "center_y", "left", "bottom", "right", "top"]


def pick_level(by_gsd, need, rule="nearest"):
    """Tile GSD label for a query of `need` m/px: "nearest" in log ratio, or "cover" = finest level >= need
    (the sqrt(2) ladder's rule, see offline_grid_setup/gsd_ladder.py)."""
    if rule == "cover":
        ok = [k for k in by_gsd if float(k) >= need * (1 - 1e-4)]
        return min(ok, key=float) if ok else max(by_gsd, key=float)
    return min(by_gsd, key=lambda k: abs(math.log(need / float(k))))


def list_tokens(tokens_dir):
    """{gsd label: [token paths]} for files named gsd_<value>_tile_rRRRR_cCCCC.npy."""
    by_gsd = {}
    for p in sorted(tokens_dir.glob("*.npy")):
        m = TOKEN_RE.match(p.stem)
        if m:
            by_gsd.setdefault(m["gsd"], []).append(p)
    return by_gsd


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("query_dir", nargs="?", type=Path, default=Path("/home/box/dataset/post_processed_query"),
                    help="Folder with north_up_preview.png and metadata.json from the query preprocessor")
    ap.add_argument("--tokens", type=Path, default=Path("/home/box/dataset/post_processed_grid"),
                    help="Folder with the tile CLS tokens (gsd_<value>_tile_rRRRR_cCCCC.npy)")
    ap.add_argument("--tiles-csv", type=Path, default=Path("/home/box/dataset/pre_processed_grid/tiles.csv"),
                    help="tiles.csv from the tiler, used to attach coordinates to the matches")
    ap.add_argument("--gsd", type=float, default=None,
                    help="Force this tile GSD instead of choosing the closest one")
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--level-rule", choices=["nearest", "cover"], default="nearest",
                    help="Tile GSD choice: nearest in log ratio, or cover = finest level >= query m/px (sqrt(2) ladder)")
    ap.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:0")
    ap.add_argument("--out", type=Path, default=None, help="Folder for retrieval.csv (default: query_dir)")
    args = ap.parse_args()

    out = args.out or args.query_dir
    preview = args.query_dir / "north_up_preview.png"
    meta_path = args.query_dir / "metadata.json"
    for p in (preview, meta_path):
        if not p.is_file():
            ap.error(f"Not found: {p}")
    prev_meta = json.loads(meta_path.read_text()).get("north_up_preview")
    if prev_meta is None:
        ap.error("metadata.json has no 'north_up_preview' block; re-run the query preprocessor.")
    query_gsd = float(prev_meta["gsd_m_per_px"])

    # 1) choose the tile scale
    by_gsd = list_tokens(args.tokens)
    if not by_gsd:
        ap.error(f"No tokens named gsd_<value>_tile_rRRRR_cCCCC.npy in {args.tokens}")
    if args.gsd is not None:
        label = min(by_gsd, key=lambda k: abs(float(k) - args.gsd))
        if abs(float(label) - args.gsd) > 1e-6:
            ap.error(f"No tokens for GSD {args.gsd}; available: {', '.join(sorted(by_gsd, key=float))}")
    else:
        label = pick_level(by_gsd, query_gsd, args.level_rule)
    ratio = max(query_gsd, float(label)) / min(query_gsd, float(label))
    w_m, h_m = prev_meta["ground_extent_m"]
    print(f"Query covers {w_m:.0f} x {h_m:.0f} m = {query_gsd:.3f} m/px at 256 px; tile GSDs available: "
          f"{', '.join(sorted(by_gsd, key=float))} -> using {label} m/px ({len(by_gsd[label])} tiles)")
    if ratio > 1.5:
        print(f"WARNING: closest tile GSD is {ratio:.2f}x away from the query scale; matching may be poor.",
              file=sys.stderr)

    # 2) embed the whole preview (the extractor resizes it to 256 x 256)
    extractor = DinoV3CLSExtractor(device=args.device)
    q = extractor(preview).numpy().astype(np.float32)

    # 3) cosine similarity against the tile tokens of that GSD
    files = by_gsd[label]
    M = np.stack([np.load(p) for p in files]).astype(np.float32)
    M /= np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-12)
    scores = M @ (q / max(float(np.linalg.norm(q)), 1e-12))
    order = np.argsort(-scores)[:args.top_k]

    # 4) attach coordinates from tiles.csv (if available)
    geo = {}
    if args.tiles_csv.is_file():
        with open(args.tiles_csv, newline="") as f:
            geo = {Path(r["file"]).stem: r for r in csv.DictReader(f)}
    else:
        print(f"WARNING: {args.tiles_csv} not found; results will have no coordinates.", file=sys.stderr)

    rows = []
    for rank, i in enumerate(order, 1):
        stem = files[i].stem
        m = TOKEN_RE.match(stem)
        g = geo.get(stem, {})
        rows.append({"rank": rank, "score": round(float(scores[i]), 6), "tile": stem + ".png", "gsd": label,
                     "row": int(m["r"]), "col": int(m["c"]),
                     **{k: g.get(k, "") for k in RESULT_COLUMNS[6:]}})
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "retrieval.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=RESULT_COLUMNS)
        w.writeheader()
        w.writerows(rows)

    print(f"\nTop {len(rows)} of {len(files)} tiles at {label} m/px:")
    for r in rows:
        where = f"  lon {r['center_lon']}, lat {r['center_lat']}" if r["center_lon"] != "" else ""
        print(f"{r['rank']:>3}  {r['score']:.4f}  {r['tile']}{where}")
    print(f"\nSaved retrieval.csv -> {out}")


if __name__ == "__main__":
    main()