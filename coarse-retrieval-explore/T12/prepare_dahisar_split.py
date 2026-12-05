#!/usr/bin/env python3
"""Create the frozen SHA-256 Dahisar 100-tune / 400-test split with 5 km perturbed search centres.

Also stages a clean single-file merged DEM directory (avoiding 410 MB of redundant multi-tile float64
DEM RAM on Jetson Orin NX) and audits all 500 Dahisar frames through `sd.query.prepare()` to detect
any corrupt images, [0, 360) angle wrap edge cases, or out-of-bounds search discs up front.
"""
from __future__ import annotations

import os

for _ev in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "GDAL_NUM_THREADS",
):
    os.environ[_ev] = "1"

import argparse
import csv
import hashlib
import json
import math
import random
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import rasterio
from rasterio.warp import transform_bounds


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _geodesic_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = (
        math.sin((p2 - p1) / 2.0) ** 2
        + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2.0) ** 2
    )
    return 2.0 * 6371008.8 * math.asin(math.sqrt(min(1.0, max(0.0, a))))


def _wrap180(deg: float) -> float:
    return ((float(deg) + 180.0) % 360.0) - 180.0


def _write_split(
    rows: List[Dict[str, str]],
    header: List[str],
    src_img_dir: Path,
    out_split_dir: Path,
    list_name: str,
) -> Dict[str, Any]:
    img_out = out_split_dir / "images"
    img_out.mkdir(parents=True, exist_ok=True)
    for r in rows:
        src = (src_img_dir / r["filename"]).resolve()
        dst = img_out / r["filename"]
        if not src.is_file():
            raise FileNotFoundError(f"Missing Dahisar image: {src}")
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        os.symlink(str(src), str(dst))

    meta_out = out_split_dir / "metadata.csv"
    with meta_out.open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=header)
        wr.writeheader()
        wr.writerows(rows)

    list_out = out_split_dir / list_name
    list_out.write_text("\n".join(r["filename"] for r in rows) + "\n", encoding="utf-8")

    dists = [
        _geodesic_m(float(r["lat_gtruth"]), float(r["lon_gtruth"]), float(r["lat_sc"]), float(r["lon_sc"]))
        for r in rows
    ]
    alts = [float(r["alt"]) for r in rows]
    return {
        "n_frames": len(rows),
        "n_lt_300m": sum(1 for a in alts if a < 300.0),
        "n_ge_300m": sum(1 for a in alts if a >= 300.0),
        "alt_min_m": round(min(alts), 2),
        "alt_med_m": round(float(np.median(alts)), 2),
        "alt_max_m": round(max(alts), 2),
        "perturb_min_m": round(min(dists), 1),
        "perturb_med_m": round(float(np.median(dists)), 1),
        "perturb_max_m": round(max(dists), 1),
        "metadata_csv": str(meta_out),
        "metadata_sha256": _sha256_file(meta_out),
        "frames_txt": str(list_out),
        "frames_sha256": _sha256_file(list_out),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-meta", type=Path, required=True, help="Raw Dahisar metadata.csv")
    ap.add_argument("--sat-dir", type=Path, required=True, help="Dahisar sat_imagery directory")
    ap.add_argument("--merged-dem", type=Path, required=True, help="Path to dahiser_copernicus_glo30_merged.tif")
    ap.add_argument("--dem-out-dir", type=Path, required=True, help="Clean single-file DEM output directory")
    ap.add_argument("--out-dir", type=Path, required=True, help="Split output directory (writes tune100/ & test400/)")
    ap.add_argument("--code-dir", type=Path, required=True, help="Path to submission/code for query.prepare() audit")
    ap.add_argument("--n-tune", type=int, default=100)
    ap.add_argument("--max-m", type=float, default=5000.0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    sys.path.insert(0, str(args.code_dir.resolve()))
    from sd import query as sd_query

    # 1. Stage clean single-file merged DEM directory
    args.dem_out_dir.mkdir(parents=True, exist_ok=True)
    dem_dst = args.dem_out_dir / args.merged_dem.name
    if not dem_dst.is_file() or dem_dst.stat().st_size != args.merged_dem.stat().st_size:
        shutil.copy2(args.merged_dem, dem_dst)

    # 2. Verify satellite union & DEM bounds
    sat_paths = sorted(args.sat_dir.rglob("*.tif*"))
    assert len(sat_paths) >= 1, f"No GeoTIFFs found under {args.sat_dir}"
    sat_boxes: List[Tuple[float, float, float, float]] = []
    for sp in sat_paths:
        with rasterio.open(sp) as ds:
            b = transform_bounds(ds.crs, "EPSG:4326", *ds.bounds, densify_pts=21)
            sat_boxes.append(tuple(float(x) for x in b))
    sat_union = (
        min(b[0] for b in sat_boxes),
        min(b[1] for b in sat_boxes),
        max(b[2] for b in sat_boxes),
        max(b[3] for b in sat_boxes),
    )
    with rasterio.open(dem_dst) as ds:
        dem_bounds = tuple(float(x) for x in transform_bounds(ds.crs, "EPSG:4326", *ds.bounds, densify_pts=21))
    assert (
        dem_bounds[0] <= sat_union[0]
        and dem_bounds[2] >= sat_union[2]
        and dem_bounds[1] <= sat_union[1]
        and dem_bounds[3] >= sat_union[3]
    ), f"Merged DEM {dem_bounds} does not fully cover satellite union {sat_union}!"

    # 3. Load raw metadata and audit every frame through sd.query.prepare() + [0, 360) equivalence
    src_img_dir = args.raw_meta.parent
    with args.raw_meta.open("r", newline="", encoding="utf-8") as f:
        raw_rows = list(csv.DictReader(f))
    header = list(raw_rows[0].keys())
    n_total = len(raw_rows)
    assert n_total == 500, f"Expected 500 Dahisar frames, found {n_total}"

    n_unperturbed_raw = 0
    max_wrap_diff = 0.0
    gsds: List[float] = []
    prep_failures: List[str] = []
    for idx, r in enumerate(raw_rows):
        if (
            abs(float(r["lat_sc"]) - float(r["lat_gtruth"])) < 1e-9
            and abs(float(r["lon_sc"]) - float(r["lon_gtruth"])) < 1e-9
        ):
            n_unperturbed_raw += 1
        img_p = src_img_dir / r["filename"]
        try:
            q = sd_query.prepare(r, str(img_p))
            gsds.append(float(q["preview_gsd"]))
            if idx < 25:
                r_sgn = dict(r)
                r_sgn["pitch"] = f"{_wrap180(float(r['pitch'])):.6f}"
                r_sgn["roll"] = f"{_wrap180(float(r['roll'])):.6f}"
                q2 = sd_query.prepare(r_sgn, str(img_p))
                diff = float(np.max(np.abs(q["image"] - q2["image"])))
                max_wrap_diff = max(max_wrap_diff, diff)
        except Exception as exc:
            prep_failures.append(f"{r['filename']}: {exc!r}")

    assert not prep_failures, f"query.prepare() failed on {len(prep_failures)} frames: {prep_failures[:5]}"
    assert max_wrap_diff < 1e-5, f"[0, 360) vs [-180, 180) pitch/roll diff too high: {max_wrap_diff}"

    # 4. Deterministic altitude-stratified split (<300 m vs >=300 m) + uniform-area 5 km perturbation
    low_rows = [dict(r) for r in raw_rows if float(r["alt"]) < 300.0]
    hi_rows = [dict(r) for r in raw_rows if float(r["alt"]) >= 300.0]
    rng = random.Random(int(args.seed))
    rng.shuffle(low_rows)
    rng.shuffle(hi_rows)

    n_tune_hi = int(round(args.n_tune * len(hi_rows) / float(n_total)))
    n_tune_low = int(args.n_tune) - n_tune_hi
    tune_rows = low_rows[:n_tune_low] + hi_rows[:n_tune_hi]
    test_rows = low_rows[n_tune_low:] + hi_rows[n_tune_hi:]
    rng.shuffle(tune_rows)
    rng.shuffle(test_rows)

    # Perturb (lat_sc, lon_sc) identically to submission/tools/perturb_sc.py (uniform in area <= max_m)
    m_lat = 111320.0
    for r in tune_rows + test_rows:
        lat_gt, lon_gt = float(r["lat_gtruth"]), float(r["lon_gtruth"])
        d = float(args.max_m) * math.sqrt(rng.random())
        th = rng.uniform(0.0, 2.0 * math.pi)
        lat_sc = lat_gt + d * math.cos(th) / m_lat
        lon_sc = lon_gt + d * math.sin(th) / (m_lat * math.cos(math.radians(lat_gt)))
        r["lat_sc"] = f"{lat_sc:.6f}"
        r["lon_sc"] = f"{lon_sc:.6f}"
        # Assert GT and perturbed search centre lie strictly inside satellite union & DEM bounds
        assert (
            sat_union[0] <= lon_sc <= sat_union[2] and sat_union[1] <= lat_sc <= sat_union[3]
        ), f"Perturbed search centre for {r['filename']} outside satellite union!"
        assert (
            dem_bounds[0] <= lon_sc - 5500.0 / (m_lat * math.cos(math.radians(lat_sc)))
            and lon_sc + 5500.0 / (m_lat * math.cos(math.radians(lat_sc))) <= dem_bounds[2]
            and dem_bounds[1] <= lat_sc - 5500.0 / m_lat
            and lat_sc + 5500.0 / m_lat <= dem_bounds[3]
        ), f"Search disc for {r['filename']} clips DEM bounds!"

    tune_set = {r["filename"] for r in tune_rows}
    test_set = {r["filename"] for r in test_rows}
    assert len(tune_set & test_set) == 0, "Split leakage detected!"
    assert len(tune_set) == args.n_tune and len(test_set) == n_total - args.n_tune

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tune_info = _write_split(tune_rows, header, src_img_dir, args.out_dir / "tune100", "tune100.txt")
    test_info = _write_split(test_rows, header, src_img_dir, args.out_dir / "test400", "test400.txt")

    manifest = {
        "dataset": "dahisar_d1_transfer",
        "seed": int(args.seed),
        "max_perturb_m": float(args.max_m),
        "raw_metadata_csv": str(args.raw_meta),
        "raw_metadata_sha256": _sha256_file(args.raw_meta),
        "raw_unperturbed_rows": f"{n_unperturbed_raw}/{n_total}",
        "merged_dem_path": str(dem_dst),
        "merged_dem_sha256": _sha256_file(dem_dst),
        "sat_union_wgs84": [round(x, 6) for x in sat_union],
        "dem_bounds_wgs84": [round(x, 6) for x in dem_bounds],
        "query_prepare_audit": {
            "n_checked": n_total,
            "n_failed": len(prep_failures),
            "wrap360_max_abs_diff": max_wrap_diff,
            "preview_gsd_min": round(min(gsds), 3),
            "preview_gsd_med": round(float(np.median(gsds)), 3),
            "preview_gsd_max": round(max(gsds), 3),
        },
        "tune100": tune_info,
        "test400": test_info,
        "zero_overlap_verified": True,
    }
    mpath = args.out_dir / "split_manifest.json"
    mpath.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
