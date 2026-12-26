"""Command-line entrypoints for Thermal-GeoLoc (preprocess, batch inference, streaming server)."""
from __future__ import annotations

import argparse
import os
import sys


def _set_default_runtime_env(gdal_cache_mb: str = "512", cap_blas: bool = False) -> None:
    if cap_blas:
        for var in (
            "OPENBLAS_NUM_THREADS",
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS",
            "VECLIB_MAXIMUM_THREADS",
        ):
            os.environ.setdefault(var, "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("GDAL_CACHEMAX", gdal_cache_mb)


def preprocess_main(argv=None) -> None:
    """Offline map preprocessing CLI (`thermal-geoloc-preprocess`)."""
    _set_default_runtime_env(gdal_cache_mb="256", cap_blas=True)
    ap = argparse.ArgumentParser(
        prog="thermal-geoloc-preprocess",
        description="Build a memory-mapped satellite reference store (pyramids, DEMs, coarse descriptors).",
    )
    ap.add_argument("--map-dir", default=None, help="Directory of raw satellite GeoTIFFs (default: GEOLOC_MAP).")
    ap.add_argument("--out-dir", default=None, help="Output directory for preprocessed store (default: GEOLOC_PREPROCESS).")
    ap.add_argument("--dem-dir", default=None, help="Optional directory of Copernicus/SRTM DEM GeoTIFFs (default: <GEOLOC_MODELS>/dem).")
    ap.add_argument(
        "--copy-map",
        dest="copy_map",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Write lossless tiled DEFLATE copies of satellite rasters into <out-dir>/map/ (default: --copy-map).",
    )
    ap.add_argument("--device", default="auto", help="Torch device(s) for tile embedding (default: auto).")
    ap.add_argument("--overrides", default=None, help="Optional JSON file with settings overrides.")
    args = ap.parse_args(argv)

    if args.overrides:
        os.environ["GEOLOC_OVERRIDES"] = os.path.abspath(args.overrides)

    from . import build, settings

    dem_dir = os.path.abspath(args.dem_dir) if args.dem_dir else os.path.join(settings.MODELS_DIR, "dem")
    if not os.path.isdir(dem_dir):
        dem_dir = None
    build.run(
        map_dir=os.path.abspath(args.map_dir) if args.map_dir else None,
        out_dir=os.path.abspath(args.out_dir) if args.out_dir else None,
        device=args.device,
        copy_map=bool(args.copy_map),
        dem_dir=dem_dir,
    )


def infer_main(argv=None) -> None:
    """Batch UAV frame localization CLI (`thermal-geoloc-infer`)."""
    _set_default_runtime_env(gdal_cache_mb="512", cap_blas=False)
    ap = argparse.ArgumentParser(
        prog="thermal-geoloc-infer",
        description="Run single-frame thermal-to-satellite localization over a folder of UAV frames and metadata CSV.",
    )
    ap.add_argument("--ref-dir", required=True, help="Preprocessed reference store directory (containing index.json).")
    ap.add_argument("--input-dir", required=True, help="Directory with UAV thermal frames and metadata CSV.")
    ap.add_argument("--output", required=True, help="Output CSV path (filename,status,lat,lon,confidence).")
    ap.add_argument("--overrides", default=None, help="Optional JSON file with settings overrides.")
    args = ap.parse_args(argv)

    if args.overrides:
        os.environ["GEOLOC_OVERRIDES"] = os.path.abspath(args.overrides)

    from .batch_infer import main as batch_main

    batch_main([args.ref_dir, args.input_dir, args.output])


def serve_main(argv=None) -> None:
    """Streaming localization server CLI (`thermal-geoloc-serve`)."""
    _set_default_runtime_env(gdal_cache_mb="512", cap_blas=False)
    ap = argparse.ArgumentParser(
        prog="thermal-geoloc-serve",
        description="Run the fault-isolated streaming localization server over stdin/stdout.",
    )
    ap.add_argument(
        "--worker",
        action="store_true",
        help="Run directly as the GPU inference worker subprocess (default: supervisor mode).",
    )
    ap.add_argument("--overrides", default=None, help="Optional JSON file with settings overrides.")
    args = ap.parse_args(argv)

    if args.overrides:
        os.environ["GEOLOC_OVERRIDES"] = os.path.abspath(args.overrides)

    if args.worker:
        from .serve import worker_main
        worker_main()
    else:
        from .supervisor import main as supervise_main
        supervise_main()
