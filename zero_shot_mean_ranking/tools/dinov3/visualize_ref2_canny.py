"""Show each thermal preprocessing image beside its OpenCV Canny edges."""

import argparse
import base64
from contextlib import ExitStack
from html import escape
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "pipeline/preprocessor"))
import query_image_preprocessor as qip


IMAGE_IDS = (
    "2b12c8c4789b4cc6ac63fb6e26064eb6",
    "2cb475669949410898bb321a99f1c2da",
    "2ffef11b7cf64860b4f89626aea990a5",
    "3bb14fea9a574efaa06ab6adc672a2db",
    "3d9c76bc24ae4c2aab016ba0229aea99",
    "3dda3813cdc94b90bd927888691183bf",
    "4e84f11ae6a64c519e1f3d5eb5c31249",
    "5a8d72d126ed4312b373cba2a78a7656",
    "6f0a9b28e10e40f1a77435f892a418b0",
    "8c3315206ddf472d983fe16ef4787662",
)
PRODUCTS = ("2684532111", "2684532121", "2684532171", "268453231")


def select_rows(rows, image_ids):
    stems = rows.filename.map(lambda name: Path(name).stem)
    indexed = rows.set_index(stems, verify_integrity=True)
    requested = [Path(name).stem for name in image_ids]
    missing = [name for name in requested if name not in indexed.index]
    if missing:
        raise ValueError(f"Image IDs missing from metadata: {', '.join(missing)}")
    return indexed.loc[requested]


def map_sources(data_root, cache):
    """Prefer existing GeoTIFFs, including the prior run's extracted raster cache."""
    for product in PRODUCTS:
        candidates = [root / product / "BAND.tif" for root in (data_root, cache)]
        raster = next((path for path in candidates if path.is_file()), None)
        if raster:
            yield product, str(raster)
            continue
        archives = sorted(data_root.glob(f"{product}-*.zip"))
        if not archives:
            continue
        if len(archives) != 1:
            raise ValueError(f"Multiple archives for {product}. Pass explicit --map paths.")
        archive = archives[0]
        with ZipFile(archive) as members:
            bands = [name for name in members.namelist() if Path(name).name.lower() == "band.tif"]
        if len(bands) != 1:
            raise ValueError(f"Expected one BAND.tif in {archive}")
        yield product, f"zip://{archive.resolve().as_posix()}!{bands[0]}"


def ground_truth_crop(row, result, maps):
    """Read a north-up PAN window on the thermal warp's metric grid, anchored at GT."""
    from rasterio.crs import CRS
    from rasterio.enums import Resampling
    from rasterio.transform import from_origin
    from rasterio.vrt import WarpedVRT
    from rasterio.warp import transform_bounds

    lat, lon = float(row.lat_gtruth), float(row.lon_gtruth)
    if not np.isfinite([lat, lon]).all():
        raise ValueError(f"Missing ground truth for {row.filename}")
    info = result["meta"]["north_up"]
    extent = info["extent_m"]
    height, width = info["shape"]
    gsd = info["gsd_m_per_px"]
    west, north = extent["east_min"], extent["north_max"]
    grid = from_origin(west, north, gsd, gsd)
    local_crs = CRS.from_string(f"+proj=aeqd +lat_0={lat} +lon_0={lon} +datum=WGS84 +units=m")
    footprint = (west, north - height * gsd, west + width * gsd, north)
    best = None
    coverage = 0
    for name, src in maps:
        left, bottom, right, top = transform_bounds(local_crs, src.crs, *footprint)
        if right <= src.bounds.left or left >= src.bounds.right or top <= src.bounds.bottom or bottom >= src.bounds.top:
            continue
        with WarpedVRT(src, crs=local_crs, transform=grid, width=width, height=height,
                       src_nodata=src.nodata if src.nodata is not None else 0,
                       nodata=0, resampling=Resampling.bilinear) as vrt:
            patch = vrt.read(1, masked=True).astype(np.float32).filled(np.nan)
        valid = np.isfinite(patch)
        count = int(valid.sum())
        if count > coverage:
            low, high = np.percentile(patch[valid], [2, 98])
            best = name, to_uint8(patch, low, high), count / patch.size
            coverage = count
        if count == patch.size:
            break
    return best


def truth_marker(image, result):
    marked = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    x, y = (round(v) for v in result["meta"]["north_up"]["uav_pixel_xy"])
    if 0 <= x < image.shape[1] and 0 <= y < image.shape[0]:
        cv2.drawMarker(marked, (x, y), (0, 0, 255), cv2.MARKER_CROSS, 15, 2)
    return marked


def to_uint8(image, low=0.0, high=1.0):
    """Convert to grayscale uint8 for display and Canny, with invalid pixels black."""
    result = np.zeros(image.shape, dtype=np.uint8)
    if high > low:
        valid = np.isfinite(image)
        result[valid] = np.rint(np.clip((image[valid] - low) / (high - low), 0, 1) * 255)
    return result


def stages(result, scratch):
    raw = result["raw"]
    low, high = float(raw.min()), float(raw.max())
    yield "Loaded thermal frame", to_uint8(raw, low, high)
    yield "Lens undistortion", to_uint8(result["undistorted"], low, high)
    yield "Percentile normalization", to_uint8(result["normalised"])
    yield "North-up warp", to_uint8(result["north_up"])
    # Read the exact encoder preview produced by the existing preprocessor.
    folder = Path(scratch)
    qip.save(result, folder)
    preview = cv2.imread(str(folder / "north_up_preview.png"), cv2.IMREAD_GRAYSCALE)
    if preview is None:
        raise OSError("Could not read the generated north-up preview")
    gsd = result["meta"]["north_up_preview"]["gsd_m_per_px"]
    yield f"North-up encoder preview · {gsd:g} m/px", preview


def panel(image, label):
    ok, png = cv2.imencode(".png", image)
    if not ok:
        raise ValueError(f"Could not encode {label}")
    data = base64.b64encode(png.tobytes()).decode("ascii")
    label = escape(label)
    return (f'<figure><img loading="lazy" alt="{label}" src="data:image/png;base64,{data}">'
            f'<figcaption>{label}</figcaption></figure>')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data-ref2"))
    parser.add_argument("--images", type=Path, help="Override the thermal image folder")
    parser.add_argument("--metadata", type=Path, help="Override metadata.csv; can be a saved query selection")
    parser.add_argument("--output", type=Path, default=Path("artifacts/ref2-selected-canny-ground-truth.html"))
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--ids", nargs="+", help="Use these image filenames or stems in order")
    selection.add_argument("--random", action="store_true", help="Sample randomly instead of using the ten requested IDs")
    parser.add_argument("--map", action="append", help="Override the PAN GeoTIFF paths (repeat for multiple maps)")
    parser.add_argument("--map-cache", type=Path,
                        default=Path("artifacts/ref2-dinov3-l16-patch-concat-top450/maps"),
                        help="Directory containing existing <product>/BAND.tif rasters")
    parser.add_argument("--n", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--canny-low", type=float, default=80, help="Base low threshold (default: 80)")
    parser.add_argument("--canny-high", type=float, default=240, help="Base high threshold (default: 240)")
    parser.add_argument("--canny-scale", type=float, default=1.0,
                        help="Multiply both Canny thresholds. Values above 1 keep stronger edges.")
    parser.add_argument("--dem", type=Path, help="Optional DEM passed to the query preprocessor")
    args = parser.parse_args()
    low = args.canny_low * args.canny_scale
    high = args.canny_high * args.canny_scale
    if not (0 < args.canny_scale < float("inf") and 0 <= low < high < float("inf")):
        parser.error("Require a positive finite Canny scale and finite thresholds with 0 <= low < high")
    if args.n < 1:
        parser.error("Require n >= 1")

    images = args.images
    if images is None:
        images = args.data_root / "images"
        if not images.is_dir():
            images = args.data_root / "d1/images"
    metadata = args.metadata or images / "metadata.csv"
    rows = pd.read_csv(metadata)
    if rows.filename.duplicated().any():
        parser.error(f"Need unique filenames in {metadata}")
    sample = rows.sample(n=args.n, random_state=args.seed) if args.random else select_rows(rows, args.ids or IMAGE_IDS)

    import rasterio
    sources = [(Path(path).name, path) for path in args.map] if args.map else list(
        map_sources(args.data_root, args.map_cache))
    if not sources:
        parser.error("No PAN maps found. Pass --map with a georeferenced PAN GeoTIFF.")

    sections = []
    with TemporaryDirectory() as scratch, ExitStack() as stack:
        maps = [(name, stack.enter_context(rasterio.open(path))) for name, path in sources]
        if any(src.crs is None for _, src in maps):
            parser.error("Each PAN map must have a CRS")
        for i, row in enumerate(sample.itertuples(index=False), 1):
            print(f"[{i}/{len(sample)}] {row.filename}", flush=True)
            result = qip.preprocess(row, images / row.filename, dem_path=args.dem)
            sections.append(f"<section><h2>{escape(row.filename)}</h2>"
                            f"<p>Altitude {float(row.alt):g} m · AGL {result['meta']['agl_m']:g} m · "
                            f"GT {row.lat_gtruth:.6f}, {row.lon_gtruth:.6f}</p>")
            for name, image in stages(result, scratch):
                edges = cv2.Canny(image, low, high)
                h, w = image.shape
                sections.append(f"<h3>{escape(name)} ({w} × {h})</h3><div class='pair'>"
                                + panel(image, "Stage image") + panel(edges, "Canny edges") + "</div>")
            crop = ground_truth_crop(row, result, maps)
            sections.append("<h3>Ground-truth satellite crop</h3>")
            if crop is None:
                sections.append("<p>No valid PAN pixels found in this footprint.</p>")
            else:
                map_name, pan, coverage = crop
                thermal = to_uint8(result["north_up"])
                sections.append(f"<p>PAN map {escape(map_name)} · {coverage:.1%} valid coverage · red cross marks GT</p>")
                sections.append('<div class="pair">'
                                + panel(truth_marker(thermal, result), "North-up thermal query")
                                + panel(truth_marker(pan, result), "PAN crop on the same footprint")
                                + panel(cv2.Canny(thermal, low, high), "Thermal Canny edges")
                                + panel(cv2.Canny(pan, low, high), "PAN Canny edges")
                                + "</div>")
            sections.append("</section>")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(
        """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Thermal preprocessing and Canny edges</title>
<style>
body{font:16px system-ui,sans-serif;color:#e9eef2;background:#12191f;max-width:1000px;margin:auto;padding:24px}
section{border-top:1px solid #425566;padding:16px 0 32px}h2{overflow-wrap:anywhere}
.pair{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}
figure{margin:0}img{display:block;width:100%;height:auto;background:black}
figcaption{color:#aebecd;margin-top:6px}nav a{color:#9fd5f1;margin-right:12px}
</style><body><h1>Thermal preprocessing and Canny edges</h1>"""
        + f"<p>{len(sample)} queries · Canny thresholds {low:g} / {high:g}</p>"
          "<p>Canny runs at each stage's native size on the displayed 8-bit image. The loaded "
          "and undistorted frames share the loaded frame's min–max display stretch. Black "
          "padding can create edges at the valid footprint boundary. Viewing rays and height "
          "estimation feed the warp and do not produce separate image stages. The PAN crop "
          "uses the thermal warp's footprint anchored at the ground-truth UAV nadir. "
          "The crop uses a 2–98 percentile display stretch.</p>"
        + "".join(sections) + "</body></html>",
        encoding="utf-8",
    )
    temporary.replace(args.output)
    print(f"Saved {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
