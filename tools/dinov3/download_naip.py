"""Download a small, georeferenced RGB sample from The National Map.

Uses the public exportImage API, not screenshots of the downloader UI.
Nothing is downloaded until this script is explicitly executed.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
from pyproj import Transformer
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry


SERVICE = "https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPImagery/ImageServer"
# Each area supplies nearby distractors rather than only easy cross-city negatives.
AREAS = [
    ("denver", -104.995, 39.750),
    ("sacramento", -121.530, 38.550),
    ("phoenix", -112.090, 33.490),
]


def get_json(session, url, params):
    response = session.get(url, params=params, timeout=(15, 120))
    response.raise_for_status()
    result = response.json()
    if "error" in result:
        raise RuntimeError(f"USGS error: {result['error']}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/dinov3/imagery"))
    parser.add_argument("--grid", type=int, default=4, help="Tiles per axis per area (default: 48 total).")
    parser.add_argument("--pixels", type=int, default=512)
    parser.add_argument("--gsd-m", type=float, default=0.6, help="Requested UTM spacing, not native source GSD.")
    parser.add_argument("--area", nargs=3, action="append", metavar=("NAME", "LON", "LAT"),
                        help="Replace defaults; repeat for several areas within CONUS.")
    args = parser.parse_args()
    if args.grid < 2 or not 32 <= args.pixels <= 4000 or args.gsd_m <= 0:
        parser.error("Require grid >= 2, 32 <= pixels <= 4000, and positive GSD.")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Output must be empty. Choose a new directory to preserve sample provenance.")
    args.output.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers["User-Agent"] = "SocialDivine-DINOv3-research/0.1"
    retry = Retry(total=4, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504])
    session.mount("https://", HTTPAdapter(max_retries=retry))
    service_info = get_json(session, SERVICE, {"f": "json"})
    (args.output / "service.json").write_text(json.dumps(service_info, indent=2), encoding="utf-8")
    areas = args.area or AREAS
    records = []
    manifest = {
        "source": SERVICE,
        "data_type": "NAIP aerial orthoimagery, not satellite imagery",
        "attribution": service_info.get("copyrightText"),
        "terms": "USGS describes these NAIP downloads as public domain; see source service.",
        "downloaded_utc": datetime.now(timezone.utc).isoformat(),
        "requested_gsd_m": args.gsd_m,
        "tiles": records,
    }
    for area_index, (name, lon, lat) in enumerate(areas):
        lon, lat = float(lon), float(lat)
        if not (-125 <= lon <= -66 and 24 <= lat <= 50):
            parser.error("Use an area inside the conterminous US NAIP coverage.")
        epsg = 32600 + int((lon + 180) // 6) + 1
        centre_E, centre_N = Transformer.from_crs(4326, epsg, always_xy=True).transform(lon, lat)
        width_m = args.pixels * args.gsd_m
        for row in range(args.grid):
            for col in range(args.grid):
                left = centre_E + (col - args.grid / 2) * width_m
                top = centre_N + (args.grid / 2 - row) * width_m
                bbox = [left, top - width_m, left + width_m, top]
                params = {
                    "f": "json", "bbox": ",".join(map(str, bbox)),
                    "bboxSR": epsg, "imageSR": epsg,
                    "size": f"{args.pixels},{args.pixels}", "format": "png32",
                    "renderingRule": json.dumps({"rasterFunction": "NaturalColor"}),
                    "interpolation": "RSP_BilinearInterpolation", "adjustAspectRatio": "false",
                }
                export = get_json(session, SERVICE + "/exportImage", params)
                response = session.get(export["href"], timeout=(15, 120))
                response.raise_for_status()
                with Image.open(io.BytesIO(response.content)) as source:
                    rgba = np.asarray(source.convert("RGBA"))
                    if source.size != (args.pixels, args.pixels):
                        raise RuntimeError(f"Unexpected export dimensions: {source.size}")
                    if np.mean(rgba[:, :, 3] == 255) < 0.99 or rgba[:, :, :3].std() < 2:
                        raise RuntimeError(f"Missing/blank imagery near {name}; select another --area.")
                    image = source.convert("RGB")
                filename = f"a{area_index:02d}_r{row:02d}_c{col:02d}.png"
                image.save(args.output / filename)
                digest = hashlib.sha256((args.output / filename).read_bytes()).hexdigest()
                if any(record["sha256"] == digest for record in records):
                    raise RuntimeError("Duplicate export; check coverage before benchmarking.")
                extent = export["extent"]
                pixel_width = (extent["xmax"] - extent["xmin"]) / args.pixels
                pixel_height = (extent["ymax"] - extent["ymin"]) / args.pixels
                # World file: pixel CENTRE, row direction north to south.
                world = [pixel_width, 0, 0, -pixel_height,
                         extent["xmin"] + pixel_width / 2, extent["ymax"] - pixel_height / 2]
                (args.output / filename).with_suffix(".pgw").write_text(
                    "\n".join(map(str, world)) + "\n", encoding="utf-8")
                records.append({
                    "file": filename, "area": str(name), "sha256": digest,
                    "epsg": epsg, "extent": extent, "request": params,
                    "pixel_to_map_corner": [pixel_width, 0, extent["xmin"],
                                            0, -pixel_height, extent["ymax"]],
                    "export_metadata": export,
                })
                # Save incrementally so a failed network call leaves provenance.
                (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
                print(f"[{len(records)}/{len(areas) * args.grid ** 2}] {name}: {filename}", flush=True)
    (args.output / "COMPLETE").write_text("Download finished.\n", encoding="utf-8")
    print(f"Saved {len(records)} tiles and georeferencing to {args.output}")


if __name__ == "__main__":
    main()
