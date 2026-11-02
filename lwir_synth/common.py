"""Shared config loading, AOI grids and output paths."""

from dataclasses import dataclass
import hashlib
import math
from pathlib import Path

import yaml
from pyproj import Transformer
from rasterio.transform import from_origin


def load_config(path):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    ids = [a["id"] for a in cfg["aois"]]
    if len(set(ids)) != len(ids):
        raise ValueError("AOI ids must be unique")
    return cfg


def select_aois(cfg, ids=None):
    if not ids:
        return cfg["aois"]
    known = {a["id"]: a for a in cfg["aois"]}
    missing = [i for i in ids if i not in known]
    if missing:
        raise ValueError(f"unknown AOI ids {missing}; known: {sorted(known)}")
    return [known[i] for i in ids]


def utm_epsg(lat, lon):
    """WGS84 UTM zone EPSG code for a point (no Norway/Svalbard exceptions; fine for CONUS)."""
    zone = int(math.floor((lon + 180) / 6)) + 1
    return (32600 if lat >= 0 else 32700) + zone


@dataclass(frozen=True)
class Grid:
    """North-up metric raster grid: top-left corner (west_E, north_N), square pixels."""

    epsg: int
    west_E: float
    north_N: float
    gsd_m: float
    width: int
    height: int

    @property
    def transform(self):
        return from_origin(self.west_E, self.north_N, self.gsd_m, self.gsd_m)

    @property
    def bounds(self):
        """(west_E, south_N, east_E, north_N)."""
        return (self.west_E, self.north_N - self.height * self.gsd_m,
                self.west_E + self.width * self.gsd_m, self.north_N)


def aoi_grid(aoi, gsd_m):
    """Grid of `gsd_m` covering the AOI square; every grid of one AOI shares the top-left corner."""
    epsg = utm_epsg(aoi["centre_lat"], aoi["centre_lon"])
    centre_E, centre_N = Transformer.from_crs(4326, epsg, always_xy=True).transform(
        aoi["centre_lon"], aoi["centre_lat"])
    half = aoi["size_m"] / 2
    west_E, north_N = round(centre_E - half), round(centre_N + half)  # whole-metre corner
    n = int(math.ceil(aoi["size_m"] / gsd_m))
    return Grid(epsg, float(west_E), float(north_N), gsd_m, n, n)


def lonlat_bbox(grid, margin_m=0.0):
    """WGS84 (min_lon, min_lat, max_lon, max_lat) enclosing the grid plus a margin."""
    w, s, e, n = grid.bounds
    to_ll = Transformer.from_crs(grid.epsg, 4326, always_xy=True)
    xs, ys = [], []
    for E in (w - margin_m, e + margin_m):
        for N in (s - margin_m, n + margin_m):
            lon, lat = to_ll.transform(E, N)
            xs.append(lon)
            ys.append(lat)
    return min(xs), min(ys), max(xs), max(ys)


def eo_path(cfg, aoi_id):
    return Path(cfg["output_root"]) / "naip" / aoi_id / "eo.tif"


def ir_dir(cfg, model_id, style, aoi_id):
    tag = model_id.split("/")[-1]
    return Path(cfg["output_root"]) / "translated" / f"thermalgen_{tag}" / style / aoi_id


def stable_seed(*parts):
    """Deterministic 63-bit seed from arbitrary parts (Python's hash() is salted per process)."""
    digest = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return int.from_bytes(digest[:8], "little") >> 1
