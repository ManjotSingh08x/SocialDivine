"""Mosaic NAIP over each AOI into one 4-band (R, G, B, NIR) uint8 GeoTIFF on a WGS84 UTM grid.

Source: Microsoft Planetary Computer STAC (NAIP COGs, anonymous SAS token). Pixels are read
remotely window by window and written chunk by chunk, so memory stays ~4 * chunk_px^2 bytes
regardless of AOI size. NAIP is public domain (credit: USDA Farm Production and Conservation
Business Center / USGS); declare it in LICENSES.md.

    python -m lwir_synth.fetch_naip --config lwir_synth/configs/naip_thermalgen.yaml
"""

import argparse
import calendar
import json
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np
import rasterio
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window

from .common import aoi_grid, eo_path, load_config, lonlat_bbox, select_aois

OVERVIEWS = [2, 4, 8, 16, 32]


def _post_json(url, body, timeout=60):
    req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def stac_items(cfg, bbox):
    """All NAIP items intersecting a lon/lat bbox, following pagination."""
    body = {"collections": [cfg["naip"]["collection"]], "bbox": list(bbox), "limit": 200}
    items, url = [], cfg["naip"]["stac_search"]
    while url:
        page = _post_json(url, body)
        items += page["features"]
        nxt = [l for l in page.get("links", []) if l.get("rel") == "next"]
        url, body = (nxt[0]["href"], nxt[0].get("body", body)) if nxt else (None, None)
    return items


def _point_in_ring(x, y, ring):
    inside, n = False, len(ring)
    for i in range(n):
        x1, y1 = ring[i][:2]
        x2, y2 = ring[(i + 1) % n][:2]
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            inside = not inside
    return inside


def _covers(geom, x, y):
    polys = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
    return any(_point_in_ring(x, y, p[0]) and not any(_point_in_ring(x, y, h) for h in p[1:])
               for p in polys)


def coverage(items, grid, n=40):
    """Fraction of an n x n lattice of AOI points inside the union of item footprints."""
    w, s, e, nn = grid.bounds
    to_ll = Transformer.from_crs(grid.epsg, 4326, always_xy=True)
    Es = w + (np.arange(n) + 0.5) * (e - w) / n
    Ns = s + (np.arange(n) + 0.5) * (nn - s) / n
    hit = 0
    for E in Es:
        for N in Ns:
            lon, lat = to_ll.transform(E, N)
            hit += any(_covers(it["geometry"], lon, lat) for it in items)
    return hit / n ** 2


def choose_year(cfg, items, grid):
    by_year = defaultdict(list)
    for it in items:
        by_year[int(it["properties"]["naip:year"])].append(it)
    want = cfg["naip"]["year"]
    if want != "latest_full":
        if int(want) not in by_year:
            raise RuntimeError(f"no NAIP for year {want}; available {sorted(by_year)}")
        return int(want), by_year[int(want)], coverage(by_year[int(want)], grid)
    for year in sorted(by_year, reverse=True):
        cov = coverage(by_year[year], grid)
        if cov >= cfg["naip"]["min_coverage"]:
            return year, by_year[year], cov
    raise RuntimeError(f"no NAIP year reaches min_coverage; years {sorted(by_year)}")


class SasToken:
    """Planetary Computer SAS token; they expire ~15 min after issue, so refresh before use."""

    def __init__(self, url, margin_s=180):
        self.url, self.margin_s, self.token, self.expiry = url, margin_s, None, 0.0

    def get(self, force=False):
        if force or self.token is None or time.time() > self.expiry - self.margin_s:
            with urllib.request.urlopen(self.url, timeout=60) as r:
                d = json.load(r)
            self.token = d["token"]
            exp = d.get("msft:expiry")
            self.expiry = (time.time() + 600 if exp is None else
                           calendar.timegm(time.strptime(exp[:19], "%Y-%m-%dT%H:%M:%S")))
        return self.token


def download(href, token, dest, tries=4):
    """Stream a file to disk in 8 MB pieces (bounded memory), signing each attempt afresh.

    A SAS token is checked when the request starts, so a download that outlives the token
    still completes; a 403 forces a token refresh before the retry.
    """
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    force = False
    for k in range(tries):
        try:
            url = href + "?" + token.get(force=force)
            with urllib.request.urlopen(url, timeout=120) as r, open(part, "wb") as f:
                while block := r.read(8 << 20):
                    f.write(block)
            part.replace(dest)
            return dest
        except OSError as e:
            force = getattr(e, "code", None) == 403
            if k == tries - 1:
                raise
            time.sleep(2 ** k)


def item_utm_bounds(item, grid):
    """Item bbox projected to the AOI CRS (conservative: projected corners of the lon/lat bbox)."""
    lo0, la0, lo1, la1 = item["bbox"]
    to_utm = Transformer.from_crs(4326, grid.epsg, always_xy=True)
    pts = [to_utm.transform(lo, la) for lo in (lo0, lo1) for la in (la0, la1)]
    return min(p[0] for p in pts), min(p[1] for p in pts), max(p[0] for p in pts), max(p[1] for p in pts)


def _read_retry(vrt, window, tries=4):
    for k in range(tries):
        try:
            return vrt.read([1, 2, 3, 4], window=window)
        except rasterio.errors.RasterioIOError:
            if k == tries - 1:
                raise
            time.sleep(2 ** k)


def fetch_aoi(cfg, aoi, overwrite=False):
    grid = aoi_grid(aoi, cfg["naip"]["eo_gsd_m"])
    out = eo_path(cfg, aoi["id"])
    meta_path = out.with_suffix(".json")
    if out.exists() and meta_path.exists() and not overwrite:
        print(f"[{aoi['id']}] exists, skipping ({out})")
        return
    out.parent.mkdir(parents=True, exist_ok=True)

    items = stac_items(cfg, lonlat_bbox(grid, margin_m=100))
    year, items, cov = choose_year(cfg, items, grid)
    print(f"[{aoi['id']}] EPSG:{grid.epsg} {grid.width}x{grid.height} px @ {grid.gsd_m} m, "
          f"NAIP {year}: {len(items)} items, coverage {cov:.3f}")
    token = SasToken(cfg["naip"]["token_url"])
    boxes = [(it, item_utm_bounds(it, grid)) for it in items]
    cache = Path(cfg["output_root"]) / "naip" / "_download_cache"
    sources = {}
    for i, (it, _) in enumerate(boxes, 1):
        # Whole-file download: much faster than remote range reads, and immune to token expiry
        # during the (long) warp.
        href = it["assets"]["image"]["href"]
        print(f"[{aoi['id']}] downloading {i}/{len(boxes)} {href.rsplit('/', 1)[-1]}", flush=True)
        sources[it["id"]] = str(download(href, token, cache / href.rsplit("/", 1)[-1]))

    profile = dict(driver="GTiff", width=grid.width, height=grid.height, count=4, dtype="uint8",
                   crs=f"EPSG:{grid.epsg}", transform=grid.transform, nodata=0, tiled=True,
                   blockxsize=512, blockysize=512, compress="deflate", predictor=2,
                   interleave="pixel", BIGTIFF="IF_SAFER")
    tmp = out.with_suffix(".partial.tif")
    chunk = cfg["naip"]["chunk_px"] // 512 * 512 or 512   # keep chunks tile-aligned
    opened = {}
    t0 = time.time()
    try:
        with rasterio.open(tmp, "w", **profile) as dst:
            dst.set_band_description(1, "red")
            dst.set_band_description(2, "green")
            dst.set_band_description(3, "blue")
            dst.set_band_description(4, "nir")
            for row in range(0, grid.height, chunk):
                for col in range(0, grid.width, chunk):
                    win = Window(col, row, min(chunk, grid.width - col), min(chunk, grid.height - row))
                    cw = grid.west_E + col * grid.gsd_m
                    cn = grid.north_N - row * grid.gsd_m
                    ce, cs = cw + win.width * grid.gsd_m, cn - win.height * grid.gsd_m
                    buf = np.zeros((4, win.height, win.width), np.uint8)
                    for it, (bw, bs, be, bn) in boxes:
                        if be < cw or bw > ce or bn < cs or bs > cn:
                            continue
                        key = it["id"]
                        if key not in opened:
                            src = rasterio.open(sources[key])
                            opened[key] = (src, WarpedVRT(
                                src, crs=f"EPSG:{grid.epsg}", transform=grid.transform,
                                width=grid.width, height=grid.height, nodata=0,
                                resampling=Resampling.average))
                        part = _read_retry(opened[key][1], win)
                        empty = ~buf.any(0)
                        valid = part.any(0) & empty
                        buf[:, valid] = part[:, valid]
                        if not (~buf.any(0)).any():
                            break
                    dst.write(buf, window=win)
                done = min(row + chunk, grid.height) / grid.height
                print(f"[{aoi['id']}] {100 * done:5.1f}%  {time.time() - t0:6.0f}s", flush=True)
        with rasterio.open(tmp, "r+") as dst:
            dst.build_overviews(OVERVIEWS, Resampling.average)
            dst.update_tags(ns="rio_overview", resampling="average")
            nodata_frac = 1.0 - float((dst.read(1, out_shape=(1024, 1024)) > 0).mean())
    finally:
        for src, vrt in opened.values():
            vrt.close()
            src.close()
    tmp.replace(out)
    if not cfg["naip"].get("keep_downloads", False):
        for path in sources.values():
            Path(path).unlink(missing_ok=True)
    meta = dict(aoi=aoi, epsg=grid.epsg, bounds=grid.bounds, gsd_m=grid.gsd_m, naip_year=year,
                coverage=cov, nodata_frac_overview=nodata_frac,
                items=[dict(id=it["id"], href=it["assets"]["image"]["href"], gsd=it["properties"].get("gsd"))
                       for it in items],
                licence="NAIP: public domain (USDA FPAC-BC / USGS)", source="Microsoft Planetary Computer",
                seconds=round(time.time() - t0, 1))
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"[{aoi['id']}] wrote {out} ({out.stat().st_size / 2**20:.0f} MB, nodata {nodata_frac:.3f})")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--aoi", nargs="*", help="AOI ids (default: all in config)")
    p.add_argument("--overwrite", action="store_true")
    a = p.parse_args(argv)
    cfg = load_config(a.config)
    env = dict(GDAL_CACHEMAX=cfg["gdal_cache_mb"], GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
               CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif", GDAL_HTTP_MAX_RETRY=5, GDAL_HTTP_RETRY_DELAY=2)
    with rasterio.Env(**env):
        for aoi in select_aois(cfg, a.aoi):
            fetch_aoi(cfg, aoi, a.overwrite)


if __name__ == "__main__":
    main()
