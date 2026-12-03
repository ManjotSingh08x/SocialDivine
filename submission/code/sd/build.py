"""code/preprocess: map -> pyramid + tile index + DINOv3 tokens in /data/preprocess.

Output (all read-only during serve):
    index.json        settings, per-map stretch and pyramid files, tile levels
    pyramid/m<i>_d<f>.npy   uint8 decimated copies of map i (0 = no data)
    tiles.npy         (N, 4) float64: level gsd (m/px), centre lat, centre lon, valid fraction
    tokens.npy        (N, D) float16 L2-normalised DINOv3 CLS tokens, same row order
    sat_means.npz     mean token per tile level (float32), for centred retrieval (sd/centring.py)
    preprocess.log
    map/              (end-term, copy_map=True) lossless DEFLATE copy of every reference raster: same pixels, georef and
                      nodata; the index points here, so the artefacts folder alone is enough to serve
Deterministic: fixed tile grid, fixed sampling for the stretch, no randomness.
"""
import glob
import json
import os
import time

import numpy as np
import rasterio
from rasterio.windows import Window

from . import geo, settings
from .centring import SAT_MEANS_FILE, write_sat_means
from .mapsrc import MapSet, grey_bands

MAP_EXTS = (".tif", ".tiff", ".TIF", ".TIFF", ".jp2", ".vrt")


class Log:
    def __init__(self, path):
        self.f = open(path, "a", buffering=1)

    def __call__(self, *a):
        line = time.strftime("%Y-%m-%d %H:%M:%S ") + " ".join(str(x) for x in a)
        print(line, flush=True)
        self.f.write(line + "\n")


def find_maps(map_dir):
    out = []
    for p in sorted(glob.glob(os.path.join(map_dir, "**", "*"), recursive=True)):
        if os.path.isfile(p) and p.endswith(MAP_EXTS):
            try:
                with rasterio.open(p) as ds:
                    if ds.crs is not None:
                        out.append(os.path.relpath(p, map_dir))
            except rasterio.errors.RasterioIOError:
                pass
    return out


def sampled_stretch(ds, bands, nodata, grid=8, win=512):
    """Percentile stretch from a fixed grid x grid of win x win windows (cheap on huge maps)."""
    vals = []
    for r in np.linspace(0, max(0, ds.height - win), grid).astype(int):
        for c in np.linspace(0, max(0, ds.width - win), grid).astype(int):
            d = ds.read(bands, window=Window(int(c), int(r), min(win, ds.width), min(win, ds.height)))
            d = d.astype(np.float64)
            m = d[0] != (nodata if nodata is not None else 0)
            vals.append(d.mean(0)[m][::4])
    v = np.concatenate(vals)
    if v.size == 0:
        raise ValueError(f"{ds.name}: no valid pixels in the stretch sample")
    lo, hi = np.percentile(v, settings.STRETCH_PERCENTILES)
    return float(lo), float(hi if hi > lo else lo + 1)


def build_pyramid(ds, bands, nodata, stretch, out_prefix, log, strip=1024, chunk=8192):
    """uint8 pyramid levels for settings.PYRAMID_FACTORS, pooled from native with nodata weights."""
    factors = [f for f in settings.PYRAMID_FACTORS if min(ds.width, ds.height) // f >= 16]
    fmax = max(settings.PYRAMID_FACTORS)
    assert strip % fmax == 0 and chunk % fmax == 0
    lo, hi = stretch
    arrays = {f: np.lib.format.open_memmap(f"{out_prefix}_d{f}.npy", mode="w+", dtype=np.uint8,
                                           shape=(-(-ds.height // f), -(-ds.width // f))) for f in factors}
    t = time.time()
    for r0 in range(0, ds.height, strip):
        rh = min(strip, ds.height - r0)
        for c0 in range(0, ds.width, chunk):
            cw = min(chunk, ds.width - c0)
            d = ds.read(bands, window=Window(c0, r0, cw, rh)).astype(np.float32)
            m = (d[0] != (nodata if nodata is not None else 0)).astype(np.float32)
            v = np.clip((d.mean(0) - lo) / (hi - lo), 0, 1) * m
            ph, pw = -(-rh // fmax) * fmax, -(-cw // fmax) * fmax
            v = np.pad(v, ((0, ph - rh), (0, pw - cw)))
            m = np.pad(m, ((0, ph - rh), (0, pw - cw)))
            for f in factors:
                sv = v.reshape(ph // f, f, pw // f, f).sum((1, 3))
                sm = m.reshape(ph // f, f, pw // f, f).sum((1, 3))
                code = np.where(sm >= f * f / 2, 1 + np.rint(254 * sv / np.maximum(sm, 1)), 0).astype(np.uint8)
                a = arrays[f]
                rr, cc = r0 // f, c0 // f
                hh, ww = min(code.shape[0], a.shape[0] - rr), min(code.shape[1], a.shape[1] - cc)
                a[rr:rr + hh, cc:cc + ww] = code[:hh, :ww]
        if (r0 // strip) % 8 == 0:
            log(f"  pyramid rows {r0 + rh}/{ds.height} ({time.time() - t:.0f} s)")
    for a in arrays.values():
        a.flush()
    return {str(f): os.path.basename(f"{out_prefix}_d{f}.npy") for f in factors}


def tile_centres(maps, gsd):
    """Fixed lat/lon grid with stride = TILE_STRIDE_FRACTION * tile size, inside any map's bounds."""
    w = min(m.bounds_wgs84[0] for m in maps)
    s = min(m.bounds_wgs84[1] for m in maps)
    e = max(m.bounds_wgs84[2] for m in maps)
    n = max(m.bounds_wgs84[3] for m in maps)
    lat_ref = (s + n) / 2
    m_lat, m_lon = geo.m_per_deg(lat_ref)
    bbox = settings.TILE_BBOX
    step = settings.TILE_STRIDE_FRACTION * settings.TILE_PX * gsd
    lats = np.arange(n, s, -step / m_lat)
    lons = np.arange(w, e, step / m_lon)
    out = []
    for la in lats:
        for lo in lons:
            if bbox and not (bbox[0] <= lo <= bbox[2] and bbox[1] <= la <= bbox[3]):
                continue
            if any(m.bounds_wgs84[0] <= lo <= m.bounds_wgs84[2] and m.bounds_wgs84[1] <= la <= m.bounds_wgs84[3]
                   for m in maps):
                out.append((la, lo))
    return out


def _copy_raster(job):
    """Lossless copy of one raster: tiled 256, DEFLATE, horizontal predictor (same pixels, georef, nodata)."""
    src, dst = job
    t = time.time()
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    with rasterio.open(src) as s:
        p = s.profile.copy()
        p.update(driver="GTiff", tiled=True, blockxsize=256, blockysize=256, compress="deflate", predictor=2,
                 zlevel=6, BIGTIFF="YES")
        with rasterio.open(dst + ".part", "w", **p) as d:
            for r in range(0, s.height, 4096):
                w = Window(0, r, s.width, min(4096, s.height - r))
                d.write(s.read(window=w), window=w)
    os.replace(dst + ".part", dst)
    return os.path.basename(dst), time.time() - t, os.path.getsize(src), os.path.getsize(dst)


def copy_rasters(map_dir, dst_dir, log=print):
    """Lossless compressed copy of every raster under map_dir into dst_dir (same relative paths, .tif), in parallel."""
    import multiprocessing as mp
    from concurrent.futures import ProcessPoolExecutor
    files = find_maps(map_dir)
    if not files:
        raise SystemExit(f"no georeferenced raster in {map_dir}")
    jobs = [(os.path.join(map_dir, rel), os.path.join(dst_dir, os.path.splitext(rel)[0] + ".tif")) for rel in files]
    t = time.time()
    # spawn, not fork: the parent may already hold torch / GDAL threads
    with ProcessPoolExecutor(max(1, min(len(jobs), os.cpu_count() or 1, 8)), mp_context=mp.get_context("spawn")) as ex:
        for name, dt, a, b in ex.map(_copy_raster, jobs):
            log(f"  map copy {name}: {a / 2**30:.2f} -> {b / 2**30:.2f} GiB ({dt:.0f} s)")
    log(f"map copy: {len(jobs)} raster(s) in {time.time() - t:.0f} s")


def run(map_dir=None, out_dir=None, device="auto", copy_map=False):
    """copy_map: first write a lossless copy of the rasters into <out_dir>/map and build everything from it, so the
    index refers to files inside out_dir (end-term: the containers get only the artefacts folder)."""
    from .models import make_encoder, seed_all  # torch only here, so the rest stays importable without it

    map_dir = map_dir or settings.MAP_DIR
    out_dir = out_dir or settings.PREPROCESS_DIR
    os.makedirs(out_dir, exist_ok=True)
    log = Log(os.path.join(out_dir, "preprocess.log"))
    t_all = time.time()
    log(f"preprocess: raw reference {map_dir} -> artefacts {out_dir} (copy_map={copy_map})")
    if copy_map:
        copy_rasters(map_dir, os.path.join(out_dir, "map"), log)
        map_dir = os.path.join(out_dir, "map")
    seed_all(settings.SEED)
    # GPU memory first: on Jetson, page cache from reading a large map can starve NvMap allocations
    hh = None
    if settings.COARSE == "h_heldout":   # sd/hh stores instead of tokens.npy (the default coarse stage's)
        from .hh.build import Writer
        from .models import pick_device
        enc, hh = None, Writer([settings.HH_VARIANT], pick_device(device))
    else:
        enc = make_encoder(device=device)
    index = build_maps(map_dir, out_dir, log)
    log(f"encoder {settings.RETRIEVAL_ENCODER} on {enc.device} ({enc.dtype})" if enc is not None else
        f"coarse h_heldout: CAEVL + CNN-VLAD stores, variant {settings.HH_VARIANT}")
    maps = MapSet.from_index(index, map_dir, out_dir)
    embed_tiles(index, maps, enc, out_dir, log, hh=hh)
    log(f"done in {time.time() - t_all:.0f} s")


def build_maps(map_dir, out_dir, log=print):
    """Stretch + uint8 pyramid of every map file; writes index.json (rewritten with the tiles by run)."""
    os.makedirs(os.path.join(out_dir, "pyramid"), exist_ok=True)
    files = find_maps(map_dir)
    if not files:
        raise SystemExit(f"no georeferenced raster in {map_dir}")
    log(f"maps: {files}")

    index = {"version": 1, "settings": {k: v for k, v in settings.snapshot().items() if not k.endswith(("_DIR", "_CKPT", "_REPO"))},
             "maps": [], "levels": list(settings.TILE_GSD_LEVELS),
             "tile_px": settings.TILE_PX, "stride_fraction": settings.TILE_STRIDE_FRACTION}
    for i, rel in enumerate(files):
        with rasterio.open(os.path.join(map_dir, rel)) as ds:
            bands = grey_bands(ds)
            stretch = sampled_stretch(ds, bands, ds.nodata)
            log(f"[{rel}] {ds.width}x{ds.height}, {ds.count} band(s) -> grey {bands}, {ds.crs}, "
                f"res {ds.res}, nodata {ds.nodata}, stretch {stretch}")
            pyr = build_pyramid(ds, bands, ds.nodata, stretch, os.path.join(out_dir, "pyramid", f"m{i}"), log)
        index["maps"].append({"file": rel, "stretch": stretch,
                              "pyramid": {f: os.path.join("pyramid", p) for f, p in pyr.items()}})
    with open(os.path.join(out_dir, "index.json"), "w") as f:
        json.dump(index, f, indent=1)
    return index


def embed_tiles(index, maps, enc, out_dir, log=print, hh=None):
    """Tile grid at every TILE_GSD_LEVELS level -> tiles.npy, tokens.npy, sat_means.npz, index.json.
    hh (sd/hh/build.Writer): also the h_heldout stores from the same rendered tiles; enc None: no tokens.npy."""
    t_all = time.time()
    rows, toks = [], []
    T = settings.TILE_PX
    for g in settings.TILE_GSD_LEVELS:
        t = time.time()
        centres = tile_centres(maps.sources, g)
        kept, t_render, t_embed = 0, 0.0, 0.0
        log(f"level {g} m/px: {len(centres)} candidate centres")
        # serial rendering: rasterio dataset handles are not thread-safe
        for b in range(0, len(centres), settings.EMBED_BATCH):
            if b and b % (settings.EMBED_BATCH * 64) == 0:
                log(f"  {b}/{len(centres)} ({kept} kept; render {t_render:.0f} s, embed {t_embed:.0f} s)")
            t1 = time.time()
            sel = []
            for la, lo in centres[b:b + settings.EMBED_BATCH]:
                im, m = maps.render(la, lo, g, T, T)
                if m.mean() >= settings.TILE_MIN_VALID:
                    sel.append((la, lo, float(m.mean()), np.rint(im * 255).astype(np.uint8), m))
            t_render += time.time() - t1
            if not sel:
                continue
            t1 = time.time()
            if enc is not None:
                toks.append(enc(np.stack([s[3] for s in sel]), np.stack([s[4] for s in sel])).astype(np.float16))
            if hh is not None:
                hh.add(np.stack([s[3] for s in sel]))
            t_embed += time.time() - t1
            rows += [(g, la, lo, fr) for la, lo, fr, _, _ in sel]
            kept += len(sel)
        log(f"level {g} m/px: {kept}/{len(centres)} tiles ({time.time() - t:.0f} s)")
    if not rows:
        raise SystemExit("no tiles with enough valid map")
    tiles = np.array(rows, np.float64)
    np.save(os.path.join(out_dir, "tiles.npy"), tiles)
    if enc is not None:
        tokens = np.concatenate(toks)
        np.save(os.path.join(out_dir, "tokens.npy"), tokens)
        levels, _ = write_sat_means(out_dir, tiles, tokens)  # from the stored float16 tokens, as serve loads them
        log(f"satellite means for {len(levels)} levels -> {SAT_MEANS_FILE}")
    if hh is not None:
        hh.save(out_dir, tiles, time.time() - t_all, log)
    with open(os.path.join(out_dir, "index.json"), "w") as f:
        json.dump(index, f, indent=1)
    log(f"{len(rows)} tiles")
