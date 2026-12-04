"""code/preprocess: parallel map preprocessor (sd/map_proc/) -> Jetson-ready artefacts folder.

Uses our parallel map_processing engine bundled under sd/map_proc/:
  Stage 0: Auto-discover satellite rasters (newest-date-first) & separate DEM tiles -> dem/ + index['dem']
  Stage 1: Parallel lossless tiled 256x256 DEFLATE copy -> map/ (when copy_map=True)
  Stage 2: Parallel 2-step hierarchical uint8 overview pyramids (d4..d256, reading raw uncompressed rasters)
  Stage 3: Parallel CPU tile rendering + Canny in 2.5 km spatial blocks -> Multi-GPU batched embedding
           -> streaming open_memmap + in-place chunked pre-centring (tokens_centred=True, level_slices, sat_means.npz)
  Stage 4: Automated lossless map-copy, pyramid & token verification (when PREPROCESS_VERIFY=True)

Output (all read-only during serve):
    index.json        settings, maps (stretch + pyramid), dem tiles, levels, level_slices, tokens_centred
    map/              (end-term, copy_map=True) lossless DEFLATE copy of every satellite raster
    pyramid/m<i>_d<f>.npy   uint8 overview memmaps (0 = no data)
    dem/              (when DEM tiles found) Copernicus/SRTM DEM tile(s) for T8/T9/T10 & PnP
    tiles.npy         (N, 4) float64: level gsd (m/px), centre lat, centre lon, valid fraction
    tokens.npy        (N, D) float16 L2-normalised, pre-centred coarse descriptors (mmap-ready)
    sat_means.npz     per-level mean vectors (float32)
    preprocess.log
"""
import json
import os
import time

import numpy as np
import rasterio

from . import geo, settings
from .centring import SAT_MEANS_FILE, file_sha256, write_sat_means
from .map_proc import embed as mp_embed
from .map_proc import raster_ops as mp_raster
from .map_proc import verify as mp_verify
from .mapsrc import MapSet, grey_bands

MAP_EXTS = mp_raster.MAP_EXTS


class Log:
    def __init__(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.f = open(path, "a", buffering=1)

    def __call__(self, *a):
        line = time.strftime("%Y-%m-%d %H:%M:%S ") + " ".join(str(x) for x in a)
        print(line, flush=True)
        self.f.write(line + "\n")

    def close(self):
        self.f.close()


def _ensure_spawn_pythonpath():
    """Ensure spawned ProcessPoolExecutor workers can always import sd.map_proc.*."""
    code_dir = os.path.abspath(settings.CODE_DIR)
    cur = os.environ.get("PYTHONPATH", "")
    parts = [p for p in cur.split(os.pathsep) if p]
    if code_dir not in parts:
        os.environ["PYTHONPATH"] = os.pathsep.join([code_dir] + parts) if parts else code_dir


def find_maps(map_dir):
    """Return relative paths of satellite rasters under map_dir (excluding DEMs, newest-date-first)."""
    sat_files, _ = mp_raster.discover_rasters(map_dir)
    return sat_files


def sampled_stretch(ds, bands, nodata, grid=8, win=512):
    """Percentile stretch from a fixed grid x grid of win x win windows."""
    return mp_raster.sampled_stretch(ds, bands, nodata, grid=grid, win=win)


def copy_rasters(map_dir, dst_dir, log=print, workers=None):
    """Lossless compressed copy of every satellite raster under map_dir into dst_dir (same relative paths, .tif)."""
    _ensure_spawn_pythonpath()
    sat_files, _ = mp_raster.discover_rasters(map_dir)
    if not sat_files:
        raise SystemExit(f"no georeferenced raster in {map_dir}")
    cpu = os.cpu_count() or 1
    n_workers = settings.PREPROCESS_COPY_WORKERS if workers is None else workers
    if n_workers is None:
        n_workers = min(8, cpu)
    return mp_raster.copy_rasters(sat_files, map_dir, dst_dir, workers=n_workers, log=log)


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


def _encoder_args_from_settings(out_dir=None, log=None):
    """Map settings.RETRIEVAL_ENCODER + model paths into sd.map_proc.embed arguments.

    Checks `<out_dir>/models/<encoder>.pt` first so post-freeze fine-tuned retrieval weights placed in the
    artefacts folder are used to embed the map (matching Localiser's artefacts-bundled model lookup).
    """
    enc = settings.RETRIEVAL_ENCODER
    if enc in ("caevl", "mixvpr"):
        default_w = settings.CAEVL_WEIGHTS if enc == "caevl" else getattr(settings, "MIXVPR_WEIGHTS", settings.CAEVL_WEIGHTS)
        weights = default_w
        if out_dir:
            art_w = os.path.join(out_dir, "models", f"{enc}.pt")
            if os.path.isfile(art_w):
                weights = art_w
                if log is not None:
                    log(f"encoder: using artefacts-bundled weights {art_w}")
        return enc, weights, settings.DINOV3_DIR
    if enc in ("dinov3", "dinov3_canny"):
        return enc, settings.DINOV3_DIR, settings.DINOV3_DIR
    raise ValueError(f"unsupported RETRIEVAL_ENCODER for preprocess: {enc!r}")


def build_maps(map_dir, out_dir, log=print, copy_map=False, dem_dir=None):
    """Discover rasters (+ optional DEMs), optionally copy losslessly, build 2-step pyramids, write index.json."""
    _ensure_spawn_pythonpath()
    cpu = os.cpu_count() or 1
    sat_files, dem_files = mp_raster.discover_rasters(map_dir, dem_dir=dem_dir)
    if not sat_files:
        raise SystemExit(f"no georeferenced raster in {map_dir}")
    log(f"discovered {len(sat_files)} satellite raster(s), {len(dem_files)} DEM tile(s)")
    dem_entries = mp_raster.copy_dems(dem_files, os.path.join(out_dir, "dem"), log=log)

    if copy_map:
        c_workers = settings.PREPROCESS_COPY_WORKERS or min(8, cpu)
        stored_rels = mp_raster.copy_rasters(sat_files, map_dir, os.path.join(out_dir, "map"),
                                             workers=c_workers, log=log)
    else:
        stored_rels = list(sat_files)

    p_workers = settings.PREPROCESS_PYR_WORKERS or min(8, cpu)
    map_entries = mp_raster.build_pyramids(
        sat_files, stored_rels, map_dir, out_dir,
        factors=settings.PYRAMID_FACTORS, workers=p_workers, log=log,
    )
    index = {
        "version": 1,
        "settings": {k: v for k, v in settings.snapshot().items() if not k.endswith(("_DIR", "_CKPT", "_REPO"))},
        "maps": map_entries,
        "dem": dem_entries,
        "levels": list(settings.TILE_GSD_LEVELS),
        "tile_px": settings.TILE_PX,
        "stride_fraction": settings.TILE_STRIDE_FRACTION,
    }
    raw_index = {
        "maps": [
            {"file": raw_rel, "stretch": entry["stretch"], "pyramid": entry["pyramid"]}
            for raw_rel, entry in zip(sat_files, map_entries)
        ]
    }
    with open(os.path.join(out_dir, "index.json") + ".part", "w") as f:
        json.dump(index, f, indent=1)
    os.replace(os.path.join(out_dir, "index.json") + ".part", os.path.join(out_dir, "index.json"))
    return index, raw_index


def embed_tiles(index, maps, enc, out_dir, log=print, hh=None):
    """Legacy serial tile embedder (used for COARSE='h_heldout' stores or direct callers with a preloaded encoder)."""
    t_all = time.time()
    rows, toks = [], []
    T = settings.TILE_PX
    for g in settings.TILE_GSD_LEVELS:
        t = time.time()
        centres = tile_centres(maps.sources, g)
        kept, t_render, t_embed = 0, 0.0, 0.0
        log(f"level {g} m/px: {len(centres)} candidate centres")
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
        levels, _ = write_sat_means(out_dir, tiles, tokens)
        log(f"satellite means for {len(levels)} levels -> {SAT_MEANS_FILE}")
    if hh is not None:
        hh.save(out_dir, tiles, time.time() - t_all, log)
    with open(os.path.join(out_dir, "index.json") + ".part", "w") as f:
        json.dump(index, f, indent=1)
    os.replace(os.path.join(out_dir, "index.json") + ".part", os.path.join(out_dir, "index.json"))
    log(f"{len(rows)} tiles")


def run(map_dir=None, out_dir=None, device="auto", copy_map=False, dem_dir=None):
    """End-to-end reference preprocessing using the parallel sd/map_proc engine.

    copy_map=True (end-term): writes lossless DEFLATE copies into <out_dir>/map/ while reading directly from
    uncompressed `map_dir` for Stages 2 & 3, copies any discovered DEM tiles into <out_dir>/dem/, and produces
    pre-centred, spatially blocked, mmap-ready tokens.npy + index.json (tokens_centred=True, level_slices, dem).
    """
    from .models import seed_all  # torch only here, so map helpers stay importable without torch

    _ensure_spawn_pythonpath()
    raw_dir = os.path.abspath(map_dir or settings.MAP_DIR)
    out_dir = os.path.abspath(out_dir or settings.PREPROCESS_DIR)
    os.makedirs(out_dir, exist_ok=True)
    log = Log(os.path.join(out_dir, "preprocess.log"))
    t_all = time.time()
    try:
        log(f"preprocess (sd/map_proc): raw={raw_dir} -> artefacts={out_dir} (copy_map={copy_map})")
        seed_all(settings.SEED)

        if settings.COARSE == "h_heldout":
            from .hh.build import Writer
            from .models import pick_device
            hh = Writer([settings.HH_VARIANT], pick_device(device))
            index, raw_index = build_maps(raw_dir, out_dir, log=log, copy_map=copy_map, dem_dir=dem_dir)
            log(f"coarse h_heldout: CAEVL + CNN-VLAD stores, variant {settings.HH_VARIANT}")
            maps = MapSet.from_index(raw_index, raw_dir, out_dir)
            embed_tiles(index, maps, None, out_dir, log=log, hh=hh)
            log(f"done in {time.time() - t_all:.0f} s")
            return index

        # Parallel pipeline (COARSE == "default"): discover + DEMs + lossless copy + 2-step pyramids (reading raw_dir)
        t12 = time.time()
        index, raw_index = build_maps(raw_dir, out_dir, log=log, copy_map=copy_map, dem_dir=dem_dir)
        dt_maps = time.time() - t12

        enc_kind, weights_path, dinov3_dir = _encoder_args_from_settings(out_dir=out_dir, log=log)
        weights_sha256 = file_sha256(weights_path) if (weights_path and os.path.isfile(weights_path)) else None
        cpu = os.cpu_count() or 8
        workers = settings.PREPROCESS_WORKERS or min(16, cpu)
        pre_centre = bool(settings.PREPROCESS_PRE_CENTRE and settings.CENTRE_DESCRIPTORS)
        t3 = time.time()
        embed_info = mp_embed.embed_all_levels(
            raw_index=raw_index,
            raw_dir=raw_dir,
            out_dir=out_dir,
            encoder=enc_kind,
            weights=weights_path,
            dinov3_dir=dinov3_dir,
            devices=device,
            workers=workers,
            batch_size=settings.PREPROCESS_BATCH_SIZE,
            levels=settings.TILE_GSD_LEVELS,
            block_m=settings.PREPROCESS_BLOCK_M,
            bbox=settings.TILE_BBOX,
            pre_centre=pre_centre,
            canny_thr=settings.CAEVL_CANNY_TILE,
            tile_px=settings.TILE_PX,
            min_valid=settings.TILE_MIN_VALID,
            stride_fraction=settings.TILE_STRIDE_FRACTION,
            log=log,
        )
        dt_embed = time.time() - t3

        index["tokens_centred"] = bool(embed_info["tokens_centred"])
        index["spatial_block_m"] = float(embed_info["spatial_block_m"])
        index["level_slices"] = embed_info["level_slices"]
        index["builder"] = {
            "tool": "sd/build.py (sd/map_proc)",
            "encoder": embed_info["encoder"],
            "encoder_arch": embed_info["encoder_arch"],
            "weights": os.path.basename(weights_path) if weights_path else None,
            "weights_sha256": weights_sha256,
            "copy_map": bool(copy_map),
            "total_tiles": int(embed_info["total_tiles"]),
            "dim": int(embed_info["dim"]),
        }
        with open(os.path.join(out_dir, "index.json") + ".part", "w") as f:
            json.dump(index, f, indent=1)
        os.replace(os.path.join(out_dir, "index.json") + ".part", os.path.join(out_dir, "index.json"))

        if settings.PREPROCESS_VERIFY:
            log("stage 4 (verify): checking lossless copy, pyramids, DEMs, and tokens")
            mp_verify.verify_artefacts(raw_dir if copy_map else None, out_dir, log=log)

        log(f"done in {time.time() - t_all:.0f} s (maps+pyr {dt_maps:.0f} s, embed {dt_embed:.0f} s, "
            f"tiles={embed_info['total_tiles']:,}, tokens_centred={index['tokens_centred']}, "
            f"dems={len(index.get('dem', []))})")
        return index
    finally:
        log.close()
