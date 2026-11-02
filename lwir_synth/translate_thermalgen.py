"""Translate each AOI's NAIP mosaic to a georeferenced LWIR-style map with ThermalGen.

Overlapping crops (crop_px at map_gsd_m, stride_px apart) are translated and Hann-blended.
Blending is done in a rolling strip buffer of crop_px rows, so host memory is
~ 2 * crop_px * width * 4 bytes (about 40 MB for a 10 km AOI at 1 m), independent of AOI size.
Output: single-band uint16 GeoTIFF (nodata 0, valid 1..65535) on the AOI's UTM grid, with
overviews, plus a per-crop manifest CSV and a run-metadata JSON.

    python -m lwir_synth.translate_thermalgen --config lwir_synth/configs/naip_thermalgen.yaml \
        --style day --max-crops 16     # benchmark first
"""

import argparse
import csv
import json
import math
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.windows import Window, from_bounds

from .common import aoi_grid, eo_path, ir_dir, load_config, select_aois, stable_seed

OVERVIEWS = [2, 4, 8, 16, 32]
LATENT_DOWN = 8  # KL-VAE spatial downsampling inside ThermalGen


def hann_weight(n, floor=1e-3):
    """Separable sin^2 window; sums to ~1 for stride n/2, never exactly 0 at the edges."""
    w = np.sin(np.pi * (np.arange(n) + 0.5) / n) ** 2
    return np.maximum(np.outer(w, w), floor).astype(np.float32)


def crop_origins(size, crop, stride):
    """Crop start offsets on a stride lattice; the last crop may overhang the edge (clipped later)."""
    return list(range(0, max(size - crop, 0) + stride, stride)) if size > crop else [0]


class StripBlender:
    """Weighted overlap-add over a raster, one crop row at a time, with bounded memory.

    Crop rows must start at 0, stride, 2*stride, ... After each row, the top `stride` lines can no
    longer receive contributions, so they are normalised and handed to `emit(y0, lines)`.
    """

    def __init__(self, width, height, crop, stride, emit):
        if not 0 < stride <= crop:
            raise ValueError("need 0 < stride <= crop")
        self.width, self.height, self.crop, self.stride, self.emit = width, height, crop, stride, emit
        self.acc = np.zeros((crop, width), np.float32)
        self.wsum = np.zeros((crop, width), np.float32)
        self.y0 = 0  # raster row of buffer line 0

    def add(self, patch, weight, y, x):
        if not self.y0 <= y < self.y0 + self.stride:
            raise ValueError("patches must be added in crop-row order")
        dy = y - self.y0
        h = min(patch.shape[0], self.crop - dy, self.height - y)
        w = min(patch.shape[1], self.width - x)
        if h <= 0 or w <= 0:
            return
        self.acc[dy:dy + h, x:x + w] += patch[:h, :w] * weight[:h, :w]
        self.wsum[dy:dy + h, x:x + w] += weight[:h, :w]

    def _flush(self, n):
        n = min(n, self.height - self.y0)
        if n <= 0:
            return
        w = self.wsum[:n]
        out = np.where(w > 0, self.acc[:n] / np.maximum(w, 1e-12), np.nan)
        self.emit(self.y0, out)

    def next_row(self):
        self._flush(self.stride)
        s = self.stride
        self.acc[:-s] = self.acc[s:]
        self.wsum[:-s] = self.wsum[s:]
        self.acc[-s:] = 0
        self.wsum[-s:] = 0
        self.y0 += s

    def finish(self):
        while self.y0 < self.height:
            self._flush(self.crop)
            self.y0 += self.crop


class BlockWriter:
    """Buffers finished lines and writes them in whole tile rows (no rewrites of compressed tiles)."""

    def __init__(self, dst, block):
        self.dst, self.block = dst, block
        self.lines, self.y_next, self.y_written = [], 0, 0

    def __call__(self, y0, lines):
        assert y0 == self.y_next, (y0, self.y_next)
        self.lines.append(lines)
        self.y_next += lines.shape[0]
        if self.y_next - self.y_written >= self.block:
            self._write(final=False)

    def _write(self, final):
        data = np.concatenate(self.lines, 0)
        n = data.shape[0] if final else data.shape[0] // self.block * self.block
        if n == 0:
            return
        out = np.zeros((n, data.shape[1]), np.uint16)  # nodata 0
        v = data[:n]
        ok = np.isfinite(v)
        out[ok] = 1 + np.round(np.clip(v[ok], 0, 1) * 65534).astype(np.uint16)
        self.dst.write(out, 1, window=Window(0, self.y_written, data.shape[1], n))
        self.y_written += n
        self.lines = [data[n:]] if n < data.shape[0] else []

    def close(self):
        if self.lines:
            self._write(final=True)


class EOReader:
    """Reads RGB crops of the NAIP mosaic on the translation grid (area-averaged, boundless)."""

    def __init__(self, path, grid):
        self.src = rasterio.open(path)
        self.grid = grid

    def crop(self, x, y, n):
        g = self.grid
        w = g.west_E + x * g.gsd_m
        nn = g.north_N - y * g.gsd_m
        # Crop to the part inside the EO raster and pad, instead of rasterio's (slow) boundless VRT read.
        x1 = min(x + n, g.width)
        y1 = min(y + n, g.height)
        rgb = np.zeros((3, n, n), np.uint8)
        if x1 > x and y1 > y:
            e, s = g.west_E + x1 * g.gsd_m, g.north_N - y1 * g.gsd_m
            win = from_bounds(w, s, e, nn, self.src.transform)
            rgb[:, :y1 - y, :x1 - x] = self.src.read([1, 2, 3], window=win, out_shape=(3, y1 - y, x1 - x),
                                                     resampling=Resampling.average)
        return rgb, float((~rgb.any(0)).mean())

    def close(self):
        self.src.close()


# --------------------------------------------------------------------------- translators

class ThermalGenTranslator:
    """Wraps ThermalGenSIT (thermalgen_demo.py) with configurable ODE sampler and explicit noise."""

    def __init__(self, tcfg, device, model_id):
        import torch
        repo = Path(tcfg["repo_dir"]).resolve()
        if not (repo / "thermalgen_demo.py").exists():
            raise FileNotFoundError(f"ThermalGen repo not found at {repo} (set thermalgen.repo_dir)")
        sys.path.insert(0, str(repo))
        from thermalgen_demo import ThermalGenSIT  # noqa: E402  (ThermalGen's own module)

        self.torch, self.device, self.tcfg = torch, device, tcfg
        self.model = ThermalGenSIT.from_pretrained(model_id).to(device).eval()
        self.model.model_config["cfg_scale"] = tcfg["cfg_scale"]
        self.model.use_cfg = tcfg["cfg_scale"] > 1.0
        s = tcfg["sampler"]
        self.sample_fn = self.model.sampler.sample_ode(
            sampling_method=s["method"], num_steps=s["num_steps"], atol=s["atol"], rtol=s["rtol"])
        self.autocast = {"none": None, "bf16": torch.bfloat16, "fp16": torch.float16}[tcfg["autocast"]]
        try:
            self.commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                                         capture_output=True, text=True).stdout.strip() or None
        except OSError:
            self.commit = None

    def __call__(self, rgb_u8, noise, style_idx, seed):
        """rgb_u8: (B,3,crop,crop) uint8; noise: (B,4,h,w) float32. Returns (B,crop,crop) in [0,1]."""
        torch, m = self.torch, self.model
        crop, mp = rgb_u8.shape[-1], self.tcfg["model_px"]
        x = torch.from_numpy(rgb_u8).to(self.device).float() / 255.0
        x = torch.nn.functional.interpolate(x, size=(mp, mp), mode="bilinear", antialias=True,
                                            align_corners=False)
        x = (x - 0.5) / 0.5
        zs = torch.from_numpy(noise).to(self.device)
        ys = torch.full((x.shape[0],), style_idx, dtype=torch.long, device=self.device)
        torch.manual_seed(seed)  # VAE posterior sampling below uses the global generator
        ctx = (torch.autocast(device_type=self.device.split(":")[0], dtype=self.autocast)
               if self.autocast else torch.autocast(device_type="cpu", enabled=False))
        with torch.no_grad(), ctx:
            x_rgb = m.RGB_vae.encode(x).latent_dist.sample()
            if m.RGB_normalizer is not None:
                x_rgb = x_rgb * m.RGB_normalizer
            if m.use_cfg:
                zs = torch.cat([zs, zs], 0)
                ys = torch.cat([ys, torch.full_like(ys, 1000)], 0)
                x_rgb = torch.cat([x_rgb, x_rgb], 0)
                kw = dict(y=ys, x_RGB=x_rgb, cfg_scale=m.model_config["cfg_scale"])
                samples = self.sample_fn(zs, m.ema.forward_with_cfg, **kw)[-1].chunk(2, 0)[0]
            else:
                samples = self.sample_fn(zs, m.ema.forward, y=ys, x_RGB=x_rgb)[-1]
            if m.thermal_normalizer is not None:
                samples = samples / m.thermal_normalizer
            th = m.thermal_vae.decode(samples.float()).sample.float()
        th = torch.clamp(th * 0.5 + 0.5, 0, 1)
        th = torch.nn.functional.interpolate(th, size=(crop, crop), mode="bilinear", align_corners=False)
        return th[:, 0].cpu().numpy()


class StubTranslator:
    """No-model stand-in (inverted, blurred luminance) for testing the pipeline without a GPU."""

    commit = None

    def __call__(self, rgb_u8, noise, style_idx, seed):
        import cv2
        out = []
        for im in rgb_u8.astype(np.float32) / 255.0:
            lum = cv2.GaussianBlur(im.mean(0), (0, 0), 2.0)
            out.append(1.0 - lum if style_idx == 1 else lum)
        return np.stack(out)


# --------------------------------------------------------------------------- main loop

def noise_field(seed, grid, tcfg):
    """Latent-resolution Gaussian field over the whole AOI (shared mode); a few MB per AOI."""
    px_per_latent = tcfg["crop_px"] / tcfg["model_px"] * LATENT_DOWN
    n = int(math.ceil(grid.width / px_per_latent)) + int(tcfg["crop_px"] / px_per_latent) + 1
    m = int(math.ceil(grid.height / px_per_latent)) + int(tcfg["crop_px"] / px_per_latent) + 1
    return np.random.default_rng(seed).standard_normal((4, m, n), dtype=np.float32), px_per_latent


def translate_aoi(cfg, aoi, style, translator, model_id, max_crops=None, overwrite=False):
    tcfg = cfg["thermalgen"]
    crop, stride, lat = tcfg["crop_px"], tcfg["stride_px"], tcfg["model_px"] // LATENT_DOWN
    px_per_latent = crop / tcfg["model_px"] * LATENT_DOWN
    if stride % px_per_latent or crop % px_per_latent:
        raise ValueError(f"crop_px and stride_px must be multiples of {px_per_latent:g} (latent cell)")
    style_idx = tcfg["styles"][style]
    grid = aoi_grid(aoi, tcfg["map_gsd_m"])
    src_path = eo_path(cfg, aoi["id"])
    if not src_path.exists():
        raise FileNotFoundError(f"{src_path} missing; run lwir_synth.fetch_naip first")
    out_dir = ir_dir(cfg, model_id, style, aoi["id"])
    name = "lwir_bench" if max_crops else "lwir"
    out, meta_path = out_dir / f"{name}.tif", out_dir / f"{name}.json"
    if out.exists() and meta_path.exists() and not overwrite:
        print(f"[{aoi['id']}/{style}] exists, skipping ({out})")
        return
    out_dir.mkdir(parents=True, exist_ok=True)

    ys_, xs_ = crop_origins(grid.height, crop, stride), crop_origins(grid.width, crop, stride)
    if max_crops:  # benchmark: the first whole crop rows (StripBlender needs rows from 0)
        rows = max(1, int(math.ceil(max_crops / len(xs_))))
        ys_ = ys_[:min(rows, len(ys_))]
    total = len(ys_) * len(xs_)
    aoi_seed = stable_seed(cfg["seed"], aoi["id"], style, model_id)
    field, _ = noise_field(aoi_seed, grid, tcfg) if tcfg["noise"] == "shared" else (None, None)
    weight = hann_weight(crop)

    eo = EOReader(src_path, grid)
    height = grid.height if not max_crops else min(grid.height, ys_[-1] + crop)
    profile = dict(driver="GTiff", width=grid.width, height=height, count=1, dtype="uint16",
                   crs=f"EPSG:{grid.epsg}", transform=grid.transform, nodata=0, tiled=True,
                   blockxsize=512, blockysize=512, compress="deflate", predictor=2, BIGTIFF="IF_SAFER")
    tmp = out.with_suffix(".partial.tif")
    man_rows, t0, done, skipped, model_s = [], time.time(), 0, 0, 0.0
    with rasterio.open(tmp, "w", **profile) as dst:
        dst.set_band_description(1, f"thermalgen {style} (relative, not radiometric)")
        writer = BlockWriter(dst, 512)
        blend = StripBlender(grid.width, height, crop, stride, writer)
        for ri, y in enumerate(ys_):
            if ri:
                blend.next_row()
            batch = []

            def run(batch):
                nonlocal model_s
                rgb = np.stack([b["rgb"] for b in batch])
                if field is not None:
                    noise = np.stack([field[:, b["y"] // int(px_per_latent): b["y"] // int(px_per_latent) + lat,
                                            b["x"] // int(px_per_latent): b["x"] // int(px_per_latent) + lat]
                                      for b in batch])
                else:
                    noise = np.stack([np.random.default_rng(b["seed"]).standard_normal((4, lat, lat), dtype=np.float32)
                                      for b in batch])
                ts = time.time()
                th = translator(rgb, noise, style_idx, batch[0]["seed"])
                dt = time.time() - ts
                model_s += dt
                for b, t in zip(batch, th):
                    blend.add(t, weight, b["y"], b["x"])
                    man_rows.append(dict(row=ri, x_px=b["x"], y_px=b["y"], seed=b["seed"],
                                         nodata_frac=round(b["nodata"], 4), skipped=0,
                                         batch_s=round(dt, 3), batch_n=len(batch)))

            for x in xs_:
                rgb, nod = eo.crop(x, y, crop)
                seed = stable_seed(aoi_seed, y, x)
                if nod > tcfg["max_nodata_frac"]:
                    skipped += 1
                    man_rows.append(dict(row=ri, x_px=x, y_px=y, seed=seed, nodata_frac=round(nod, 4),
                                         skipped=1, batch_s=0, batch_n=0))
                    continue
                batch.append(dict(rgb=rgb, x=x, y=y, seed=seed, nodata=nod))
                if len(batch) == tcfg["batch_size"]:
                    run(batch)
                    done += len(batch)
                    batch = []
            if batch:
                run(batch)
                done += len(batch)
            el = time.time() - t0
            eta = el / (ri + 1) * (len(ys_) - ri - 1)
            print(f"[{aoi['id']}/{style}] row {ri + 1}/{len(ys_)}  crops {done}/{total} (skipped {skipped})  "
                  f"{el:7.0f}s  ETA {eta:7.0f}s", flush=True)
        blend.finish()
        writer.close()
    eo.close()
    with rasterio.open(tmp, "r+") as dst:
        dst.build_overviews(OVERVIEWS, Resampling.average)
        dst.update_tags(ns="rio_overview", resampling="average")
    tmp.replace(out)

    with open(out_dir / f"{name}_crops.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(man_rows[0]) if man_rows else ["row"])
        w.writeheader()
        w.writerows(man_rows)
    import importlib.metadata as md
    versions = {}
    for pkg in ("torch", "diffusers", "rasterio", "numpy"):
        try:
            versions[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            pass
    meta = dict(aoi=aoi, style=style, style_idx=style_idx, model=model_id, thermalgen_commit=translator.commit,
                eo_source=str(src_path), epsg=grid.epsg, bounds=list(grid.bounds), gsd_m=grid.gsd_m,
                encoding="uint16: 0 nodata, 1 + round(v * 65534) for ThermalGen output v in [0, 1]",
                thermalgen=tcfg, seed=cfg["seed"], aoi_seed=aoi_seed, crops_total=total,
                crops_translated=done, crops_skipped=skipped, wall_s=round(time.time() - t0, 1),
                model_s=round(model_s, 1), s_per_crop=round(model_s / max(done, 1), 3),
                host=platform.node(), versions=versions, benchmark=bool(max_crops))
    meta_path.write_text(json.dumps(meta, indent=2))
    print(f"[{aoi['id']}/{style}] wrote {out}  {meta['s_per_crop']} s/crop model time")
    if max_crops:
        full = len(crop_origins(grid.height, crop, stride)) * len(crop_origins(grid.width, crop, stride))
        print(f"[{aoi['id']}/{style}] full AOI = {full} crops -> ~{full * meta['s_per_crop'] / 3600:.1f} h "
              f"model time per style per AOI on this machine")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--aoi", nargs="*", help="AOI ids (default: all)")
    p.add_argument("--style", nargs="*", help="styles from config (default: all)")
    p.add_argument("--model", help="override thermalgen.hf_model")
    p.add_argument("--device", default=None, help="cuda, cuda:1, cpu (default: cuda if available)")
    p.add_argument("--max-crops", type=int, help="benchmark: translate only the first rows (~N crops)")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--stub", action="store_true", help="no model; luminance stand-in for pipeline tests")
    a = p.parse_args(argv)
    cfg = load_config(a.config)
    model_id = a.model or cfg["thermalgen"]["hf_model"]
    styles = a.style or list(cfg["thermalgen"]["styles"])
    if a.stub:
        translator, model_id = StubTranslator(), "stub"
    else:
        import torch
        device = a.device or ("cuda" if torch.cuda.is_available() else "cpu")
        if device == "cpu":
            print("WARNING: running ThermalGen on CPU will be extremely slow", file=sys.stderr)
        translator = ThermalGenTranslator(cfg["thermalgen"], device, model_id)
    with rasterio.Env(GDAL_CACHEMAX=cfg["gdal_cache_mb"]):
        for aoi in select_aois(cfg, a.aoi):
            for style in styles:
                translate_aoi(cfg, aoi, style, translator, model_id, a.max_crops, a.overwrite)


if __name__ == "__main__":
    main()
