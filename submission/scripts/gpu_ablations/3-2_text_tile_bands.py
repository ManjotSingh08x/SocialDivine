#!/usr/bin/env python3
"""Which satellite bands should the retrieval tiles use? (experiment, not part of serve)

Re-renders the deployed tile set (the exact rows of preprocess/tiles.npy: same levels, centres, 256 px) from
different band combinations of the 6-band Pleiades Neo map, embeds them with the deployed DINOv3 encoder, and
ranks them for the 440 held-out queries exactly as 4-4_table_8_descriptor_centring.py does (query previews, search disc and right tile
from emb_heldout.npz). Each channel = mean of its bands, global 2-98 % stretch from build.sampled_stretch, and a
uint8 pyramid from build.build_pyramid, i.e. the deployed rendering path with other bands.

The GeoTIFF tags bands 1-3 as red, green, blue and leaves 4-6 undefined. Pleiades Neo products are usually
ordered R, G, B, NIR, red edge, deep blue; the band statistics fit that (band 4 brightest and most varied,
band 6 flattest), but 4-6 are not confirmed by metadata.

    python3 3-2_text_tile_bands.py OUT_DIR [variant ...]      (env SD_MAP, SD_MODELS, SD_PREPROCESS as in run_all.sh)
"""
import json
import os
import sys
import time

import numpy as np
import rasterio
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))  # repo root
WORK = os.environ.get("FI_WORK", os.path.join(ROOT, "refdata", "final_ironing"))  # data + results (git-ignored)
sys.path.insert(0, os.path.join(ROOT, "submission", "code"))
sys.path.insert(0, HERE)
from sd import settings  # noqa: E402
from sd.build import build_pyramid, find_maps, sampled_stretch  # noqa: E402
from sd.mapsrc import MapSource  # noqa: E402
from sd.models import DinoEncoder  # noqa: E402
from sibling import load  # noqa: E402
centring = load("4-4_table_8_descriptor_centring.py", "centring")

# name -> channels; each channel is the list of 1-based bands averaged into it
VARIANTS = {
    "grey_rgb": [[1, 2, 3]],              # deployed: grey = mean(R, G, B)
    "rgb": [[1], [2], [3]],               # true colour
    "b456": [[4], [5], [6]],              # the other three bands as false colour (NIR, red edge, deep blue?)
    "nir": [[4]],                         # band 4 alone, grey
    "pan_like": [[1, 2, 3, 4]],           # grey over visible + NIR, closer to a panchromatic band (450-900 nm)
}


class Channel:
    def __init__(self, path, bands, work, log):
        with rasterio.open(path) as ds:
            stretch = sampled_stretch(ds, bands, ds.nodata)
            tag = "b" + "".join(map(str, bands))
            os.makedirs(work, exist_ok=True)
            pyr = build_pyramid(ds, bands, ds.nodata, stretch, os.path.join(work, tag), log)
        self.src = MapSource(path, stretch, {f: os.path.join(work, p) for f, p in pyr.items()})
        self.src.bands = bands  # MapSource picks the grey bands itself; read these instead
        self.stretch = stretch

    def render(self, lat, lon, g):
        im, m = self.src.render(lat, lon, g, settings.TILE_PX, settings.TILE_PX)
        if im is None:
            return np.zeros((settings.TILE_PX,) * 2, np.uint8)
        im = np.where(m, im, 0)  # as MapSet.render: only fully valid pixels, the rest 0
        return np.rint(np.clip(im, 0, 1) * 255).astype(np.uint8)


@torch.inference_mode()
def embed(enc, tiles_u8):
    """tiles_u8: (B, C, H, W), C = 1 (grey, replicated) or 3 (colour). Same maths as DinoEncoder.__call__."""
    x = torch.from_numpy(np.ascontiguousarray(tiles_u8)).to(enc.device).float().div_(255)
    if x.shape[1] == 1:
        x = x.expand(-1, 3, -1, -1)
    x = ((x - enc.mean) / enc.std).to(enc.dtype)
    cls = enc.model(pixel_values=x).last_hidden_state[:, 0].float()
    return torch.nn.functional.normalize(cls, dim=1).cpu().numpy()


def main():
    out, names = sys.argv[1], sys.argv[2:] or list(VARIANTS)
    os.makedirs(out, exist_ok=True)
    pre = os.environ["SD_PREPROCESS"]
    tiles = np.load(os.path.join(pre, "tiles.npy"))
    deployed = np.load(os.path.join(pre, "tokens.npy")).astype(np.float32)
    path = os.path.join(os.environ["SD_MAP"], find_maps(os.environ["SD_MAP"])[0])
    enc = DinoEncoder()
    for name in names:
        tok_path = os.path.join(out, f"tokens_{name}.npy")
        if os.path.isfile(tok_path):
            print(f"{name}: tokens exist, skipping render")
            continue
        t = time.time()
        chans = [Channel(path, b, os.path.join(out, "pyramid"), lambda m: None) for b in VARIANTS[name]]
        toks = []
        B = settings.EMBED_BATCH
        for i in range(0, len(tiles), B):
            batch = np.stack([np.stack([c.render(la, lo, g) for c in chans]) for g, la, lo, _ in tiles[i:i + B]])
            toks.append(embed(enc, batch))
            if (i // B) % 40 == 0:
                print(f"{name}: {i}/{len(tiles)} ({time.time() - t:.0f} s)", flush=True)
        toks = np.concatenate(toks)
        np.save(tok_path, toks.astype(np.float16))
        cos = (toks * deployed).sum(1)
        print(f"{name}: {len(toks)} tiles in {time.time() - t:.0f} s; cosine to deployed tokens: "
              f"median {np.median(cos):.4f}, min {cos.min():.4f}", flush=True)
        with open(os.path.join(out, f"tokens_{name}.json"), "w") as f:
            json.dump({"channels": VARIANTS[name], "stretch": [c.stretch for c in chans],
                       "cos_to_deployed_median": float(np.median(cos)), "seconds": time.time() - t}, f)


if __name__ == "__main__":
    main()
