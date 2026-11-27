"""CAEVL retrieval encoder (Canny edge map -> 5-conv CNN -> 1024-d) and VLAD over its conv maps.

Encoder and edges() are copied from submission/code/sd/caevl.py (branch goku, commit 258f597), a re-implementation of
Amadei et al., "Beyond Paired Data: Self-Supervised UAV Geo-Localization from Reference Imagery Alone" (WACV 2026,
arXiv 2512.02737). Canny settings are those of weights/caevl/MANIFEST.json: query 30/90 after a Gaussian blur of
sigma 1, tiles 70/200, no blur.

Feature maps for 256 px input: conv.3 -> (16, 16, 512), conv.4 -> (8, 8, 512). VICRegL (stage 2) trains the
8 x 8 map with a local loss, so both maps are usable local descriptors for VLAD.

Validity. Query previews carry their own mask. tiles_u8.npy has no mask, and valid dark pixels can also be 0 after
the 2-98 % stretch, so for tiles a pixel is invalid only inside a zero region that survives a 7 x 7 opening
(nodata is large and contiguous; clipped dark pixels are not). Edges within EDGE_ERODE_PX of an invalid pixel are
dropped, so the valid/invalid border is never an edge.
"""
from __future__ import annotations

import os
from typing import Optional, Sequence

import cv2
import numpy as np
import torch
from torch import nn

EDGE_ERODE_PX = 2
CANNY_QUERY = (30, 90)
CANNY_TILE = (70, 200)
QUERY_BLUR = 1.0
SIZE = 256
CONV_LAYERS = (3, 4)          # conv blocks whose output maps can feed VLAD


def edges(img_u8: np.ndarray, valid: Optional[np.ndarray] = None, thresholds=CANNY_TILE,
          blur_sigma: float = 0.0) -> np.ndarray:
    """(H, W) uint8 grey -> (H, W) float32 {0, 1} Canny edges, zero where (or next to where) valid is False."""
    img = np.ascontiguousarray(img_u8)
    if blur_sigma > 0:
        img = cv2.GaussianBlur(img, (0, 0), blur_sigma)
    e = cv2.Canny(img, thresholds[0], thresholds[1], apertureSize=3, L2gradient=False) > 0
    if valid is not None and not valid.all():
        k = np.ones((2 * EDGE_ERODE_PX + 1,) * 2, np.uint8)
        e &= cv2.erode(valid.astype(np.uint8), k, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    return e.astype(np.float32)


def tile_valid(tile_u8: np.ndarray) -> np.ndarray:
    """Validity of a tiles_u8 tile: invalid = zero pixels that survive a 7 x 7 morphological opening."""
    zero = (tile_u8 == 0).astype(np.uint8)
    if not zero.any():
        return np.ones(tile_u8.shape, bool)
    nod = cv2.morphologyEx(zero, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    return nod == 0


def to_canvas(img: np.ndarray, valid: np.ndarray, size: int = SIZE):
    """Fit a preview into a size x size canvas at its own GSD: centre-pad if smaller, centre-crop if larger.
    Padding is invalid. Squash previews (already size x size) pass through."""
    h, w = img.shape
    if (h, w) == (size, size):
        return img, valid
    out = np.zeros((size, size), img.dtype)
    ov = np.zeros((size, size), bool)
    sy, sx = max(0, (h - size) // 2), max(0, (w - size) // 2)           # crop offsets in the source
    dy, dx = max(0, (size - h) // 2), max(0, (size - w) // 2)           # paste offsets in the canvas
    ch, cw = min(h, size), min(w, size)
    out[dy:dy + ch, dx:dx + cw] = img[sy:sy + ch, sx:sx + cw]
    ov[dy:dy + ch, dx:dx + cw] = valid[sy:sy + ch, sx:sx + cw]
    return out, ov


_POOL = None


def _pool():
    """Shared thread pool for edge extraction (CAEVL_THREADS, default min(16, cpu count))."""
    global _POOL
    if _POOL is None:
        from concurrent.futures import ThreadPoolExecutor
        _POOL = ThreadPoolExecutor(int(os.environ.get("CAEVL_THREADS", min(16, os.cpu_count() or 4))))
    return _POOL


class Encoder(nn.Module):
    """5 x (3x3 conv stride 2 + BatchNorm + LeakyReLU), flatten, linear to `latent` (paper section 3.1)."""

    def __init__(self, size=256, width=64, latent=1024):
        super().__init__()
        chans = [1, width, 2 * width, 4 * width, 8 * width, 8 * width]
        self.conv = nn.Sequential(*[nn.Sequential(nn.Conv2d(a, b, 3, 2, 1), nn.BatchNorm2d(b), nn.LeakyReLU())
                                    for a, b in zip(chans[:-1], chans[1:])])
        self.grid = size // 32
        self.fc = nn.Linear(chans[-1] * self.grid ** 2, latent)
        self.size, self.width, self.latent = size, width, latent

    def forward_maps(self, x: torch.Tensor, layers: Sequence[int] = ()):
        """(B, 1, S, S) -> (descriptor (B, latent), {layer: (B, C, h, w)} for the requested conv blocks)."""
        maps = {}
        for i, block in enumerate(self.conv):
            x = block(x)
            if i in layers:
                maps[i] = x
        return self.fc(x.flatten(1)), maps

    def forward(self, x):
        return self.forward_maps(x)[0]


def load_encoder(path: str, device: str = "cpu") -> Encoder:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    cfg = dict(ck["config"])
    if cfg.pop("arch", "cnn") != "cnn":
        raise ValueError(f"{path}: only the CNN CAEVL encoder is supported")
    enc = Encoder(**cfg)
    enc.load_state_dict(ck["encoder"], strict=True)
    return enc.eval().to(device)


class CaevlNet:
    """Inference wrapper. encode_u8 -> L2-normalised global descriptors; conv_maps -> (B, h, w, C) local maps."""

    def __init__(self, weights: str, device: str = "cuda"):
        if not weights or not os.path.isfile(weights):
            raise FileNotFoundError(f"CAEVL weights not found: {weights!r}")
        self.device = torch.device(device if device != "cuda" or torch.cuda.is_available() else "cpu")
        self.model = load_encoder(weights, str(self.device))
        if self.model.size != SIZE:
            raise ValueError(f"CAEVL trained at {self.model.size} px, expected {SIZE}")

    def edge_batch(self, images_u8: np.ndarray, valid: Optional[np.ndarray], query: bool) -> torch.Tensor:
        thr = CANNY_QUERY if query else CANNY_TILE
        blur = QUERY_BLUR if query else 0.0

        def one(i):
            im = images_u8[i]
            v = valid[i] if valid is not None else (None if query else tile_valid(im))
            if v is not None:
                im, v = to_canvas(im, v)
            elif im.shape != (SIZE, SIZE):
                im, v = to_canvas(im, np.ones(im.shape, bool))
            return edges(im, v, thr, blur)

        # OpenCV releases the GIL: threads keep the GPU fed (the CNN is far cheaper than the edges on one core)
        out = list(_pool().map(one, range(len(images_u8)))) if len(images_u8) > 4 else \
            [one(i) for i in range(len(images_u8))]
        return torch.from_numpy(np.stack(out))[:, None].to(self.device)

    @torch.inference_mode()
    def forward(self, images_u8, valid=None, query: bool = False, layers: Sequence[int] = ()):
        images_u8 = [np.asarray(im) for im in images_u8]
        valid = None if valid is None else [np.asarray(v, bool) for v in valid]
        d, maps = self.model.forward_maps(self.edge_batch(images_u8, valid, query), tuple(layers))
        d = d.float()
        if not torch.isfinite(d).all():
            raise FloatingPointError("CAEVL produced non-finite descriptors")
        return torch.nn.functional.normalize(d, dim=1), {k: m.float().permute(0, 2, 3, 1) for k, m in maps.items()}

    def encode_u8(self, images_u8, valid=None, query: bool = False) -> np.ndarray:
        return self.forward(images_u8, valid, query)[0].cpu().numpy()

    def conv_maps(self, images_u8, valid=None, query: bool = False, layer: int = 4) -> torch.Tensor:
        return self.forward(images_u8, valid, query, (layer,))[1][layer]


def vlad_model_dir(models_dir: str, weights: str, layer: int, clusters: int) -> str:
    tag = os.path.splitext(os.path.basename(weights))[0]
    return os.path.join(models_dir, f"{tag}_conv{layer}_c{clusters}")


class CaevlVladNet:
    """VLAD over a CAEVL conv map (fit by scripts/fit_caevl_vlad.py): PCA-whitened k_in -> L2 -> hard VLAD with
    intra-normalisation (cre.scorers.vlad.raw_vlad) -> PCA-whitened d_out -> L2. Same maths as VladScorer."""

    def __init__(self, weights: str, model_dir: str, device: str = "cuda"):
        from ..pca import PCAModel
        self.net = CaevlNet(weights, device)
        with open(os.path.join(model_dir, "vlad.json")) as f:
            import json
            self.meta = json.load(f)
        self.layer, self.k_in, self.d_out = int(self.meta["layer"]), int(self.meta["k_in"]), int(self.meta["d_out"])
        self.pca = PCAModel.load(os.path.join(model_dir, "pca.npz"))
        self.proj = PCAModel.load(os.path.join(model_dir, "vladproj.npz"))
        with np.load(os.path.join(model_dir, "vocab.npz")) as z:
            self.centroids = torch.from_numpy(np.asarray(z["centroids"], np.float32)).to(self.net.device)

    @staticmethod
    def cell_valid(valid_px: Optional[np.ndarray], grid: int) -> Optional[np.ndarray]:
        """(B, S, S) pixel validity -> (B, grid, grid): a cell counts if >= half of its pixels are valid."""
        if valid_px is None:
            return None
        v = np.stack([to_canvas(np.zeros(x.shape, np.uint8), x)[1] for x in valid_px]).astype(np.float32)
        B, S, _ = v.shape
        f = S // grid
        return v.reshape(B, grid, f, grid, f).mean(axis=(2, 4)) >= 0.5

    def encode_u8(self, images_u8, valid=None, query: bool = False) -> np.ndarray:
        from ..scorers.vlad import _l2, raw_vlad
        images_u8 = [np.asarray(im) for im in images_u8]
        if valid is None and not query:
            valid = [tile_valid(im) for im in images_u8]
        m = self.net.conv_maps(images_u8, valid, query, self.layer)                 # (B, h, w, C)
        B, h, w, C = m.shape
        x = self.pca.transform(m, self.k_in, whiten=True)
        x = _l2(torch.as_tensor(x, dtype=torch.float32, device=m.device)).reshape(B, h * w, self.k_in)
        cv = self.cell_valid(None if valid is None else np.stack([np.asarray(v, bool) for v in valid]), h)
        vt = None if cv is None else torch.from_numpy(cv.reshape(B, h * w)).to(m.device)
        v = raw_vlad(x, vt, self.centroids)
        out = torch.as_tensor(self.proj.transform(v, self.d_out, whiten=True), dtype=torch.float32)
        return _l2(out).cpu().numpy()
