"""CAEVL global descriptor + CNN-VLAD over its conv3 map, one CNN pass for both (coarse mode "h_heldout").

COPIED from coarse-retrieval-explore (branch coarse-retreival-explore, commit 83b20b4; the maths of cre/ext/caevl.py
is unchanged since 1d2a9e9, which built the reference stores ext_caevl_heldout / ext_cvlad_heldout_conv3_c64):
    edges, tile_valid, to_canvas, Encoder.forward_maps, load_encoder, CaevlNet.edge_batch  <- cre/ext/caevl.py
    CaevlVladNet.cell_valid / encode_u8 maths                                              <- cre/ext/caevl.py
    PCA.transform (torch branch)                                                           <- cre/pca.py PCAModel
    _l2, raw_vlad                                                                          <- cre/scorers/vlad.py
Only change: CaevlNet.encode_u8 and CaevlVladNet.encode_u8 each ran the CNN; HHEncoder.encode runs it once and takes
the global descriptor and the conv map from the same forward pass (same input, same layers: same numbers).
CAEVL: Amadei et al., WACV 2026, arXiv 2512.02737 (re-implementation, no authors' code).
"""
from __future__ import annotations

import json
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
    """Validity of a uint8 tile: invalid = zero pixels that survive a 7 x 7 morphological opening (the reference
    stores were built from tiles_u8.npy, which has no mask; the builder does the same, sd/hh/build.py)."""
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


class PCA:
    """cre/pca.PCAModel: load + transform (torch branch only)."""

    def __init__(self, path):
        with np.load(path) as z:
            self.mean = np.asarray(z["mean"], dtype=np.float32)
            self.components = np.asarray(z["components"], dtype=np.float32)   # (Kmax, D), rows = eigenvectors
            self.eigvals = np.asarray(z["eigvals"], dtype=np.float32)         # (Kmax,), descending

    def transform(self, x: torch.Tensor, k: int, whiten: bool = True) -> torch.Tensor:
        if k < 1 or k > self.components.shape[0]:
            raise ValueError(f"k={k} outside 1..{self.components.shape[0]}")
        dt = torch.float64 if x.dtype == torch.float64 else torch.float32
        mean = torch.as_tensor(self.mean, dtype=dt, device=x.device)
        comp = torch.as_tensor(self.components[:k], dtype=dt, device=x.device)
        y = (x.to(dt) - mean) @ comp.T
        if whiten:
            ev = torch.as_tensor(self.eigvals[:k], dtype=dt, device=x.device)
            y = y / torch.sqrt(ev + 1e-6)
        return y


def _l2(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    return x / torch.linalg.norm(x, dim=dim, keepdim=True).clamp_min(1e-12)


def raw_vlad(xproj: torch.Tensor, valid: Optional[torch.Tensor], centroids: torch.Tensor) -> torch.Tensor:
    """xproj (B, P, k) L2-normalised, valid (B, P) bool or None, centroids (C, k) -> (B, C*k) L2-normalised VLAD.
    Each valid patch is hard-assigned to its most cosine-similar centroid; residuals are summed per cluster,
    each cluster is L2-normalised (zero clusters stay zero), then the flattened vector is L2-normalised."""
    B, P, k = xproj.shape
    C = centroids.shape[0]
    x = xproj.float()
    c = centroids.to(device=x.device, dtype=x.dtype)
    if valid is None:
        v = torch.ones(B, P, dtype=x.dtype, device=x.device)
    else:
        v = valid.to(device=x.device, dtype=x.dtype)
    assign = (x @ c.T).argmax(dim=-1)                        # (B, P)
    onehot = torch.nn.functional.one_hot(assign, C).to(x.dtype) * v.unsqueeze(-1)   # (B, P, C), invalid -> 0
    resid = x - c[assign]                                    # (B, P, k)
    V = onehot.transpose(1, 2) @ resid                       # (B, C, k)
    V = V / torch.linalg.norm(V, dim=-1, keepdim=True).clamp_min(1e-12)
    return _l2(V.reshape(B, C * k))


def cell_valid(valid_px: Optional[np.ndarray], grid: int) -> Optional[np.ndarray]:
    """(B, S, S) pixel validity -> (B, grid, grid): a cell counts if >= half of its pixels are valid."""
    if valid_px is None:
        return None
    v = np.stack([to_canvas(np.zeros(x.shape, np.uint8), x)[1] for x in valid_px]).astype(np.float32)
    B, S, _ = v.shape
    f = S // grid
    return v.reshape(B, grid, f, grid, f).mean(axis=(2, 4)) >= 0.5


class HHEncoder:
    """CAEVL (global, L2) + CNN-VLAD (conv map -> PCA-whitened k_in -> L2 -> hard VLAD -> PCA-whitened d_out -> L2).

    weights: CAEVL checkpoint (caevl_heldout_vicregl.pt or caevl_all_scenes_vicregl.pt); vlad_dir: its
    scripts/fit_caevl_vlad.py folder (vlad.json, pca.npz, vladproj.npz, vocab.npz)."""

    def __init__(self, weights: str, vlad_dir: str, device="cuda"):
        if not weights or not os.path.isfile(weights):
            raise FileNotFoundError(f"CAEVL weights not found: {weights!r}")
        dev = str(device)
        self.device = torch.device(dev if not dev.startswith("cuda") or torch.cuda.is_available() else "cpu")
        self.model = load_encoder(weights, str(self.device))
        if self.model.size != SIZE:
            raise ValueError(f"CAEVL trained at {self.model.size} px, expected {SIZE}")
        with open(os.path.join(vlad_dir, "vlad.json")) as f:
            self.meta = json.load(f)
        self.layer, self.k_in, self.d_out = int(self.meta["layer"]), int(self.meta["k_in"]), int(self.meta["d_out"])
        self.pca = PCA(os.path.join(vlad_dir, "pca.npz"))
        self.proj = PCA(os.path.join(vlad_dir, "vladproj.npz"))
        with np.load(os.path.join(vlad_dir, "vocab.npz")) as z:
            self.centroids = torch.from_numpy(np.asarray(z["centroids"], np.float32)).to(self.device)

    def edge_batch(self, images_u8, valid, query: bool) -> torch.Tensor:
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
    def encode(self, images_u8, valid=None, query: bool = False):
        """images (B of (h, w) uint8), valid (B of (h, w) bool) or None (tiles: tile_valid) -> (caevl (B, 1024),
        cvlad (B, d_out)) float32 numpy, each L2-normalised. = CaevlNet.encode_u8 and CaevlVladNet.encode_u8."""
        images_u8 = [np.asarray(im) for im in images_u8]
        if valid is None and not query:
            valid = [tile_valid(im) for im in images_u8]          # CaevlVladNet; CaevlNet computes the same masks
        valid = None if valid is None else [np.asarray(v, bool) for v in valid]
        d, maps = self.model.forward_maps(self.edge_batch(images_u8, valid, query), (self.layer,))
        d = d.float()
        if not torch.isfinite(d).all():
            raise FloatingPointError("CAEVL produced non-finite descriptors")
        d = torch.nn.functional.normalize(d, dim=1)
        m = maps[self.layer].float().permute(0, 2, 3, 1)                         # (B, h, w, C)
        B, h, w, C = m.shape
        x = self.pca.transform(m, self.k_in, whiten=True)
        x = _l2(torch.as_tensor(x, dtype=torch.float32, device=m.device)).reshape(B, h * w, self.k_in)
        cv = cell_valid(None if valid is None else np.stack(valid), h)
        vt = None if cv is None else torch.from_numpy(cv.reshape(B, h * w)).to(m.device)
        v = raw_vlad(x, vt, self.centroids)
        out = torch.as_tensor(self.proj.transform(v, self.d_out, whiten=True), dtype=torch.float32)
        return d.cpu().numpy(), _l2(out).cpu().numpy()

    def encode_tiles(self, tiles_u8, batch: int = 256):
        """Tiles (k, 256, 256) uint8, no mask -> (caevl, cvlad) in CNN batches of exactly `batch` (the last one padded
        with blank tiles). cuDNN picks its algorithm by batch size, and CNN-VLAD's hard assignment turns the resulting
        last-bit differences into visible ones (a 32-tile batch vs 256: CNN-VLAD cos down to 0.98); the reference stores
        were encoded in batches of 256, so the builder always uses 256."""
        tiles_u8 = np.asarray(tiles_u8)
        out_c, out_v = [], []
        for s in range(0, len(tiles_u8), batch):
            chunk = tiles_u8[s:s + batch]
            k = len(chunk)
            if k < batch:
                chunk = np.concatenate([chunk, np.zeros((batch - k,) + chunk.shape[1:], chunk.dtype)])
            c, v = self.encode(list(chunk), None, query=False)
            out_c.append(c[:k])
            out_v.append(v[:k])
        return np.concatenate(out_c), np.concatenate(out_v)
