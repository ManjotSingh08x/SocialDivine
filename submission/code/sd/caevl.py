"""CAEVL retrieval encoder: Canny edge map -> small CNN -> 1024-d descriptor.

Re-implemented from the paper (Amadei et al., "Beyond Paired Data: Self-Supervised UAV Geo-Localization from
Reference Imagery Alone", WACV 2026, arXiv 2512.02737, CC BY 4.0). The authors' repository has no licence, so
none of its code is copied. Training (satellite tiles only): fine_tuning/caevl/.

Both sides go through the same edge extraction, so the descriptor does not depend on the sign of the contrast
(PAN shows vegetation bright, daytime LWIR dark). Invalid pixels (outside the map, outside the north-up query
footprint) are removed from the edge map, so their border is not an edge.
"""
import cv2
import numpy as np
import torch
from torch import nn

from . import settings

EDGE_ERODE_PX = 2  # edges within this many px of an invalid pixel are dropped (the valid/invalid border)


def edges(img_u8, valid=None, thresholds=(70, 200), blur_sigma=0.0):
    """(H, W) uint8 grey -> (H, W) float32 {0, 1} Canny edges, zero where (or next to where) valid is False."""
    img = img_u8
    if blur_sigma > 0:
        img = cv2.GaussianBlur(img, (0, 0), blur_sigma)
    e = cv2.Canny(img, thresholds[0], thresholds[1], apertureSize=3, L2gradient=False) > 0
    if valid is not None and not valid.all():
        k = np.ones((2 * EDGE_ERODE_PX + 1,) * 2, np.uint8)
        e &= cv2.erode(valid.astype(np.uint8), k, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    return e.astype(np.float32)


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

    arch = "cnn"

    def config(self):
        return {"arch": "cnn", "size": self.size, "width": self.width, "latent": self.latent}

    def features(self, x):
        """(B, 1, S, S) -> unpooled (B, 8w, S/32, S/32), descriptor (B, latent)."""
        f = self.conv(x)
        return f, self.fc(f.flatten(1))

    def forward(self, x):
        return self.features(x)[1]


def build_encoder(config, pretrained=False):
    """Encoder from a checkpoint config; 'arch' is 'cnn' (default, older checkpoints), 'mixvpr' (sd.mixvpr)
    or 'dinov3' (sd.dinoedge)."""
    cfg = dict(config)
    arch = cfg.pop("arch", "cnn")
    if arch == "cnn":
        return Encoder(**cfg)
    if arch == "mixvpr":
        from .mixvpr import MixVPREncoder
        return MixVPREncoder(pretrained=pretrained, **cfg)
    if arch == "dinov3":  # always the pretrained backbone (DINOV3_DIR) plus the checkpoint's LoRA weights
        from .dinoedge import DinoEdgeEncoder
        return DinoEdgeEncoder(**cfg)
    raise ValueError(f"unknown CAEVL encoder arch {arch!r}")


def load_encoder(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=True)
    enc = build_encoder(ck["config"])
    enc.load_state_dict(ck["encoder"], strict=True)
    return enc.eval().to(device), ck


class CaevlEncoder:
    """Same contract as models.DinoEncoder: (B, 256, 256) uint8 tiles (+ optional valid masks) ->
    L2-normalised float32 (B, latent). `query=True` uses the query-side Canny settings."""

    def __init__(self, weights=None, device="auto"):
        from .models import pick_device

        self.device = pick_device(device)
        self.model, ck = load_encoder(weights or settings.CAEVL_WEIGHTS, self.device)
        self.dtype = torch.float32
        if self.model.size != settings.TILE_PX:
            raise ValueError(f"CAEVL trained at {self.model.size} px, tiles are {settings.TILE_PX} px")

    @torch.inference_mode()
    def __call__(self, tiles_u8, valid=None, query=False):
        tiles_u8 = np.asarray(tiles_u8)
        if tiles_u8.ndim == 2:
            tiles_u8 = tiles_u8[None]
            valid = None if valid is None else np.asarray(valid)[None]
        thr = settings.CAEVL_CANNY_QUERY if query else settings.CAEVL_CANNY_TILE
        blur = settings.CAEVL_QUERY_BLUR if query else 0.0
        e = np.stack([edges(t, None if valid is None else valid[i], thr, blur) for i, t in enumerate(tiles_u8)])
        d = self.model(torch.from_numpy(e)[:, None].to(self.device)).float()
        if not torch.isfinite(d).all():
            raise FloatingPointError("CAEVL produced non-finite descriptors")
        return torch.nn.functional.normalize(d, dim=1).cpu().numpy()
