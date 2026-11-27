"""Image encoders that are not the DINOv3 token pipeline ("external" global descriptors).

An encoder maps grey uint8 images (B, H, W) to L2-normalised global descriptors (B, d). The SAME encoder runs on
the tiles (scripts/build_external_store.py -> stores/ext_<name>) and on the query previews
(-> ext_queries/<name>/<aspect>.npz), and cre/scorers/ext.py ranks with them.

sccloc: the coarse retrieval of SCC-Loc (arXiv 2604.03120, github.com/FloralHercules/SCC-Loc, Apache-2.0),
Retrieval_Models/DINOv2_Shared.py: DINOv2 ViT-L/14 (the RoMa / MINIMA-RoMa backbone, original pretrain weights),
input resized to 336 x 336, ImageNet normalisation, forward_features -> x_norm_patchtokens, GeM p = 4 with
clamp(min=1e-6), L2. `weights` loads a fine-tuned state dict (scripts/train_sccloc.py) over the pretrain weights.
"""
from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def gem(patch_tokens: torch.Tensor, p: float, eps: float = 1e-6) -> torch.Tensor:
    """SCC-Loc GeM: (B, P, D) -> (B, D) L2-normalised. Float32 maths."""
    x = patch_tokens.float().clamp(min=eps)
    return F.normalize(x.pow(p).mean(dim=1).pow(1.0 / p), p=2, dim=-1)


class SccLocNet(nn.Module):
    """DINOv2 ViT-L/14 + GeM. forward() is differentiable (training); encode_u8() is the inference path."""

    def __init__(self, p: float = 4.0, size: int = 336, learn_p: bool = False):
        super().__init__()
        self.backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vitl14", trust_repo=True)
        self.p = nn.Parameter(torch.tensor(float(p)), requires_grad=learn_p)
        self.size = int(size)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)

    def preprocess(self, x: torch.Tensor) -> torch.Tensor:
        """x (B, 1|3, H, W) float in [0, 1] -> normalised (B, 3, size, size)."""
        if x.shape[1] == 1:
            x = x.expand(-1, 3, -1, -1)
        if x.shape[-2:] != (self.size, self.size):
            x = F.interpolate(x, size=(self.size, self.size), mode="bilinear", align_corners=False, antialias=True)
        return (x - self.mean) / self.std

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone.forward_features(self.preprocess(x))
        return gem(feats["x_norm_patchtokens"], float(self.p.clamp(min=1.0)))

    @torch.no_grad()
    def encode_u8(self, images_u8: np.ndarray, valid=None, query: bool = False, dtype=torch.float16) -> np.ndarray:
        dev = next(self.parameters()).device
        x = torch.from_numpy(np.ascontiguousarray(images_u8)).to(dev).float().div_(255.0).unsqueeze(1)
        with torch.autocast(device_type=dev.type, dtype=dtype, enabled=dev.type == "cuda"):
            d = self.forward(x)
        return d.float().cpu().numpy()


def load_sccloc(weights: Optional[str] = None, device: str = "cuda", p: float = 4.0, size: int = 336,
                **_) -> SccLocNet:
    net = SccLocNet(p=p, size=size)
    if weights:
        sd = torch.load(weights, map_location="cpu", weights_only=True)
        sd = sd.get("state_dict", sd)
        missing, unexpected = net.load_state_dict(sd, strict=False)
        bad = [k for k in missing if not k.startswith(("mean", "std"))]
        if bad or unexpected:
            raise ValueError(f"{weights}: missing {bad[:5]} unexpected {unexpected[:5]}")
    return net.to(device).eval()


def load_caevl(weights: Optional[str] = None, device: str = "cuda", vlad_dir: Optional[str] = None, **_):
    from .caevl import CaevlNet
    return CaevlNet(weights, device)


def load_caevl_vlad(weights: Optional[str] = None, device: str = "cuda", vlad_dir: Optional[str] = None, **_):
    from .caevl import CaevlVladNet
    if not vlad_dir:
        raise ValueError("caevl_vlad needs --vlad-dir (scripts/fit_caevl_vlad.py output)")
    return CaevlVladNet(weights, vlad_dir, device)


# encode_u8(images, valid=None, query=False) -> (B, d) L2-normalised. caevl / caevl_vlad: cre/ext/caevl.py
ENCODERS = {"sccloc": load_sccloc, "caevl": load_caevl, "caevl_vlad": load_caevl_vlad}
