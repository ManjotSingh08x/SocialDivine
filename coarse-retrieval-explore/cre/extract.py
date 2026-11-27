"""DINOv3 token extractor (CONTRACTS.md section 7).

Same preprocessing as vendor.models.DinoEncoder: grey u8 -> /255 -> 3 channels -> ImageNet mean/std from
preprocessor_config.json. Layer L is the output of block L (forward hook on model.layer[L-1]) passed through the
model's final LayerNorm. Token layout: 0 = CLS, 1..R = registers, then patches row-major (H/16, W/16).
"""
from __future__ import annotations

import json
import os
from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import torch

from . import config
from .types import TokenBundle

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
_TORCH_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


class DinoExtractor:
    """DINOv3 ViT tokens for grey u8 images.

    `model` may be injected (tests use a tiny randomly initialised DINOv3ViTModel); then model_dir is not read
    for weights and ImageNet mean/std are used unless model_dir has a preprocessor_config.json.
    """

    def __init__(self, model_dir: Optional[str] = None, device: str = "auto", dtype: Optional[str] = None,
                 model=None):
        model_dir = model_dir or config.DINO_DIR
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        dtype = dtype or config.DINO_DTYPE
        if self.device.type != "cuda":
            torch_dtype = torch.float32  # bf16/fp16 on the CPU are slow and not needed for the tests
        else:
            torch_dtype = _TORCH_DTYPES[dtype]
        self.dtype = torch_dtype

        mean, std = IMAGENET_MEAN, IMAGENET_STD
        pre_path = os.path.join(model_dir, "preprocessor_config.json")
        if os.path.isfile(pre_path):
            with open(pre_path) as f:
                pc = json.load(f)
            mean, std = pc.get("image_mean", mean), pc.get("image_std", std)
        self.mean = torch.tensor(mean, device=self.device, dtype=torch.float32).view(1, 3, 1, 1)
        self.std = torch.tensor(std, device=self.device, dtype=torch.float32).view(1, 3, 1, 1)

        if model is None:
            from transformers import AutoModel

            model = AutoModel.from_pretrained(model_dir, local_files_only=True)
            if model.config.model_type != "dinov3_vit":
                raise ValueError(f"{model_dir} is not a DINOv3 ViT checkpoint")
        self.model = model.to(self.dtype).to(self.device).eval()
        self.num_layers = int(self.model.config.num_hidden_layers)
        self.num_registers = config.DINO_NUM_REGISTERS
        self.patch = int(getattr(self.model.config, "patch_size", config.DINO_PATCH))
        if self.patch != config.DINO_PATCH:
            raise ValueError(f"patch size {self.patch} != config.DINO_PATCH {config.DINO_PATCH}")

    def _blocks(self):
        """Transformer blocks: model.layer (transformers 4.x) or model.model.layer (5.x, DINOv3ViTEncoder)."""
        if hasattr(self.model, "layer"):
            return self.model.layer
        return self.model.model.layer

    # ------------------------------------------------------------------ forward
    @torch.inference_mode()
    def __call__(self, images_u8, layers: Iterable[int]) -> Dict[int, Tuple[torch.Tensor, torch.Tensor]]:
        """images_u8 (B, H, W) uint8 (equal sizes, multiples of 16) -> {l: (cls (B, D) L2-normalised float32,
        patches (B, h, w, D) float32 raw)} on the device. One forward pass."""
        layers = sorted(set(int(l) for l in layers))
        for l in layers:
            if not 1 <= l <= self.num_layers:
                raise ValueError(f"layer {l} outside 1..{self.num_layers}")
        x = torch.as_tensor(np.ascontiguousarray(images_u8), device=self.device)
        if x.ndim == 2:
            x = x[None]
        if x.ndim != 3:
            raise ValueError(f"expected (B, H, W) images, got shape {tuple(x.shape)}")
        _, H, W = x.shape
        if H % self.patch or W % self.patch:
            raise ValueError(f"image {H}x{W} is not a multiple of {self.patch}")
        h, w = H // self.patch, W // self.patch
        x = x.float().div_(255).unsqueeze(1).expand(-1, 3, -1, -1)
        x = ((x - self.mean) / self.std).to(self.dtype)

        captured: Dict[int, torch.Tensor] = {}
        handles = []
        try:
            for l in layers:
                def hook(_mod, _inp, out, l=l):
                    captured[l] = out[0] if isinstance(out, tuple) else out
                handles.append(self._blocks()[l - 1].register_forward_hook(hook))
            self.model(pixel_values=x)
        finally:
            for hd in handles:
                hd.remove()

        out = {}
        p0 = 1 + self.num_registers
        for l in layers:
            tok = self.model.norm(captured[l])
            if tok.shape[1] != p0 + h * w:
                raise ValueError(f"layer {l}: {tok.shape[1]} tokens, expected {p0 + h * w}")
            tok = tok.float()
            cls = torch.nn.functional.normalize(tok[:, 0], dim=1)
            patches = tok[:, p0:].reshape(tok.shape[0], h, w, tok.shape[-1])
            if not (torch.isfinite(cls).all() and torch.isfinite(patches).all()):
                raise FloatingPointError(f"DINOv3 layer {l} produced non-finite tokens")
            out[l] = (cls, patches)
        return out

    # ------------------------------------------------------------------ numpy bundle
    def bundle(self, preview_u8: np.ndarray, preview_valid: np.ndarray,
               layers: Iterable[int] = config.CACHE_LAYERS) -> TokenBundle:
        """One image -> TokenBundle (numpy). patch_valid = 16x16 mean of the valid mask >= 0.5."""
        preview_u8 = np.asarray(preview_u8, dtype=np.uint8)
        valid = np.asarray(preview_valid, dtype=bool)
        if preview_u8.shape != valid.shape or preview_u8.ndim != 2:
            raise ValueError(f"preview {preview_u8.shape} and valid {valid.shape} must be the same (H, W)")
        H, W = preview_u8.shape
        p = self.patch
        if H % p or W % p:
            raise ValueError(f"preview {H}x{W} is not a multiple of {p}")
        feats = self(preview_u8[None], layers)
        cls, patches = {}, {}
        grid = (H // p, W // p)
        for l, (c, pt) in feats.items():
            cls[l] = c[0].cpu().numpy().astype(np.float32)
            patches[l] = pt[0].cpu().numpy().astype(np.float32)
        pv = valid.reshape(grid[0], p, grid[1], p).mean(axis=(1, 3)) >= 0.5
        return TokenBundle(grid=grid, cls=cls, patches=patches, patch_valid=pv)
