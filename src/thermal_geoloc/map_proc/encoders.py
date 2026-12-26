"""Coarse retrieval encoder adapter for offline map preprocessing.

Delegates model architectures directly to `thermal_geoloc.caevl`, `mixvpr`, `dinoedge`,
and `models` so preprocessing and inference share a single source of truth.
"""
from __future__ import annotations

import os

import numpy as np
import torch
import torch.nn.functional as F

from .. import caevl, models, settings

TILE_PX = settings.TILE_PX
CANNY_TILE_THR = settings.CAEVL_CANNY_TILE
CaevlCNN = caevl.CAEVLEncoder
caevl_edges = caevl.edges


def resolve_encoder_kind(encoder_arg, weights, dinov3_dir):
    """Resolve 'auto' by inspecting checkpoint config['arch'] or model directory."""
    if encoder_arg != "auto":
        return encoder_arg
    if weights and os.path.isfile(weights):
        ck = torch.load(weights, map_location="cpu", weights_only=True)
        arch = ck.get("config", {}).get("arch", "cnn")
        return {"cnn": "caevl", "mixvpr": "mixvpr", "dinov3": "caevl_dino"}[arch]
    if (weights and os.path.isdir(weights)) or (dinov3_dir and os.path.isdir(dinov3_dir)):
        return "dinov3"
    raise ValueError("cannot auto-detect encoder: pass --weights <ckpt.pt|model_dir> or --dinov3-dir")


class GPUEncoderReplica:
    """Single-device wrapper exposing encode_prepared(batch_u8) -> (B, D) float32 L2-normalized numpy."""

    def __init__(self, encoder_kind, weights, dinov3_dir, device, amp=None):
        self.device = torch.device(device)
        self.kind = encoder_kind
        self.amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "none": None, None: None}[amp]
        if self.device.type != "cuda":
            self.amp_dtype = None
        self._dino = None
        self.model = None

        if encoder_kind in ("caevl", "mixvpr", "caevl_dino"):
            if not weights or not os.path.isfile(weights):
                raise FileNotFoundError(f"checkpoint not found for encoder={encoder_kind!r}: {weights}")
            prev_dino = settings.DINOV3_DIR
            if dinov3_dir:
                settings.DINOV3_DIR = dinov3_dir
            try:
                self.model, ck = caevl.load_encoder(weights, self.device)
            finally:
                settings.DINOV3_DIR = prev_dino
            self.arch = ck.get("config", {}).get("arch", "cnn")
            self.dim = int(self.model.latent)
            self.retrieval_encoder_tag = "mixvpr" if (encoder_kind == "mixvpr" or self.arch == "mixvpr") else "caevl"
            self.needs_canny = True
            self.canny_scale = 1
            return

        if encoder_kind in ("dinov3", "dinov3_canny"):
            mdir = weights if (weights and os.path.isdir(weights)) else dinov3_dir
            if not mdir or not os.path.isdir(mdir):
                raise FileNotFoundError(f"DINOv3 model directory not found: {mdir}")
            self._dino = models.DinoEncoder(model_dir=mdir, device=str(self.device))
            self.arch = encoder_kind
            self.dim = int(self._dino.model.config.hidden_size)
            self.retrieval_encoder_tag = encoder_kind
            self.needs_canny = encoder_kind == "dinov3_canny"
            self.canny_scale = 255
            return

        raise ValueError(f"unknown encoder {encoder_kind!r}")

    @torch.inference_mode()
    def encode_prepared(self, batch_u8):
        if self._dino is not None:
            return self._dino(batch_u8)

        x = torch.from_numpy(np.ascontiguousarray(batch_u8))
        x = x.pin_memory().to(self.device, non_blocking=True) if self.device.type == "cuda" else x.to(self.device)
        x = x.float().unsqueeze(1)
        if self.amp_dtype is not None:
            with torch.autocast("cuda", dtype=self.amp_dtype):
                d = self.model(x)
        else:
            d = self.model(x)
        d = d.float()
        if not torch.isfinite(d).all():
            raise FloatingPointError(f"{self.kind} ({self.arch}) produced non-finite descriptors")
        return F.normalize(d, dim=1).cpu().numpy()
