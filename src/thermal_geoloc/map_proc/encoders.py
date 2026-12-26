"""Coarse retrieval encoder adapter for offline map preprocessing.

Delegates model architectures directly to `thermal_geoloc.caevl`, `mixvpr`, `dinoedge`,
and `models` so preprocessing and inference share a single source of truth.
"""
from __future__ import annotations

import importlib
import importlib.util
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

from .. import caevl, models, settings

TILE_PX = settings.TILE_PX
CANNY_TILE_THR = settings.CAEVL_CANNY_TILE
CaevlCNN = caevl.CAEVLEncoder
caevl_edges = caevl.edges


def _load_spec_factory(spec, encoder_dir=None):
    """Load factory callable from 'path/to/file.py:fn' or 'pkg.mod:fn'."""
    if ":" not in spec:
        raise ValueError(f"--encoder-spec must be '<file_or_module>:<factory_fn>', got {spec!r}")
    mod_ref, fn_name = spec.rsplit(":", 1)
    if encoder_dir and encoder_dir not in sys.path:
        sys.path.insert(0, encoder_dir)
    if mod_ref.endswith(".py") or os.path.isfile(mod_ref):
        path = os.path.abspath(mod_ref)
        parent = os.path.dirname(path)
        if parent not in sys.path:
            sys.path.insert(0, parent)
        sp = importlib.util.spec_from_file_location("_mp_custom_encoder", path)
        if sp is None or sp.loader is None:
            raise ImportError(f"cannot load encoder file {path}")
        mod = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(mod)
    else:
        mod = importlib.import_module(mod_ref)
    if not hasattr(mod, fn_name):
        raise AttributeError(f"{mod_ref} has no callable {fn_name!r}")
    return getattr(mod, fn_name)


def resolve_encoder_kind(encoder_arg, weights, dinov3_dir, encoder_spec=None):
    """Resolve 'auto' by inspecting --encoder-spec, checkpoint config['arch'], or model directory."""
    if encoder_spec:
        return "custom"
    if encoder_arg != "auto":
        return encoder_arg
    if weights and os.path.isfile(weights):
        ck = torch.load(weights, map_location="cpu", weights_only=True)
        arch = ck.get("config", {}).get("arch", "cnn")
        return {"cnn": "caevl", "mixvpr": "mixvpr", "dinov3": "caevl_dino"}[arch]
    if (weights and os.path.isdir(weights)) or (dinov3_dir and os.path.isdir(dinov3_dir)):
        return "dinov3"
    raise ValueError("cannot auto-detect encoder: pass --weights <ckpt.pt|model_dir>, --dinov3-dir, or --encoder-spec")


class GPUEncoderReplica:
    """Single-device wrapper exposing encode_prepared(batch_u8) -> (B, D) float32 L2-normalized numpy."""

    def __init__(self, encoder_kind, weights, dinov3_dir, device, amp=None, encoder_dir=None, encoder_spec=None):
        self.device = torch.device(device)
        self.kind = encoder_kind
        self.amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "none": None, None: None}[amp]
        if self.device.type != "cuda":
            self.amp_dtype = None
        self._custom = None
        self._dino = None
        self.model = None

        if encoder_spec:
            obj = _load_spec_factory(encoder_spec, encoder_dir=encoder_dir)(weights, self.device)
            self._custom = obj
            self.needs_canny = bool(getattr(obj, "needs_canny", False))
            self.canny_scale = int(getattr(obj, "canny_scale", 1))
            self.arch = str(getattr(obj, "arch", encoder_spec.rsplit(":", 1)[-1]))
            self.retrieval_encoder_tag = str(getattr(obj, "retrieval_encoder_tag", self.arch))
            dim = getattr(obj, "dim", None)
            if dim is None:
                dim = int(self._run_custom(np.zeros((1, TILE_PX, TILE_PX), dtype=np.uint8)).shape[1])
            self.dim = int(dim)
            return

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
            self._dino = models.TileEncoder(model_dir=mdir, device=str(self.device))
            self.arch = encoder_kind
            self.dim = int(self._dino.dim)
            self.retrieval_encoder_tag = encoder_kind
            self.needs_canny = encoder_kind == "dinov3_canny"
            self.canny_scale = 255
            return

        raise ValueError(f"unknown encoder {encoder_kind!r}")

    @torch.inference_mode()
    def _run_custom(self, batch_u8):
        out = self._custom(batch_u8)
        if isinstance(out, torch.Tensor):
            d = out.float()
            if not torch.isfinite(d).all():
                raise FloatingPointError(f"custom encoder {self.arch} produced non-finite descriptors")
            return F.normalize(d, dim=1).cpu().numpy()
        arr = np.asarray(out, dtype=np.float32)
        if not np.isfinite(arr).all():
            raise FloatingPointError(f"custom encoder {self.arch} produced non-finite descriptors")
        return arr / np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-12)

    @torch.inference_mode()
    def encode_prepared(self, batch_u8):
        if self._custom is not None:
            return self._run_custom(batch_u8)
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
