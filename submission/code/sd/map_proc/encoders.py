"""Self-contained & pluggable coarse retrieval encoder registry (zero dependency on mid-term submission/code).

Supports:
  1. Built-in architectures (out-of-the-box, no external folder required):
       - caevl        (pretrained or finetuned CAEVL CNN, arch="cnn")
       - mixvpr       (MixVPR ResNet-50 on Canny edges, arch="mixvpr")
       - caevl_dino   (DINOv3 ViT-L/16 LoRA on Canny edges, arch="dinov3")
       - dinov3       (DINOv3 ViT-L/16 pretrained or LoRA-merged finetune.json)
       - dinov3_canny (DINOv3 ViT-L/16 on Canny edge maps)
       - auto         (auto-detects arch from checkpoint config['arch'] or HF model dir)
  2. Variable external folder (--encoder-dir / MAP_ENCODER_DIR):
       Point at any new end-term folder containing custom encoder modules.
  3. Arbitrary custom plugin (--encoder-spec path/to/file.py:factory or module.sub:factory):
       factory(weights, device) -> callable(batch_u8) -> (B, D) float32 array/tensor
       Optional attributes on returned object:
         .needs_canny (bool, default False), .canny_scale (int, default 1),
         .dim (int, auto-inferred if absent), .arch (str), .retrieval_encoder_tag (str).
"""
from __future__ import annotations

import importlib
import importlib.util
import json
import math
import os
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

TILE_PX = 256
CANNY_TILE_THR = (70, 200)
EDGE_ERODE_PX = 2


def caevl_edges(img_u8, valid=None, thresholds=CANNY_TILE_THR, blur_sigma=0.0):
    """(H, W) uint8 grey -> (H, W) bool Canny edges, zero on/next to invalid pixels."""
    img = cv2.GaussianBlur(img_u8, (0, 0), blur_sigma) if blur_sigma > 0 else img_u8
    e = cv2.Canny(img, thresholds[0], thresholds[1], apertureSize=3, L2gradient=False) > 0
    if valid is not None and not valid.all():
        k = np.ones((2 * EDGE_ERODE_PX + 1,) * 2, np.uint8)
        e &= cv2.erode(valid.astype(np.uint8), k, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
    return e


# ---- Built-in architectures (standalone, matching end-term checkpoints) --------------------------

class CaevlCNN(nn.Module):
    arch = "cnn"

    def __init__(self, size=256, width=64, latent=1024):
        super().__init__()
        chans = [1, width, 2 * width, 4 * width, 8 * width, 8 * width]
        self.conv = nn.Sequential(*[
            nn.Sequential(nn.Conv2d(a, b, 3, 2, 1), nn.BatchNorm2d(b), nn.LeakyReLU())
            for a, b in zip(chans[:-1], chans[1:])
        ])
        self.grid = size // 32
        self.fc = nn.Linear(chans[-1] * self.grid ** 2, latent)
        self.size, self.width, self.latent = size, width, latent

    def config(self):
        return {"arch": "cnn", "size": self.size, "width": self.width, "latent": self.latent}

    def forward(self, x):
        return self.fc(self.conv(x).flatten(1))


class _FeatureMixerLayer(nn.Module):
    def __init__(self, in_dim, mlp_ratio=1):
        super().__init__()
        self.mix = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, int(in_dim * mlp_ratio)),
            nn.ReLU(),
            nn.Linear(int(in_dim * mlp_ratio), in_dim),
        )

    def forward(self, x):
        return x + self.mix(x)


class _MixVPRHead(nn.Module):
    def __init__(self, in_channels=1024, in_h=16, in_w=16, out_channels=256, mix_depth=4, mlp_ratio=1, out_rows=4):
        super().__init__()
        hw = in_h * in_w
        self.mix = nn.Sequential(*[_FeatureMixerLayer(hw, mlp_ratio) for _ in range(mix_depth)])
        self.channel_proj = nn.Linear(in_channels, out_channels)
        self.row_proj = nn.Linear(hw, out_rows)

    def forward(self, x):
        x = self.mix(x.flatten(2)).permute(0, 2, 1)
        x = self.channel_proj(x).permute(0, 2, 1)
        return F.normalize(self.row_proj(x).flatten(1), p=2, dim=-1)


class MixVPREncoder(nn.Module):
    arch = "mixvpr"

    def __init__(self, size=256, out_channels=256, out_rows=4, pretrained=False, frozen=2):
        super().__init__()
        import torchvision
        r = torchvision.models.resnet50(weights="IMAGENET1K_V1" if pretrained else None)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool)
        self.layer1, self.layer2, self.layer3 = r.layer1, r.layer2, r.layer3
        self.agg = _MixVPRHead(
            in_channels=1024, in_h=size // 16, in_w=size // 16, out_channels=out_channels, out_rows=out_rows
        )
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.size, self.latent = size, out_channels * out_rows

    def forward(self, x):
        x = (x.expand(-1, 3, -1, -1) - self.mean) / self.std
        return self.agg(self.layer3(self.layer2(self.layer1(self.stem(x)))))


class _LoRALinear(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base.requires_grad_(False)
        self.lora_A = nn.Parameter(base.weight.new_empty(rank, base.in_features))
        self.lora_B = nn.Parameter(base.weight.new_zeros(base.out_features, rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.scaling = alpha / rank

    def forward(self, x):
        return self.base(x) + F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scaling


class DinoEdgeEncoder(nn.Module):
    arch = "dinov3"

    def __init__(self, model_dir, size=256, rank=16, alpha=32, targets=("q_proj", "v_proj")):
        super().__init__()
        from transformers import AutoModel

        self.vit = AutoModel.from_pretrained(model_dir, local_files_only=True).float()
        self.vit.requires_grad_(False)
        hits = [(n, m) for n, m in self.vit.named_modules() if isinstance(m, nn.Linear) and n.rsplit(".", 1)[-1] in targets]
        for n, m in hits if rank else []:
            parent, _, attr = n.rpartition(".")
            setattr(self.vit.get_submodule(parent), attr, _LoRALinear(m, rank, alpha))
        with open(os.path.join(model_dir, "preprocessor_config.json")) as f:
            pp = json.load(f)
        self.register_buffer("mean", torch.tensor(pp["image_mean"]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(pp["image_std"]).view(1, 3, 1, 1), persistent=False)
        self.size, self.latent = size, int(self.vit.config.hidden_size)

    def forward(self, x):
        x = (x.expand(-1, 3, -1, -1) - self.mean) / self.std
        return self.vit(pixel_values=x).last_hidden_state[:, 0]


class StandaloneDinoEncoder:
    """DINOv3 ViT-L/16 CLS encoder (pretrained or LoRA-merged finetune.json), bf16 on CUDA."""

    def __init__(self, model_dir, device):
        from transformers import AutoModel

        self.device = torch.device(device)
        self.dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        with open(os.path.join(model_dir, "preprocessor_config.json")) as f:
            cfg = json.load(f)
        self.mean = torch.tensor(cfg["image_mean"], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(cfg["image_std"], device=self.device).view(1, 3, 1, 1)
        ft_path = os.path.join(model_dir, "finetune.json")
        self.ft = json.load(open(ft_path)) if os.path.isfile(ft_path) else None
        self.model = AutoModel.from_pretrained(model_dir, local_files_only=True).to(self.dtype).to(self.device).eval()
        self.dim = int(self.model.config.hidden_size)

    @torch.inference_mode()
    def __call__(self, tiles_u8):
        if self.ft is not None:
            from PIL import Image
            size = int(self.ft["image_size"])
            arr = np.stack([np.asarray(Image.fromarray(t).resize((size, size), Image.BILINEAR)) for t in tiles_u8])
            x = torch.from_numpy(arr).to(self.device).float().div_(255.0).unsqueeze(1).expand(-1, 3, -1, -1)
        else:
            x = torch.from_numpy(np.ascontiguousarray(tiles_u8))
            if self.device.type == "cuda":
                x = x.pin_memory().to(self.device, non_blocking=True)
            else:
                x = x.to(self.device)
            x = x.float().div_(255.0).unsqueeze(1).expand(-1, 3, -1, -1)
        x = ((x - self.mean) / self.std).to(self.dtype)
        cls = self.model(pixel_values=x).last_hidden_state[:, 0].float()
        if not torch.isfinite(cls).all():
            raise FloatingPointError("DINOv3 produced non-finite tokens")
        return F.normalize(cls, dim=1).cpu().numpy()


# ---- Dynamic plugin / variable directory loading -------------------------------------------------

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


def _try_external_load_encoder(encoder_dir, weights, device, dinov3_dir=None):
    """If --encoder-dir is specified, try importing its caevl.load_encoder (supporting flat or nested package)."""
    if not encoder_dir:
        return None
    enc_dir = os.path.abspath(encoder_dir)
    if enc_dir not in sys.path:
        sys.path.insert(0, enc_dir)
    for mod_name in ("caevl", "sd.caevl", "encoders.caevl"):
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        if hasattr(mod, "load_encoder"):
            if dinov3_dir and hasattr(mod, "settings"):
                mod.settings.DINOV3_DIR = dinov3_dir
            return mod.load_encoder(weights, device)
    return None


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
            factory = _load_spec_factory(encoder_spec, encoder_dir=encoder_dir)
            obj = factory(weights, self.device)
            self._custom = obj
            self.needs_canny = bool(getattr(obj, "needs_canny", False))
            self.canny_scale = int(getattr(obj, "canny_scale", 1))
            self.arch = str(getattr(obj, "arch", encoder_spec.rsplit(":", 1)[-1]))
            self.retrieval_encoder_tag = str(getattr(obj, "retrieval_encoder_tag", self.arch))
            dim = getattr(obj, "dim", None)
            if dim is None:
                probe = self._run_custom(np.zeros((1, TILE_PX, TILE_PX), dtype=np.uint8))
                dim = int(probe.shape[1])
            self.dim = int(dim)
            return

        if encoder_kind in ("caevl", "mixvpr", "caevl_dino"):
            if not weights or not os.path.isfile(weights):
                raise FileNotFoundError(f"checkpoint not found for encoder={encoder_kind!r}: {weights}")
            ext = _try_external_load_encoder(encoder_dir, weights, self.device, dinov3_dir=dinov3_dir)
            if ext is not None:
                self.model, ck = ext
                self.arch = ck.get("config", {}).get("arch", "cnn")
                self.dim = int(self.model.latent)
            else:
                ck = torch.load(weights, map_location="cpu", weights_only=True)
                cfg = dict(ck.get("config", {}))
                self.arch = cfg.pop("arch", "cnn")
                if self.arch == "cnn":
                    self.model = CaevlCNN(**cfg)
                    self.model.load_state_dict(ck["encoder"], strict=True)
                elif self.arch == "mixvpr":
                    self.model = MixVPREncoder(pretrained=False, **cfg)
                    self.model.load_state_dict(ck["encoder"], strict=True)
                elif self.arch == "dinov3":
                    if not dinov3_dir or not os.path.isdir(dinov3_dir):
                        raise FileNotFoundError("--dinov3-dir is required for arch='dinov3' (caevl_dino) checkpoints")
                    self.model = DinoEdgeEncoder(model_dir=dinov3_dir, **cfg)
                    self.model.load_state_dict(ck["encoder"], strict=False)
                else:
                    raise ValueError(
                        f"unknown checkpoint arch {self.arch!r}; pass --encoder-dir or --encoder-spec"
                    )
                self.model = self.model.eval().to(self.device)
                self.dim = int(self.model.latent)
            self.retrieval_encoder_tag = "mixvpr" if (encoder_kind == "mixvpr" or self.arch == "mixvpr") else "caevl"
            self.needs_canny = True
            self.canny_scale = 1
            return

        if encoder_kind in ("dinov3", "dinov3_canny"):
            mdir = weights if (weights and os.path.isdir(weights)) else dinov3_dir
            if not mdir or not os.path.isdir(mdir):
                raise FileNotFoundError(f"DINOv3 model directory not found: {mdir}")
            self._dino = StandaloneDinoEncoder(model_dir=mdir, device=self.device)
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
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        return arr / np.maximum(norms, 1e-12)

    @torch.inference_mode()
    def encode_prepared(self, batch_u8):
        if self._custom is not None:
            return self._run_custom(batch_u8)
        if self._dino is not None:
            return self._dino(batch_u8)

        x = torch.from_numpy(np.ascontiguousarray(batch_u8))
        if self.device.type == "cuda":
            x = x.pin_memory().to(self.device, non_blocking=True)
        else:
            x = x.to(self.device)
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
