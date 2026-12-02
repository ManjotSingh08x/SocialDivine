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


class MixVprMixer(nn.Module):
    def __init__(self, grid_area: int, hidden: int):
        super().__init__()
        self.mix = nn.Sequential(
            nn.LayerNorm(grid_area), nn.Linear(grid_area, hidden),
            nn.ReLU(), nn.Linear(hidden, grid_area),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.mix(x)


class MixVprNet(nn.Module):
    """Inference for the upstream MixVPR ResNet-50 checkpoints."""

    def __init__(self, state: dict, size: int = 320):
        super().__init__()
        from torchvision.models import resnet50

        self.backbone = nn.Module()
        self.backbone.model = resnet50(weights=None)
        del self.backbone.model.layer4, self.backbone.model.avgpool, self.backbone.model.fc

        channels_out, channels_in = state["aggregator.channel_proj.weight"].shape
        rows_out, grid_area = state["aggregator.row_proj.weight"].shape
        if channels_in != 1024 or grid_area != (size // 16) ** 2:
            raise ValueError(f"expected a MixVPR ResNet-50 checkpoint for {size} x {size} inputs")
        self.size = size
        mixer_keys = sorted(
            (key for key in state if key.startswith("aggregator.mix.") and key.endswith(".mix.1.weight")),
            key=lambda key: int(key.split(".")[2]),
        )
        self.aggregator = nn.Module()
        self.aggregator.mix = nn.Sequential(*(MixVprMixer(grid_area, state[key].shape[0]) for key in mixer_keys))
        self.aggregator.channel_proj = nn.Linear(channels_in, channels_out)
        self.aggregator.row_proj = nn.Linear(grid_area, rows_out)
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)
        self.load_state_dict(state)

    @torch.inference_mode()
    def encode_u8(self, images_u8: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(np.array(images_u8, copy=True, order="C")).to(self.mean.device, torch.float32)
        x = x[:, None] / 255.0
        if x.shape[-2:] != (self.size, self.size):
            x = F.interpolate(x, size=(self.size, self.size), mode="bilinear",
                              align_corners=False, antialias=True)
        x = (x - self.mean) / self.std
        model = self.backbone.model
        x = model.maxpool(model.relu(model.bn1(model.conv1(x))))
        x = model.layer3(model.layer2(model.layer1(x))).flatten(2)
        x = self.aggregator.mix(x)
        x = self.aggregator.channel_proj(x.transpose(1, 2)).transpose(1, 2)
        x = self.aggregator.row_proj(x)
        return F.normalize(x.flatten(1), dim=-1).cpu().numpy()


def load_mixvpr(weights: Optional[str] = None, device: str = "cuda") -> MixVprNet:
    if not weights:
        raise ValueError("MixVPR requires --weights pointing to a local checkpoint")
    state = torch.load(weights, map_location="cpu", weights_only=True)
    state = state.get("state_dict", state)
    return MixVprNet(state).to(device).eval()


class CaevlEncoder:
    """Canny preprocessing used to train the supplied CAEVL checkpoints (SD commit 258f597)."""

    def __init__(self, encode_edges):
        self.encode_edges = encode_edges

    def encode_u8(self, images_u8: np.ndarray, valid: Optional[np.ndarray] = None) -> np.ndarray:
        import cv2

        edges = []
        for i, image in enumerate(images_u8):
            edge = cv2.Canny(image, 70, 200, apertureSize=3, L2gradient=False)
            if valid is not None and not (mask := valid[i]).all():
                interior = cv2.erode(mask.astype(np.uint8), np.ones((5, 5), np.uint8),
                                     borderType=cv2.BORDER_CONSTANT, borderValue=0)
                edge[interior == 0] = 0
            edges.append(edge)
        result = self.encode_edges(np.stack(edges))
        if not np.isfinite(result).all():
            raise FloatingPointError("CAEVL produced non-finite descriptors")
        return result


def load_caevl_mixvpr(weights: str, device: str = "cuda") -> CaevlEncoder:
    ck = torch.load(weights, map_location="cpu", weights_only=True)
    cfg = ck["config"]
    if cfg["arch"] != "mixvpr":
        raise ValueError(f"{weights}: expected a CAEVL MixVPR checkpoint")
    # CAEVL and upstream use the same ResNet-50 blocks and mixer, with different state dict names.
    prefixes = {"stem.0.": "backbone.model.conv1.", "stem.1.": "backbone.model.bn1.",
                "layer1.": "backbone.model.layer1.", "layer2.": "backbone.model.layer2.",
                "layer3.": "backbone.model.layer3.", "agg.": "aggregator."}
    state = {}
    for key, value in ck["encoder"].items():
        if key in ("mean", "std"):
            continue
        prefix = next((p for p in prefixes if key.startswith(p)), None)
        if prefix is None:
            raise ValueError(f"{weights}: unexpected MixVPR parameter {key}")
        state[prefixes[prefix] + key[len(prefix):]] = value
    net = MixVprNet(state, size=cfg["size"]).to(device).eval()
    return CaevlEncoder(net.encode_u8)


def load_caevl_dinov3(weights: str, device: str = "cuda") -> CaevlEncoder:
    from ..extract import DinoExtractor

    ck = torch.load(weights, map_location="cpu", weights_only=True)
    cfg, state = ck["config"], ck["encoder"]
    if cfg["arch"] != "dinov3":
        raise ValueError(f"{weights}: expected a CAEVL DINOv3 LoRA checkpoint")
    extractor = DinoExtractor(device=device, dtype="fp32")
    rank, scale = cfg["rank"], cfg["alpha"] / cfg["rank"]
    targets = {name: module for name, module in extractor.model.named_modules()
               if isinstance(module, nn.Linear) and name.rsplit(".", 1)[-1] in cfg["targets"]}
    expected = {f"vit.{name}.lora_{part}" for name in targets for part in ("A", "B")}
    if not expected or expected != state.keys():
        raise ValueError(f"{weights}: LoRA keys do not match the configured DINOv3 backbone")
    # Merge B @ A into the frozen projection in fp32 for inference.
    with torch.no_grad():
        for name, module in targets.items():
            a, b = (state[f"vit.{name}.lora_{part}"] for part in ("A", "B"))
            if a.shape != (rank, module.in_features) or b.shape != (module.out_features, rank):
                raise ValueError(f"{weights}: invalid LoRA shape for {name}")
            module.weight.add_((b.float() @ a.float()).to(module.weight.device), alpha=scale)

    def encode_edges(images):
        layer = extractor.num_layers
        return extractor(images, [layer])[layer][0].cpu().numpy()

    return CaevlEncoder(encode_edges)


ENCODERS = {"sccloc": load_sccloc, "mixvpr": load_mixvpr,
            "caevl_mixvpr": load_caevl_mixvpr, "caevl_dinov3": load_caevl_dinov3}
