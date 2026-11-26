"""DINOv3 ViT-L/16 on CAEVL edge maps, adapted by CAEVL stage 2 (VICRegL) with LoRA - experimental.

Same contract as sd.caevl.Encoder: features(x) -> (local map (B, 1024, S/32, S/32), descriptor (B, 1024)).
Input: (B, 1, S, S) Canny edges in {0, 1}, replicated to 3 channels and normalised with DINOv3's
preprocessor mean/std. Descriptor = final CLS token (as models.DinoEncoder); local map = the S/16 patch tokens
average-pooled 2 x 2 onto the CNN's S/32 grid. No stage 1: the backbone is already pretrained.

The base weights stay frozen and are read from settings.DINOV3_DIR, so state_dict() holds only the LoRA
weights (a checkpoint is a few MB, not 1.2 GB) and load_state_dict() expects exactly those.
LoRALinear is the one in fine_tuning/fine_tuning_script/dinov3_thermal_rgb/model.py (same repo).
"""
import json
import math
import os

import torch
import torch.nn.functional as F
from torch import nn

from . import settings


class LoRALinear(nn.Module):
    """Frozen W plus (alpha / rank) * B A; starts exactly at the pretrained W (B = 0)."""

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

    def __init__(self, size=256, rank=16, alpha=32, targets=("q_proj", "v_proj"), model_dir=None):
        super().__init__()
        from transformers import AutoModel

        model_dir = model_dir or settings.DINOV3_DIR
        self.vit = AutoModel.from_pretrained(model_dir, local_files_only=True).float()
        if self.vit.config.model_type != "dinov3_vit":
            raise ValueError(f"{model_dir} is not a DINOv3 ViT checkpoint")
        self.vit.requires_grad_(False)
        hits = [(n, m) for n, m in self.vit.named_modules() if isinstance(m, nn.Linear) and n.rsplit(".", 1)[-1] in targets]
        if rank and {n.rsplit(".", 1)[-1] for n, _ in hits} != set(targets):
            raise ValueError(f"LoRA targets {targets} not all found in the DINOv3 model")
        for n, m in hits if rank else []:
            parent, _, attr = n.rpartition(".")
            setattr(self.vit.get_submodule(parent), attr, LoRALinear(m, rank, alpha))
        with open(os.path.join(model_dir, "preprocessor_config.json")) as f:
            pp = json.load(f)
        self.register_buffer("mean", torch.tensor(pp["image_mean"]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(pp["image_std"]).view(1, 3, 1, 1), persistent=False)
        self.size, self.latent, self.patch_grid = size, self.vit.config.hidden_size, size // 16
        self._cfg = {"arch": "dinov3", "size": size, "rank": rank, "alpha": alpha, "targets": list(targets)}

    def config(self):
        return dict(self._cfg)

    def features(self, x):
        x = (x.expand(-1, 3, -1, -1) - self.mean) / self.std
        h = self.vit(pixel_values=x).last_hidden_state  # (B, 1 + registers + g*g, C), patch tokens last
        g = self.patch_grid
        p = h[:, -g * g:].transpose(1, 2).reshape(len(h), -1, g, g)
        return F.avg_pool2d(p, 2), h[:, 0]

    def forward(self, x):
        return self.features(x)[1]

    # checkpoints hold only the LoRA weights; the frozen base always comes from DINOV3_DIR
    def state_dict(self, *args, destination=None, prefix="", keep_vars=False):
        full = super().state_dict(prefix=prefix, keep_vars=keep_vars)
        out = {k: v for k, v in full.items() if ".lora_" in k}
        if destination is not None:
            destination.update(out)
            return destination
        return out

    def load_state_dict(self, state_dict, strict=True, assign=False):
        missing, unexpected = super().load_state_dict(state_dict, strict=False, assign=assign)
        lost = [k for k in missing if ".lora_" in k]
        if strict and (lost or unexpected):
            raise RuntimeError(f"DINOv3 LoRA state mismatch: missing {lost[:4]}, unexpected {unexpected[:4]}")
        return torch.nn.modules.module._IncompatibleKeys(lost, unexpected)
