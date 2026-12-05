"""MixVPR retrieval encoder for CAEVL edge maps (experimental alternative to sd.caevl.Encoder).

FeatureMixerLayer and MixVPR are vendored verbatim from OpenVPRLab (github.com/amaralibey/OpenVPRLab,
src/models/aggregators/mixvpr.py, MIT licence, Copyright (c) 2024 Amar Ali-bey). The original MixVPR repository
(github.com/amaralibey/MixVPR) has no licence, so nothing is taken from it. Paper: Ali-bey et al., "MixVPR:
Feature Mixing for Visual Place Recognition", WACV 2023.

MixVPREncoder: ImageNet ResNet-50 (torchvision) cropped after layer3, conv1..layer2 frozen (MixVPR's default
config), then MixVPR (4 mixers, 256 channels x 4 rows = 1024-d, L2-normalised). Input: (B, 1, S, S) Canny edges
in {0, 1}, replicated to 3 channels and ImageNet-normalised for the pretrained stem.
"""
import torch
import torch.nn.functional as F
from torch import nn


# ---- vendored from OpenVPRLab (MIT), unchanged ------------------------------------
class FeatureMixerLayer(nn.Module):
    def __init__(self, in_dim, mlp_ratio=1):
        super().__init__()
        self.mix = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, int(in_dim * mlp_ratio)),
            nn.ReLU(),
            nn.Linear(int(in_dim * mlp_ratio), in_dim),
        )

        for m in self.modules():
            if isinstance(m, (nn.Linear)):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        return x + self.mix(x)


class MixVPR(nn.Module):
    def __init__(self,
                 in_channels=1024,
                 in_h=20,
                 in_w=20,
                 out_channels=512,
                 mix_depth=4,
                 mlp_ratio=1,
                 out_rows=4,
                 ) -> None:
        super().__init__()

        self.in_h = in_h  # height of input feature maps
        self.in_w = in_w  # width of input feature maps
        self.in_channels = in_channels  # depth of input feature maps

        self.out_channels = out_channels  # depth wise projection dimension
        self.out_rows = out_rows  # row wise projection dimesion

        self.mix_depth = mix_depth  # L the number of stacked FeatureMixers
        self.mlp_ratio = mlp_ratio  # ratio of the mid projection layer in the mixer block

        hw = in_h * in_w
        self.mix = nn.Sequential(*[
            FeatureMixerLayer(in_dim=hw, mlp_ratio=mlp_ratio)
            for _ in range(self.mix_depth)
        ])
        self.channel_proj = nn.Linear(in_channels, out_channels)
        self.row_proj = nn.Linear(hw, out_rows)

    def forward(self, x):
        x = x.flatten(2)
        x = self.mix(x)
        x = x.permute(0, 2, 1)
        x = self.channel_proj(x)
        x = x.permute(0, 2, 1)
        x = self.row_proj(x)
        x = F.normalize(x.flatten(1), p=2, dim=-1)
        return x
# ---- end of vendored code ----------------------------------------------------------


class MixVPREncoder(nn.Module):
    """Same contract as sd.caevl.Encoder: features(x) -> (local map (B, 1024, S/32, S/32), descriptor (B, latent))."""

    arch = "mixvpr"

    def __init__(self, size=256, out_channels=256, out_rows=4, pretrained=True, frozen=2):
        super().__init__()
        import torchvision
        r = torchvision.models.resnet50(weights="IMAGENET1K_V1" if pretrained else None)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool)
        self.layer1, self.layer2, self.layer3 = r.layer1, r.layer2, r.layer3
        self.frozen = int(frozen)
        for m in (self.stem, self.layer1, self.layer2)[:max(0, self.frozen + 1)]:  # MixVPR: layers_to_freeze=2
            m.requires_grad_(False)
            m.eval()
        self.agg = MixVPR(in_channels=1024, in_h=size // 16, in_w=size // 16, out_channels=out_channels,
                          mix_depth=4, mlp_ratio=1, out_rows=out_rows)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))
        self.size, self.latent = size, out_channels * out_rows
        self._cfg = {"arch": "mixvpr", "size": size, "out_channels": out_channels, "out_rows": out_rows,
                     "frozen": frozen}

    def train(self, mode: bool = True):
        super().train(mode)
        if mode and self.frozen >= 0:
            for m in (self.stem, self.layer1, self.layer2)[:self.frozen + 1]:
                m.eval()
        return self

    def config(self):
        return dict(self._cfg)

    def features(self, x):
        x = (x.expand(-1, 3, -1, -1) - self.mean) / self.std
        f = self.layer3(self.layer2(self.layer1(self.stem(x))))  # (B, 1024, S/16, S/16)
        return F.avg_pool2d(f, 2), self.agg(f)  # local map on the same S/32 grid as the CNN encoder

    def forward(self, x):
        return self.features(x)[1]
