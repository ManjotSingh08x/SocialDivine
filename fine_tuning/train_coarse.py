#!/usr/bin/env python3
"""Unified coarse retrieval trainer for CAEVL (CNN) and MixVPR (ResNet-50 + FeatureMixer).

Supports both Stage 1 (denoising edge autoencoder) and Stage 2 (spatially equivariant VICRegL)
over prepared shard caches (`ShardPatchStore`) or streaming GeoTIFF pyramids (`StreamingMapStore`).

Key architecture and training guarantees:
  - Single-thread BLAS/OpenMP/OpenCV worker caps to avoid CPU oversubscription.
  - Seamless single-GPU or `torchrun` DDP execution with gradient-preserving cross-rank
    `all_gather` (`_AllGatherGrad`) for global and local VICReg statistics.
  - Fixed per-cell 1x1 convolutional local expander (`LocalConvExpander`) preserving 8x8
    spatial equivariance (replacing flattened linear projection).
  - Strictly masked local VICRegL loss (`valid_8x8_clean`) excluding border trapezoids,
    opaque clouds (alpha >= 0.50), and out-of-bounds projections with symmetric top-k matching
    (`k_loc = 20`, `k_feat = 20`) and consistent covariance normalization (`/ c`).
  - Offline-safe perceptual loss (local DINOv2 when present, multi-scale gradient fallback offline).
  - Atomic checkpointing, Google Drive background sync (`DriveCheckpointManager`), cluster
    heartbeat/lease ownership + graceful `should_drain()` exit 0 (`NodeHeartbeatAgent`),
    production `weights_only=True` export verified via `sd.caevl.load_encoder`, and automatic
    validation `query_mean.json` export with matching `weights_sha256`.
"""
from __future__ import annotations

import os

# Enforce single-thread CPU library caps before importing numpy / cv2 / torch
for _env_k in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ.setdefault(_env_k, "1")

import argparse
import contextlib
import copy
import dataclasses
import datetime as _dt
import json
import math
import multiprocessing as mp
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, Dataset

cv2.setNumThreads(1)

# Ensure repo root and submission/code are importable whether launched as script or module
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SUBMISSION_CODE = os.path.join(_REPO_ROOT, "submission", "code")
for _p in (_REPO_ROOT, _SUBMISSION_CODE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from sd import centring as sd_centring  # noqa: E402
from sd.caevl import Encoder as CaevlCNNEncoder, load_encoder as sd_load_encoder  # noqa: E402
from sd.mixvpr import FeatureMixerLayer, MixVPREncoder  # noqa: E402

from fine_tuning.checkpoint_drive import (  # noqa: E402
    DriveCheckpointManager,
    atomic_torch_save,
    atomic_write_json,
    sha256_file,
)
from fine_tuning.cluster_monitor import NodeHeartbeatAgent  # noqa: E402
from fine_tuning.geo_config import build_frozen_manifest, load_toml_config  # noqa: E402
from fine_tuning.prepare_data import PreparedDataHandle, set_single_thread_env  # noqa: E402
from fine_tuning.settings import (  # noqa: E402
    CaevlTrainConfig,
    MixVPRTrainConfig,
    PhysicsConfig,
    RunConfig,
    config_sha256,
)
from fine_tuning.sim_physics import generate_coarse_ae_sample, generate_coarse_pair  # noqa: E402


# ---- Distributed & runtime helpers ---------------------------------------------------------------

def _init_distributed() -> Tuple[int, int, int, torch.device]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world_size > 1:
        use_cuda = torch.cuda.is_available()
        backend = "nccl" if use_cuda else "gloo"
        if use_cuda:
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
        else:
            device = torch.device("cpu")
        if not dist.is_initialized():
            dist.init_process_group(backend=backend)
        return rank, local_rank, world_size, device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return 0, 0, 1, device


def _cleanup_distributed() -> None:
    if dist.is_available() and dist.is_initialized():
        try:
            dist.barrier()
        except Exception:
            pass
        try:
            dist.destroy_process_group()
        except Exception:
            pass


def _broadcast_flag(flag: bool, device: torch.device) -> bool:
    if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
        return bool(flag)
    t = torch.tensor([1 if flag else 0], dtype=torch.int32, device=device)
    dist.broadcast(t, src=0)
    return bool(t.item())


def _broadcast_object(obj: Any) -> Any:
    if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
        return obj
    box = [obj]
    dist.broadcast_object_list(box, src=0)
    return box[0]


def _all_reduce_sum(vals: Sequence[float], device: torch.device) -> List[float]:
    if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
        return [float(v) for v in vals]
    t = torch.tensor([float(v) for v in vals], dtype=torch.float64, device=device)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return [float(x) for x in t.cpu().tolist()]


def _resolve_amp(amp_dtype_str: str, device: torch.device) -> Tuple[bool, torch.dtype, bool]:
    """Return (amp_enabled, autocast_dtype, use_grad_scaler)."""
    if device.type != "cuda":
        return False, torch.float32, False
    mode = str(amp_dtype_str).strip().lower()
    if mode in ("fp32", "float32", "off", "none"):
        return False, torch.float32, False
    if mode in ("bf16", "bfloat16"):
        if torch.cuda.is_bf16_supported():
            return True, torch.bfloat16, False
        return True, torch.float16, True
    if mode in ("fp16", "float16"):
        return True, torch.float16, True
    return False, torch.float32, False


def _amp_context(enabled: bool, dtype: torch.dtype, device: torch.device):
    if enabled and device.type == "cuda":
        return torch.amp.autocast(device_type="cuda", dtype=dtype)
    return contextlib.nullcontext()


def _capture_rng_state() -> Dict[str, Any]:
    state: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        try:
            state["torch_cuda"] = torch.cuda.get_rng_state()
        except Exception:
            pass
    return state


def _restore_rng_state(state: Optional[Dict[str, Any]]) -> None:
    if not state:
        return
    try:
        if "python" in state:
            random.setstate(state["python"])
        if "numpy" in state:
            np.random.set_state(state["numpy"])
        if "torch_cpu" in state:
            torch.set_rng_state(state["torch_cpu"])
        if "torch_cuda" in state and torch.cuda.is_available():
            torch.cuda.set_rng_state(state["torch_cuda"])
    except Exception:
        pass


def _seed_everything(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed) % (2**32 - 1))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def _cosine_warmup_lr(step: int, total_steps: int, base_lr: float, warmup_steps: int) -> float:
    total = max(1, int(total_steps))
    wu = max(0, min(int(warmup_steps), total // 2))
    if wu > 0 and step < wu:
        return float(base_lr) * float(step + 1) / float(wu)
    denom = max(1, total - wu)
    prog = min(1.0, max(0.0, float(step - wu) / float(denom)))
    min_lr = float(base_lr) * 0.01
    return min_lr + 0.5 * (float(base_lr) - min_lr) * (1.0 + math.cos(math.pi * prog))


def _build_adamw_param_groups(
    modules: Sequence[nn.Module],
    lr: float,
    weight_decay: float,
    exclude_bias_norm: bool = True,
) -> List[Dict[str, Any]]:
    norm_types = (
        nn.BatchNorm1d,
        nn.BatchNorm2d,
        nn.BatchNorm3d,
        nn.SyncBatchNorm,
        nn.LayerNorm,
        nn.GroupNorm,
        nn.InstanceNorm1d,
        nn.InstanceNorm2d,
        nn.InstanceNorm3d,
    )
    norm_param_ids: set[int] = set()
    for mod in modules:
        for sub in mod.modules():
            if isinstance(sub, norm_types):
                for p in sub.parameters(recurse=False):
                    norm_param_ids.add(id(p))

    decay: List[nn.Parameter] = []
    no_decay: List[nn.Parameter] = []
    seen_ids: set[int] = set()
    for mod in modules:
        for name, p in mod.named_parameters():
            if not p.requires_grad or id(p) in seen_ids:
                continue
            seen_ids.add(id(p))
            if exclude_bias_norm and (p.ndim <= 1 or name.endswith(".bias") or id(p) in norm_param_ids):
                no_decay.append(p)
            else:
                decay.append(p)

    groups: List[Dict[str, Any]] = []
    if decay:
        groups.append({"params": decay, "lr": float(lr), "weight_decay": float(weight_decay)})
    if no_decay:
        groups.append({"params": no_decay, "lr": float(lr), "weight_decay": 0.0})
    return groups


def _enforce_frozen_eval(enc: nn.Module) -> None:
    """Guarantee frozen MixVPR backbone stages stay in eval mode with frozen BN statistics."""
    raw = enc.module if isinstance(enc, DDP) else enc
    if getattr(raw, "arch", "") == "mixvpr":
        frozen_n = int(getattr(raw, "frozen", -1))
        if frozen_n >= 0:
            for m in (raw.stem, raw.layer1, raw.layer2)[: frozen_n + 1]:
                m.requires_grad_(False)
                m.eval()


def _append_jsonl(path: Path, record: Dict[str, Any]) -> None:
    rec = {"utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ"), **record}
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, default=str) + "\n")


# ---- Models: Encoders, Decoders, Perceptual Loss, Fixed VICRegL ----------------------------------

def _load_local_resnet50_into_mixvpr(enc: MixVPREncoder, ckpt_path: str) -> None:
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    mapped: Dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if k.startswith("conv1."):
            mapped["stem.0." + k[len("conv1.") :]] = v
        elif k.startswith("bn1."):
            mapped["stem.1." + k[len("bn1.") :]] = v
        elif k.startswith(("layer1.", "layer2.", "layer3.")):
            mapped[k] = v
    missing, unexpected = enc.load_state_dict(mapped, strict=False)
    # Only aggregator/buffers should remain unpopulated from ResNet-50 weights
    bad_missing = [k for k in missing if k.startswith(("stem.", "layer1.", "layer2.", "layer3."))]
    if bad_missing:
        raise RuntimeError(f"ResNet-50 weights {ckpt_path} missing expected backbone keys: {bad_missing[:5]}")
    if unexpected:
        raise RuntimeError(f"Unexpected keys when mapping ResNet-50 weights: {unexpected[:5]}")


def _build_coarse_encoder(
    arch: str,
    arch_cfg: CaevlTrainConfig | MixVPRTrainConfig,
    allow_download: bool = True,
) -> nn.Module:
    if arch == "cnn":
        assert isinstance(arch_cfg, CaevlTrainConfig)
        return CaevlCNNEncoder(
            size=int(arch_cfg.tile_px),
            width=int(arch_cfg.width),
            latent=int(arch_cfg.latent_dim),
        )
    if arch == "mixvpr":
        assert isinstance(arch_cfg, MixVPRTrainConfig)
        local_r50 = str(arch_cfg.resnet50_local_path or "").strip()
        if local_r50 and os.path.isfile(local_r50):
            enc = MixVPREncoder(
                size=int(arch_cfg.tile_px),
                out_channels=int(arch_cfg.out_channels),
                out_rows=int(arch_cfg.out_rows),
                pretrained=False,
                frozen=2,
            )
            _load_local_resnet50_into_mixvpr(enc, local_r50)
            _enforce_frozen_eval(enc)
            return enc

        # Check local torch hub cache first to stay offline-safe
        torch_home = os.environ.get("TORCH_HOME", os.path.expanduser("~/.cache/torch"))
        cached_r50 = os.path.join(torch_home, "hub", "checkpoints", "resnet50-0676ba61.pth")
        if os.path.isfile(cached_r50):
            enc = MixVPREncoder(
                size=int(arch_cfg.tile_px),
                out_channels=int(arch_cfg.out_channels),
                out_rows=int(arch_cfg.out_rows),
                pretrained=False,
                frozen=2,
            )
            _load_local_resnet50_into_mixvpr(enc, cached_r50)
            _enforce_frozen_eval(enc)
            return enc

        if allow_download:
            try:
                enc = MixVPREncoder(
                    size=int(arch_cfg.tile_px),
                    out_channels=int(arch_cfg.out_channels),
                    out_rows=int(arch_cfg.out_rows),
                    pretrained=True,
                    frozen=2,
                )
                _enforce_frozen_eval(enc)
                return enc
            except Exception as exc:
                print(
                    f"[train_coarse] WARNING: pretrained ResNet-50 unavailable offline ({exc}); "
                    "initializing MixVPR ResNet-50 from random weights.",
                    flush=True,
                )

        enc = MixVPREncoder(
            size=int(arch_cfg.tile_px),
            out_channels=int(arch_cfg.out_channels),
            out_rows=int(arch_cfg.out_rows),
            pretrained=False,
            frozen=2,
        )
        _enforce_frozen_eval(enc)
        return enc

    raise ValueError(f"Unsupported coarse architecture {arch!r}; expected 'cnn' or 'mixvpr'")


class CaevlDecoder(nn.Module):
    """Mirror of sd.caevl.Encoder reconstructing (B, 1, S, S) Canny edge probability maps."""

    def __init__(self, latent: int = 1024, width: int = 64, size: int = 256) -> None:
        super().__init__()
        self.size = int(size)
        self.s16 = self.size // 16
        ch = [8 * width, 4 * width, 2 * width, width]
        self.ch0 = ch[0]
        self.fc = nn.Linear(latent, ch[0] * self.s16 * self.s16)
        layers = [
            nn.Sequential(nn.ConvTranspose2d(a, b, 2, 2), nn.BatchNorm2d(b), nn.LeakyReLU())
            for a, b in zip(ch[:-1], ch[1:])
        ]
        self.up = nn.Sequential(*layers, nn.ConvTranspose2d(ch[-1], 1, 2, 2), nn.Sigmoid())

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.up(self.fc(z).view(z.shape[0], self.ch0, self.s16, self.s16))


class MixVPRDecoder(nn.Module):
    """Mirror of sd.mixvpr.MixVPREncoder reconstructing (B, 1, S, S) Canny edge maps."""

    def __init__(
        self,
        out_channels: int = 256,
        out_rows: int = 4,
        in_channels: int = 1024,
        size: int = 256,
    ) -> None:
        super().__init__()

        def up(a: int, b: int) -> nn.Sequential:
            return nn.Sequential(nn.ConvTranspose2d(a, b, 2, 2), nn.BatchNorm2d(b), nn.LeakyReLU())

        self.d = int(out_channels)
        self.r = int(out_rows)
        self.c = int(in_channels)
        self.h = int(size) // 16
        n = self.h * self.h
        self.row_proj = nn.Linear(self.r, n)
        self.channel_proj = nn.Linear(self.d, self.c)
        self.mix = nn.Sequential(*[FeatureMixerLayer(in_dim=n) for _ in range(4)])
        self.up = nn.Sequential(
            up(1024, 512),
            up(512, 256),
            nn.Sequential(nn.Conv2d(256, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.LeakyReLU()),
            up(64, 64),
            nn.ConvTranspose2d(64, 1, 2, 2),
            nn.Sigmoid(),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = self.row_proj(z.view(z.shape[0], self.d, self.r))
        x = self.channel_proj(x.permute(0, 2, 1)).permute(0, 2, 1)
        return self.up(self.mix(x).reshape(z.shape[0], self.c, self.h, self.h))


class MultiScaleGradientPerceptualLoss(nn.Module):
    """Lightweight offline-safe multi-scale Sobel & edge-pyramid structural perceptual loss."""

    def __init__(self, scales: Tuple[int, ...] = (1, 2, 4, 8)) -> None:
        super().__init__()
        self.scales = tuple(int(s) for s in scales)
        kx = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]], dtype=torch.float32)
        ky = kx.T.contiguous()
        self.register_buffer("sobel_x", kx.view(1, 1, 3, 3))
        self.register_buffer("sobel_y", ky.view(1, 1, 3, 3))

    def _grad_features(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        gx = F.conv2d(x, self.sobel_x, padding=1)
        gy = F.conv2d(x, self.sobel_y, padding=1)
        return gx, gy

    def forward(self, target: torch.Tensor, recon: torch.Tensor) -> torch.Tensor:
        t = target.float()
        r = recon.float()
        losses = []
        for s in self.scales:
            ts = F.avg_pool2d(t, s) if s > 1 else t
            rs = F.avg_pool2d(r, s) if s > 1 else r
            tgx, tgy = self._grad_features(ts)
            rgx, rgy = self._grad_features(rs)
            losses.append(F.mse_loss(rs, ts) + 0.5 * (F.mse_loss(rgx, tgx) + F.mse_loss(rgy, tgy)))
        return torch.stack(losses).mean()


class DINOv2PerceptualLoss(nn.Module):
    """12-block DINOv2-B/14 token MSE perceptual loss loaded strictly from local files."""

    def __init__(self, model_path_or_id: str, local_files_only: bool = True) -> None:
        super().__init__()
        from transformers import Dinov2Model

        self.dino = (
            Dinov2Model.from_pretrained(model_path_or_id, local_files_only=local_files_only)
            .eval()
            .requires_grad_(False)
        )
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def _tokens(self, x: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        x = F.interpolate(x, size=224, mode="bilinear", align_corners=False).expand(-1, 3, -1, -1)
        out = self.dino(pixel_values=(x - self.mean) / self.std, output_hidden_states=True)
        return out.hidden_states[1:]

    def forward(self, target: torch.Tensor, recon: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            ht = self._tokens(target)
        hr = self._tokens(recon)
        return sum(F.mse_loss(r.float(), t.float()) for r, t in zip(hr, ht)) / float(len(ht))


def _build_perceptual_loss(dinov2_local_path: str, enable_dinov2: bool) -> Tuple[nn.Module, str]:
    cand = str(dinov2_local_path or "").strip()
    if cand and os.path.exists(cand):
        try:
            return DINOv2PerceptualLoss(cand, local_files_only=True), f"dinov2:{cand}"
        except Exception as exc:
            print(
                f"[train_coarse] WARNING: failed to load local DINOv2 from {cand} ({exc}); "
                "using multi-scale gradient perceptual fallback.",
                flush=True,
            )
    elif enable_dinov2:
        try:
            return DINOv2PerceptualLoss("facebook/dinov2-base", local_files_only=True), "dinov2:local_cache"
        except Exception as exc:
            print(
                f"[train_coarse] INFO: offline DINOv2 cache unavailable ({exc}); "
                "using multi-scale gradient perceptual fallback.",
                flush=True,
            )
    return MultiScaleGradientPerceptualLoss(), "multiscale_sobel"


class _AllGatherGrad(torch.autograd.Function):
    """Differentiable cross-rank all_gather so DDP VICReg statistics match global batch size."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor) -> torch.Tensor:
        if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
            ctx.world_size = 1
            return x
        ws = dist.get_world_size()
        out = [torch.empty_like(x) for _ in range(ws)]
        dist.all_gather(out, x.contiguous())
        ctx.world_size = ws
        ctx.rank = dist.get_rank()
        ctx.chunk = x.shape[0]
        return torch.cat(out, dim=0)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> torch.Tensor:
        if ctx.world_size <= 1:
            return grad_output
        # Every rank computes the identical loss over the gathered global tensor; scaling this
        # rank's slice by world_size cancels DDP's 1/world_size gradient average cleanly.
        start = ctx.rank * ctx.chunk
        end = start + ctx.chunk
        return grad_output[start:end].contiguous() * float(ctx.world_size)


def _all_gather_no_grad(x: torch.Tensor) -> torch.Tensor:
    if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
        return x
    ws = dist.get_world_size()
    out = [torch.empty_like(x) for _ in range(ws)]
    dist.all_gather(out, x.contiguous())
    return torch.cat(out, dim=0)


class GlobalMLPExpander(nn.Module):
    """3-layer VICReg global projector (latent -> global_proj_dim)."""

    def __init__(self, in_dim: int, proj_dim: int = 4096) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, proj_dim, bias=False),
            nn.BatchNorm1d(proj_dim),
            nn.ReLU(inplace=True),
            nn.Linear(proj_dim, proj_dim, bias=False),
            nn.BatchNorm1d(proj_dim),
            nn.ReLU(inplace=True),
            nn.Linear(proj_dim, proj_dim, bias=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class LocalConvExpander(nn.Module):
    """Shared 1x1 conv local expander preserving 8x8 spatial equivariance across cells."""

    def __init__(self, in_channels: int, hidden_dim: int = 512, out_dim: int = 512) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, out_dim, kernel_size=1, bias=True),
        )

    def forward(self, f: torch.Tensor) -> torch.Tensor:
        # f: (B, C, G, G) -> (B, G*G, out_dim)
        y = self.net(f)
        return y.flatten(2).transpose(1, 2).contiguous()


def _off_diag_sq(cov: torch.Tensor) -> torch.Tensor:
    return cov.pow(2).sum(dim=(-2, -1)) - cov.diagonal(dim1=-2, dim2=-1).pow(2).sum(dim=-1)


def vicreg_loss_2d(
    x: torch.Tensor,
    y: torch.Tensor,
    inv_w: float = 25.0,
    var_w: float = 25.0,
    cov_w: float = 1.0,
    gather_ddp: bool = True,
) -> torch.Tensor:
    """VICReg loss on (N, D) embeddings with consistent `/ D` covariance normalization."""
    xf = x.float()
    yf = y.float()
    if gather_ddp:
        xf = _AllGatherGrad.apply(xf)
        yf = _AllGatherGrad.apply(yf)
    n, d = xf.shape
    if n < 2:
        return F.mse_loss(xf, yf) * float(inv_w)
    loss_inv = F.mse_loss(xf, yf)
    xc = xf - xf.mean(dim=0, keepdim=True)
    yc = yf - yf.mean(dim=0, keepdim=True)
    std_x = torch.sqrt(xc.var(dim=0, unbiased=True) + 1e-4)
    std_y = torch.sqrt(yc.var(dim=0, unbiased=True) + 1e-4)
    loss_var = 0.5 * (F.relu(1.0 - std_x).mean() + F.relu(1.0 - std_y).mean())
    denom = float(max(1, n - 1))
    cov_x = (xc.T @ xc) / denom
    cov_y = (yc.T @ yc) / denom
    loss_cov = (_off_diag_sq(cov_x) + _off_diag_sq(cov_y)) / float(d)
    return float(inv_w) * loss_inv + float(var_w) * loss_var + float(cov_w) * loss_cov


def _select_topk_masked_pairs(
    feat_a: torch.Tensor,
    feat_b: torch.Tensor,
    dist_ab: torch.Tensor,
    k: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Select up to k closest valid (row -> col) pairs per sample.

    Args:
      feat_a  : (B, Na, C)
      feat_b  : (B, Nb, C)
      dist_ab : (B, Na, Nb), +inf wherever invalid/masked
      k       : max matched pairs per sample

    Returns:
      pa    : (B, K, C)
      pb    : (B, K, C)
      valid : (B, K) bool mask of finite matched pairs
    """
    b, na, _ = feat_a.shape
    kk = min(int(k), na)
    d_min, j_min = dist_ab.min(dim=-1)  # (B, Na)
    d_top, i_top = torch.topk(d_min, kk, dim=1, largest=False)  # (B, K)
    j_top = j_min.gather(1, i_top)  # (B, K)
    valid = torch.isfinite(d_top)
    bi = torch.arange(b, device=feat_a.device)[:, None]
    pa = feat_a[bi, i_top]
    pb = feat_b[bi, j_top]
    return pa, pb, valid


def _vicreg_local_masked(
    pa: torch.Tensor,
    pb: torch.Tensor,
    valid: torch.Tensor,
    inv_w: float = 25.0,
    var_w: float = 25.0,
    cov_w: float = 1.0,
) -> torch.Tensor:
    """Gather (B, K, C) + (B, K) across DDP ranks and compute VICReg over valid pairs only (`/ C`)."""
    pa_g = _AllGatherGrad.apply(pa.float())
    pb_g = _AllGatherGrad.apply(pb.float())
    val_g = _all_gather_no_grad(valid)
    flat_v = val_g.reshape(-1)
    if int(flat_v.sum().item()) < 2:
        return (pa_g.sum() + pb_g.sum()) * 0.0
    xa = pa_g.reshape(-1, pa_g.shape[-1])[flat_v]
    xb = pb_g.reshape(-1, pb_g.shape[-1])[flat_v]
    return vicreg_loss_2d(xa, xb, inv_w=inv_w, var_w=var_w, cov_w=cov_w, gather_ddp=False)


def masked_local_vicreg_loss(
    m1: torch.Tensor,
    m2: torch.Tensor,
    loc2: torch.Tensor,
    valid2: torch.Tensor,
    cell1: torch.Tensor,
    k_loc: int = 20,
    k_feat: int = 20,
) -> torch.Tensor:
    """Spatially masked symmetric local VICRegL loss (`valid_8x8_clean`, `k_loc=20`, `k_feat=20`, `/ c`)."""
    b, n_cells, _ = m1.shape
    v2 = valid2.bool() & torch.isfinite(loc2).all(dim=-1)  # (B, 64)
    loc2_safe = torch.where(v2.unsqueeze(-1), loc2.float(), torch.zeros_like(loc2.float()))
    c1 = cell1.to(device=loc2.device, dtype=torch.float32).unsqueeze(0).expand(b, n_cells, 2)

    inf_val = torch.tensor(float("inf"), device=m1.device, dtype=torch.float32)

    # 1. Geometric distance matching (masked out wherever valid_8x8_clean is False)
    d_geo = torch.cdist(c1, loc2_safe)  # (B, 64, 64)
    d_geo = torch.where(v2.unsqueeze(1), d_geo, inf_val)

    pa12, pb12, val12 = _select_topk_masked_pairs(m1, m2, d_geo, k_loc)
    pa21, pb21, val21 = _select_topk_masked_pairs(m2, m1, d_geo.transpose(1, 2), k_loc)
    loss_geo = 0.5 * (_vicreg_local_masked(pa12, pb12, val12) + _vicreg_local_masked(pa21, pb21, val21))

    # 2. Feature distance matching (strictly masked to clean View-2 cells too!)
    d_feat = torch.cdist(m1.float(), m2.float())
    d_feat = torch.where(v2.unsqueeze(1), d_feat, inf_val)

    fa12, fb12, fval12 = _select_topk_masked_pairs(m1, m2, d_feat, k_feat)
    fa21, fb21, fval21 = _select_topk_masked_pairs(m2, m1, d_feat.transpose(1, 2), k_feat)
    loss_feat = 0.5 * (_vicreg_local_masked(fa12, fb12, fval12) + _vicreg_local_masked(fa21, fb21, fval21))

    return 0.5 * (loss_geo + loss_feat)


class VICRegLWrapper(nn.Module):
    """Unified Stage-2 VICRegL wrapper with GlobalMLPExpander + equivariant LocalConvExpander."""

    def __init__(
        self,
        enc: nn.Module,
        tile_px: int = 256,
        alpha_global: float = 0.75,
        global_proj_dim: int = 4096,
        local_proj_dim: int = 512,
        k_loc: int = 20,
        k_feat: int = 20,
    ) -> None:
        super().__init__()
        self.enc = enc
        self.alpha_global = float(alpha_global)
        self.k_loc = int(k_loc)
        self.k_feat = int(k_feat)
        grid = int(tile_px) // 32
        cell_stride = float(tile_px) / float(grid)
        xs = (np.arange(grid, dtype=np.float32) + 0.5) * cell_stride - 0.5
        gx, gy = np.meshgrid(xs, xs)
        cell1 = np.stack([gx, gy], axis=-1).reshape(-1, 2)
        self.register_buffer("cell1", torch.from_numpy(cell1))

        # Infer exact local feature channels without LazyLinear
        local_ch = 1024 if getattr(enc, "arch", "cnn") == "mixvpr" else int(8 * getattr(enc, "width", 64))
        latent_dim = int(getattr(enc, "latent", 1024))
        self.glob_proj = GlobalMLPExpander(latent_dim, proj_dim=int(global_proj_dim))
        self.loc_proj = LocalConvExpander(local_ch, hidden_dim=int(local_proj_dim), out_dim=int(local_proj_dim))

    def train(self, mode: bool = True):
        super().train(mode)
        if mode:
            _enforce_frozen_eval(self.enc)
        return self

    def forward(
        self,
        e1: torch.Tensor,
        e2: torch.Tensor,
        loc2: torch.Tensor,
        valid2: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        f1, d1 = self.enc.features(e1)
        f2, d2 = self.enc.features(e2)
        g1 = self.glob_proj(d1)
        g2 = self.glob_proj(d2)
        loss_g = vicreg_loss_2d(g1, g2, gather_ddp=True)
        m1 = self.loc_proj(f1)
        m2 = self.loc_proj(f2)
        loss_l = masked_local_vicreg_loss(
            m1,
            m2,
            loc2,
            valid2,
            self.cell1,
            k_loc=self.k_loc,
            k_feat=self.k_feat,
        )
        loss = self.alpha_global * loss_g + (1.0 - self.alpha_global) * loss_l
        return loss, loss_g.detach(), loss_l.detach()


class DenoisingAEWrapper(nn.Module):
    """Stage-1 denoising autoencoder reconstructing clean aligned satellite edge maps."""

    def __init__(self, enc: nn.Module, dec: nn.Module) -> None:
        super().__init__()
        self.enc = enc
        self.dec = dec

    def train(self, mode: bool = True):
        super().train(mode)
        if mode:
            _enforce_frozen_eval(self.enc)
        return self

    def forward(self, noisy_in: torch.Tensor) -> torch.Tensor:
        return self.dec(self.enc(noisy_in))


# ---- Aligned denoising edge corruption for Stage 1 AE --------------------------------------------

def _corrupt_edge_for_ae(
    sat_edge: np.ndarray,
    rng: np.random.Generator,
    valid_hint: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Create pixel-aligned degraded edge map mimicking thermal dropout, blur jitter, and cutouts."""
    out = sat_edge.copy().astype(np.float32)
    h, w = out.shape

    # 1. Edge-pixel dropout (simulating weaker thermal contrast edges)
    drop_p = float(rng.uniform(0.08, 0.30))
    keep = rng.random((h, w)) >= drop_p
    out *= keep.astype(np.float32)

    # 2. Occasional slight morphological thickening/shift (blur-induced edge shift)
    u_m = float(rng.random())
    if u_m < 0.25:
        ker = np.ones((3, 3), dtype=np.uint8)
        dil = cv2.dilate((out > 0.5).astype(np.uint8), ker, iterations=1).astype(np.float32)
        keep_d = rng.random((h, w)) < float(rng.uniform(0.35, 0.65))
        out = np.maximum(out, dil * keep_d.astype(np.float32))

    # 3. Spurious thermal noise edge speckles
    if float(rng.random()) < 0.50:
        speckle_p = float(rng.uniform(0.002, 0.012))
        out = np.maximum(out, (rng.random((h, w)) < speckle_p).astype(np.float32))

    # 4. Random rectangular/blob occlusion cutout (mimicking partial clouds / border masking)
    if float(rng.random()) < 0.45:
        ch = int(rng.integers(max(8, h // 10), max(16, h // 3)))
        cw = int(rng.integers(max(8, w // 10), max(16, w // 3)))
        cy = int(rng.integers(0, max(1, h - ch)))
        cx = int(rng.integers(0, max(1, w - cw)))
        out[cy : cy + ch, cx : cx + cw] = 0.0

    if valid_hint is not None and float(rng.random()) < 0.50:
        # Mask out coarse border cells where View-2 trapezoid was invalid
        vh_up = cv2.resize(valid_hint.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
        if float(vh_up.mean()) > 0.35:
            out[~vh_up] = 0.0

    return out


# ---- Deterministic multi-rank Dataset ------------------------------------------------------------

def _worker_init_fn(worker_id: int) -> None:
    set_single_thread_env(128)


class CoarsePairDataset(Dataset):
    """Deterministic coarse pair stream over ShardPatchStore or StreamingMapStore.

    Each sample's RNG is uniquely keyed by `(seed, epoch, global_idx)` so 1-GPU and N-GPU DDP
    process the exact same synthetic sample sequence regardless of worker count.
    """

    def __init__(
        self,
        work_dir: str,
        storage_mode: str,
        split: str,
        phys_cfg: PhysicsConfig,
        arch_cfg: CaevlTrainConfig | MixVPRTrainConfig,
        seed: int,
        num_samples: int,
        epoch: int = 0,
        rank: int = 0,
        world_size: int = 1,
        fixed_val: bool = False,
        stage_mode: str = "vicregl",
    ) -> None:
        self.work_dir = os.path.abspath(work_dir)
        self.storage_mode = str(storage_mode)
        self.split = str(split)
        self.phys_cfg = phys_cfg
        self.arch_cfg = arch_cfg
        self.seed = int(seed)
        self.num_samples = max(1, int(num_samples))
        self._epoch_shared = mp.Value("i", int(epoch))
        self.rank = int(rank)
        self.world_size = max(1, int(world_size))
        self.fixed_val = bool(fixed_val)
        self.stage_mode = str(stage_mode)
        self.tile_px = int(arch_cfg.tile_px)

        self._store = None
        self._store_len: Optional[int] = None
        self._perm_cache: Dict[Tuple[int, int, int], np.ndarray] = {}

        # Precompute rank-local slice of global indices [0 .. num_samples-1]
        self._global_indices = list(range(self.rank, self.num_samples, self.world_size))

    @property
    def epoch(self) -> int:
        return int(self._epoch_shared.value)

    @epoch.setter
    def epoch(self, value: int) -> None:
        self._epoch_shared.value = int(value)

    def _get_store(self):
        if self._store is None:
            handle = PreparedDataHandle.open(self.work_dir)
            self._store = handle.open_store(split=self.split, storage_mode=self.storage_mode)
            if len(self._store) == 0 and self.split == "val":
                self._store = handle.open_store(split="train", storage_mode=self.storage_mode)
            self._store_len = len(self._store)
        return self._store

    def __len__(self) -> int:
        return len(self._global_indices)

    def __getitem__(self, local_k: int) -> Tuple[torch.Tensor, ...]:
        store = self._get_store()
        n_store = max(1, len(store))
        g_idx = int(self._global_indices[local_k])
        ep = 0 if self.fixed_val else int(self.epoch)

        ss = np.random.SeedSequence([self.seed, ep, g_idx, 101 if self.fixed_val else 17])
        rng = np.random.default_rng(ss)

        # Deterministic permutation of raw patches per epoch cycle (cached per worker)
        cycle = g_idx // n_store
        pos_in_cycle = g_idx % n_store
        if self.fixed_val:
            sample_idx = g_idx % n_store
        else:
            p_key = (ep, cycle, n_store)
            perm = self._perm_cache.get(p_key)
            if perm is None:
                if len(self._perm_cache) >= 4:
                    self._perm_cache.clear()
                perm_rng = np.random.default_rng(np.random.SeedSequence([self.seed, ep, cycle, 7919]))
                perm = perm_rng.permutation(n_store)
                self._perm_cache[p_key] = perm
            sample_idx = int(perm[pos_in_cycle])

        raw = store.get_sample(sample_idx)
        if self.stage_mode == "ae":
            sat_edge_v1, valid_hint = generate_coarse_ae_sample(
                raw,
                phys_cfg=self.phys_cfg,
                caevl_cfg=self.arch_cfg,
                rng=rng,
                tile_px=self.tile_px,
            )
            e1 = torch.from_numpy(np.ascontiguousarray(sat_edge_v1, dtype=np.float32))[None]
            noisy = _corrupt_edge_for_ae(sat_edge_v1, rng, valid_hint=valid_hint)
            noisy_t = torch.from_numpy(np.ascontiguousarray(noisy, dtype=np.float32))[None]
            return noisy_t, e1

        pair = generate_coarse_pair(
            raw,
            phys_cfg=self.phys_cfg,
            caevl_cfg=self.arch_cfg,
            rng=rng,
            tile_px=self.tile_px,
        )

        e1 = torch.from_numpy(np.ascontiguousarray(pair.sat_edge_v1, dtype=np.float32))[None]
        e2 = torch.from_numpy(np.ascontiguousarray(pair.query_edge_v2, dtype=np.float32))[None]
        loc2 = torch.from_numpy(np.ascontiguousarray(pair.loc_map_8x8.reshape(-1, 2), dtype=np.float32))
        val2 = torch.from_numpy(np.ascontiguousarray(pair.valid_8x8_clean.reshape(-1), dtype=bool))
        return e1, e2, loc2, val2


# ---- Export & Query-Mean Generation --------------------------------------------------------------

def _export_production_and_query_mean(
    enc: nn.Module,
    arch: str,
    run_dir: Path,
    work_dir: str,
    storage_mode: str,
    cfg: RunConfig,
    arch_cfg: CaevlTrainConfig | MixVPRTrainConfig,
    meta: Dict[str, Any],
    device: torch.device,
    ckpt_mgr: Optional[DriveCheckpointManager] = None,
) -> Tuple[Path, Path]:
    """Export production weights_only=True encoder checkpoint + verified validation query_mean.json."""
    raw_enc = enc.module if isinstance(enc, DDP) else enc
    raw_enc.eval()

    enc_tag = "caevl" if arch == "cnn" else "mixvpr"
    export_dir = run_dir / "exports"
    export_dir.mkdir(parents=True, exist_ok=True)
    export_pt = export_dir / f"{enc_tag}.pt"
    qmean_json = export_dir / f"{enc_tag}_query_mean.json"

    export_payload = {
        "config": raw_enc.config(),
        "encoder": {k: v.detach().cpu() for k, v in raw_enc.state_dict().items()},
        "meta": dict(meta),
    }
    weights_sha = atomic_torch_save(export_payload, export_pt)

    # Round-trip verification with production sd.caevl.load_encoder (weights_only=True, strict=True)
    loaded_enc, _ = sd_load_encoder(str(export_pt), device)
    loaded_enc.eval()

    # Compute query_mean.json from validation query previews using production query Canny (30, 90) + blur 1.0
    handle = PreparedDataHandle.open(work_dir)
    val_store = handle.open_store(split="val", storage_mode=storage_mode)
    if len(val_store) == 0:
        val_store = handle.open_store(split="train", storage_mode=storage_mode)

    prod_q_cfg = copy.deepcopy(arch_cfg)
    prod_q_cfg.canny_query_low_range = (30, 30)
    prod_q_cfg.canny_query_high_range = (90, 90)
    prod_q_cfg.query_blur_range = (1.0, 1.0)

    n_q = max(1, min(int(arch_cfg.val_samples), max(len(val_store), 16)))
    n_q = min(n_q, 512)
    batch_edges: List[np.ndarray] = []
    descs: List[np.ndarray] = []

    with torch.inference_mode():
        for i in range(n_q):
            rng_q = np.random.default_rng(np.random.SeedSequence([int(cfg.seed), 54321, i]))
            raw_s = val_store.get_sample(i % len(val_store))
            pair = generate_coarse_pair(
                raw_s,
                phys_cfg=cfg.physics,
                caevl_cfg=prod_q_cfg,
                rng=rng_q,
                tile_px=int(arch_cfg.tile_px),
            )
            batch_edges.append(pair.query_edge_v2)
            if len(batch_edges) >= 32 or i == n_q - 1:
                x = torch.from_numpy(np.stack(batch_edges, axis=0))[:, None].to(device=device, dtype=torch.float32)
                d = loaded_enc(x).float()
                d = F.normalize(d, dim=1)
                descs.append(d.cpu().numpy())
                batch_edges.clear()

    all_d = np.concatenate(descs, axis=0).astype(np.float32)
    mu = all_d.mean(axis=0).astype(np.float32)
    qmean_doc = {
        "encoder": enc_tag,
        "weights_sha256": weights_sha,
        "dim": int(mu.shape[0]),
        "mean": [float(v) for v in mu.tolist()],
        "n_samples": int(all_d.shape[0]),
        "weights": str(export_pt),
        "utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
    }
    atomic_write_json(qmean_json, qmean_doc)

    # Verify round-trip via production sd.centring.load_thermal_mean with strict SHA-256 check
    mu_chk = sd_centring.load_thermal_mean(
        str(qmean_json),
        dim=int(mu.shape[0]),
        encoder=enc_tag,
        weights_path=str(export_pt),
        require_sha_match=True,
    )
    if mu_chk.shape != mu.shape or not np.allclose(mu_chk, mu, atol=1e-5):
        raise RuntimeError("query_mean.json round-trip verification failed")

    # Push both production export and query_mean.json immediately to Google Drive
    if ckpt_mgr is not None and ckpt_mgr.drive_enabled:
        ckpt_mgr.upload_file_now(
            export_pt,
            f"exports/{export_pt.name}",
            priority=DriveCheckpointManager.PRIORITY_BEST,
            upload_sha_sidecar=True,
            coalesce=False,
        )
        ckpt_mgr.upload_file_now(
            qmean_json,
            f"exports/{qmean_json.name}",
            priority=DriveCheckpointManager.PRIORITY_BEST,
            upload_sha_sidecar=False,
            coalesce=False,
        )

    return export_pt, qmean_json


# ---- Validation routines -------------------------------------------------------------------------

@torch.no_grad()
def _validate_ae(
    model: nn.Module,
    perc_loss: nn.Module,
    perceptual_beta: float,
    val_dl: DataLoader,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
) -> Dict[str, float]:
    model.eval()
    tot_loss, tot_mse, tot_perc, n_samples = 0.0, 0.0, 0.0, 0.0
    for noisy, target in val_dl:
        noisy = noisy.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        bs = float(noisy.shape[0])
        with _amp_context(amp_enabled, amp_dtype, device):
            rec = model(noisy)
            l_mse = F.mse_loss(rec.float(), target.float())
            l_perc = perc_loss(target.float(), rec.float()) if perceptual_beta > 0 else l_mse.new_zeros(())
            loss = l_mse + float(perceptual_beta) * l_perc
        tot_loss += float(loss.item()) * bs
        tot_mse += float(l_mse.item()) * bs
        tot_perc += float(l_perc.item()) * bs
        n_samples += bs
    tot_loss, tot_mse, tot_perc, n_samples = _all_reduce_sum([tot_loss, tot_mse, tot_perc, n_samples], device)
    denom = max(1.0, n_samples)
    return {
        "val_loss": tot_loss / denom,
        "val_mse": tot_mse / denom,
        "val_perc": tot_perc / denom,
        "val_n": int(round(n_samples)),
    }


@torch.no_grad()
def _validate_vicregl(
    model: nn.Module,
    val_dl: DataLoader,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
) -> Dict[str, float]:
    model.eval()
    tot_loss, tot_g, tot_l, tot_cos, n_samples = 0.0, 0.0, 0.0, 0.0, 0.0
    raw = model.module if isinstance(model, DDP) else model
    for e1, e2, loc2, val2 in val_dl:
        e1 = e1.to(device, non_blocking=True)
        e2 = e2.to(device, non_blocking=True)
        loc2 = loc2.to(device, non_blocking=True)
        val2 = val2.to(device, non_blocking=True)
        bs = float(e1.shape[0])
        with _amp_context(amp_enabled, amp_dtype, device):
            loss, lg, ll = model(e1, e2, loc2, val2)
            d1 = F.normalize(raw.enc(e1).float(), dim=1)
            d2 = F.normalize(raw.enc(e2).float(), dim=1)
            cos = (d1 * d2).sum(dim=1).mean()
        tot_loss += float(loss.item()) * bs
        tot_g += float(lg.item()) * bs
        tot_l += float(ll.item()) * bs
        tot_cos += float(cos.item()) * bs
        n_samples += bs
    tot_loss, tot_g, tot_l, tot_cos, n_samples = _all_reduce_sum(
        [tot_loss, tot_g, tot_l, tot_cos, n_samples], device
    )
    denom = max(1.0, n_samples)
    return {
        "val_loss": tot_loss / denom,
        "val_global": tot_g / denom,
        "val_local": tot_l / denom,
        "val_pos_cos": tot_cos / denom,
        "val_n": int(round(n_samples)),
    }


# ---- Stage runner --------------------------------------------------------------------------------

def _run_stage(
    stage_name: str,
    enc: nn.Module,
    args: argparse.Namespace,
    cfg: RunConfig,
    arch_cfg: CaevlTrainConfig | MixVPRTrainConfig,
    storage_mode: str,
    run_dir: Path,
    device: torch.device,
    rank: int,
    world_size: int,
    ckpt_mgr: Optional[DriveCheckpointManager],
    hb: Optional[NodeHeartbeatAgent],
    resume_state: Optional[Dict[str, Any]],
    global_step_offset: int = 0,
    global_seen_offset: int = 0,
) -> Tuple[nn.Module, bool, Dict[str, Any]]:
    """Run Stage 1 ('ae') or Stage 2 ('vicregl'). Returns (unwrapped_enc, drained, stage_summary)."""
    amp_enabled, amp_dtype, use_scaler = _resolve_amp(arch_cfg.amp_dtype, device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    if stage_name == "ae":
        if args.arch == "cnn":
            assert isinstance(arch_cfg, CaevlTrainConfig)
            dec: nn.Module = CaevlDecoder(
                latent=int(arch_cfg.latent_dim),
                width=int(arch_cfg.width),
                size=int(arch_cfg.tile_px),
            )
        else:
            assert isinstance(arch_cfg, MixVPRTrainConfig)
            dec = MixVPRDecoder(
                out_channels=int(arch_cfg.out_channels),
                out_rows=int(arch_cfg.out_rows),
                in_channels=1024,
                size=int(arch_cfg.tile_px),
            )
        model: nn.Module = DenoisingAEWrapper(enc, dec).to(device)
        perc_loss, perc_kind = _build_perceptual_loss(arch_cfg.dinov2_local_path, bool(args.perceptual))
        perc_loss = perc_loss.to(device).eval()
        epochs = int(arch_cfg.stage1_epochs)
        batch_size = int(arch_cfg.batch_size_ae)
        base_lr = float(arch_cfg.lr_ae)
        if rank == 0:
            print(f"[train_coarse] Stage 1 (ae) perceptual={perc_kind} beta={arch_cfg.perceptual_beta}", flush=True)
    else:
        model = VICRegLWrapper(
            enc,
            tile_px=int(arch_cfg.tile_px),
            alpha_global=float(arch_cfg.alpha_global),
            global_proj_dim=int(arch_cfg.global_proj_dim),
            local_proj_dim=int(arch_cfg.local_proj_dim),
            k_loc=20,
            k_feat=20,
        ).to(device)
        perc_loss = None
        epochs = int(arch_cfg.stage2_epochs)
        batch_size = int(arch_cfg.batch_size_vicregl)
        base_lr = float(arch_cfg.lr_vicregl)

    if world_size > 1:
        ddp_kw: Dict[str, Any] = {"find_unused_parameters": False}
        if device.type == "cuda":
            ddp_kw["device_ids"] = [device.index]
        model = DDP(model, **ddp_kw)

    raw_model = model.module if isinstance(model, DDP) else model
    param_groups = _build_adamw_param_groups(
        [raw_model],
        lr=base_lr,
        weight_decay=float(arch_cfg.weight_decay),
        exclude_bias_norm=bool(arch_cfg.exclude_bias_norm_wd),
    )
    opt = torch.optim.AdamW(param_groups, lr=base_lr)

    # Compute exact epoch/step geometry
    per_rank_samples = max(batch_size, int(math.ceil(int(arch_cfg.samples_per_epoch) / float(world_size))))
    steps_per_epoch = max(1, per_rank_samples // batch_size)
    total_steps = epochs * steps_per_epoch
    if args.max_steps is not None and int(args.max_steps) > 0:
        total_steps = min(total_steps, int(args.max_steps))
    warmup_steps = int(arch_cfg.warmup_epochs) * steps_per_epoch
    if args.max_steps is not None and int(args.max_steps) > 0:
        warmup_steps = min(warmup_steps, max(0, total_steps // 4))

    start_epoch = 0
    step = 0
    seen = 0
    global_step = int(global_step_offset)
    global_seen = int(global_seen_offset)
    best_val = math.inf
    best_enc_sd: Optional[Dict[str, torch.Tensor]] = None
    resume_skip_in_epoch = 0

    if resume_state is not None and resume_state.get("stage") == stage_name:
        if "encoder" in resume_state:
            raw_model.enc.load_state_dict(resume_state["encoder"], strict=True)
        if stage_name == "ae" and "decoder" in resume_state:
            raw_model.dec.load_state_dict(resume_state["decoder"], strict=True)
        if stage_name == "vicregl" and "projectors" in resume_state:
            raw_model.glob_proj.load_state_dict(resume_state["projectors"]["glob"], strict=True)
            raw_model.loc_proj.load_state_dict(resume_state["projectors"]["loc"], strict=True)
        if "opt" in resume_state:
            try:
                opt.load_state_dict(resume_state["opt"])
            except ValueError:
                pass
        if "scaler" in resume_state and use_scaler:
            try:
                scaler.load_state_dict(resume_state["scaler"])
            except Exception:
                pass
        step = int(resume_state.get("stage_step", resume_state.get("step", 0)))
        seen = int(resume_state.get("stage_seen", resume_state.get("seen", 0)))
        global_step = int(resume_state.get("step", step))
        global_seen = int(resume_state.get("seen", seen))
        start_epoch = int(resume_state.get("epoch", 0))
        resume_skip_in_epoch = int(resume_state.get("batch_in_epoch", 0))
        best_val = float(resume_state.get("best_val", math.inf))
        _restore_rng_state(resume_state.get("rng_state"))
        if rank == 0:
            print(
                f"[train_coarse] resumed stage={stage_name} at epoch={start_epoch} stage_step={step} "
                f"global_step={global_step} seen={global_seen} best_val={best_val:.4f}",
                flush=True,
            )

    # Validation DataLoader (`drop_last=False` guaranteed!)
    val_ds = CoarsePairDataset(
        work_dir=args.work_dir,
        storage_mode=storage_mode,
        split="val",
        phys_cfg=cfg.physics,
        arch_cfg=arch_cfg,
        seed=int(cfg.seed) + 99991,
        num_samples=int(arch_cfg.val_samples),
        epoch=0,
        rank=rank,
        world_size=world_size,
        fixed_val=True,
        stage_mode=stage_name,
    )
    num_workers = int(arch_cfg.num_workers)
    val_workers = min(4, num_workers)
    val_dl = DataLoader(
        val_ds,
        batch_size=max(1, min(batch_size, max(1, len(val_ds)))),
        shuffle=False,
        num_workers=val_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
        worker_init_fn=_worker_init_fn if val_workers > 0 else None,
        prefetch_factor=2 if val_workers > 0 else None,
        persistent_workers=False,
    )
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

    metrics_path = run_dir / "metrics.jsonl"
    poll_every = max(1, int(cfg.monitor.poll_control_every_steps))
    save_every = max(1, int(cfg.checkpoint.save_every_steps))
    milestone_every = max(1, int(cfg.checkpoint.milestone_every_steps))
    val_every_ep = max(1, int(arch_cfg.val_every_epochs))
    enc_tag = "caevl" if args.arch == "cnn" else "mixvpr"

    def _build_ckpt_payload(ep_i: int, batch_in_ep: int) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "arch": args.arch,
            "stage": stage_name,
            "config": raw_model.enc.config(),
            "encoder": {k: v.detach().cpu() for k, v in raw_model.enc.state_dict().items()},
            "opt": opt.state_dict(),
            "sched": {"step": step, "total_steps": total_steps, "warmup_steps": warmup_steps, "base_lr": base_lr},
            "scaler": scaler.state_dict() if use_scaler else None,
            "epoch": int(ep_i),
            "batch_in_epoch": int(batch_in_ep),
            "step": int(global_step),
            "seen": int(global_seen),
            "stage_step": int(step),
            "stage_seen": int(seen),
            "best_val": float(best_val),
            "rng_state": _capture_rng_state(),
            "config_sha256": config_sha256(cfg),
        }
        if stage_name == "ae":
            payload["decoder"] = {k: v.detach().cpu() for k, v in raw_model.dec.state_dict().items()}
        else:
            payload["projectors"] = {
                "glob": {k: v.detach().cpu() for k, v in raw_model.glob_proj.state_dict().items()},
                "loc": {k: v.detach().cpu() for k, v in raw_model.loc_proj.state_dict().items()},
            }
        return payload

    if rank == 0 and hb is not None:
        hb.update_metrics(
            stage=stage_name,
            step=global_step,
            seen=global_seen,
            total_steps=int(global_step_offset) + total_steps,
            status="RUNNING",
        )

    drained = False
    last_val_metrics: Dict[str, float] = {}
    t_window = time.monotonic()
    seen_window = 0

    tr_ds = CoarsePairDataset(
        work_dir=args.work_dir,
        storage_mode=storage_mode,
        split="train",
        phys_cfg=cfg.physics,
        arch_cfg=arch_cfg,
        seed=int(cfg.seed),
        num_samples=int(arch_cfg.samples_per_epoch),
        epoch=start_epoch,
        rank=rank,
        world_size=world_size,
        fixed_val=False,
        stage_mode=stage_name,
    )
    tr_dl = DataLoader(
        tr_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=(len(tr_ds) >= batch_size),
        worker_init_fn=_worker_init_fn if num_workers > 0 else None,
        prefetch_factor=2 if num_workers > 0 else None,
        persistent_workers=(num_workers > 0),
    )

    for ep in range(start_epoch, epochs):
        if step >= total_steps:
            break
        tr_ds.epoch = ep

        model.train()
        _enforce_frozen_eval(raw_model.enc)

        for b_idx, batch in enumerate(tr_dl):
            if ep == start_epoch and b_idx < resume_skip_in_epoch:
                continue
            if step >= total_steps:
                break

            cur_lr = _cosine_warmup_lr(step, total_steps, base_lr, warmup_steps)
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            opt.zero_grad(set_to_none=True)
            if stage_name == "ae":
                noisy, target = batch
                noisy = noisy.to(device, non_blocking=True)
                target = target.to(device, non_blocking=True)
                bs_local = int(noisy.shape[0])
                with _amp_context(amp_enabled, amp_dtype, device):
                    rec = model(noisy)
                    l_mse = F.mse_loss(rec.float(), target.float())
                    assert perc_loss is not None
                    l_perc = (
                        perc_loss(target.float(), rec.float())
                        if float(arch_cfg.perceptual_beta) > 0.0
                        else l_mse.new_zeros(())
                    )
                    loss = l_mse + float(arch_cfg.perceptual_beta) * l_perc
                extra_train = {"mse": float(l_mse.detach().item()), "perc": float(l_perc.detach().item())}
            else:
                e1, e2, loc2, val2 = batch
                e1 = e1.to(device, non_blocking=True)
                e2 = e2.to(device, non_blocking=True)
                loc2 = loc2.to(device, non_blocking=True)
                val2 = val2.to(device, non_blocking=True)
                bs_local = int(e1.shape[0])
                with _amp_context(amp_enabled, amp_dtype, device):
                    loss, lg, ll = model(e1, e2, loc2, val2)
                extra_train = {"global": float(lg.item()), "local": float(ll.item())}

            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at stage={stage_name} epoch={ep} step={step}")

            scaler.scale(loss).backward()
            if float(arch_cfg.grad_clip) > 0.0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in raw_model.parameters() if p.requires_grad],
                    float(arch_cfg.grad_clip),
                )
            scaler.step(opt)
            scaler.update()

            step += 1
            global_step += 1
            global_bs = bs_local * world_size
            seen += global_bs
            global_seen += global_bs
            seen_window += global_bs

            loss_val = float(loss.detach().item())
            dt = max(1e-6, time.monotonic() - t_window)
            sps = seen_window / dt

            if rank == 0 and (step == 1 or step % 10 == 0 or step == total_steps):
                rec = {
                    "event": "train",
                    "arch": args.arch,
                    "stage": stage_name,
                    "epoch": ep,
                    "step": global_step,
                    "stage_step": step,
                    "seen": global_seen,
                    "lr": cur_lr,
                    "loss": loss_val,
                    "samples_per_s": round(sps, 2),
                    **extra_train,
                }
                _append_jsonl(metrics_path, rec)
                print(json.dumps(rec), flush=True)
                t_window = time.monotonic()
                seen_window = 0

            if rank == 0 and hb is not None:
                hb.update_metrics(
                    stage=stage_name,
                    step=global_step,
                    seen=global_seen,
                    total_steps=int(global_step_offset) + total_steps,
                    samples_per_s=round(sps, 2),
                    loss=loss_val,
                )

            # Periodic checkpointing & 5%-increment production milestone exports (p05..p100)
            _ms_step_map = {
                max(1, int(round(_pct * total_steps / 100.0))): f"p{_pct:02d}"
                for _pct in range(5, 105, 5)
            }
            _is_5pct = step in _ms_step_map
            if rank == 0 and ckpt_mgr is not None and _is_5pct and stage_name == "vicregl":
                _ms_tag = _ms_step_map[step]
                _ms_path = run_dir / "exports" / f"{enc_tag}_{_ms_tag}.pt"
                _ms_path.parent.mkdir(parents=True, exist_ok=True)
                atomic_torch_save(
                    {
                        "config": raw_model.enc.config(),
                        "encoder": {k: v.detach().cpu() for k, v in raw_model.enc.state_dict().items()},
                        "meta": {
                            "arch": args.arch,
                            "stage": stage_name,
                            "milestone": _ms_tag,
                            "epoch": ep + 1,
                            "step": global_step,
                            "seen": global_seen,
                            "config_sha256": config_sha256(cfg),
                        },
                    },
                    _ms_path,
                )
                if ckpt_mgr.drive_enabled:
                    ckpt_mgr.upload_file_now(
                        _ms_path,
                        f"exports/{_ms_path.name}",
                        priority=DriveCheckpointManager.PRIORITY_MILESTONE,
                        upload_sha_sidecar=True,
                        coalesce=False,
                    )
                print(f"[train_coarse] exported 5%-milestone {_ms_tag} -> {_ms_path}", flush=True)

            if rank == 0 and ckpt_mgr is not None and (
                _is_5pct or global_step % save_every == 0 or global_step % milestone_every == 0
            ):
                is_ms = (_is_5pct or (global_step % milestone_every == 0))
                info = ckpt_mgr.save_checkpoint(
                    _build_ckpt_payload(ep, b_idx + 1),
                    step=global_step,
                    seen=global_seen,
                    is_milestone=is_ms,
                    metrics={"loss": loss_val, "best_val": best_val},
                    extra_meta={"stage": stage_name, "arch": args.arch},
                )
                if hb is not None:
                    hb.update_metrics(last_ckpt=info["ckpt_file"])

            # Graceful drain / preemption check (broadcast across DDP ranks!)
            drain_reason: Optional[str] = None
            if rank == 0 and hb is not None:
                drain_reason = hb.should_drain(check_remote=(global_step % poll_every == 0))
            if _broadcast_flag(drain_reason is not None, device):
                drained = True
                if rank == 0:
                    print(
                        f"[train_coarse] drain signal received ({drain_reason}) at stage={stage_name} step={global_step}; "
                        "saving emergency checkpoint...",
                        flush=True,
                    )
                    if ckpt_mgr is not None:
                        info = ckpt_mgr.save_checkpoint(
                            _build_ckpt_payload(ep, b_idx + 1),
                            step=global_step,
                            seen=global_seen,
                            metrics={"loss": loss_val, "best_val": best_val},
                            extra_meta={"stage": stage_name, "arch": args.arch, "drain_reason": drain_reason},
                        )
                        if metrics_path.is_file():
                            ckpt_mgr.upload_file_now(
                                metrics_path, "metrics.jsonl", priority=DriveCheckpointManager.PRIORITY_META
                            )
                        if hb is not None:
                            hb.update_metrics(last_ckpt=info["ckpt_file"], status="DRAINING")
                break

        if drained:
            break

        # Validation at epoch boundary or final capped step
        should_val = ((ep + 1) % val_every_ep == 0) or (ep + 1 == epochs) or (step >= total_steps)
        if should_val:
            if stage_name == "ae":
                assert perc_loss is not None
                val_m = _validate_ae(
                    model, perc_loss, float(arch_cfg.perceptual_beta), val_dl, device, amp_enabled, amp_dtype
                )
            else:
                val_m = _validate_vicregl(model, val_dl, device, amp_enabled, amp_dtype)
            last_val_metrics = val_m
            is_best = float(val_m["val_loss"]) < best_val
            if is_best:
                best_val = float(val_m["val_loss"])
                best_enc_sd = {k: v.detach().cpu().clone() for k, v in raw_model.enc.state_dict().items()}

            if rank == 0:
                v_rec = {
                    "event": "val",
                    "arch": args.arch,
                    "stage": stage_name,
                    "epoch": ep,
                    "step": global_step,
                    "stage_step": step,
                    "seen": global_seen,
                    "is_best": is_best,
                    "best_val": best_val,
                    **val_m,
                }
                _append_jsonl(metrics_path, v_rec)
                print(json.dumps(v_rec), flush=True)
                if hb is not None:
                    hb.update_metrics(val_score=-best_val)
                if ckpt_mgr is not None:
                    export_payload = None
                    export_name = None
                    if is_best:
                        export_payload = {
                            "config": raw_model.enc.config(),
                            "encoder": {k: v.detach().cpu() for k, v in raw_model.enc.state_dict().items()},
                            "meta": {
                                "arch": args.arch,
                                "stage": stage_name,
                                "epoch": ep,
                                "step": global_step,
                                "seen": global_seen,
                                "best_val": best_val,
                                "config_sha256": config_sha256(cfg),
                            },
                        }
                        export_name = f"exports/{enc_tag}.pt" if stage_name == "vicregl" else f"exports/{enc_tag}_ae.pt"
                    info = ckpt_mgr.save_checkpoint(
                        _build_ckpt_payload(ep + 1, 0),
                        step=global_step,
                        seen=global_seen,
                        is_best=is_best,
                        export_payload=export_payload,
                        export_name=export_name,
                        metrics=val_m,
                        extra_meta={"stage": stage_name, "arch": args.arch},
                    )
                    if hb is not None:
                        hb.update_metrics(last_ckpt=info["ckpt_file"])

            # (5%-increment p05..p100 production milestones are exported & uploaded inside the step loop above.)

    # Restore best weights from this stage for handoff to next stage or final export
    if best_enc_sd is not None and not drained:
        raw_model.enc.load_state_dict(best_enc_sd, strict=True)

    return raw_model.enc, drained, {
        "stage": stage_name,
        "step": global_step,
        "seen": global_seen,
        "best_val": best_val,
        "last_val": last_val_metrics,
    }


# ---- CLI & Main ----------------------------------------------------------------------------------

def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Unified CAEVL CNN & MixVPR coarse retrieval trainer (Stage 1 AE + Stage 2 VICRegL)."
    )
    ap.add_argument("--work-dir", required=True, help="Prepared data directory containing prepared_manifest.json")
    ap.add_argument("--run-dir", required=True, help="Output directory for checkpoints, logs, and production exports")
    ap.add_argument("--arch", choices=("cnn", "mixvpr"), default="cnn", help="Coarse encoder architecture")
    ap.add_argument("--config", default=None, help="Optional TOML configuration file")
    ap.add_argument("--preset", default=None, help="Optional hardware preset override")
    ap.add_argument(
        "--stage",
        choices=("ae", "vicregl", "both"),
        default="both",
        help="Training stage to run: 'ae', 'vicregl', or 'both' (default)",
    )
    ap.add_argument("--init", default=None, help="Optional encoder checkpoint to initialize from (e.g. AE export)")
    ap.add_argument("--resume", action="store_true", help="Resume from latest local/Drive checkpoint in --run-dir")
    ap.add_argument("--drive-remote", default=None, help="Override rclone Google Drive remote path")
    ap.add_argument("--no-drive", action="store_true", help="Disable all Google Drive synchronization")
    ap.add_argument("--node-id", default=None, help="Explicit cluster node identifier")
    ap.add_argument("--takeover-stale", action="store_true", help="Allow taking over expired track leases")
    ap.add_argument("--max-steps", type=int, default=None, help="Cap optimizer steps per stage (for budgeted/smoke runs)")
    ap.add_argument("--epochs-ae", type=int, default=None, help="Override Stage-1 AE epochs")
    ap.add_argument("--epochs-vicregl", type=int, default=None, help="Override Stage-2 VICRegL epochs")
    ap.add_argument("--batch-size", type=int, default=None, help="Override batch size for both stages")
    ap.add_argument("--seed", type=int, default=None, help="Override random seed")
    ap.add_argument("--perceptual", action="store_true", help="Attempt local DINOv2 perceptual loss if cached")
    ap.add_argument("--modal", action="store_true", help="Run this training job on a Modal GPU function")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_argparser().parse_args(argv)
    if args.modal:
        from fine_tuning.modal_app import dispatch_remote

        raw_argv = list(sys.argv[1:] if argv is None else argv)
        return dispatch_remote("coarse", raw_argv)
    rank, _local_rank, world_size, device = _init_distributed()

    cli_overrides: Dict[str, Any] = {}
    if args.preset is not None:
        cli_overrides["preset"] = args.preset
    if args.seed is not None:
        cli_overrides["seed"] = int(args.seed)
    if args.no_drive:
        cli_overrides["checkpoint.drive_enabled"] = False
        cli_overrides["monitor.sync_heartbeat_to_drive"] = False
    if args.drive_remote is not None:
        cli_overrides["checkpoint.drive_remote"] = args.drive_remote

    cfg, geo_cfg = load_toml_config(args.config, cli_overrides=cli_overrides)
    set_single_thread_env(cfg.data_prep.gdal_cache_mb)
    _seed_everything(int(cfg.seed) + rank)

    arch_cfg: CaevlTrainConfig | MixVPRTrainConfig = cfg.caevl if args.arch == "cnn" else cfg.mixvpr
    if args.epochs_ae is not None:
        arch_cfg.stage1_epochs = int(args.epochs_ae)
    if args.epochs_vicregl is not None:
        arch_cfg.stage2_epochs = int(args.epochs_vicregl)
    if args.batch_size is not None:
        arch_cfg.batch_size_ae = int(args.batch_size)
        arch_cfg.batch_size_vicregl = int(args.batch_size)

    handle = PreparedDataHandle.open(args.work_dir)
    storage_mode = str(handle.manifest.get("storage_mode", cfg.data_prep.storage_mode))
    if storage_mode == "shard_cache" and not handle.manifest.get("shards_manifest_path"):
        storage_mode = "streaming"

    run_dir = Path(os.path.abspath(os.path.expanduser(args.run_dir)))
    run_dir.mkdir(parents=True, exist_ok=True)
    track_name = f"coarse_{args.arch}"

    drive_enabled = bool(cfg.checkpoint.drive_enabled) and not bool(args.no_drive)
    drive_remote = None if not drive_enabled else (args.drive_remote or cfg.checkpoint.drive_remote)
    sync_hb = bool(cfg.monitor.sync_heartbeat_to_drive) and drive_enabled

    ckpt_mgr: Optional[DriveCheckpointManager] = None
    hb: Optional[NodeHeartbeatAgent] = None

    try:
        if rank == 0:
            ckpt_mgr = DriveCheckpointManager(
                run_dir=run_dir,
                drive_remote=drive_remote,
                drive_enabled=drive_enabled,
                keep_last_n=int(cfg.checkpoint.keep_last_n),
                drain_timeout_s=float(cfg.checkpoint.drain_timeout_s),
                max_retries=int(cfg.checkpoint.max_retries),
            )
            hb = NodeHeartbeatAgent(
                run_dir=run_dir,
                node_id=args.node_id,
                drive_remote=drive_remote,
                drive_enabled=sync_hb,
                track=track_name,
                stage=args.stage,
                heartbeat_interval_s=float(cfg.monitor.heartbeat_interval_s),
                lease_ttl_s=float(cfg.monitor.lease_ttl_s),
                install_signals=True,
            )
            if not hb.acquire_lease(track=track_name, takeover_stale=bool(args.takeover_stale)):
                raise RuntimeError(f"Track lease {track_name!r} is actively held by another node.")
            hb.start_background_heartbeat()

            manifest = build_frozen_manifest(cfg, geo_cfg, toml_path=args.config)
            manifest["arch"] = args.arch
            manifest["stage"] = args.stage
            manifest["storage_mode"] = storage_mode
            manifest_path = run_dir / "manifest.json"
            atomic_write_json(manifest_path, manifest)
            if ckpt_mgr.drive_enabled:
                ckpt_mgr.upload_file_now(
                    manifest_path, "manifest.json", priority=DriveCheckpointManager.PRIORITY_META
                )

        # Resolve optional resume checkpoint on rank 0 and broadcast
        resume_path_str: Optional[str] = None
        if args.resume:
            if rank == 0 and ckpt_mgr is not None:
                rp = ckpt_mgr.resolve_latest_checkpoint(prefer_drive=drive_enabled)
                resume_path_str = str(rp) if rp is not None else None
            resume_path_str = _broadcast_object(resume_path_str)

        resume_state: Optional[Dict[str, Any]] = None
        if resume_path_str is not None and os.path.isfile(resume_path_str):
            resume_state = torch.load(resume_path_str, map_location="cpu", weights_only=False)

        allow_download = (cfg.preset != "smoke_cpu")
        enc = _build_coarse_encoder(args.arch, arch_cfg, allow_download=allow_download)

        if args.init is not None and resume_state is None:
            init_p = os.path.abspath(os.path.expanduser(args.init))
            if not os.path.isfile(init_p):
                raise FileNotFoundError(f"--init checkpoint not found: {init_p}")
            ck = torch.load(init_p, map_location="cpu", weights_only=False)
            enc_sd = ck["encoder"] if isinstance(ck, dict) and "encoder" in ck else ck
            enc.load_state_dict(enc_sd, strict=True)
            if rank == 0:
                print(f"[train_coarse] initialized {args.arch} encoder from {init_p}", flush=True)

        stages_to_run = ["ae", "vicregl"] if args.stage == "both" else [args.stage]
        if resume_state is not None and resume_state.get("stage") in stages_to_run:
            idx_st = stages_to_run.index(resume_state["stage"])
            stages_to_run = stages_to_run[idx_st:]

        drained = False
        last_summary: Dict[str, Any] = {}
        global_step_offset = 0
        global_seen_offset = 0
        for st_name in stages_to_run:
            enc, drained, last_summary = _run_stage(
                stage_name=st_name,
                enc=enc,
                args=args,
                cfg=cfg,
                arch_cfg=arch_cfg,
                storage_mode=storage_mode,
                run_dir=run_dir,
                device=device,
                rank=rank,
                world_size=world_size,
                ckpt_mgr=ckpt_mgr,
                hb=hb,
                resume_state=resume_state,
                global_step_offset=global_step_offset,
                global_seen_offset=global_seen_offset,
            )
            global_step_offset = int(last_summary.get("step", global_step_offset))
            global_seen_offset = int(last_summary.get("seen", global_seen_offset))
            resume_state = None
            if drained:
                break

        if drained:
            if rank == 0:
                if ckpt_mgr is not None:
                    ckpt_mgr.flush_and_close()
                if hb is not None:
                    hb.release_lease(final_status="PREEMPTED")
            return 0

        # Final production export + verified query_mean.json on rank 0
        if rank == 0:
            export_pt, qmean_json = _export_production_and_query_mean(
                enc=enc,
                arch=args.arch,
                run_dir=run_dir,
                work_dir=args.work_dir,
                storage_mode=storage_mode,
                cfg=cfg,
                arch_cfg=arch_cfg,
                meta={
                    "arch": args.arch,
                    "stage": last_summary.get("stage", args.stage),
                    "step": int(last_summary.get("step", 0)),
                    "seen": int(last_summary.get("seen", 0)),
                    "best_val": float(last_summary.get("best_val", 0.0)),
                    "config_sha256": config_sha256(cfg),
                },
                device=device,
                ckpt_mgr=ckpt_mgr,
            )
            print(
                f"[train_coarse] exported production weights -> {export_pt} (sha256={sha256_file(export_pt)[:12]}) "
                f"and query_mean -> {qmean_json}",
                flush=True,
            )
            metrics_path = run_dir / "metrics.jsonl"
            if ckpt_mgr is not None:
                if metrics_path.is_file() and ckpt_mgr.drive_enabled:
                    ckpt_mgr.upload_file_now(
                        metrics_path, "metrics.jsonl", priority=DriveCheckpointManager.PRIORITY_META
                    )
                ckpt_mgr.flush_and_close()
            if hb is not None:
                hb.release_lease(final_status="COMPLETED")
        return 0

    except Exception as exc:
        if rank == 0:
            if hb is not None:
                hb.release_lease(final_status="FAILED", error=str(exc))
            if ckpt_mgr is not None:
                ckpt_mgr.flush_and_close()
        raise
    finally:
        _cleanup_distributed()


if __name__ == "__main__":
    raise SystemExit(main())
