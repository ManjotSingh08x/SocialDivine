#!/usr/bin/env python3
"""Stage 1 — Epipolar DISK local descriptor & keypoint adaptation trainer.

Fine-tunes the official Kornia DISK U-Net (`submission/code/sd/disklg/disk.py`) on 3D DEM
thermal-to-satellite pairs with zero extra inference overhead on edge hardware (native Kornia
checkpoint export `{"extractor": state_dict}`).

Key features:
  - Single-thread BLAS/OpenMP/OpenCV worker caps + single-GPU or `torchrun` DDP support.
  - Option A default `trainable_scope="path_up"` (freezes encoder `path_down` + bottleneck,
    adapts decoder `path_up`) or `trainable_scope="full"` (differential encoder/decoder LRs).
  - Frozen `copy.deepcopy(disk)` teacher for stable keypoint detection and heatmap MSE
    distillation (`det_distill_weight = 1.0`).
  - Spatial bucket batching (`512`, `640`, `768`) with tight sub-batch grouping (`< 10%` padding)
    to prevent `InstanceNorm2d` statistics distortion.
  - Exact 3D DEM dense bidirectional InfoNCE (`dense_3d_infonce_loss`) using per-pixel
    `corr_0to1` / `corr_1to0` correspondence maps, production `3 px` mask erosion,
    parabolic sub-pixel refinement + bilinear sampling on Pass-2 pairs, and strict cloud/strut
    visibility gating (`vis_pos0 & ~vis_occ0`).
  - Spatially held-out validation reporting `val_nn_prec6` and `val_mnn_inliers` across all
    4 altitude bands (`100-300`, `300-1000`, `1000-2000`, `2000-3000 m`).
  - Atomic checkpointing, Google Drive sync (`DriveCheckpointManager`), cluster heartbeat +
    lease management + graceful `should_drain()` exit 0 (`NodeHeartbeatAgent`).
"""
from __future__ import annotations

import os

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
import datetime as _dt
import json
import math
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

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_SUBMISSION_CODE = os.path.join(_REPO_ROOT, "submission", "code")
for _p in (_REPO_ROOT, _SUBMISSION_CODE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from sd.disklg import fill_invalid, refine_keypoints_parabolic  # noqa: E402
from sd.disklg.detector import heatmap_to_keypoints  # noqa: E402
from sd.disklg.disk import DISK  # noqa: E402

from fine_tuning.checkpoint_drive import (  # noqa: E402
    DriveCheckpointManager,
    atomic_torch_save,
    atomic_write_json,
    sha256_file,
)
from fine_tuning.cluster_monitor import NodeHeartbeatAgent  # noqa: E402
from fine_tuning.geo_config import build_frozen_manifest, load_toml_config  # noqa: E402
from fine_tuning.prepare_data import PreparedDataHandle, set_single_thread_env  # noqa: E402
from fine_tuning.settings import DiskTrainConfig, PhysicsConfig, RunConfig, config_sha256  # noqa: E402
from fine_tuning.sim_physics import FinePair, generate_fine_pair  # noqa: E402

ALTITUDE_BANDS: Tuple[Tuple[str, float, float], ...] = (
    ("100_300", 100.0, 300.0),
    ("300_1000", 300.0, 1000.0),
    ("1000_2000", 1000.0, 2000.0),
    ("2000_3000", 2000.0, 3000.0),
)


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
            from datetime import timedelta
            dist.init_process_group(backend=backend, timeout=timedelta(minutes=30))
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


def _cosine_warmup_scale(step: int, total_steps: int, warmup_steps: int) -> float:
    total = max(1, int(total_steps))
    wu = max(0, min(int(warmup_steps), total // 2))
    if wu > 0 and step < wu:
        return float(step + 1) / float(wu)
    denom = max(1, total - wu)
    prog = min(1.0, max(0.0, float(step - wu) / float(denom)))
    return 0.01 + 0.99 * 0.5 * (1.0 + math.cos(math.pi * prog))


def _append_jsonl(path: Path, record: Dict[str, Any]) -> None:
    rec = {"utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ"), **record}
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, default=str) + "\n")


def _erode_mask_np(mask: np.ndarray, margin_px: int) -> np.ndarray:
    if margin_px <= 0:
        return np.asarray(mask, dtype=bool)
    k = np.ones((2 * int(margin_px) + 1, 2 * int(margin_px) + 1), dtype=np.uint8)
    return cv2.erode(mask.astype(np.uint8), k, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0


# ---- DISK weight resolution & trainable scope ----------------------------------------------------

def resolve_disk_weights(spec: Optional[str], cfg: RunConfig) -> Optional[str]:
    """Resolve DISK initial weight checkpoint path (epipolar default with graceful local search)."""
    s = str(spec or cfg.disk.init_weights or "epipolar").strip()
    low = s.lower()
    if low in ("random", "none", "scratch"):
        return None

    # Explicit filesystem path
    if os.path.sep in s or s.endswith((".pt", ".pth")):
        p = os.path.abspath(os.path.expanduser(s))
        if not os.path.isfile(p):
            raise FileNotFoundError(f"DISK --init-weights file not found: {p}")
        return p

    torch_home = os.environ.get("TORCH_HOME", os.path.expanduser("~/.cache/torch"))
    sd_models = os.environ.get("SD_MODELS", "")
    filenames = (
        ("epipolar-save.pth", "depth-save.pth") if low == "epipolar" else ("depth-save.pth", "epipolar-save.pth")
    )
    roots = [
        os.path.join(cfg.models_dir, "disklg") if cfg.models_dir else "",
        cfg.models_dir or "",
        os.path.join(_REPO_ROOT, "submission", "models", "disklg"),
        os.path.join(sd_models, "disklg") if sd_models else "",
        os.path.join(torch_home, "hub", "checkpoints"),
    ]
    for fname in filenames:
        for r in roots:
            if not r:
                continue
            cand = os.path.join(os.path.expanduser(r), fname)
            if os.path.isfile(cand):
                return os.path.abspath(cand)
    return None


def _load_disk_model(weights_path: Optional[str], device: torch.device) -> Tuple[DISK, str]:
    if weights_path is not None:
        disk = DISK.from_pretrained(weights_path, device=device)
        return disk, sha256_file(weights_path)
    print(
        "[train_disk] WARNING: no pretrained DISK checkpoint found locally; initializing DISK U-Net randomly.",
        flush=True,
    )
    return DISK(desc_dim=128).to(device), "random_init"


def _configure_disk_scope(
    disk: DISK,
    trainable_scope: str,
    lr_decoder: float,
    lr_encoder: float,
    weight_decay: float,
) -> List[Dict[str, Any]]:
    """Configure Option A (`path_up`) or `full` differential-LR parameter groups."""
    scope = str(trainable_scope).strip().lower()
    if scope not in ("path_up", "full"):
        raise ValueError(f"Invalid trainable_scope {trainable_scope!r}; expected 'path_up' or 'full'")

    disk.requires_grad_(False)
    dec_modules: List[nn.Module] = [disk.unet.path_up]
    if hasattr(disk.unet, "path_out") and isinstance(disk.unet.path_out, nn.Module):
        dec_modules.append(disk.unet.path_out)

    for m in dec_modules:
        m.requires_grad_(True)

    enc_params: List[nn.Parameter] = []
    if scope == "full":
        disk.unet.path_down.requires_grad_(True)
        enc_params = [p for p in disk.unet.path_down.parameters() if p.requires_grad]

    dec_params = [p for m in dec_modules for p in m.parameters() if p.requires_grad]
    # Include any remaining trainable parameters safely
    accounted = {id(p) for p in enc_params} | {id(p) for p in dec_params}
    extra_dec = [p for p in disk.parameters() if p.requires_grad and id(p) not in accounted]
    dec_params.extend(extra_dec)

    groups: List[Dict[str, Any]] = []
    if enc_params:
        groups.append(
            {
                "name": "encoder_path_down",
                "params": enc_params,
                "lr": float(lr_encoder),
                "base_lr": float(lr_encoder),
                "weight_decay": float(weight_decay),
            }
        )
    if dec_params:
        groups.append(
            {
                "name": "decoder_path_up",
                "params": dec_params,
                "lr": float(lr_decoder),
                "base_lr": float(lr_decoder),
                "weight_decay": float(weight_decay),
            }
        )
    return groups


# ---- Spatial bucket batching (<10% padding) & DISK dense helpers ---------------------------------

def _to_rgb3_tensor(img: np.ndarray, mask: np.ndarray, device: torch.device) -> torch.Tensor:
    filled = fill_invalid(img, mask)
    t = torch.from_numpy(np.ascontiguousarray(filled, dtype=np.float32)).to(device, non_blocking=True)
    return t.unsqueeze(0).expand(3, -1, -1).contiguous()


def _group_spatial_buckets(
    tensors: Sequence[torch.Tensor],
    max_pad_ratio: float = 1.10,
    max_batch: int = 4,
) -> List[List[int]]:
    """Group `(3, H, W)` tensors so every padded sub-batch has `< 10%` padding and bounded VRAM."""
    n = len(tensors)
    if n == 0:
        return []
    dims = [(int(t.shape[-2]), int(t.shape[-1])) for t in tensors]
    order = sorted(range(n), key=lambda i: (dims[i][0] * dims[i][1], dims[i][0], dims[i][1]), reverse=True)
    groups: List[List[int]] = []
    for idx in order:
        h, w = dims[idx]
        placed = False
        for grp in groups:
            if max_batch > 0 and len(grp) >= max_batch:
                continue
            gh = max(h, max(dims[j][0] for j in grp))
            gw = max(w, max(dims[j][1] for j in grp))
            gh16 = ((gh + 15) // 16) * 16
            gw16 = ((gw + 15) // 16) * 16
            padded_area = float(gh16 * gw16)
            ok = True
            for j in grp + [idx]:
                real_area = float(max(1, dims[j][0] * dims[j][1]))
                if padded_area / real_area > float(max_pad_ratio):
                    ok = False
                    break
            if ok:
                grp.append(idx)
                placed = True
                break
        if not placed:
            groups.append([idx])
    return groups


def _forward_unet_bucketed(
    disk_or_ddp: nn.Module,
    tensors: Sequence[torch.Tensor],
    max_pad_ratio: float = 1.10,
) -> List[Dict[str, Any]]:
    """Run DISK U-Net over tightly bucketed sub-batches (`< 10%` padding) and crop back to exact sizes."""
    n = len(tensors)
    results: List[Optional[Dict[str, Any]]] = [None] * n
    groups = _group_spatial_buckets(tensors, max_pad_ratio=max_pad_ratio)

    for grp in groups:
        max_h = max(int(tensors[i].shape[-2]) for i in grp)
        max_w = max(int(tensors[i].shape[-1]) for i in grp)
        ph_tot = ((max_h + 15) // 16) * 16
        pw_tot = ((max_w + 15) // 16) * 16
        padded = []
        for i in grp:
            t = tensors[i]
            h, w = int(t.shape[-2]), int(t.shape[-1])
            pad_r = pw_tot - w
            pad_b = ph_tot - h
            if pad_r > 0 or pad_b > 0:
                t = F.pad(t, (0, pad_r, 0, pad_b), mode="constant", value=0.0)
            padded.append(t)
        xb = torch.stack(padded, dim=0)
        unet_out = disk_or_ddp(xb)
        desc_b = unet_out[:, :128]
        det_b = unet_out[:, 128:]
        for slot, orig_i in enumerate(grp):
            h, w = int(tensors[orig_i].shape[-2]), int(tensors[orig_i].shape[-1])
            results[orig_i] = {
                "det": det_b[slot : slot + 1, :, :h, :w],
                "desc": desc_b[slot : slot + 1, :, :h, :w],
                "hw": (h, w),
            }
    return [r for r in results if r is not None]


class _DiskUnetRunner(nn.Module):
    """Thin wrapper exposing `unet(x)` through `forward(x)` for seamless DDP wrapping."""

    def __init__(self, disk: DISK) -> None:
        super().__init__()
        self.disk = disk

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.disk.unet(x)


# ---- Exact 3D DEM correspondence sampling & Dense Bidirectional InfoNCE --------------------------

def _on_valid_torch(pts: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    h, w = int(mask.shape[0]), int(mask.shape[1])
    if pts.numel() == 0:
        return torch.zeros((0,), dtype=torch.bool, device=pts.device)
    xy = pts.round().long()
    ok = (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
    out = torch.zeros((pts.shape[0],), dtype=torch.bool, device=pts.device)
    if ok.any():
        out[ok] = mask[xy[ok, 1], xy[ok, 0]]
    return out


def sample_corr_map(
    corr_hw2: torch.Tensor,
    pts: torch.Tensor,
    max_corner_jump_px: float = 4.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Bilinearly sample exact 3D correspondence map `corr_hw2 (H, W, 2)` at `pts (N, 2)`.

    Returns `(proj (N, 2), valid (N,) bool)` where `valid` enforces all 4 bilinear corners are
    in-bounds, finite, and continuous (no interpolation across DEM occlusion discontinuities).
    """
    n = int(pts.shape[0])
    dev = pts.device
    if n == 0:
        return torch.zeros((0, 2), dtype=torch.float32, device=dev), torch.zeros((0,), dtype=torch.bool, device=dev)

    h, w = int(corr_hw2.shape[0]), int(corr_hw2.shape[1])
    x = pts[:, 0].float()
    y = pts[:, 1].float()
    in_bounds = (x >= 0.0) & (x <= float(w - 1)) & (y >= 0.0) & (y <= float(h - 1))

    x0 = x.floor().long().clamp(0, w - 1)
    y0 = y.floor().long().clamp(0, h - 1)
    x1 = (x0 + 1).clamp(0, w - 1)
    y1 = (y0 + 1).clamp(0, h - 1)
    wx = (x - x0.float()).clamp(0.0, 1.0).unsqueeze(-1)
    wy = (y - y0.float()).clamp(0.0, 1.0).unsqueeze(-1)

    c00 = corr_hw2[y0, x0]
    c01 = corr_hw2[y0, x1]
    c10 = corr_hw2[y1, x0]
    c11 = corr_hw2[y1, x1]

    corners = torch.stack([c00, c01, c10, c11], dim=1)  # (N, 4, 2)
    all_fin = torch.isfinite(corners).all(dim=(1, 2))
    c_safe = torch.where(all_fin[:, None, None], corners, torch.zeros_like(corners))
    span = c_safe.max(dim=1).values - c_safe.min(dim=1).values  # (N, 2)
    smooth = (span[:, 0] <= float(max_corner_jump_px)) & (span[:, 1] <= float(max_corner_jump_px))
    valid = in_bounds & all_fin & smooth

    top = (1.0 - wx) * c_safe[:, 0] + wx * c_safe[:, 1]
    bot = (1.0 - wx) * c_safe[:, 2] + wx * c_safe[:, 3]
    proj = (1.0 - wy) * top + wy * bot
    proj = torch.where(valid.unsqueeze(-1), proj, torch.full_like(proj, float("nan")))
    return proj, valid


def describe_at(dense: Dict[str, Any], kps: torch.Tensor) -> torch.Tensor:
    """Bilinearly sample L2-normalized descriptors `(N, 128)` at continuous `(x, y)` coordinates (with grad)."""
    desc = dense["desc"]  # (1, 128, H, W)
    h, w = dense["hw"]
    if kps.numel() == 0:
        return desc.new_zeros((0, 128), dtype=torch.float32)
    wh = torch.tensor([max(1, w - 1), max(1, h - 1)], device=kps.device, dtype=torch.float32)
    kn = 2.0 * kps.float() / wh - 1.0
    sampled = F.grid_sample(desc.float(), kn[None, None], mode="bilinear", align_corners=True)
    return F.normalize(sampled[0, :, 0].T, dim=-1)


@torch.no_grad()
def detect_keypoints(
    dense: Dict[str, Any],
    max_kp: int,
    subpixel: bool = False,
    window_size: int = 5,
    score_threshold: float = 0.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Detect keypoints from heatmap `(1, 1, H, W)` with optional parabolic sub-pixel refinement."""
    det = dense["det"].float()
    k = heatmap_to_keypoints(det, n=int(max_kp), window_size=int(window_size), score_threshold=float(score_threshold))[0]
    xy = k.xys.float()
    if subpixel and len(xy) > 0:
        xy = refine_keypoints_parabolic(det[0, 0], xy)
    return xy, k.detection_logp.float()


def _infonce_direction_3d(
    dsrc: Dict[str, Any],
    dtgt: Dict[str, Any],
    kp_src: torch.Tensor,
    kp_tgt: torch.Tensor,
    corr_src2tgt: torch.Tensor,
    tgt_pos_mask: torch.Tensor,
    tau: float,
    eps_px: float,
    max_pos: int,
    gen: torch.Generator,
) -> Optional[Tuple[torch.Tensor, torch.Tensor, int]]:
    if len(kp_src) < 8:
        return None
    proj, corr_ok = sample_corr_map(corr_src2tgt, kp_src)
    ok = corr_ok & _on_valid_torch(proj, tgt_pos_mask)
    n_ok = int(ok.sum().item())
    if n_ok < 8:
        return None
    idx = ok.nonzero(as_tuple=False)[:, 0]
    if len(idx) > int(max_pos):
        if idx.device.type == "cuda":
            perm = torch.randperm(len(idx), device=idx.device)[: int(max_pos)]
        else:
            perm = torch.randperm(len(idx), generator=gen, device="cpu")[: int(max_pos)].to(idx.device)
        idx = idx[perm]

    kp_a = kp_src[idx]
    pp = proj[idx]
    a = describe_at(dsrc, kp_a)  # (P, 128)
    p = describe_at(dtgt, pp)  # (P, 128)
    n = describe_at(dtgt, kp_tgt) if len(kp_tgt) > 0 else p[:0]  # (K, 128)

    all_tgt = torch.cat([p, n], dim=0)
    logits = (a @ all_tgt.T) / float(tau)

    near_pp = torch.cdist(pp, pp)
    near_pn = torch.cdist(pp, kp_tgt) if len(kp_tgt) > 0 else pp.new_zeros((len(pp), 0))
    near = torch.cat([near_pp, near_pn], dim=1)
    eye = torch.zeros_like(near, dtype=torch.bool)
    ar = torch.arange(len(pp), device=logits.device)
    eye[ar, ar] = True
    logits = logits.masked_fill((near < float(eps_px)) & (~eye), float("-inf"))

    loss = F.cross_entropy(logits.float(), ar)
    top1 = (logits.argmax(dim=1) == ar).float().mean()
    return loss, top1, int(len(pp))


def dense_3d_infonce_loss(
    s0: Dict[str, Any],
    s1: Dict[str, Any],
    t0: Dict[str, Any],
    t1: Dict[str, Any],
    pair: FinePair,
    disk_cfg: DiskTrainConfig,
    device: torch.device,
    gen: torch.Generator,
) -> Tuple[Optional[torch.Tensor], Dict[str, float]]:
    """Exact 3D DEM Dense Bidirectional InfoNCE + teacher heatmap MSE distillation + strict cloud guard."""
    is_pass2 = str(pair.meta.get("regime", "")) == "pass2_dem_persp"
    margin_px = int(disk_cfg.valid_margin_px)

    # Strict cloud & strut guard: vis_pos0 excludes clouds (alpha > 0.15), struts, and eroded border
    mask0_eroded = pair.meta.get("_mask0_eroded")
    if mask0_eroded is None:
        mask0_eroded = _erode_mask_np(pair.mask0, margin_px)
    mask1_eroded = pair.meta.get("_mask1_eroded")
    if mask1_eroded is None:
        mask1_eroded = _erode_mask_np(pair.mask1, margin_px)
    clean_pos0_np = np.asarray(pair.vis_pos0, dtype=bool) & (~np.asarray(pair.vis_occ0, dtype=bool)) & mask0_eroded

    clean_pos0 = torch.from_numpy(np.ascontiguousarray(clean_pos0_np)).to(device, non_blocking=True)
    mask1_ok = torch.from_numpy(np.ascontiguousarray(mask1_eroded)).to(device, non_blocking=True)
    corr01 = torch.from_numpy(np.ascontiguousarray(pair.corr_0to1, dtype=np.float32)).to(device, non_blocking=True)
    corr10 = torch.from_numpy(np.ascontiguousarray(pair.corr_1to0, dtype=np.float32)).to(device, non_blocking=True)

    # Detect keypoints using the FROZEN teacher (with parabolic subpixel refinement on Pass-2)
    kp0_raw, _ = detect_keypoints(t0, max_kp=int(disk_cfg.max_kp_train), subpixel=is_pass2)
    kp1_raw, _ = detect_keypoints(t1, max_kp=int(disk_cfg.max_kp_train), subpixel=is_pass2)

    # CRITICAL CLOUD GUARD: anchor keypoints in img0 MUST lie strictly inside clean_pos0 (never vis_occ0!)
    kp0_clean = kp0_raw[_on_valid_torch(kp0_raw, clean_pos0)]
    kp1_valid = kp1_raw[_on_valid_torch(kp1_raw, mask1_ok)]

    q2s = _infonce_direction_3d(
        s0,
        s1,
        kp0_clean,
        kp1_valid,
        corr01,
        mask1_ok,
        tau=float(disk_cfg.tau),
        eps_px=float(disk_cfg.eps_px),
        max_pos=int(disk_cfg.max_pos),
        gen=gen,
    )
    # Reverse direction 1->0 also enforces target lands on clean_pos0 (never clouds/struts!)
    s2q = _infonce_direction_3d(
        s1,
        s0,
        kp1_valid,
        kp0_clean,
        corr10,
        clean_pos0,
        tau=float(disk_cfg.tau),
        eps_px=float(disk_cfg.eps_px),
        max_pos=int(disk_cfg.max_pos),
        gen=gen,
    )

    parts = [p for p in (q2s, s2q) if p is not None]
    if not parts:
        return None, {}

    desc_loss = torch.stack([p[0] for p in parts]).mean()
    det_loss = 0.5 * (
        F.mse_loss(s0["det"].float(), t0["det"].float()) + F.mse_loss(s1["det"].float(), t1["det"].float())
    )
    total_loss = desc_loss + float(disk_cfg.det_distill_weight) * det_loss

    stats: Dict[str, float] = {
        "loss": float(total_loss.detach().item()),
        "desc_loss": float(desc_loss.detach().item()),
        "det_loss": float(det_loss.detach().item()),
        "n_pos": float(sum(p[2] for p in parts)),
        "n_kp0": float(len(kp0_clean)),
        "n_kp1": float(len(kp1_valid)),
    }
    if q2s is not None:
        stats["top1_q2s"] = float(q2s[1].detach().item())
    return total_loss, stats


# ---- Deterministic Bucketed Step Dataset ---------------------------------------------------------

def _worker_init_fn(worker_id: int) -> None:
    set_single_thread_env(128)


def _collate_identity(batch: List[FinePair]) -> List[FinePair]:
    return batch


class DiskStepDataset(Dataset):
    """Deterministic step-aligned dataset yielding bucket-grouped FinePair items for exact resume."""

    def __init__(
        self,
        work_dir: str,
        storage_mode: str,
        phys_cfg: PhysicsConfig,
        disk_cfg: DiskTrainConfig,
        seed: int,
        start_step: int,
        total_steps: int,
        local_batch_size: int,
        rank: int = 0,
        world_size: int = 1,
    ) -> None:
        self.work_dir = os.path.abspath(work_dir)
        self.storage_mode = str(storage_mode)
        self.phys_cfg = phys_cfg
        self.disk_cfg = disk_cfg
        self.seed = int(seed)
        self.start_step = int(start_step)
        self.total_steps = int(total_steps)
        self.local_batch_size = max(1, int(local_batch_size))
        self.rank = int(rank)
        self.world_size = max(1, int(world_size))
        self._store = None
        self._perm_cache: Dict[Tuple[int, int], np.ndarray] = {}

    def _get_store(self):
        if self._store is None:
            handle = PreparedDataHandle.open(self.work_dir)
            self._store = handle.open_store(split="train", storage_mode=self.storage_mode)
        return self._store

    def __len__(self) -> int:
        rem_steps = max(0, self.total_steps - self.start_step)
        return rem_steps * self.local_batch_size

    def __getitem__(self, idx: int) -> FinePair:
        store = self._get_store()
        n_store = max(1, len(store))
        step_idx = self.start_step + (idx // self.local_batch_size)
        in_batch = idx % self.local_batch_size
        global_idx = step_idx * (self.local_batch_size * self.world_size) + self.rank * self.local_batch_size + in_batch

        # Step-level shared spatial bucket & regime keeps batch shapes tightly aligned (<10% padding)
        step_rng = np.random.default_rng(np.random.SeedSequence([self.seed, step_idx, 313]))
        buckets = tuple(self.disk_cfg.crop_buckets)
        bucket = int(buckets[int(step_rng.integers(0, len(buckets)))])
        regime = "pass2_dem_persp" if float(step_rng.random()) < float(self.disk_cfg.pass2_frac) else "pass1_northup"

        # Deterministic per-sample RNG (cached cycle permutation per worker)
        cycle = global_idx // n_store
        pos = global_idx % n_store
        p_key = (cycle, n_store)
        perm = self._perm_cache.get(p_key)
        if perm is None:
            if len(self._perm_cache) >= 4:
                self._perm_cache.clear()
            perm_rng = np.random.default_rng(np.random.SeedSequence([self.seed, cycle, 7919]))
            perm = perm_rng.permutation(n_store)
            self._perm_cache[p_key] = perm
        sample_idx = int(perm[pos])

        sample_rng = np.random.default_rng(np.random.SeedSequence([self.seed, global_idx, 977]))
        raw = store.get_sample(sample_idx)
        pair = generate_fine_pair(
            raw,
            phys_cfg=self.phys_cfg,
            train_cfg=self.disk_cfg,
            rng=sample_rng,
            regime=regime,
            crop_bucket=bucket,
        )
        # Drop large unused diagnostic arrays before multiprocessing pickle & pre-erode masks in worker
        pair.meta.pop("alpha0", None)
        pair.meta.pop("vis_ignore0", None)
        mpx = int(self.disk_cfg.valid_margin_px)
        pair.meta["_mask0_eroded"] = _erode_mask_np(pair.mask0, mpx)
        pair.meta["_mask1_eroded"] = _erode_mask_np(pair.mask1, mpx)
        return pair


# ---- Held-Out Multi-Altitude Validation ----------------------------------------------------------

def _build_val_pairs_disk(
    work_dir: str,
    storage_mode: str,
    cfg: RunConfig,
    rank: int,
    world_size: int,
) -> List[FinePair]:
    handle = PreparedDataHandle.open(work_dir)
    val_store = handle.open_store(split="val", storage_mode=storage_mode)
    if len(val_store) == 0:
        val_store = handle.open_store(split="train", storage_mode=storage_mode)

    n_val = max(4, int(cfg.disk.val_samples))
    pairs: List[FinePair] = []
    buckets = tuple(cfg.disk.crop_buckets)
    views = tuple(cfg.disk.views)

    for i in range(rank, n_val, world_size):
        rng = np.random.default_rng(np.random.SeedSequence([int(cfg.seed) + 77777, i]))
        raw = dict(val_store.get_sample(i % len(val_store)))
        # Stratify validation uniformly across all 4 altitude bands (100-3000 m)
        band_name, lo_a, hi_a = ALTITUDE_BANDS[i % len(ALTITUDE_BANDS)]
        raw["alt_hint"] = float(np.exp(rng.uniform(math.log(lo_a), math.log(hi_a))))
        regime = "pass2_dem_persp" if (i % 5) >= 3 else "pass1_northup"
        view_mode = views[i % len(views)]
        bucket = int(buckets[i % len(buckets)])
        pair = generate_fine_pair(
            raw,
            phys_cfg=cfg.physics,
            train_cfg=cfg.disk,
            rng=rng,
            regime=regime,
            view_mode=view_mode,
            crop_bucket=bucket,
        )
        pair.meta["val_band"] = band_name
        pairs.append(pair)
    return pairs


@torch.no_grad()
def val_disk(
    disk: DISK,
    val_pairs: Sequence[FinePair],
    disk_cfg: DiskTrainConfig,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
) -> Dict[str, Any]:
    """Evaluate `val_nn_prec6` (NN precision <= 6 px) and `val_mnn_inliers` across all 4 altitude bands."""
    disk.eval()
    margin_px = int(disk_cfg.valid_margin_px)
    prec_sum, mnn_sum, pair_cnt = 0.0, 0.0, 0.0
    band_stats: Dict[str, List[float]] = {b[0]: [0.0, 0.0, 0.0] for b in ALTITUDE_BANDS}

    for pair in val_pairs:
        if int(pair.mask0.sum()) < 64 or int(pair.mask1.sum()) < 64:
            continue
        is_pass2 = str(pair.meta.get("regime", "")) == "pass2_dem_persp"
        x0 = _to_rgb3_tensor(pair.img0, pair.mask0, device)
        x1 = _to_rgb3_tensor(pair.img1, pair.mask1, device)
        with _amp_context(amp_enabled, amp_dtype, device):
            d0 = _forward_unet_bucketed(disk.unet, [x0])[0]
            d1 = _forward_unet_bucketed(disk.unet, [x1])[0]

        kp0_raw, _ = detect_keypoints(d0, max_kp=int(disk_cfg.max_kp_train), subpixel=is_pass2)
        kp1_raw, _ = detect_keypoints(d1, max_kp=int(disk_cfg.max_kp_train), subpixel=is_pass2)

        m0_er = _erode_mask_np(pair.mask0, margin_px)
        m1_er = _erode_mask_np(pair.mask1, margin_px)
        clean0_np = np.asarray(pair.vis_pos0, dtype=bool) & (~np.asarray(pair.vis_occ0, dtype=bool)) & m0_er
        clean0 = torch.from_numpy(np.ascontiguousarray(clean0_np)).to(device)
        mask1_t = torch.from_numpy(np.ascontiguousarray(m1_er)).to(device)

        kp0 = kp0_raw[_on_valid_torch(kp0_raw, clean0)]
        kp1 = kp1_raw[_on_valid_torch(kp1_raw, mask1_t)]
        if len(kp0) < 4 or len(kp1) < 4:
            continue

        corr01 = torch.from_numpy(np.ascontiguousarray(pair.corr_0to1, dtype=np.float32)).to(device)
        proj1, ok01 = sample_corr_map(corr01, kp0)
        ok_q = ok01 & _on_valid_torch(proj1, mask1_t)
        if int(ok_q.sum().item()) < 4:
            continue

        desc0 = describe_at(d0, kp0)
        desc1 = describe_at(d1, kp1)
        sim = desc0 @ desc1.T  # (M, N)
        nn0 = sim.argmax(dim=1)
        nn1 = sim.argmax(dim=0)

        # NN descriptor precision within 6 px over query keypoints with valid ground truth in img1
        pred_p1 = kp1[nn0[ok_q]]
        gt_p1 = proj1[ok_q]
        err_nn = torch.linalg.norm(pred_p1 - gt_p1, dim=-1)
        prec6 = float((err_nn <= 6.0).float().mean().item())

        # Mutual nearest-neighbor (MNN) inliers within 6 px
        ar0 = torch.arange(len(kp0), device=device)
        mutual = (nn1[nn0] == ar0) & ok_q
        if mutual.any():
            err_mnn = torch.linalg.norm(kp1[nn0[mutual]] - proj1[mutual], dim=-1)
            mnn_inl = float((err_mnn <= 6.0).sum().item())
        else:
            mnn_inl = 0.0

        prec_sum += prec6
        mnn_sum += mnn_inl
        pair_cnt += 1.0

        bname = str(pair.meta.get("val_band", ""))
        if bname in band_stats:
            band_stats[bname][0] += prec6
            band_stats[bname][1] += mnn_inl
            band_stats[bname][2] += 1.0

    # Reduce across DDP ranks
    flat_vals = [prec_sum, mnn_sum, pair_cnt]
    for b_name, _, _ in ALTITUDE_BANDS:
        flat_vals.extend(band_stats[b_name])
    reduced = _all_reduce_sum(flat_vals, device)
    tot_prec, tot_mnn, tot_cnt = reduced[0], reduced[1], reduced[2]

    out: Dict[str, Any] = {
        "val_nn_prec6": tot_prec / max(1.0, tot_cnt),
        "val_mnn_inliers": tot_mnn / max(1.0, tot_cnt),
        "val_pairs": int(round(tot_cnt)),
    }
    offset = 3
    for b_name, _, _ in ALTITUDE_BANDS:
        bp, bm, bc = reduced[offset], reduced[offset + 1], reduced[offset + 2]
        offset += 3
        out[f"band_{b_name}_prec6"] = bp / max(1.0, bc)
        out[f"band_{b_name}_mnn"] = bm / max(1.0, bc)
        out[f"band_{b_name}_n"] = int(round(bc))

    disk.train()
    return out


# ---- Native Kornia Export Verification -----------------------------------------------------------

def _export_native_disk(
    disk: DISK,
    run_dir: Path,
    meta: Dict[str, Any],
    ckpt_mgr: Optional[DriveCheckpointManager] = None,
) -> Path:
    export_dir = run_dir / "exports"
    export_dir.mkdir(parents=True, exist_ok=True)
    export_pt = export_dir / "disk.pt"
    payload = {
        "extractor": {k: v.detach().cpu() for k, v in disk.state_dict().items()},
        "meta": dict(meta),
    }
    atomic_torch_save(payload, export_pt)
    # Round-trip verification with production Kornia DISK.from_pretrained (strict=True!)
    _ = DISK.from_pretrained(str(export_pt), device=torch.device("cpu"))
    if ckpt_mgr is not None and ckpt_mgr.drive_enabled:
        ckpt_mgr.upload_file_now(
            export_pt,
            "exports/disk.pt",
            priority=DriveCheckpointManager.PRIORITY_BEST,
            upload_sha_sidecar=True,
            coalesce=False,
        )
    return export_pt


# ---- CLI & Main ----------------------------------------------------------------------------------

def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Stage 1 — Epipolar DISK cross-modal fine-tuning trainer.")
    ap.add_argument("--work-dir", required=True, help="Prepared data directory containing prepared_manifest.json")
    ap.add_argument("--run-dir", required=True, help="Output directory for checkpoints, logs, and disk.pt export")
    ap.add_argument("--config", default=None, help="Optional TOML configuration file")
    ap.add_argument("--preset", default=None, help="Optional hardware preset override")
    ap.add_argument("--init-weights", default=None, help="Initial DISK checkpoint path or 'epipolar'/'depth'/'random'")
    ap.add_argument(
        "--trainable-scope",
        choices=("path_up", "full"),
        default=None,
        help="Trainable U-Net scope: 'path_up' (Option A default) or 'full' (differential LRs)",
    )
    ap.add_argument("--resume", action="store_true", help="Resume from latest local/Drive checkpoint in --run-dir")
    ap.add_argument("--drive-remote", default=None, help="Override rclone Google Drive remote path")
    ap.add_argument("--no-drive", action="store_true", help="Disable all Google Drive synchronization")
    ap.add_argument("--node-id", default=None, help="Explicit cluster node identifier")
    ap.add_argument("--takeover-stale", action="store_true", help="Allow taking over expired track leases")
    ap.add_argument("--steps", type=int, default=None, help="Override total optimizer steps")
    ap.add_argument("--batch-size", type=int, default=None, help="Override per-rank batch size")
    ap.add_argument("--seed", type=int, default=None, help="Override random seed")
    ap.add_argument("--modal", action="store_true", help="Run this training job on a Modal GPU function")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_argparser().parse_args(argv)
    if args.modal:
        from fine_tuning.modal_app import dispatch_remote

        raw_argv = list(sys.argv[1:] if argv is None else argv)
        return dispatch_remote("disk", raw_argv)
    rank, _local_rank, world_size, device = _init_distributed()

    cli_overrides: Dict[str, Any] = {}
    if args.preset is not None:
        cli_overrides["preset"] = args.preset
    if args.seed is not None:
        cli_overrides["seed"] = int(args.seed)
    if args.steps is not None:
        cli_overrides["disk.steps"] = int(args.steps)
    if args.batch_size is not None:
        cli_overrides["disk.batch_size"] = int(args.batch_size)
    if args.trainable_scope is not None:
        cli_overrides["disk.trainable_scope"] = str(args.trainable_scope)
    if args.init_weights is not None:
        cli_overrides["disk.init_weights"] = str(args.init_weights)
    if args.no_drive:
        cli_overrides["checkpoint.drive_enabled"] = False
        cli_overrides["monitor.sync_heartbeat_to_drive"] = False
    if args.drive_remote is not None:
        cli_overrides["checkpoint.drive_remote"] = args.drive_remote

    cfg, geo_cfg = load_toml_config(args.config, cli_overrides=cli_overrides)
    set_single_thread_env(cfg.data_prep.gdal_cache_mb)
    _seed_everything(int(cfg.seed) + rank)

    disk_cfg = cfg.disk
    handle = PreparedDataHandle.open(args.work_dir)
    storage_mode = str(handle.manifest.get("storage_mode", cfg.data_prep.storage_mode))
    if storage_mode == "shard_cache" and not handle.manifest.get("shards_manifest_path"):
        storage_mode = "streaming"

    run_dir = Path(os.path.abspath(os.path.expanduser(args.run_dir)))
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.jsonl"
    track_name = "disk"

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
                stage="disk_stage1",
                heartbeat_interval_s=float(cfg.monitor.heartbeat_interval_s),
                lease_ttl_s=float(cfg.monitor.lease_ttl_s),
                install_signals=True,
            )
            if not hb.acquire_lease(track=track_name, takeover_stale=bool(args.takeover_stale)):
                raise RuntimeError(f"Track lease {track_name!r} is actively held by another node.")
            hb.start_background_heartbeat()

            manifest = build_frozen_manifest(cfg, geo_cfg, toml_path=args.config)
            manifest["storage_mode"] = storage_mode
            manifest_path = run_dir / "manifest.json"
            atomic_write_json(manifest_path, manifest)
            if ckpt_mgr.drive_enabled:
                ckpt_mgr.upload_file_now(
                    manifest_path, "manifest.json", priority=DriveCheckpointManager.PRIORITY_META
                )

        # Load official DISK + frozen teacher
        init_path = resolve_disk_weights(args.init_weights or disk_cfg.init_weights, cfg)
        disk, init_sha = _load_disk_model(init_path, device)
        teacher = copy.deepcopy(disk).eval().requires_grad_(False).to(device)

        param_groups = _configure_disk_scope(
            disk,
            trainable_scope=disk_cfg.trainable_scope,
            lr_decoder=float(disk_cfg.lr_decoder),
            lr_encoder=float(disk_cfg.lr_encoder),
            weight_decay=float(disk_cfg.weight_decay),
        )
        n_trainable = sum(p.numel() for g in param_groups for p in g["params"])
        if rank == 0:
            print(
                f"[train_disk] init={init_path or 'random'} sha={init_sha[:12]} scope={disk_cfg.trainable_scope} "
                f"trainable_params={n_trainable:,} device={device}",
                flush=True,
            )

        runner: nn.Module = _DiskUnetRunner(disk).to(device)
        if world_size > 1:
            ddp_kw: Dict[str, Any] = {"find_unused_parameters": False}
            if device.type == "cuda":
                ddp_kw["device_ids"] = [device.index]
            runner = DDP(runner, **ddp_kw)

        amp_enabled, amp_dtype, use_scaler = _resolve_amp(disk_cfg.amp_dtype, device)
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
        opt = torch.optim.AdamW(param_groups)

        step = 0
        seen = 0
        best_val = -1.0
        best_disk_sd: Optional[Dict[str, torch.Tensor]] = None

        # Resolve optional resume checkpoint across ranks
        resume_path_str: Optional[str] = None
        if args.resume:
            if rank == 0 and ckpt_mgr is not None:
                rp = ckpt_mgr.resolve_latest_checkpoint(prefer_drive=drive_enabled)
                resume_path_str = str(rp) if rp is not None else None
            resume_path_str = _broadcast_object(resume_path_str)

        if resume_path_str is not None and os.path.isfile(resume_path_str):
            ck = torch.load(resume_path_str, map_location="cpu", weights_only=False)
            disk.load_state_dict(ck["extractor"], strict=True)
            if "opt" in ck:
                try:
                    opt.load_state_dict(ck["opt"])
                except ValueError:
                    pass
            if "scaler" in ck and ck["scaler"] is not None and use_scaler:
                try:
                    scaler.load_state_dict(ck["scaler"])
                except Exception:
                    pass
            step = int(ck.get("step", 0))
            seen = int(ck.get("seen", 0))
            best_val = float(ck.get("best_val", -1.0))
            _restore_rng_state(ck.get("rng_state"))
            if rank == 0:
                print(
                    f"[train_disk] resumed from {resume_path_str} at step={step} seen={seen} best_val={best_val:.4f}",
                    flush=True,
                )

        total_steps = int(disk_cfg.steps)
        val_every = max(1, int(disk_cfg.val_every_steps))
        save_every = max(1, int(cfg.checkpoint.save_every_steps))
        milestone_every = max(1, int(cfg.checkpoint.milestone_every_steps))
        poll_every = max(1, int(cfg.monitor.poll_control_every_steps))
        local_bs = max(1, int(disk_cfg.batch_size))

        val_pairs = _build_val_pairs_disk(args.work_dir, storage_mode, cfg, rank, world_size)

        def _build_ckpt_payload(metrics_d: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
            return {
                "extractor": {k: v.detach().cpu() for k, v in disk.state_dict().items()},
                "opt": opt.state_dict(),
                "sched": {
                    "step": step,
                    "total_steps": total_steps,
                    "warmup_steps": int(disk_cfg.warmup_steps),
                },
                "scaler": scaler.state_dict() if use_scaler else None,
                "step": int(step),
                "seen": int(seen),
                "best_val": float(best_val),
                "trainable_scope": str(disk_cfg.trainable_scope),
                "init_weights": init_path or "random",
                "init_sha256": init_sha,
                "rng_state": _capture_rng_state(),
                "config_sha256": config_sha256(cfg),
                "metrics": dict(metrics_d) if metrics_d else {},
            }

        if rank == 0 and hb is not None:
            hb.update_metrics(stage="disk_stage1", step=step, seen=seen, total_steps=total_steps, status="RUNNING")

        ds = DiskStepDataset(
            work_dir=args.work_dir,
            storage_mode=storage_mode,
            phys_cfg=cfg.physics,
            disk_cfg=disk_cfg,
            seed=int(cfg.seed),
            start_step=step,
            total_steps=total_steps,
            local_batch_size=local_bs,
            rank=rank,
            world_size=world_size,
        )
        if device.type == "cuda":
            # Keep cudnn.benchmark=False: Pass-1 north-up crops have variable (B,H,W) aspect ratios that thrash cuDNN autotune!
            torch.backends.cudnn.benchmark = False
            torch.set_float32_matmul_precision("high")
        vram_gb = (
            float(torch.cuda.get_device_properties(device).total_memory) / (1024.0 ** 3)
            if device.type == "cuda"
            else 0.0
        )
        max_micro_bs = 16 if vram_gb >= 80.0 else 4
        nw = int(disk_cfg.num_workers)
        dl = DataLoader(
            ds,
            batch_size=local_bs,
            shuffle=False,
            num_workers=nw,
            collate_fn=_collate_identity,
            drop_last=False,
            worker_init_fn=_worker_init_fn if nw > 0 else None,
            prefetch_factor=2 if nw > 0 else None,
        )

        gen = torch.Generator().manual_seed(int(cfg.seed) + 1009 * (rank + 1) + step)
        drained = False
        last_val_metrics: Dict[str, Any] = {}
        t_win = time.monotonic()
        seen_win = 0

        disk.train()
        for batch_pairs in dl:
            if step >= total_steps:
                break

            lr_scale = _cosine_warmup_scale(step, total_steps, int(disk_cfg.warmup_steps))
            for pg in opt.param_groups:
                pg["lr"] = float(pg["base_lr"]) * lr_scale

            valid_pairs = [p for p in batch_pairs if int(p.mask0.sum()) >= 64 and int(p.mask1.sum()) >= 64]
            opt.zero_grad(set_to_none=True)

            loss_val = 0.0
            step_stats: List[Dict[str, float]] = []
            if valid_pairs:
                # Micro-batch gradient accumulation (DISK uses InstanceNorm2d + strictly per-pair InfoNCE,
                # so larger micro_bs on >=80 GiB GPUs yields mathematically identical gradients ~1.9x faster).
                micro_bs = min(max_micro_bs, len(valid_pairs))
                chunks = [valid_pairs[c0 : c0 + micro_bs] for c0 in range(0, len(valid_pairs), micro_bs)]
                denom = float(len(valid_pairs))
                loss_sum_f = 0.0
                n_finite = 0
                for ci, chunk in enumerate(chunks):
                    is_last = ci == (len(chunks) - 1)
                    sync_ctx = (
                        runner.no_sync()
                        if (world_size > 1 and not is_last and hasattr(runner, "no_sync"))
                        else contextlib.nullcontext()
                    )
                    xs0 = [_to_rgb3_tensor(p.img0, p.mask0, device) for p in chunk]
                    xs1 = [_to_rgb3_tensor(p.img1, p.mask1, device) for p in chunk]
                    with sync_ctx:
                        with _amp_context(amp_enabled, amp_dtype, device):
                            s0_list = _forward_unet_bucketed(runner, xs0, max_pad_ratio=1.10)
                            s1_list = _forward_unet_bucketed(runner, xs1, max_pad_ratio=1.10)
                            with torch.no_grad():
                                t0_list = _forward_unet_bucketed(teacher.unet, xs0, max_pad_ratio=1.10)
                                t1_list = _forward_unet_bucketed(teacher.unet, xs1, max_pad_ratio=1.10)

                        chunk_losses: List[torch.Tensor] = []
                        for i, pair in enumerate(chunk):
                            l_i, st_i = dense_3d_infonce_loss(
                                s0_list[i], s1_list[i], t0_list[i], t1_list[i], pair, disk_cfg, device, gen
                            )
                            if l_i is not None and torch.isfinite(l_i):
                                chunk_losses.append(l_i)
                                step_stats.append(st_i)

                        if chunk_losses:
                            chunk_sum = torch.stack(chunk_losses).sum()
                            loss_sum_f += float(chunk_sum.detach().item())
                            n_finite += len(chunk_losses)
                            scaler.scale(chunk_sum / denom).backward()
                        elif is_last and n_finite == 0:
                            # Keep DDP gradient graph synchronized if a degenerate step had < 8 clear keypoints
                            dummy_loss = (s0_list[0]["desc"].sum() + s0_list[0]["det"].sum()) * 0.0
                            scaler.scale(dummy_loss).backward()
                    del xs0, xs1, s0_list, s1_list, t0_list, t1_list, chunk_losses

                if float(disk_cfg.grad_clip) > 0.0:
                    scaler.unscale_(opt)
                    torch.nn.utils.clip_grad_norm_(
                        [p for g in opt.param_groups for p in g["params"]],
                        float(disk_cfg.grad_clip),
                    )
                scaler.step(opt)
                scaler.update()
                loss_val = (loss_sum_f / float(n_finite)) if n_finite > 0 else 0.0

            step += 1
            global_bs = len(batch_pairs) * world_size
            seen += global_bs
            seen_win += global_bs

            dt = max(1e-6, time.monotonic() - t_win)
            sps = seen_win / dt

            if rank == 0 and (step == 1 or step % 10 == 0 or step == total_steps):
                mean_st = (
                    {k: float(np.mean([s[k] for s in step_stats if k in s])) for k in step_stats[0]}
                    if step_stats
                    else {}
                )
                rec = {
                    "event": "train",
                    "step": step,
                    "seen": seen,
                    "lr_dec": opt.param_groups[-1]["lr"],
                    "loss": loss_val,
                    "samples_per_s": round(sps, 2),
                    **mean_st,
                }
                _append_jsonl(metrics_path, rec)
                print(json.dumps(rec), flush=True)
                t_win = time.monotonic()
                seen_win = 0

            if rank == 0 and hb is not None:
                hb.update_metrics(
                    step=step,
                    seen=seen,
                    total_steps=total_steps,
                    samples_per_s=round(sps, 2),
                    loss=loss_val,
                )

            _ms_map = {
                max(1, int(round(_pct * total_steps / 100.0))): f"p{_pct:02d}"
                for _pct in range(5, 105, 5)
            }
            _is_5pct = step in _ms_map
            if rank == 0 and ckpt_mgr is not None and _is_5pct:
                _ms_tag = _ms_map[step]
                _ms_path = run_dir / "exports" / f"disk_{_ms_tag}.pt"
                _ms_path.parent.mkdir(parents=True, exist_ok=True)
                atomic_torch_save(
                    {
                        "extractor": {k: v.detach().cpu() for k, v in disk.state_dict().items()},
                        "meta": {
                            "trainable_scope": str(disk_cfg.trainable_scope),
                            "milestone": _ms_tag,
                            "step": int(step),
                            "seen": int(seen),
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
                print(f"[train_disk] exported 5%-milestone {_ms_tag} -> {_ms_path}", flush=True)

            # Validation
            if step % val_every == 0 or step == total_steps:
                val_m = val_disk(disk, val_pairs, disk_cfg, device, amp_enabled, amp_dtype)
                last_val_metrics = val_m
                val_score = float(val_m["val_nn_prec6"]) + 1e-4 * float(val_m["val_mnn_inliers"])
                is_best = val_score > best_val
                if is_best:
                    best_val = val_score
                    best_disk_sd = {k: v.detach().cpu().clone() for k, v in disk.state_dict().items()}

                if rank == 0:
                    v_rec = {
                        "event": "val",
                        "step": step,
                        "seen": seen,
                        "is_best": is_best,
                        "best_val": best_val,
                        **val_m,
                    }
                    _append_jsonl(metrics_path, v_rec)
                    print(json.dumps(v_rec), flush=True)
                    if hb is not None:
                        hb.update_metrics(val_score=float(val_m["val_nn_prec6"]))
                    if ckpt_mgr is not None:
                        export_payload = None
                        if is_best:
                            export_payload = {
                                "extractor": {k: v.detach().cpu() for k, v in disk.state_dict().items()},
                                "meta": {
                                    "trainable_scope": str(disk_cfg.trainable_scope),
                                    "step": int(step),
                                    "seen": int(seen),
                                    "val_metrics": val_m,
                                    "config_sha256": config_sha256(cfg),
                                },
                            }
                        info = ckpt_mgr.save_checkpoint(
                            _build_ckpt_payload(val_m),
                            step=step,
                            seen=seen,
                            is_best=is_best,
                            is_milestone=(_is_5pct or (step % milestone_every == 0)),
                            export_payload=export_payload,
                            export_name="exports/disk.pt" if is_best else None,
                            metrics=val_m,
                        )
                        if is_best and info.get("export_path"):
                            _ = DISK.from_pretrained(info["export_path"], device=torch.device("cpu"))
                        if hb is not None:
                            hb.update_metrics(last_ckpt=info["ckpt_file"])

            elif rank == 0 and ckpt_mgr is not None and (_is_5pct or step % save_every == 0 or step % milestone_every == 0):
                info = ckpt_mgr.save_checkpoint(
                    _build_ckpt_payload({"loss": loss_val}),
                    step=step,
                    seen=seen,
                    is_milestone=(step % milestone_every == 0),
                    metrics={"loss": loss_val, "best_val": best_val},
                )
                if hb is not None:
                    hb.update_metrics(last_ckpt=info["ckpt_file"])

            # Graceful drain check across all ranks
            drain_reason: Optional[str] = None
            if rank == 0 and hb is not None:
                drain_reason = hb.should_drain(check_remote=(step % poll_every == 0))
            if _broadcast_flag(drain_reason is not None, device):
                drained = True
                if rank == 0:
                    print(
                        f"[train_disk] drain signal received ({drain_reason}) at step={step}; saving emergency checkpoint...",
                        flush=True,
                    )
                    if ckpt_mgr is not None:
                        info = ckpt_mgr.save_checkpoint(
                            _build_ckpt_payload({"loss": loss_val}),
                            step=step,
                            seen=seen,
                            metrics={"loss": loss_val, "best_val": best_val},
                            extra_meta={"drain_reason": drain_reason},
                        )
                        if metrics_path.is_file():
                            ckpt_mgr.upload_file_now(
                                metrics_path, "metrics.jsonl", priority=DriveCheckpointManager.PRIORITY_META
                            )
                        if hb is not None:
                            hb.update_metrics(last_ckpt=info["ckpt_file"], status="DRAINING")
                break

        if drained:
            if rank == 0:
                if ckpt_mgr is not None:
                    ckpt_mgr.flush_and_close()
                if hb is not None:
                    hb.release_lease(final_status="PREEMPTED")
            return 0

        if rank == 0:
            if best_disk_sd is not None:
                disk.load_state_dict(best_disk_sd, strict=True)
            export_pt = _export_native_disk(
                disk=disk,
                run_dir=run_dir,
                meta={
                    "trainable_scope": str(disk_cfg.trainable_scope),
                    "step": int(step),
                    "seen": int(seen),
                    "best_val": float(best_val),
                    "val_metrics": last_val_metrics,
                    "config_sha256": config_sha256(cfg),
                },
                ckpt_mgr=ckpt_mgr,
            )
            print(
                f"[train_disk] exported native Kornia DISK -> {export_pt} (sha256={sha256_file(export_pt)[:12]})",
                flush=True,
            )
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
