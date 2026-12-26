#!/usr/bin/env python3
"""Stage 2 — MINIMA-style LightGlue cross-modal matcher fine-tuning on top of frozen DISK.

Trains the vendored 9-layer LightGlue transformer (`submission/code/sd/disklg/lightglue.py`,
all 9 layers unpruned matching production `lg_full`) on top of frozen fine-tuned DISK
(`--disk-weights <disk_run>/exports/disk.pt` or fallback `epipolar-save.pth`).

Key features:
  - Single-thread BLAS/OpenMP/OpenCV worker caps + single-GPU or `torchrun` DDP support.
  - Native `bf16` SDPA patch (`patch_lightglue_bf16_sdpa`): replaces LightGlue's hardcoded
    `.half()` downcast inside `Attention.forward` so `F.scaled_dot_product_attention` runs
    in native autocast dtype (`bf16` under `bf16` autocast, `fp16` under `fp16`, `fp32` in `fp32`).
  - Production-aligned frozen DISK extraction with tight spatial bucket batching (`< 10%` pad),
    `3 px` valid mask erosion, and parabolic sub-pixel refinement + bilinear descriptor sampling
    on Pass-2 pairs (`subpixel_pass2=True`).
  - Exact 3D non-planar ground-truth assignment (`gt_assignment_3d`) using `corr_0to1` /
    `corr_1to0`:
      * Clear ground (`vis_pos0`): mutual NN `<= 3.0 px` -> match; `> 5.0 px` / OOB -> dustbin `-1`;
        `3-5 px` or non-mutual -> ignore `-2`.
      * Cloud boundary (`vis_ignore0`): ignore `-2` on both sides.
      * Opaque cloud / airframe strut (`vis_occ0`, plus satellite keypoints projecting into
        `vis_occ0`): explicitly labeled dustbin `-1`.
  - Full negative pairs (`lg_neg_pair_prob = 0.08`, weighted `lg_neg_loss_weight = 0.40`,
    working at any batch size including `batch_size = 1`): 70% same-altitude `1-5 km` hard
    disjoint distractors + 30% overcast cloud negatives.
  - Deep-supervised 9-layer double-softmax NLL + detached token-confidence BCE (`conf_weight = 1.0`).
  - Safety-constrained validation (`val_lg`) maximizing `val_answer_ok + 1e-3 * val_prec`
    subject to `val_hard_neg_fa <= val_max_hard_neg_fa` and `val_cloud_neg_fa <= val_max_cloud_neg_fa`.
  - Atomic checkpointing, Google Drive sync (`DriveCheckpointManager`), cluster heartbeat +
    lease management + graceful `should_drain()` exit 0 (`NodeHeartbeatAgent`), and native
    production export `<run_dir>/exports/lg_disk.pt` verified round-trip with `sd.disklg.DiskLG`.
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
import datetime as _dt
import json
import math
import random
import sys
import time
import types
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

from sd.disklg import DiskLG, fill_invalid, refine_keypoints_parabolic  # noqa: E402
from sd.disklg.detector import heatmap_to_keypoints  # noqa: E402
from sd.disklg.disk import DISK  # noqa: E402
from sd.disklg.nms import nms2d  # noqa: E402
from sd.disklg.lightglue import (  # noqa: E402
    Attention as LGAttention,
    LightGlue,
    filter_matches,
    normalize_keypoints,
)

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
    LightGlueTrainConfig,
    PhysicsConfig,
    RunConfig,
    config_sha256,
)
from fine_tuning.sim_physics import (  # noqa: E402
    FinePair,
    generate_fine_pair,
    generate_negative_fine_pair,
)

ALTITUDE_BANDS: Tuple[Tuple[str, float, float], ...] = (
    ("100_300", 100.0, 300.0),
    ("300_1000", 300.0, 1000.0),
    ("1000_2000", 1000.0, 2000.0),
    ("2000_3000", 2000.0, 3000.0),
)
NEG_PAD_LOGIT = -1e4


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


def _cosine_warmup_lr(step: int, total_steps: int, base_lr: float, warmup_steps: int) -> float:
    total = max(1, int(total_steps))
    wu = max(0, min(int(warmup_steps), total // 2))
    if wu > 0 and step < wu:
        return float(base_lr) * float(step + 1) / float(wu)
    denom = max(1, total - wu)
    prog = min(1.0, max(0.0, float(step - wu) / float(denom)))
    min_lr = float(base_lr) * 0.01
    return min_lr + 0.5 * (float(base_lr) - min_lr) * (1.0 + math.cos(math.pi * prog))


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


# ---- CRITICAL bf16 SDPA Patch for Vendored LightGlue ---------------------------------------------

def _native_dtype_attention_forward(
    self: LGAttention,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Native-dtype SDPA replacement for Attention.forward (never hard-casts bf16 -> fp16)."""
    if q.shape[-2] == 0 or k.shape[-2] == 0:
        return q.new_zeros((*q.shape[:-1], v.shape[-1]))

    if self.has_sdp:
        # Align q/k/v to active CUDA autocast dtype (e.g. bf16 under bf16 autocast) or native q.dtype
        if q.device.type == "cuda" and torch.is_autocast_enabled():
            target_dtype = torch.get_autocast_dtype("cuda")
        else:
            target_dtype = v.dtype
        q_c = q.to(dtype=target_dtype).contiguous()
        k_c = k.to(dtype=target_dtype).contiguous()
        v_c = v.to(dtype=target_dtype).contiguous()
        if mask is not None and mask.stride(-1) != 1:
            mask = mask.contiguous()
        out = F.scaled_dot_product_attention(q_c, k_c, v_c, attn_mask=mask)
        if out.dtype != v.dtype:
            out = out.to(dtype=v.dtype)
        return out if mask is None else out.nan_to_num()

    s = q.shape[-1] ** -0.5
    sim = torch.einsum("...id,...jd->...ij", q, k) * s
    if mask is not None:
        sim = sim.masked_fill(~mask, -float("inf"))
    attn = F.softmax(sim, dim=-1)
    return torch.einsum("...ij,...jd->...id", attn, v)


def patch_lightglue_bf16_sdpa(lg: LightGlue) -> int:
    """Monkey-patch every Attention module inside `lg` to preserve bf16/fp16/fp32 native SDPA dtype."""
    patched = 0
    for mod in lg.modules():
        if isinstance(mod, LGAttention):
            mod.forward = types.MethodType(_native_dtype_attention_forward, mod)
            patched += 1
    return patched


# ---- Weight Resolution for DISK and LightGlue ----------------------------------------------------

def resolve_disk_weights(spec: Optional[str], cfg: RunConfig) -> Optional[str]:
    s = str(spec or cfg.lightglue.disk_weights or "epipolar").strip()
    low = s.lower()
    if low in ("random", "none", "scratch"):
        return None
    if os.path.sep in s or s.endswith((".pt", ".pth")):
        p = os.path.abspath(os.path.expanduser(s))
        if not os.path.isfile(p):
            raise FileNotFoundError(f"--disk-weights file not found: {p}")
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


def resolve_lg_weights(spec: Optional[str], cfg: RunConfig) -> Optional[str]:
    s = str(spec or cfg.lightglue.init_weights or "disk_lightglue").strip()
    low = s.lower()
    if low in ("random", "none", "scratch"):
        return None
    if os.path.sep in s or s.endswith((".pt", ".pth")):
        p = os.path.abspath(os.path.expanduser(s))
        if not os.path.isfile(p):
            raise FileNotFoundError(f"--init-lg checkpoint file not found: {p}")
        return p

    torch_home = os.environ.get("TORCH_HOME", os.path.expanduser("~/.cache/torch"))
    sd_models = os.environ.get("SD_MODELS", "")
    filenames = (
        "disk_lightglue.pth",
        "disk_lightglue_v0-1_arxiv.pth",
        "lg_disk_epipolar_v1_p100.pt",
        "lg_disk_epipolar_v1_p67.pt",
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


def _load_lightglue_model(init_lg_path: Optional[str], device: torch.device) -> Tuple[LightGlue, str]:
    """Instantiate unpruned 9-layer LightGlue (`depth_confidence=-1, width_confidence=-1`) + bf16 SDPA patch."""
    lg = LightGlue(
        features=None,
        input_dim=128,
        weights=None,
        depth_confidence=-1,
        width_confidence=-1,
        filter_threshold=0.1,
        flash=True,
        mp=False,
    )
    sha = "random_init"
    if init_lg_path is not None:
        raw = torch.load(init_lg_path, map_location="cpu", weights_only=False)
        sd = raw["lg"] if isinstance(raw, dict) and "lg" in raw else raw
        # Normalize legacy upstream key names if present
        norm_sd: Dict[str, Any] = dict(sd)
        for i in range(lg.conf.n_layers):
            norm_sd = {
                k.replace(f"self_attn.{i}", f"transformers.{i}.self_attn").replace(
                    f"cross_attn.{i}", f"transformers.{i}.cross_attn"
                ): v
                for k, v in norm_sd.items()
            }
        missing, unexpected = lg.load_state_dict(norm_sd, strict=False)
        bad_missing = [k for k in missing if k != "confidence_thresholds"]
        # Official v0.1 upstream LightGlue checkpoints include unused legacy scalar `log_assignment.*.r`
        bad_unexpected = [
            k for k in unexpected if not (k.startswith("log_assignment.") and k.endswith(".r"))
        ]
        if bad_missing or bad_unexpected:
            raise RuntimeError(
                f"LightGlue state_dict mismatch loading {init_lg_path}: "
                f"missing={bad_missing[:5]}, unexpected={bad_unexpected[:5]}"
            )
        sha = sha256_file(init_lg_path)
    else:
        print(
            "[train_lightglue] WARNING: no pretrained LightGlue weights found locally; initializing randomly.",
            flush=True,
        )

    n_patched = patch_lightglue_bf16_sdpa(lg)
    if n_patched <= 0:
        raise RuntimeError("Failed to patch LightGlue Attention modules for native bf16 SDPA.")
    return lg.to(device), sha


# ---- Frozen DISK Production Feature Extraction (Bucketed <10% Padding) ---------------------------

def _to_rgb3_tensor(img: np.ndarray, mask: np.ndarray, device: torch.device) -> torch.Tensor:
    filled = fill_invalid(img, mask)
    t = torch.from_numpy(np.ascontiguousarray(filled, dtype=np.float32)).to(device, non_blocking=True)
    return t.unsqueeze(0).expand(3, -1, -1).contiguous()


def _group_spatial_buckets(
    shapes: Sequence[Tuple[int, int]],
    max_pad_ratio: float = 1.10,
    max_batch: int = 8,
) -> List[List[int]]:
    n = len(shapes)
    if n == 0:
        return []
    dims = [(int(s[0]), int(s[1])) for s in shapes]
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
            if all(padded_area / float(max(1, dims[j][0] * dims[j][1])) <= float(max_pad_ratio) for j in grp + [idx]):
                grp.append(idx)
                placed = True
                break
        if not placed:
            groups.append([idx])
    return groups


@torch.no_grad()
def extract_disk_batch(
    disk: DISK,
    imgs: Sequence[np.ndarray],
    masks: Sequence[np.ndarray],
    subpixel_flags: Sequence[bool],
    max_kp: int,
    valid_margin_px: int,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    pre_eroded_masks: Optional[Sequence[Optional[np.ndarray]]] = None,
    max_bucket_batch: int = 8,
    pre_filled: bool = False,
) -> List[Dict[str, torch.Tensor]]:
    """Production-parity frozen DISK extraction with 3 px valid-mask erosion & Pass-2 subpixel refinement.

    Note: cloud/strut pixels INSIDE the eroded valid mask are intentionally retained as detected
    keypoints so LightGlue learns to assign them to the dustbin (`-1`).
    """
    n = len(imgs)
    if n == 0:
        return []

    filled_imgs = (
        [np.asarray(im, dtype=np.float32) for im in imgs]
        if pre_filled
        else [fill_invalid(im, mk) for im, mk in zip(imgs, masks)]
    )
    eroded_masks = [
        pre_eroded_masks[i]
        if (pre_eroded_masks is not None and pre_eroded_masks[i] is not None)
        else _erode_mask_np(masks[i], valid_margin_px)
        for i in range(n)
    ]
    shapes = [(int(im.shape[0]), int(im.shape[1])) for im in filled_imgs]
    groups = _group_spatial_buckets(shapes, max_pad_ratio=1.10, max_batch=int(max_bucket_batch))
    feats: List[Optional[Dict[str, torch.Tensor]]] = [None] * n
    use_cl = device.type == "cuda"

    for grp in groups:
        b_g = len(grp)
        max_h = max(shapes[i][0] for i in grp)
        max_w = max(shapes[i][1] for i in grp)
        ph_tot = ((max_h + 15) // 16) * 16
        pw_tot = ((max_w + 15) // 16) * 16

        # Pack whole spatial bucket into a single contiguous H2D copy
        canvas = np.zeros((b_g, ph_tot, pw_tot), dtype=np.float32)
        mcanvas = np.zeros((b_g, ph_tot, pw_tot), dtype=bool)
        for slot, orig_i in enumerate(grp):
            h, w = shapes[orig_i]
            canvas[slot, :h, :w] = filled_imgs[orig_i]
            mcanvas[slot, :h, :w] = eroded_masks[orig_i]

        xb_1 = torch.from_numpy(canvas).to(device, non_blocking=True)
        xb = xb_1.unsqueeze(1).expand(-1, 3, -1, -1)
        xb = xb.contiguous(memory_format=torch.channels_last) if use_cl else xb.contiguous()
        mb = torch.from_numpy(mcanvas).to(device, non_blocking=True)

        with _amp_context(amp_enabled, amp_dtype, device):
            heat_b, desc_b = disk.heatmap_and_dense_descriptors(xb)

        # Mask padded right/bottom margins before single batched 5x5 NMS + topk (zero nonzero syncs)
        heat_f = heat_b.float()
        for slot, orig_i in enumerate(grp):
            h, w = shapes[orig_i]
            if h < ph_tot:
                heat_f[slot, :, h:, :] = -1e9
            if w < pw_tot:
                heat_f[slot, :, :, w:] = -1e9

        nms_mask = nms2d(heat_f, (5, 5), mask_only=True).squeeze(1)
        h2d = heat_f.squeeze(1)
        neg_fill = torch.full_like(h2d, -1e9)
        scores_masked = torch.where(nms_mask & (h2d > 0.0), h2d, neg_fill)
        k_top = min(int(max_kp), ph_tot * pw_tot)
        vals_b, flat_b = torch.topk(scores_masked.flatten(1), k=k_top, dim=1, sorted=False)
        xs_b = (flat_b % pw_tot).float()
        ys_b = torch.div(flat_b, pw_tot, rounding_mode="floor").float()
        valid_b = vals_b > 0.0

        for slot, orig_i in enumerate(grp):
            h, w = shapes[orig_i]
            vk = valid_b[slot]
            xy = torch.stack([xs_b[slot][vk], ys_b[slot][vk]], dim=-1)
            sc = vals_b[slot][vk]
            subpx = bool(subpixel_flags[orig_i])
            if subpx and xy.shape[0] > 0:
                xy = refine_keypoints_parabolic(h2d[slot, :h, :w], xy)

            if xy.shape[0] == 0:
                d = torch.zeros((0, 128), device=device, dtype=torch.float32)
            elif not subpx:
                ix = xy[:, 0].long().clamp(0, w - 1)
                iy = xy[:, 1].long().clamp(0, h - 1)
                d = F.normalize(desc_b[slot, :, iy, ix].T.float(), dim=-1)
            else:
                wh = torch.tensor([max(1, w - 1), max(1, h - 1)], device=device, dtype=torch.float32)
                kn = 2.0 * xy / wh - 1.0
                d_s = F.grid_sample(desc_b[slot : slot + 1, :, :h, :w].float(), kn[None, None], mode="bilinear", align_corners=True)
                d = F.normalize(d_s[0, :, 0].T, dim=-1)

            # Apply production 3 px eroded valid footprint mask (retaining internal cloud/strut keypoints!)
            if xy.shape[0] > 0:
                ix_f = xy[:, 0].round().long().clamp(0, w - 1)
                iy_f = xy[:, 1].round().long().clamp(0, h - 1)
                keep = mb[slot, iy_f, ix_f]
                xy = xy[keep]
                sc = sc[keep]
                d = d[keep]

            feats[orig_i] = {
                "keypoints": xy[None].contiguous(),
                "keypoint_scores": sc[None].contiguous(),
                "descriptors": d[None].contiguous(),
                "image_size": torch.tensor([[float(w), float(h)]], device=device, dtype=torch.float32),
            }

    return [f for f in feats if f is not None]


# ---- Exact 3D Non-Planar GT Assignment (Safe Partial-Cloud & Hard-Negative) ----------------------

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

    corners = torch.stack([c00, c01, c10, c11], dim=1)
    all_fin = torch.isfinite(corners).all(dim=(1, 2))
    c_safe = torch.where(all_fin[:, None, None], corners, torch.zeros_like(corners))
    span = c_safe.max(dim=1).values - c_safe.min(dim=1).values
    smooth = (span[:, 0] <= float(max_corner_jump_px)) & (span[:, 1] <= float(max_corner_jump_px))
    valid = in_bounds & all_fin & smooth

    top = (1.0 - wx) * c_safe[:, 0] + wx * c_safe[:, 1]
    bot = (1.0 - wx) * c_safe[:, 2] + wx * c_safe[:, 3]
    proj = (1.0 - wy) * top + wy * bot
    proj = torch.where(valid.unsqueeze(-1), proj, torch.full_like(proj, float("nan")))
    return proj, valid


@torch.no_grad()
def gt_assignment_3d(
    kp0: torch.Tensor,
    kp1: torch.Tensor,
    pair: FinePair,
    th_pos: float = 3.0,
    th_neg: float = 5.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact 3D non-planar GT assignment with partial-cloud/strut dustbin & ignore-zone rules.

    Returns:
      m0 : (M,) long -> index in [0..N-1] for match, -1 for dustbin, -2 for ignore
      m1 : (N,) long -> index in [0..M-1] for match, -1 for dustbin, -2 for ignore
    """
    dev = kp0.device
    m_len, n_len = int(kp0.shape[0]), int(kp1.shape[0])

    if bool(pair.meta.get("is_negative", False)) or m_len == 0 or n_len == 0:
        return (
            torch.full((m_len,), -1, dtype=torch.long, device=dev),
            torch.full((n_len,), -1, dtype=torch.long, device=dev),
        )

    m0 = torch.full((m_len,), -2, dtype=torch.long, device=dev)
    m1 = torch.full((n_len,), -2, dtype=torch.long, device=dev)

    corr01 = torch.from_numpy(np.ascontiguousarray(pair.corr_0to1, dtype=np.float32)).to(dev)
    corr10 = torch.from_numpy(np.ascontiguousarray(pair.corr_1to0, dtype=np.float32)).to(dev)
    mask0_t = torch.from_numpy(np.ascontiguousarray(pair.mask0, dtype=bool)).to(dev)
    mask1_t = torch.from_numpy(np.ascontiguousarray(pair.mask1, dtype=bool)).to(dev)
    vis_pos0_t = torch.from_numpy(np.ascontiguousarray(pair.vis_pos0, dtype=bool)).to(dev)
    vis_occ0_t = torch.from_numpy(np.ascontiguousarray(pair.vis_occ0, dtype=bool)).to(dev)
    vis_ign0_np = pair.meta.get("vis_ignore0")
    if vis_ign0_np is None:
        vis_ign0_np = np.asarray(pair.mask0, dtype=bool) & (~np.asarray(pair.vis_pos0, dtype=bool)) & (
            ~np.asarray(pair.vis_occ0, dtype=bool)
        )
    vis_ign0_t = torch.from_numpy(np.ascontiguousarray(vis_ign0_np, dtype=bool)).to(dev)

    is_pos0 = _on_valid_torch(kp0, vis_pos0_t) & (~_on_valid_torch(kp0, vis_occ0_t))
    is_occ0 = _on_valid_torch(kp0, vis_occ0_t)

    p01, ok01_raw = sample_corr_map(corr01, kp0)
    ok01 = ok01_raw & _on_valid_torch(p01, mask1_t)

    p10, ok10_raw = sample_corr_map(corr10, kp1)
    ok10 = ok10_raw & _on_valid_torch(p10, mask0_t)

    # Classify satellite keypoints p1 by where corr_1to0(p1) lands inside img0!
    p10_hits_occ0 = ok10 & _on_valid_torch(p10, vis_occ0_t)
    p10_hits_ign0 = ok10 & _on_valid_torch(p10, vis_ign0_t) & (~p10_hits_occ0)
    p10_hits_pos0 = ok10 & _on_valid_torch(p10, vis_pos0_t) & (~p10_hits_occ0)

    # Symmetric 3D reprojection error d = max(||corr_0to1(p0) - p1||, ||p0 - corr_1to0(p1)||)
    inf_val = torch.tensor(float("inf"), device=dev, dtype=torch.float32)
    p01_safe = torch.where(ok01.unsqueeze(-1), p01, torch.zeros_like(p01))
    p10_safe = torch.where(ok10.unsqueeze(-1), p10, torch.zeros_like(p10))

    d01 = torch.cdist(p01_safe, kp1.float())
    d01 = torch.where(ok01[:, None], d01, inf_val)

    d10 = torch.cdist(kp0.float(), p10_safe)
    d10 = torch.where(ok10[None, :], d10, inf_val)

    d = torch.maximum(d01, d10)  # (M, N)

    dmin0, nn0 = d.min(dim=1)
    dmin1, nn1 = d.min(dim=0)
    ar0 = torch.arange(m_len, device=dev)
    mutual = nn1[nn0] == ar0

    # Positive matches ONLY on clear ground on BOTH sides
    pos = is_pos0 & ok01 & mutual & (dmin0 <= float(th_pos)) & p10_hits_pos0[nn0]
    m0[pos] = nn0[pos]
    m1[nn0[pos]] = ar0[pos]

    # Dustbin (-1) on img0:
    #   1) Clear-ground keypoints that are OOB or nearest match > th_neg
    neg0_clear = is_pos0 & (~pos) & ((~ok01) | (dmin0 > float(th_neg)))
    m0[neg0_clear] = -1
    #   2) Opaque cloud / airframe strut keypoints are ALWAYS dustbin (-1)
    m0[is_occ0] = -1
    #   3) Cloud boundary (vis_ignore0) stays ignore (-2)

    # Dustbin (-1) on img1:
    #   1) Unmatched satellite keypoints whose ground projection is OOB or nearest > th_neg (excluding cloud boundary)
    neg1_clear = (m1 < 0) & (~p10_hits_ign0) & (~p10_hits_occ0) & ((~ok10) | (dmin1 > float(th_neg)))
    m1[neg1_clear] = -1
    #   2) Satellite keypoints projecting onto opaque cloud / strut (vis_occ0) are ALWAYS dustbin (-1)
    m1[p10_hits_occ0] = -1
    #   3) Satellite keypoints projecting onto translucent cloud boundary (vis_ignore0) stay ignore (-2)
    m1[p10_hits_ign0] = -2

    return m0, m1


def _sample_corr_map_np(
    corr_hw2: np.ndarray,
    pts_np: np.ndarray,
    max_corner_jump_px: float = 4.0,
) -> Tuple[np.ndarray, np.ndarray]:
    n = int(pts_np.shape[0])
    if n == 0:
        return np.zeros((0, 2), dtype=np.float32), np.zeros((0,), dtype=bool)
    h, w = int(corr_hw2.shape[0]), int(corr_hw2.shape[1])
    x = pts_np[:, 0].astype(np.float32, copy=False)
    y = pts_np[:, 1].astype(np.float32, copy=False)
    in_bounds = (x >= 0.0) & (x <= float(w - 1)) & (y >= 0.0) & (y <= float(h - 1))

    x0 = np.clip(np.floor(x).astype(np.int64), 0, w - 1)
    y0 = np.clip(np.floor(y).astype(np.int64), 0, h - 1)
    x1 = np.clip(x0 + 1, 0, w - 1)
    y1 = np.clip(y0 + 1, 0, h - 1)
    wx = np.clip(x - x0.astype(np.float32), 0.0, 1.0)[:, None]
    wy = np.clip(y - y0.astype(np.float32), 0.0, 1.0)[:, None]

    c00 = corr_hw2[y0, x0]
    c01 = corr_hw2[y0, x1]
    c10 = corr_hw2[y1, x0]
    c11 = corr_hw2[y1, x1]
    corners = np.stack([c00, c01, c10, c11], axis=1)
    all_fin = np.isfinite(corners).all(axis=(1, 2))
    c_safe = np.where(all_fin[:, None, None], corners, np.float32(0.0))
    span = c_safe.max(axis=1) - c_safe.min(axis=1)
    smooth = (span[:, 0] <= float(max_corner_jump_px)) & (span[:, 1] <= float(max_corner_jump_px))
    valid = in_bounds & all_fin & smooth

    top = (np.float32(1.0) - wx) * c_safe[:, 0] + wx * c_safe[:, 1]
    bot = (np.float32(1.0) - wx) * c_safe[:, 2] + wx * c_safe[:, 3]
    proj = ((np.float32(1.0) - wy) * top + wy * bot).astype(np.float32)
    return proj, valid


def _on_valid_np(pts_np: np.ndarray, mask_np: np.ndarray) -> np.ndarray:
    if len(pts_np) == 0:
        return np.zeros((0,), dtype=bool)
    h, w = int(mask_np.shape[0]), int(mask_np.shape[1])
    xy = np.rint(pts_np).astype(np.int64)
    ok = (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
    xc = np.clip(xy[:, 0], 0, w - 1)
    yc = np.clip(xy[:, 1], 0, h - 1)
    return ok & mask_np[yc, xc]


@torch.no_grad()
def gt_assignment_3d_batch(
    kp0_pad: torch.Tensor,
    kp1_pad: torch.Tensor,
    kp0_cpu_t: torch.Tensor,
    kp1_cpu_t: torch.Tensor,
    m_lens: Sequence[int],
    n_lens: Sequence[int],
    pairs: Sequence[FinePair],
    th_pos: float = 3.0,
    th_neg: float = 5.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Bit-exact batched 3D GT assignment: CPU keypoint-only corr sampling + single batched GPU cdist."""
    dev = kp0_pad.device
    b, m_pad = int(kp0_pad.shape[0]), int(kp0_pad.shape[1])
    n_pad = int(kp1_pad.shape[1])
    kp0_cpu = kp0_cpu_t.numpy()
    kp1_cpu = kp1_cpu_t.numpy()

    p01_b = np.zeros((b, m_pad, 2), dtype=np.float32)
    p10_b = np.zeros((b, n_pad, 2), dtype=np.float32)
    ok01_b = np.zeros((b, m_pad), dtype=bool)
    ok10_b = np.zeros((b, n_pad), dtype=bool)
    is_pos0_b = np.zeros((b, m_pad), dtype=bool)
    is_occ0_b = np.zeros((b, m_pad), dtype=bool)
    p10_occ0_b = np.zeros((b, n_pad), dtype=bool)
    p10_ign0_b = np.zeros((b, n_pad), dtype=bool)
    p10_pos0_b = np.zeros((b, n_pad), dtype=bool)
    is_neg_b = np.zeros((b,), dtype=bool)

    for i, pair in enumerate(pairs):
        ml, nl = int(m_lens[i]), int(n_lens[i])
        if bool(pair.meta.get("is_negative", False)) or ml == 0 or nl == 0:
            is_neg_b[i] = True
            continue
        k0n = kp0_cpu[i, :ml]
        k1n = kp1_cpu[i, :nl]
        vpos0 = _on_valid_np(k0n, pair.vis_pos0)
        vocc0 = _on_valid_np(k0n, pair.vis_occ0)
        is_pos0_b[i, :ml] = vpos0 & (~vocc0)
        is_occ0_b[i, :ml] = vocc0

        p01, o01_raw = _sample_corr_map_np(pair.corr_0to1, k0n)
        p01_fin = np.where(o01_raw[:, None], p01, np.float32(0.0))
        o01 = o01_raw & _on_valid_np(p01_fin, pair.mask1)
        p01_b[i, :ml] = np.where(o01[:, None], p01_fin, np.float32(0.0))
        ok01_b[i, :ml] = o01

        p10, o10_raw = _sample_corr_map_np(pair.corr_1to0, k1n)
        p10_fin = np.where(o10_raw[:, None], p10, np.float32(0.0))
        o10 = o10_raw & _on_valid_np(p10_fin, pair.mask0)
        p10_b[i, :nl] = np.where(o10[:, None], p10_fin, np.float32(0.0))
        ok10_b[i, :nl] = o10

        h_occ = o10 & _on_valid_np(p10_fin, pair.vis_occ0)
        h_pos = o10 & _on_valid_np(p10_fin, pair.vis_pos0) & (~h_occ)
        vis_ign0_np = pair.meta.get("vis_ignore0")
        if vis_ign0_np is not None:
            h_ign = o10 & _on_valid_np(p10_fin, vis_ign0_np) & (~h_occ)
        else:
            h_ign = o10 & _on_valid_np(p10_fin, pair.mask0) & (~h_pos) & (~h_occ)
        p10_occ0_b[i, :nl] = h_occ
        p10_pos0_b[i, :nl] = h_pos
        p10_ign0_b[i, :nl] = h_ign

    p01_t = torch.from_numpy(p01_b).to(dev, non_blocking=True)
    p10_t = torch.from_numpy(p10_b).to(dev, non_blocking=True)
    ok01_t = torch.from_numpy(ok01_b).to(dev, non_blocking=True)
    ok10_t = torch.from_numpy(ok10_b).to(dev, non_blocking=True)
    is_pos0_t = torch.from_numpy(is_pos0_b).to(dev, non_blocking=True)
    is_occ0_t = torch.from_numpy(is_occ0_b).to(dev, non_blocking=True)
    p10_occ0_t = torch.from_numpy(p10_occ0_b).to(dev, non_blocking=True)
    p10_ign0_t = torch.from_numpy(p10_ign0_b).to(dev, non_blocking=True)
    p10_pos0_t = torch.from_numpy(p10_pos0_b).to(dev, non_blocking=True)
    is_neg_t = torch.from_numpy(is_neg_b).to(dev, non_blocking=True)

    v0_len = torch.arange(m_pad, device=dev)[None, :] < torch.tensor(m_lens, device=dev, dtype=torch.long)[:, None]
    v1_len = torch.arange(n_pad, device=dev)[None, :] < torch.tensor(n_lens, device=dev, dtype=torch.long)[:, None]

    inf_v = torch.tensor(float("inf"), device=dev, dtype=torch.float32)
    d01 = torch.cdist(p01_t, kp1_pad.float())
    d01 = torch.where(ok01_t[:, :, None] & v1_len[:, None, :], d01, inf_v)
    d10 = torch.cdist(kp0_pad.float(), p10_t)
    d10 = torch.where(v0_len[:, :, None] & ok10_t[:, None, :], d10, inf_v)
    d = torch.maximum(d01, d10)

    dmin0, nn0 = d.min(dim=2)
    dmin1, nn1 = d.min(dim=1)
    ar0 = torch.arange(m_pad, device=dev)[None, :].expand(b, m_pad)
    mutual = nn1.gather(1, nn0) == ar0

    pos = is_pos0_t & ok01_t & mutual & (dmin0 <= float(th_pos)) & p10_pos0_t.gather(1, nn0) & (~is_neg_t[:, None])
    g0 = torch.full((b, m_pad), -2, dtype=torch.long, device=dev)
    g1 = torch.full((b, n_pad), -2, dtype=torch.long, device=dev)
    g0 = torch.where(pos, nn0, g0)
    b_idx, m_idx = torch.nonzero(pos, as_tuple=True)
    g1[b_idx, nn0[b_idx, m_idx]] = m_idx

    neg0_clear = is_pos0_t & (~pos) & ((~ok01_t) | (dmin0 > float(th_neg)))
    g0 = torch.where(neg0_clear | is_occ0_t, torch.full_like(g0, -1), g0)

    neg1_clear = (g1 < 0) & (~p10_ign0_t) & (~p10_occ0_t) & ((~ok10_t) | (dmin1 > float(th_neg)))
    g1 = torch.where((neg1_clear | p10_occ0_t) & v1_len, torch.full_like(g1, -1), g1)
    g1 = torch.where(p10_ign0_t & v1_len, torch.full_like(g1, -2), g1)

    g0 = torch.where(is_neg_t[:, None] & v0_len, torch.full_like(g0, -1), g0)
    g1 = torch.where(is_neg_t[:, None] & v1_len, torch.full_like(g1, -1), g1)
    g0 = torch.where(v0_len, g0, torch.full_like(g0, -2))
    g1 = torch.where(v1_len, g1, torch.full_like(g1, -2))
    return g0, g1, is_neg_t


# ---- Batched 9-Layer Deep-Supervised Forward & Loss (Native bf16/fp16/fp32) ----------------------

def _pad_feats(fs: Sequence[Dict[str, torch.Tensor]], key: str, n: int, fill: float = 0.0) -> torch.Tensor:
    out = []
    for f in fs:
        v = f[key][0]
        pad = n - int(v.shape[0])
        if pad > 0:
            v = torch.cat([v, v.new_full((pad, *v.shape[1:]), fill)], dim=0)
        out.append(v)
    return torch.stack(out, dim=0)


def _attn_masks(m0: torch.Tensor, m1: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    p0, p1 = ~m0, ~m1
    s0 = torch.zeros_like(m0)
    s0[:, -1] = True
    s1 = torch.zeros_like(m1)
    s1[:, -1] = True
    self0 = (m0[:, :, None] & m0[:, None, :]) | (p0[:, :, None] & p0[:, None, :])
    self1 = (m1[:, :, None] & m1[:, None, :]) | (p1[:, :, None] & p1[:, None, :])
    cross = (m0[:, :, None] & m1[:, None, :]) | (p0[:, :, None] & s1[:, None, :]) | (s0[:, :, None] & p1[:, None, :])
    return self0[:, None], cross[:, None], self1[:, None]


def _masked_assignment(
    la: nn.Module,
    d0: torch.Tensor,
    d1: torch.Tensor,
    m0: torch.Tensor,
    m1: torch.Tensor,
) -> torch.Tensor:
    md0, md1 = la.final_proj(d0), la.final_proj(d1)
    dd = md0.shape[-1]
    scale = dd**-0.25
    md0 = md0 * scale
    md1 = md1 * scale
    sim = torch.bmm(md0, md1.transpose(1, 2)).float()
    valid = m0[:, :, None] & m1[:, None, :]
    sim = sim.masked_fill(~valid, NEG_PAD_LOGIT)
    z0 = la.matchability(d0).float()
    z1 = la.matchability(d1).float()
    b, m, n = sim.shape
    cert = F.logsigmoid(z0) + F.logsigmoid(z1).transpose(1, 2)
    sc = sim.new_zeros((b, m + 1, n + 1))
    sc[:, :m, :n] = F.log_softmax(sim, dim=2) + F.log_softmax(sim, dim=1) + cert
    sc[:, :-1, -1] = F.logsigmoid(-z0.squeeze(-1))
    sc[:, -1, :-1] = F.logsigmoid(-z1.squeeze(-1))
    return sc


class _LightGlueTrainWrapper(nn.Module):
    """DDP- & torch.compile-compatible wrapper running LightGlue's 9-layer deep-supervised forward."""

    def __init__(self, lg: LightGlue) -> None:
        super().__init__()
        self.lg = lg

    def forward(
        self,
        k0: torch.Tensor,
        k1: torch.Tensor,
        desc0: torch.Tensor,
        desc1: torch.Tensor,
        m0: torch.Tensor,
        m1: torch.Tensor,
    ) -> Tuple[List[torch.Tensor], List[Tuple[torch.Tensor, torch.Tensor]]]:
        d0 = self.lg.input_proj(desc0)
        d1 = self.lg.input_proj(desc1)
        e0 = self.lg.posenc(k0).to(dtype=d0.dtype)
        e1 = self.lg.posenc(k1).to(dtype=d1.dtype)
        use_1d_key_mask = d0.device.type == "cuda"
        if use_1d_key_mask:
            # 1D contiguous key-padding masks (B,1,1,L) guarantee stride(-1)==1 for fused cuDNN/MemEff SDPA
            km0 = m0[:, None, None, :].contiguous()
            km1 = m1[:, None, None, :].contiguous()
            self0 = cross = self1 = None
        else:
            km0 = km1 = None
            self0, cross, self1 = _attn_masks(m0, m1)

        scores: List[torch.Tensor] = []
        tokens: List[Tuple[torch.Tensor, torch.Tensor]] = []
        n_layers = int(self.lg.conf.n_layers)
        for i in range(n_layers):
            t = self.lg.transformers[i]
            if use_1d_key_mask and t.cross_attn.flash is not None:
                d0 = t.self_attn(d0, e0, km0)
                d1 = t.self_attn(d1, e1, km1)
                cb = t.cross_attn
                qk0, qk1 = cb.to_qk(d0), cb.to_qk(d1)
                v0, v1 = cb.to_v(d0), cb.to_v(d1)
                qk0 = qk0.unflatten(-1, (cb.heads, -1)).transpose(1, 2)
                qk1 = qk1.unflatten(-1, (cb.heads, -1)).transpose(1, 2)
                v0 = v0.unflatten(-1, (cb.heads, -1)).transpose(1, 2)
                v1 = v1.unflatten(-1, (cb.heads, -1)).transpose(1, 2)
                cm0 = cb.flash(qk0, qk1, v1, km1)
                cm1 = cb.flash(qk1, qk0, v0, km0)
                cm0 = cb.to_out(cm0.transpose(1, 2).flatten(start_dim=-2))
                cm1 = cb.to_out(cm1.transpose(1, 2).flatten(start_dim=-2))
                d0 = d0 + cb.ffn(torch.cat([d0, cm0], -1))
                d1 = d1 + cb.ffn(torch.cat([d1, cm1], -1))
            else:
                if self0 is None:
                    self0, cross, self1 = _attn_masks(m0, m1)
                d0 = t.self_attn(d0, e0, self0)
                d1 = t.self_attn(d1, e1, self1)
                d0, d1 = t.cross_attn(d0, d1, cross)
            scores.append(_masked_assignment(self.lg.log_assignment[i], d0, d1, m0, m1))
            if i < n_layers - 1:
                tokens.append(self.lg.token_confidence[i](d0.detach(), d1.detach()))
        return scores, tokens


def _bce_masked(p: torch.Tensor, y: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    pf = p.float().clamp(1e-6, 1.0 - 1e-6)
    yf = y.float()
    loss = -(yf * torch.log(pf) + (1.0 - yf) * torch.log1p(-pf))
    return torch.where(valid, loss, torch.zeros_like(loss)).sum(dim=1) / valid.sum(dim=1).clamp(min=1)


def compute_lightglue_batch_loss(
    wrapper: nn.Module,
    f0s: Sequence[Dict[str, torch.Tensor]],
    f1s: Sequence[Dict[str, torch.Tensor]],
    pairs: Sequence[FinePair],
    lg_cfg: LightGlueTrainConfig,
    neg_loss_weight: float,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    static_pad_len: Optional[int] = None,
) -> Tuple[torch.Tensor, List[Dict[str, float]]]:
    """Batched 9-layer deep-supervised NLL + detached token-confidence BCE with weighted negative pairs."""
    b = len(f0s)
    m_lens = [int(f["keypoints"].shape[1]) for f in f0s]
    n_lens = [int(f["keypoints"].shape[1]) for f in f1s]
    raw_m_max = max(m_lens)
    raw_n_max = max(n_lens)
    if device.type == "cuda":
        # 1D key-padding masks need no +1 sink slot; static pad keeps torch.compile graph fixed (0 recompiles)
        m_max = max(int(static_pad_len or 0), raw_m_max)
        n_max = max(int(static_pad_len or 0), raw_n_max)
    else:
        m_max = raw_m_max + 1  # +1 sink slot for CPU 4D fallback
        n_max = raw_n_max + 1

    v0 = torch.arange(m_max, device=device)[None, :] < torch.tensor(m_lens, device=device, dtype=torch.long)[:, None]
    v1 = torch.arange(n_max, device=device)[None, :] < torch.tensor(n_lens, device=device, dtype=torch.long)[:, None]
    sz0 = torch.cat([f["image_size"] for f in f0s], dim=0)
    sz1 = torch.cat([f["image_size"] for f in f1s], dim=0)

    kp0_pad = _pad_feats(f0s, "keypoints", m_max)
    kp1_pad = _pad_feats(f1s, "keypoints", n_max)
    # Kick off non-blocking keypoint copy before launching GPU forward so CPU corr sampling overlaps!
    kp0_cpu_t = kp0_pad.detach().to("cpu", non_blocking=True)
    kp1_cpu_t = kp1_pad.detach().to("cpu", non_blocking=True)

    k0 = normalize_keypoints(kp0_pad, sz0).clone()
    k1 = normalize_keypoints(kp1_pad, sz1).clone()
    desc0 = _pad_feats(f0s, "descriptors", m_max).detach().float().contiguous()
    desc1 = _pad_feats(f1s, "descriptors", n_max).detach().float().contiguous()

    with _amp_context(amp_enabled, amp_dtype, device):
        scores, tokens = wrapper(k0, k1, desc0, desc1, v0, v1)

    # Exact 3D non-planar GT assignment (overlaps CPU keypoint-only corr sampling with GPU forward!)
    g0, g1, nm = gt_assignment_3d_batch(
        kp0_pad,
        kp1_pad,
        kp0_cpu_t,
        kp1_cpu_t,
        m_lens,
        n_lens,
        pairs,
        th_pos=float(lg_cfg.th_pos_px),
        th_neg=float(lg_cfg.th_neg_px),
    )
    pos = g0 >= 0
    n0 = g0 == -1
    n1 = g1 == -1
    npos = pos.sum(dim=1)
    nneg = n0.sum(dim=1) + n1.sum(dim=1)
    gi = g0.clamp(min=0)[..., None]

    # Per-layer double-softmax NLL (0.5 * L_pos + 0.5 * L_neg for positive pairs; L_neg for negative pairs)
    per_layer = []
    for s in scores:
        sf = s.float()
        lp = sf[:, :-1, :-1].gather(2, gi)[..., 0]
        sum_pos = torch.where(pos, lp, torch.zeros_like(lp)).sum(dim=1)
        sum_neg = (
            torch.where(n0, sf[:, :-1, -1], torch.zeros_like(lp)).sum(dim=1)
            + torch.where(n1, sf[:, -1, :-1], torch.zeros_like(sf[:, -1, :-1])).sum(dim=1)
        )
        l_pos = torch.where(npos > 0, -sum_pos / npos.clamp(min=1), torch.zeros_like(sum_pos))
        l_neg = torch.where(nneg > 0, -sum_neg / nneg.clamp(min=1), torch.zeros_like(sum_neg))
        per_layer.append(torch.where(nm, l_neg, 0.5 * l_pos + 0.5 * l_neg))

    per_stack = torch.stack(per_layer, dim=0)  # (L, B)
    l_nll = per_stack.mean(dim=0)  # (B,)

    # Detached token-confidence BCE across layers 0..L-2
    conf_w = float(lg_cfg.conf_weight)
    if conf_w > 0.0 and tokens:
        cmask = torch.cat([v1, torch.ones_like(v1[:, :1])], dim=1)[:, None, :]
        rmask = torch.cat([v0, torch.ones_like(v0[:, :1])], dim=1)[:, :, None]
        ninf = float("-inf")

        def _argmaxes(s_mat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            return (
                s_mat[:, :-1, :].masked_fill(~cmask, ninf).argmax(dim=2),
                s_mat[:, :, :-1].masked_fill(~rmask, ninf).argmax(dim=1),
            )

        with torch.no_grad():
            fin0, fin1 = _argmaxes(scores[-1].detach().float())
            cur_args = [_argmaxes(s.detach().float()) for s in scores[:-1]]
        cs = []
        for (t0, t1), (c0, c1) in zip(tokens, cur_args):
            cs.append(_bce_masked(t0, c0 == fin0, v0))
            cs.append(_bce_masked(t1, c1 == fin1, v1))
        l_conf = torch.stack(cs, dim=0).mean(dim=0)
    else:
        l_conf = torch.zeros_like(l_nll)

    # Apply lg_neg_loss_weight (default 0.40) strictly to negative pairs!
    pair_weights = torch.where(nm, torch.full_like(l_nll, float(neg_loss_weight)), torch.ones_like(l_nll))
    per_pair_loss = (l_nll + conf_w * l_conf) * pair_weights
    total_loss = per_pair_loss.mean()

    with torch.no_grad():
        p = scores[-1].detach().float()[:, :-1, :-1].exp()
        p = torch.where(v0[:, :, None] & v1[:, None, :], p, torch.zeros_like(p))
        b0, b1 = p.argmax(dim=2), p.argmax(dim=1)
        ar = torch.arange(m_max, device=device).expand(b, m_max)
        ok = (b1.gather(1, b0) == ar) & (p.gather(2, b0[..., None])[..., 0] > 0.1) & v0
        pred = torch.where(ok, b0, torch.full_like(b0, -1))
        n_pred = (pred >= 0).sum(dim=1)
        correct = ((pred >= 0) & (pred == g0)).sum(dim=1)
        neg_pred = torch.where(nm, n_pred, torch.zeros_like(n_pred))
        st_rows = torch.stack(
            [
                per_pair_loss.detach(),
                l_nll.detach(),
                l_conf.detach(),
                npos.float(),
                n_pred.float(),
                correct.float(),
                neg_pred.float(),
                nm.float(),
            ],
            dim=1,
        ).cpu().tolist()

    stats = [
        {
            "loss": r[0],
            "nll": r[1],
            "conf": r[2],
            "n_gt": r[3],
            "n_pred": r[4],
            "correct": r[5],
            "neg_pred": r[6],
            "is_neg": r[7],
        }
        for r in st_rows
    ]
    return total_loss, stats


@torch.no_grad()
def _infer_lg_full_native(
    lg: LightGlue,
    f0: Dict[str, torch.Tensor],
    f1: Dict[str, torch.Tensor],
    amp_enabled: bool,
    amp_dtype: torch.dtype,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray]:
    """Run all 9 unpruned layers of `lg` in native autocast dtype (never hard-casting bf16 -> fp16)."""
    m = int(f0["keypoints"].shape[1])
    n = int(f1["keypoints"].shape[1])
    if m == 0 or n == 0:
        return np.zeros((0, 2), dtype=np.int64), np.zeros((0,), dtype=np.float32)

    k0 = normalize_keypoints(f0["keypoints"], f0["image_size"]).clone()
    k1 = normalize_keypoints(f1["keypoints"], f1["image_size"]).clone()
    desc0 = f0["descriptors"].detach().float().contiguous()
    desc1 = f1["descriptors"].detach().float().contiguous()

    with _amp_context(amp_enabled, amp_dtype, device):
        d0 = lg.input_proj(desc0)
        d1 = lg.input_proj(desc1)
        e0 = lg.posenc(k0).to(dtype=d0.dtype)
        e1 = lg.posenc(k1).to(dtype=d1.dtype)
        for i in range(int(lg.conf.n_layers)):
            d0, d1 = lg.transformers[i](d0, d1, e0, e1)
        scores, _ = lg.log_assignment[-1](d0, d1)

    m0, _, mscores0, _ = filter_matches(scores.float(), float(lg.conf.filter_threshold))
    valid = m0[0] > -1
    idx0 = torch.where(valid)[0]
    idx1 = m0[0][valid]
    matches = torch.stack([idx0, idx1], dim=-1).cpu().numpy().astype(np.int64)
    m_sc = mscores0[0][valid].cpu().numpy().astype(np.float32)
    return matches, m_sc


# ---- Deterministic Step Dataset (Positive + 8% Hard-Distractor / Cloud Negatives) ----------------

def _worker_init_fn(worker_id: int) -> None:
    set_single_thread_env(128)


def _collate_identity(batch: List[FinePair]) -> List[FinePair]:
    return batch


class LightGlueStepDataset(Dataset):
    """Deterministic step-aligned dataset generating Pass-1/Pass-2 positive & negative FinePairs.

    Negative pairs (`lg_neg_pair_prob`, default 8%) are sampled independently per item using
    `sample_hard_distractor` (70%) and `cloud_negative` (30%), so negative supervision works
    identically even at `batch_size = 1`.
    """

    def __init__(
        self,
        work_dir: str,
        storage_mode: str,
        phys_cfg: PhysicsConfig,
        lg_cfg: LightGlueTrainConfig,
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
        self.lg_cfg = lg_cfg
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
        rem = max(0, self.total_steps - self.start_step)
        return rem * self.local_batch_size

    def __getitem__(self, idx: int) -> FinePair:
        store = self._get_store()
        n_store = max(1, len(store))
        step_idx = self.start_step + (idx // self.local_batch_size)
        in_batch = idx % self.local_batch_size
        global_idx = step_idx * (self.local_batch_size * self.world_size) + self.rank * self.local_batch_size + in_batch

        step_rng = np.random.default_rng(np.random.SeedSequence([self.seed, step_idx, 521]))
        buckets = tuple(self.lg_cfg.crop_buckets)
        bucket = int(buckets[int(step_rng.integers(0, len(buckets)))])
        regime = "pass2_dem_persp" if float(step_rng.random()) < float(self.lg_cfg.pass2_frac) else "pass1_northup"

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

        sample_rng = np.random.default_rng(np.random.SeedSequence([self.seed, global_idx, 1291]))
        raw = store.get_sample(sample_idx)

        def _slim_pair(p: FinePair) -> FinePair:
            p.meta.pop("alpha0", None)
            p.meta.pop("vis_ignore0", None)
            ok = int(p.mask0.sum()) >= 64 and int(p.mask1.sum()) >= 64
            p.meta["_valid"] = ok
            if ok:
                p = p._replace(
                    img0=fill_invalid(p.img0, p.mask0),
                    img1=fill_invalid(p.img1, p.mask1),
                )
                mpx = int(self.lg_cfg.valid_margin_px)
                p.meta["_mask0_eroded"] = _erode_mask_np(p.mask0, mpx)
                p.meta["_mask1_eroded"] = _erode_mask_np(p.mask1, mpx)
            return p

        if float(sample_rng.random()) < float(self.phys_cfg.lg_neg_pair_prob):
            hard_frac = float(self.phys_cfg.lg_hard_distractor_frac)
            want_hard = float(sample_rng.random()) < hard_frac
            distractor = store.sample_hard_distractor(sample_idx, sample_rng, min_dist_m=1000.0, max_dist_m=5000.0)
            if want_hard:
                if distractor is not None:
                    return _slim_pair(
                        generate_negative_fine_pair(
                            raw,
                            distractor,
                            phys_cfg=self.phys_cfg,
                            train_cfg=self.lg_cfg,
                            rng=sample_rng,
                            neg_type="hard_distractor",
                            regime=regime,
                            crop_bucket=bucket,
                        )
                    )
                # If configured for hard-distractor-only (hard_frac >= 1.0) and no zero-overlap distractor exists,
                # cleanly fall through to a positive pair rather than injecting overlapping or cloud negatives!
                if hard_frac >= 1.0:
                    return _slim_pair(
                        generate_fine_pair(
                            raw,
                            phys_cfg=self.phys_cfg,
                            train_cfg=self.lg_cfg,
                            rng=sample_rng,
                            regime=regime,
                            crop_bucket=bucket,
                        )
                    )
            return _slim_pair(
                generate_negative_fine_pair(
                    raw,
                    distractor,
                    phys_cfg=self.phys_cfg,
                    train_cfg=self.lg_cfg,
                    rng=sample_rng,
                    neg_type="cloud_negative",
                    regime=regime,
                    crop_bucket=bucket,
                )
            )

        return _slim_pair(
            generate_fine_pair(
                raw,
                phys_cfg=self.phys_cfg,
                train_cfg=self.lg_cfg,
                rng=sample_rng,
                regime=regime,
                crop_bucket=bucket,
            )
        )


# ---- Safety-Constrained Production Validation (`val_lg`) -----------------------------------------

def _build_val_suite_lg(
    work_dir: str,
    storage_mode: str,
    cfg: RunConfig,
    rank: int,
    world_size: int,
) -> Tuple[List[FinePair], List[FinePair], List[FinePair]]:
    """Build deterministic held-out val positive pairs (4 alt bands), hard distractors, & cloud negatives."""
    handle = PreparedDataHandle.open(work_dir)
    val_store = handle.open_store(split="val", storage_mode=storage_mode)
    if len(val_store) == 0:
        val_store = handle.open_store(split="train", storage_mode=storage_mode)

    n_pos = max(4, int(cfg.lightglue.val_samples))
    n_hard = max(2, min(64, n_pos // 4))
    n_cloud = max(2, min(64, n_pos // 4))

    buckets = tuple(cfg.lightglue.crop_buckets)
    views = tuple(cfg.lightglue.views)

    pos_pairs: List[FinePair] = []
    for i in range(rank, n_pos, world_size):
        rng = np.random.default_rng(np.random.SeedSequence([int(cfg.seed) + 88881, i]))
        raw = dict(val_store.get_sample(i % len(val_store)))
        bname, lo_a, hi_a = ALTITUDE_BANDS[i % len(ALTITUDE_BANDS)]
        raw["alt_hint"] = float(np.exp(rng.uniform(math.log(lo_a), math.log(hi_a))))
        regime = "pass2_dem_persp" if (i % 5) >= 3 else "pass1_northup"
        pair = generate_fine_pair(
            raw,
            phys_cfg=cfg.physics,
            train_cfg=cfg.lightglue,
            rng=rng,
            regime=regime,
            view_mode=views[i % len(views)],
            crop_bucket=int(buckets[i % len(buckets)]),
        )
        pair.meta["val_band"] = bname
        pos_pairs.append(pair)

    hard_pairs: List[FinePair] = []
    for i in range(rank, n_hard, world_size):
        rng = np.random.default_rng(np.random.SeedSequence([int(cfg.seed) + 88882, i]))
        s_idx = i % len(val_store)
        raw = val_store.get_sample(s_idx)
        dist_s = val_store.sample_hard_distractor(s_idx, rng, min_dist_m=1000.0, max_dist_m=5000.0)
        if dist_s is None:
            # Never silently pair overlapping ground crops into hard_pairs!
            continue
        regime = "pass2_dem_persp" if (i % 5) >= 3 else "pass1_northup"
        pair = generate_negative_fine_pair(
            raw,
            dist_s,
            phys_cfg=cfg.physics,
            train_cfg=cfg.lightglue,
            rng=rng,
            neg_type="hard_distractor",
            regime=regime,
            view_mode=views[i % len(views)],
            crop_bucket=int(buckets[i % len(buckets)]),
        )
        hard_pairs.append(pair)

    cloud_pairs: List[FinePair] = []
    for i in range(rank, n_cloud, world_size):
        rng = np.random.default_rng(np.random.SeedSequence([int(cfg.seed) + 88883, i]))
        s_idx = i % len(val_store)
        raw = val_store.get_sample(s_idx)
        dist_s = val_store.sample_hard_distractor(s_idx, rng, min_dist_m=1000.0, max_dist_m=5000.0)
        regime = "pass2_dem_persp" if (i % 5) >= 3 else "pass1_northup"
        pair = generate_negative_fine_pair(
            raw,
            dist_s,
            phys_cfg=cfg.physics,
            train_cfg=cfg.lightglue,
            rng=rng,
            neg_type="cloud_negative",
            regime=regime,
            view_mode=views[i % len(views)],
            crop_bucket=int(buckets[i % len(buckets)]),
        )
        cloud_pairs.append(pair)

    return pos_pairs, hard_pairs, cloud_pairs


def _check_magsac_accept(
    p0: np.ndarray,
    p1: np.ndarray,
    pair: Optional[FinePair] = None,
    min_inliers: int = 30,
) -> Tuple[bool, bool, int]:
    """Run USAC_MAGSAC (3.0 px) matching production acceptance proxy.

    Returns `(passed_inliers, answer_ok, n_inliers)`.
    """
    if len(p0) < 8:
        return False, False, 0
    cv2.setRNGSeed(0)
    Hh, inl = cv2.findHomography(
        p0.astype(np.float64),
        p1.astype(np.float64),
        cv2.USAC_MAGSAC,
        3.0,
        maxIters=10000,
        confidence=0.9999,
    )
    if Hh is None or inl is None:
        return False, False, 0
    n_inl = int(inl.sum())
    if n_inl < int(min_inliers):
        return False, False, n_inl

    if pair is None:
        return True, False, n_inl

    # Find clear-ground query center closest to image midpoint with finite 3D correspondence
    h0, w0 = pair.img0.shape[:2]
    cy, cx = 0.5 * (h0 - 1), 0.5 * (w0 - 1)
    fin = np.isfinite(pair.corr_0to1[..., 0]) & np.isfinite(pair.corr_0to1[..., 1]) & pair.vis_pos0
    if not fin.any():
        fin = np.isfinite(pair.corr_0to1[..., 0]) & np.isfinite(pair.corr_0to1[..., 1]) & pair.mask0
    if not fin.any():
        return True, False, n_inl

    ys, xs = np.nonzero(fin)
    best_i = int(np.argmin((xs - cx) ** 2 + (ys - cy) ** 2))
    qx, qy = float(xs[best_i]), float(ys[best_i])
    gt_u1 = float(pair.corr_0to1[ys[best_i], xs[best_i], 0])
    gt_v1 = float(pair.corr_0to1[ys[best_i], xs[best_i], 1])

    pred = Hh @ np.array([qx, qy, 1.0], dtype=np.float64)
    if abs(pred[2]) < 1e-8:
        return True, False, n_inl
    err_px = math.hypot(pred[0] / pred[2] - gt_u1, pred[1] / pred[2] - gt_v1)
    return True, (err_px <= 10.0), n_inl


@torch.no_grad()
def val_lg(
    lg: LightGlue,
    disk: DISK,
    pos_pairs: Sequence[FinePair],
    hard_pairs: Sequence[FinePair],
    cloud_pairs: Sequence[FinePair],
    lg_cfg: LightGlueTrainConfig,
    device: torch.device,
    amp_enabled: bool,
    amp_dtype: torch.dtype,
) -> Dict[str, Any]:
    """Production validation (`adaptive=False`, `max_kp_val=2048`, 3 px erosion, Pass-2 subpixel)."""
    lg.eval()
    disk.eval()
    max_kp = int(lg_cfg.max_kp_val)
    margin_px = int(lg_cfg.valid_margin_px)
    subpx_p2 = bool(lg_cfg.subpixel_pass2)
    th_pos = float(lg_cfg.th_pos_px)

    tot_correct, tot_pred, tot_gt, tot_ok, tot_pos_n = 0.0, 0.0, 0.0, 0.0, 0.0
    band_ok: Dict[str, List[float]] = {b[0]: [0.0, 0.0] for b in ALTITUDE_BANDS}

    for pair in pos_pairs:
        if int(pair.mask0.sum()) < 64 or int(pair.mask1.sum()) < 64:
            continue
        is_p2 = str(pair.meta.get("regime", "")) == "pass2_dem_persp"
        subpx = subpx_p2 and is_p2
        f0 = extract_disk_batch(
            disk, [pair.img0], [pair.mask0], [subpx], max_kp, margin_px, device, amp_enabled, amp_dtype
        )[0]
        f1 = extract_disk_batch(
            disk, [pair.img1], [pair.mask1], [subpx], max_kp, margin_px, device, amp_enabled, amp_dtype
        )[0]

        g0, _ = gt_assignment_3d(
            f0["keypoints"][0], f1["keypoints"][0], pair, th_pos=th_pos, th_neg=float(lg_cfg.th_neg_px)
        )
        matches, _ = _infer_lg_full_native(lg, f0, f1, amp_enabled, amp_dtype, device)

        n_gt = int((g0 >= 0).sum().item())
        n_pred = int(len(matches))
        n_corr = 0
        if n_pred > 0:
            kp0_np = f0["keypoints"][0].cpu().numpy()
            kp1_np = f1["keypoints"][0].cpu().numpy()
            p0_m = kp0_np[matches[:, 0]]
            p1_m = kp1_np[matches[:, 1]]
            g0_cpu = g0.cpu().numpy()
            n_corr = int(np.sum(g0_cpu[matches[:, 0]] == matches[:, 1]))
            _, ans_ok, _ = _check_magsac_accept(p0_m, p1_m, pair=pair, min_inliers=30)
        else:
            ans_ok = False

        tot_correct += float(n_corr)
        tot_pred += float(n_pred)
        tot_gt += float(n_gt)
        tot_ok += 1.0 if ans_ok else 0.0
        tot_pos_n += 1.0

        bname = str(pair.meta.get("val_band", ""))
        if bname in band_ok:
            band_ok[bname][0] += 1.0 if ans_ok else 0.0
            band_ok[bname][1] += 1.0

    def _eval_neg_group(neg_pairs: Sequence[FinePair]) -> Tuple[float, float]:
        fa_cnt, n_cnt = 0.0, 0.0
        for pair in neg_pairs:
            if int(pair.mask0.sum()) < 64 or int(pair.mask1.sum()) < 64:
                continue
            is_p2 = str(pair.meta.get("regime", "")) == "pass2_dem_persp"
            subpx = subpx_p2 and is_p2
            f0 = extract_disk_batch(
                disk, [pair.img0], [pair.mask0], [subpx], max_kp, margin_px, device, amp_enabled, amp_dtype
            )[0]
            f1 = extract_disk_batch(
                disk, [pair.img1], [pair.mask1], [subpx], max_kp, margin_px, device, amp_enabled, amp_dtype
            )[0]
            matches, _ = _infer_lg_full_native(lg, f0, f1, amp_enabled, amp_dtype, device)
            n_cnt += 1.0
            if len(matches) >= 8:
                p0_m = f0["keypoints"][0][matches[:, 0]].cpu().numpy()
                p1_m = f1["keypoints"][0][matches[:, 1]].cpu().numpy()
                passed, _, _ = _check_magsac_accept(p0_m, p1_m, pair=None, min_inliers=30)
                if passed:
                    fa_cnt += 1.0
        return fa_cnt, n_cnt

    hard_fa, hard_n = _eval_neg_group(hard_pairs)
    cloud_fa, cloud_n = _eval_neg_group(cloud_pairs)

    flat = [tot_correct, tot_pred, tot_gt, tot_ok, tot_pos_n, hard_fa, hard_n, cloud_fa, cloud_n]
    for bname, _, _ in ALTITUDE_BANDS:
        flat.extend(band_ok[bname])
    red = _all_reduce_sum(flat, device)

    r_corr, r_pred, r_gt, r_ok, r_pos_n = red[0], red[1], red[2], red[3], red[4]
    r_hfa, r_hn, r_cfa, r_cn = red[5], red[6], red[7], red[8]

    val_prec = r_corr / max(1.0, r_pred)
    val_recall = r_corr / max(1.0, r_gt)
    val_answer_ok = r_ok / max(1.0, r_pos_n)
    val_hard_neg_fa = r_hfa / max(1.0, r_hn)
    val_cloud_neg_fa = r_cfa / max(1.0, r_cn)

    # Safety-constrained selection score: maximize val_answer_ok + 1e-3 * val_prec subject to FA caps!
    safe = (val_hard_neg_fa <= float(lg_cfg.val_max_hard_neg_fa)) and (
        val_cloud_neg_fa <= float(lg_cfg.val_max_cloud_neg_fa)
    )
    fa_excess = max(0.0, val_hard_neg_fa - float(lg_cfg.val_max_hard_neg_fa)) + max(
        0.0, val_cloud_neg_fa - float(lg_cfg.val_max_cloud_neg_fa)
    )
    raw_score = val_answer_ok + 1e-3 * val_prec
    sel_score = raw_score if safe else (raw_score - 10.0 - 100.0 * fa_excess)

    out: Dict[str, Any] = {
        "val_answer_ok": val_answer_ok,
        "val_prec": val_prec,
        "val_recall": val_recall,
        "val_hard_neg_fa": val_hard_neg_fa,
        "val_cloud_neg_fa": val_cloud_neg_fa,
        "val_safe": bool(safe),
        "val_selection_score": sel_score,
        "val_pos_n": int(round(r_pos_n)),
        "val_hard_neg_n": int(round(r_hn)),
        "val_cloud_neg_n": int(round(r_cn)),
    }
    offset = 9
    for bname, _, _ in ALTITUDE_BANDS:
        bok, bn = red[offset], red[offset + 1]
        offset += 2
        out[f"band_{bname}_ok"] = bok / max(1.0, bn)
        out[f"band_{bname}_n"] = int(round(bn))

    lg.train()
    return out


# ---- Native Production Export & DiskLG Round-Trip Verification -----------------------------------

def _write_sha256_sidecar(pt_path: Path) -> str:
    digest = sha256_file(pt_path)
    sidecar = Path(f"{pt_path}.sha256")
    tmp = Path(f"{sidecar}.tmp")
    tmp.write_text(f"{digest}  {pt_path.name}\n", encoding="utf-8")
    os.replace(tmp, sidecar)
    return digest


def _export_native_lg(
    lg: LightGlue,
    run_dir: Path,
    disk_weights_path: Optional[str],
    disk_weights_sha256: str,
    meta: Dict[str, Any],
    ckpt_mgr: Optional[DriveCheckpointManager] = None,
    filename: str = "lg_disk.pt",
    verify_roundtrip: bool = True,
) -> Path:
    export_dir = run_dir / "exports"
    export_dir.mkdir(parents=True, exist_ok=True)
    export_pt = export_dir / filename
    payload = {
        "lg": {k: v.detach().cpu() for k, v in lg.state_dict().items()},
        "disk_weights_sha256": str(disk_weights_sha256),
        "meta": dict(meta),
    }
    atomic_torch_save(payload, export_pt)
    _write_sha256_sidecar(export_pt)

    # Round-trip verification via production sd.disklg.DiskLG (strict=True!)
    if verify_roundtrip:
        if disk_weights_path is not None and os.path.isfile(disk_weights_path):
            _ = DiskLG(
                disk_weights_path,
                str(export_pt),
                device="cpu",
                adaptive=False,
                load_adaptive=True,
            )
        else:
            chk_lg = LightGlue(
                features=None,
                input_dim=128,
                weights=None,
                depth_confidence=-1,
                width_confidence=-1,
                filter_threshold=0.1,
            )
            sd_loaded = torch.load(str(export_pt), map_location="cpu", weights_only=False)
            chk_lg.load_state_dict(sd_loaded["lg"], strict=True)

    if ckpt_mgr is not None and ckpt_mgr.drive_enabled:
        ckpt_mgr.upload_file_now(
            export_pt,
            f"exports/{filename}",
            priority=DriveCheckpointManager.PRIORITY_BEST,
            upload_sha_sidecar=True,
            coalesce=False,
        )
    return export_pt


# ---- CLI & Main ----------------------------------------------------------------------------------

def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Stage 2 — MINIMA-style LightGlue cross-modal fine-tuning trainer.")
    ap.add_argument("--work-dir", required=True, help="Prepared data directory containing prepared_manifest.json")
    ap.add_argument("--run-dir", required=True, help="Output directory for checkpoints, logs, and lg_disk.pt export")
    ap.add_argument("--config", default=None, help="Optional TOML configuration file")
    ap.add_argument("--preset", default=None, help="Optional hardware preset override")
    ap.add_argument(
        "--disk-weights",
        default=None,
        help="Path to fine-tuned DISK checkpoint (<disk_run>/exports/disk.pt) or 'epipolar'/'depth'",
    )
    ap.add_argument(
        "--init-lg",
        default=None,
        help="Initial LightGlue checkpoint path (auto-resolved disk_lightglue.pth / lg_disk_epipolar_v1_p100.pt)",
    )
    ap.add_argument("--resume", action="store_true", help="Resume from latest local/Drive checkpoint in --run-dir")
    ap.add_argument("--drive-remote", default=None, help="Override rclone Google Drive remote path")
    ap.add_argument("--no-drive", action="store_true", help="Disable all Google Drive synchronization")
    ap.add_argument("--node-id", default=None, help="Explicit cluster node identifier")
    ap.add_argument("--takeover-stale", action="store_true", help="Allow taking over expired track leases")
    ap.add_argument("--steps", type=int, default=None, help="Override total optimizer steps")
    ap.add_argument("--val-every-steps", type=int, default=None, help="Override validation frequency in steps")
    ap.add_argument("--batch-size", type=int, default=None, help="Override per-rank batch size")
    ap.add_argument("--seed", type=int, default=None, help="Override random seed")
    ap.add_argument(
        "--amp-dtype",
        choices=("bf16", "fp16", "fp32"),
        default=None,
        help="Optional precision override (default from preset/config)",
    )
    ap.add_argument("--modal", action="store_true", help="Run this training job on a Modal GPU function")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_argparser().parse_args(argv)
    if args.modal:
        from fine_tuning.modal_app import dispatch_remote

        raw_argv = list(sys.argv[1:] if argv is None else argv)
        return dispatch_remote("lightglue", raw_argv)
    rank, _local_rank, world_size, device = _init_distributed()

    cli_overrides: Dict[str, Any] = {}
    if args.preset is not None:
        cli_overrides["preset"] = args.preset
    if args.seed is not None:
        cli_overrides["seed"] = int(args.seed)
    if args.steps is not None:
        cli_overrides["lightglue.steps"] = int(args.steps)
    if args.val_every_steps is not None:
        cli_overrides["lightglue.val_every_steps"] = int(args.val_every_steps)
    if args.batch_size is not None:
        cli_overrides["lightglue.batch_size"] = int(args.batch_size)
    if args.disk_weights is not None:
        cli_overrides["lightglue.disk_weights"] = str(args.disk_weights)
    if args.init_lg is not None:
        cli_overrides["lightglue.init_weights"] = str(args.init_lg)
    if args.amp_dtype is not None:
        cli_overrides["lightglue.amp_dtype"] = str(args.amp_dtype)
    if args.no_drive:
        cli_overrides["checkpoint.drive_enabled"] = False
        cli_overrides["monitor.sync_heartbeat_to_drive"] = False
    if args.drive_remote is not None:
        cli_overrides["checkpoint.drive_remote"] = args.drive_remote

    cfg, geo_cfg = load_toml_config(args.config, cli_overrides=cli_overrides)
    set_single_thread_env(cfg.data_prep.gdal_cache_mb)
    _seed_everything(int(cfg.seed) + rank)

    lg_cfg = cfg.lightglue
    handle = PreparedDataHandle.open(args.work_dir)
    storage_mode = str(handle.manifest.get("storage_mode", cfg.data_prep.storage_mode))
    if storage_mode == "shard_cache" and not handle.manifest.get("shards_manifest_path"):
        storage_mode = "streaming"

    run_dir = Path(os.path.abspath(os.path.expanduser(args.run_dir)))
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.jsonl"
    track_name = "lightglue"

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
                stage="lightglue_stage2",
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

        # Load strictly frozen DISK extractor (Stage-1 export or official epipolar fallback)
        disk_path = resolve_disk_weights(args.disk_weights or lg_cfg.disk_weights, cfg)
        if disk_path is not None:
            disk = DISK.from_pretrained(disk_path, device=device).eval().requires_grad_(False)
            disk_sha = sha256_file(disk_path)
        else:
            print(
                "[train_lightglue] WARNING: no DISK checkpoint found locally; using randomly initialized frozen DISK.",
                flush=True,
            )
            disk = DISK(desc_dim=128).to(device).eval().requires_grad_(False)
            disk_sha = "random_init"

        # Load unpruned 9-layer LightGlue + apply native bf16 SDPA patch
        init_lg_path = resolve_lg_weights(args.init_lg or lg_cfg.init_weights, cfg)
        lg, init_lg_sha = _load_lightglue_model(init_lg_path, device)
        lg.train()

        amp_enabled, amp_dtype, use_scaler = _resolve_amp(lg_cfg.amp_dtype, device)
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

        if rank == 0:
            print(
                f"[train_lightglue] disk={disk_path or 'random'} (sha={disk_sha[:12]}) "
                f"init_lg={init_lg_path or 'random'} (sha={init_lg_sha[:12]}) "
                f"amp={lg_cfg.amp_dtype} (resolved={amp_dtype}) device={device}",
                flush=True,
            )

        if device.type == "cuda":
            # Override vendored lightglue.py import-time deterministic=True so cuDNN SDPA & fast convs run.
            # Keep cudnn.benchmark=False: Pass-1 north-up crops have variable (B,H,W) aspect ratios!
            torch.backends.cudnn.deterministic = False
            torch.backends.cudnn.benchmark = False
            torch.set_float32_matmul_precision("high")
            disk = disk.to(memory_format=torch.channels_last)
            if world_size == 1 and hasattr(torch, "compile") and hasattr(disk, "unet"):
                try:
                    disk.unet = torch.compile(disk.unet, dynamic=True)
                except Exception as _ce:
                    if rank == 0:
                        print(f"[train_lightglue] disk.unet compile skipped: {_ce}", flush=True)

        wrapper_eager: nn.Module = _LightGlueTrainWrapper(lg).to(device)
        wrapper: nn.Module = wrapper_eager
        wrapper_compiled: Optional[nn.Module] = None
        if device.type == "cuda" and world_size == 1 and hasattr(torch, "compile"):
            wrapper_compiled = torch.compile(wrapper_eager)
        if world_size > 1:
            ddp_kw: Dict[str, Any] = {"find_unused_parameters": False}
            if device.type == "cuda":
                ddp_kw["device_ids"] = [device.index]
            wrapper = DDP(wrapper_eager, **ddp_kw)

        opt = torch.optim.AdamW(
            [p for p in lg.parameters() if p.requires_grad],
            lr=float(lg_cfg.lr),
            weight_decay=float(lg_cfg.weight_decay),
            fused=(device.type == "cuda"),
        )

        step = 0
        seen = 0
        best_score = -1e9
        best_step = 0
        best_lg_sd: Optional[Dict[str, torch.Tensor]] = None

        resume_path_str: Optional[str] = None
        if args.resume:
            if rank == 0 and ckpt_mgr is not None:
                rp = ckpt_mgr.resolve_latest_checkpoint(prefer_drive=drive_enabled)
                resume_path_str = str(rp) if rp is not None else None
            resume_path_str = _broadcast_object(resume_path_str)

        if resume_path_str is not None and os.path.isfile(resume_path_str):
            ck = torch.load(resume_path_str, map_location="cpu", weights_only=False)
            lg.load_state_dict(ck["lg"], strict=True)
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
            best_score = float(ck.get("best_val", -1e9))
            best_pt_disk = run_dir / "best.pt"
            if rank == 0 and best_pt_disk.is_file():
                try:
                    _bck = torch.load(best_pt_disk, map_location="cpu", weights_only=False)
                    if isinstance(_bck, dict) and isinstance(_bck.get("lg"), dict):
                        best_lg_sd = {k: v.detach().cpu().clone() for k, v in _bck["lg"].items()}
                        best_step = int(_bck.get("step", 0))
                        best_score = max(best_score, float(_bck.get("best_val", best_score)))
                except Exception as _be:
                    print(f"[train_lightglue] WARNING: could not preload best.pt on resume: {_be}", flush=True)
            _restore_rng_state(ck.get("rng_state"))
            if rank == 0:
                print(
                    f"[train_lightglue] resumed from {resume_path_str} at step={step} seen={seen} best={best_score:.4f} (best_step={best_step})",
                    flush=True,
                )

        total_steps = int(lg_cfg.steps)
        val_every = max(1, int(lg_cfg.val_every_steps))
        save_every = max(1, int(cfg.checkpoint.save_every_steps))
        milestone_every = max(1, int(cfg.checkpoint.milestone_every_steps))
        poll_every = max(1, int(cfg.monitor.poll_control_every_steps))
        local_bs = max(1, int(lg_cfg.batch_size))

        pos_val, hard_val, cloud_val = _build_val_suite_lg(args.work_dir, storage_mode, cfg, rank, world_size)

        def _build_ckpt_payload(metrics_d: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
            return {
                "lg": {k: v.detach().cpu() for k, v in lg.state_dict().items()},
                "disk_weights": disk_path or "random",
                "disk_weights_sha256": disk_sha,
                "opt": opt.state_dict(),
                "sched": {
                    "step": step,
                    "total_steps": total_steps,
                    "warmup_steps": int(lg_cfg.warmup_steps),
                    "base_lr": float(lg_cfg.lr),
                },
                "scaler": scaler.state_dict() if use_scaler else None,
                "step": int(step),
                "seen": int(seen),
                "best_val": float(best_score),
                "rng_state": _capture_rng_state(),
                "config_sha256": config_sha256(cfg),
                "metrics": dict(metrics_d) if metrics_d else {},
            }

        if rank == 0 and hb is not None:
            hb.update_metrics(stage="lightglue_stage2", step=step, seen=seen, total_steps=total_steps, status="RUNNING")

        ds = LightGlueStepDataset(
            work_dir=args.work_dir,
            storage_mode=storage_mode,
            phys_cfg=cfg.physics,
            lg_cfg=lg_cfg,
            seed=int(cfg.seed),
            start_step=step,
            total_steps=total_steps,
            local_batch_size=local_bs,
            rank=rank,
            world_size=world_size,
        )
        vram_gb = (
            float(torch.cuda.get_device_properties(device).total_memory) / (1024.0 ** 3)
            if device.type == "cuda"
            else 0.0
        )
        max_lg_micro_bs = 32 if vram_gb >= 80.0 else 8
        max_disk_bucket_bs = 32 if vram_gb >= 80.0 else 8
        nw = int(lg_cfg.num_workers)
        dl = DataLoader(
            ds,
            batch_size=local_bs,
            shuffle=False,
            num_workers=nw,
            collate_fn=_collate_identity,
            drop_last=False,
            worker_init_fn=_worker_init_fn if nw > 0 else None,
            prefetch_factor=1 if nw > 0 else None,
        )

        drained = False
        last_val_metrics: Dict[str, Any] = {}
        t_win = time.monotonic()
        seen_win = 0
        margin_px = int(lg_cfg.valid_margin_px)
        subpx_p2 = bool(lg_cfg.subpixel_pass2)

        lg.train()
        for batch_pairs in dl:
            if step >= total_steps:
                break

            cur_lr = _cosine_warmup_lr(step, total_steps, float(lg_cfg.lr), int(lg_cfg.warmup_steps))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr

            valid_pairs = [
                p for p in batch_pairs
                if p.meta.get("_valid", (int(p.mask0.sum()) >= 64 and int(p.mask1.sum()) >= 64))
            ]
            opt.zero_grad(set_to_none=True)

            loss_val = 0.0
            step_stats: List[Dict[str, float]] = []

            if valid_pairs:
                subpx_flags = [subpx_p2 and (str(p.meta.get("regime", "")) == "pass2_dem_persp") for p in valid_pairs]
                is_pre_filled = all("_valid" in p.meta for p in valid_pairs)
                f0s = extract_disk_batch(
                    disk,
                    [p.img0 for p in valid_pairs],
                    [p.mask0 for p in valid_pairs],
                    subpx_flags,
                    int(lg_cfg.max_kp_train),
                    margin_px,
                    device,
                    amp_enabled,
                    amp_dtype,
                    pre_eroded_masks=[p.meta.get("_mask0_eroded") for p in valid_pairs],
                    max_bucket_batch=max_disk_bucket_bs,
                    pre_filled=is_pre_filled,
                )
                f1s = extract_disk_batch(
                    disk,
                    [p.img1 for p in valid_pairs],
                    [p.mask1 for p in valid_pairs],
                    subpx_flags,
                    int(lg_cfg.max_kp_train),
                    margin_px,
                    device,
                    amp_enabled,
                    amp_dtype,
                    pre_eroded_masks=[p.meta.get("_mask1_eroded") for p in valid_pairs],
                    max_bucket_batch=max_disk_bucket_bs,
                    pre_filled=is_pre_filled,
                )

                keep = [
                    i
                    for i in range(len(valid_pairs))
                    if int(f0s[i]["keypoints"].shape[1]) >= 4 and int(f1s[i]["keypoints"].shape[1]) >= 4
                ]
                if keep:
                    # Micro-batch gradient accumulation (LightGlue uses LayerNorm + strictly per-pair NLL/BCE,
                    # so larger micro_bs on >=80 GiB GPUs gives identical gradients with fewer launches).
                    lg_micro_bs = min(max_lg_micro_bs, len(keep))
                    chunks = [keep[c0 : c0 + lg_micro_bs] for c0 in range(0, len(keep), lg_micro_bs)]
                    total_keep = float(len(keep))
                    weighted_loss_sum = 0.0
                    any_finite = False
                    step_stats = []
                    for ci, ck_idx in enumerate(chunks):
                        is_last = ci == (len(chunks) - 1)
                        sync_ctx = (
                            wrapper.no_sync()
                            if (world_size > 1 and not is_last and hasattr(wrapper, "no_sync"))
                            else contextlib.nullcontext()
                        )
                        kf0 = [f0s[i] for i in ck_idx]
                        kf1 = [f1s[i] for i in ck_idx]
                        kpairs = [valid_pairs[i] for i in ck_idx]
                        use_comp = (
                            wrapper_compiled is not None
                            and len(ck_idx) == min(max_lg_micro_bs, local_bs)
                        )
                        active_wrapper = wrapper_compiled if use_comp else wrapper
                        with sync_ctx:
                            c_loss, c_stats = compute_lightglue_batch_loss(
                                wrapper=active_wrapper,
                                f0s=kf0,
                                f1s=kf1,
                                pairs=kpairs,
                                lg_cfg=lg_cfg,
                                neg_loss_weight=float(cfg.physics.lg_neg_loss_weight),
                                device=device,
                                amp_enabled=amp_enabled,
                                amp_dtype=amp_dtype,
                                static_pad_len=int(lg_cfg.max_kp_train) if use_comp else None,
                            )
                            step_stats.extend(c_stats)
                            if torch.isfinite(c_loss):
                                weight = float(len(ck_idx)) / total_keep
                                scaler.scale(c_loss * weight).backward()
                                weighted_loss_sum += float(c_loss.detach().item()) * weight
                                any_finite = True
                    if any_finite:
                        if float(lg_cfg.grad_clip) > 0.0:
                            scaler.unscale_(opt)
                            torch.nn.utils.clip_grad_norm_(
                                [p for p in lg.parameters() if p.requires_grad],
                                float(lg_cfg.grad_clip),
                            )
                        scaler.step(opt)
                        scaler.update()
                        loss_val = float(weighted_loss_sum)
                elif world_size > 1:
                    # Keep DDP gradient reduction synchronized if a rank had zero valid pairs
                    dummy = sum(p.sum() for p in lg.parameters() if p.requires_grad) * 0.0
                    scaler.scale(dummy).backward()
                    scaler.step(opt)
                    scaler.update()

            step += 1
            global_bs = len(batch_pairs) * world_size
            del batch_pairs, valid_pairs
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
                    "lr": cur_lr,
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
                _ms_path = run_dir / "exports" / f"lg_disk_{_ms_tag}.pt"
                _ms_path.parent.mkdir(parents=True, exist_ok=True)
                atomic_torch_save(
                    {
                        "lg": {k: v.detach().cpu() for k, v in lg.state_dict().items()},
                        "disk_weights_sha256": disk_sha,
                        "meta": {
                            "disk_weights": disk_path or "random",
                            "milestone": _ms_tag,
                            "step": int(step),
                            "seen": int(seen),
                            "config_sha256": config_sha256(cfg),
                        },
                    },
                    _ms_path,
                )
                _ms_sha = _write_sha256_sidecar(_ms_path)
                if ckpt_mgr.drive_enabled:
                    ckpt_mgr.upload_file_now(
                        _ms_path,
                        f"exports/{_ms_path.name}",
                        priority=DriveCheckpointManager.PRIORITY_MILESTONE,
                        upload_sha_sidecar=True,
                        coalesce=False,
                    )
                print(f"[train_lightglue] exported 5%-milestone {_ms_tag} -> {_ms_path} (sha256={_ms_sha[:12]})", flush=True)

            # Safety-constrained validation
            if step % val_every == 0 or step == total_steps:
                val_m = val_lg(
                    lg=lg,
                    disk=disk,
                    pos_pairs=pos_val,
                    hard_pairs=hard_val,
                    cloud_pairs=cloud_val,
                    lg_cfg=lg_cfg,
                    device=device,
                    amp_enabled=amp_enabled,
                    amp_dtype=amp_dtype,
                )
                last_val_metrics = val_m
                sel_score = float(val_m["val_selection_score"])
                is_best = sel_score > best_score
                if is_best:
                    best_score = sel_score
                    best_step = int(step)
                    best_lg_sd = {k: v.detach().cpu().clone() for k, v in lg.state_dict().items()}

                if rank == 0:
                    v_rec = {
                        "event": "val",
                        "step": step,
                        "seen": seen,
                        "is_best": is_best,
                        "best_score": best_score,
                        "best_step": best_step,
                        **val_m,
                    }
                    _append_jsonl(metrics_path, v_rec)
                    print(json.dumps(v_rec), flush=True)
                    if hb is not None:
                        hb.update_metrics(val_score=float(val_m["val_answer_ok"]))
                    if ckpt_mgr is not None:
                        info = ckpt_mgr.save_checkpoint(
                            _build_ckpt_payload(val_m),
                            step=step,
                            seen=seen,
                            is_best=is_best,
                            is_milestone=(_is_5pct or (step % milestone_every == 0)),
                            export_payload=None,
                            export_name=None,
                            metrics=val_m,
                        )
                        if is_best:
                            _best_meta = {
                                "disk_weights": disk_path or "random",
                                "step": int(step),
                                "seen": int(seen),
                                "best_score": float(best_score),
                                "val_metrics": val_m,
                                "config_sha256": config_sha256(cfg),
                            }
                            _export_native_lg(
                                lg=lg,
                                run_dir=run_dir,
                                disk_weights_path=disk_path,
                                disk_weights_sha256=disk_sha,
                                meta=_best_meta,
                                ckpt_mgr=ckpt_mgr,
                                filename="lg_disk_best.pt",
                                verify_roundtrip=False,
                            )
                            _export_native_lg(
                                lg=lg,
                                run_dir=run_dir,
                                disk_weights_path=disk_path,
                                disk_weights_sha256=disk_sha,
                                meta=_best_meta,
                                ckpt_mgr=ckpt_mgr,
                                filename="lg_disk.pt",
                                verify_roundtrip=False,
                            )
                            print(
                                f"[train_lightglue] exported rolling BEST -> exports/lg_disk_best.pt & lg_disk.pt "
                                f"(step={step}, sel={sel_score:.4f})",
                                flush=True,
                            )
                        if hb is not None:
                            hb.update_metrics(last_ckpt=info["ckpt_file"])

            elif rank == 0 and ckpt_mgr is not None and (_is_5pct or step % save_every == 0 or step % milestone_every == 0):
                info = ckpt_mgr.save_checkpoint(
                    _build_ckpt_payload({"loss": loss_val}),
                    step=step,
                    seen=seen,
                    is_milestone=(_is_5pct or (step % milestone_every == 0)),
                    metrics={"loss": loss_val, "best_score": best_score},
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
                        f"[train_lightglue] drain signal received ({drain_reason}) at step={step}; "
                        "saving emergency checkpoint...",
                        flush=True,
                    )
                    if ckpt_mgr is not None:
                        info = ckpt_mgr.save_checkpoint(
                            _build_ckpt_payload({"loss": loss_val}),
                            step=step,
                            seen=seen,
                            metrics={"loss": loss_val, "best_score": best_score},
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
            if best_lg_sd is None and (run_dir / "best.pt").is_file():
                try:
                    _bck = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
                    if isinstance(_bck, dict) and isinstance(_bck.get("lg"), dict):
                        best_lg_sd = _bck["lg"]
                        best_step = int(_bck.get("step", best_step))
                        best_score = max(best_score, float(_bck.get("best_val", best_score)))
                except Exception as _be:
                    print(f"[train_lightglue] WARNING: fallback load of best.pt failed: {_be}", flush=True)
            if best_lg_sd is not None:
                lg.load_state_dict(best_lg_sd, strict=True)
            export_pt = _export_native_lg(
                lg=lg,
                run_dir=run_dir,
                disk_weights_path=disk_path,
                disk_weights_sha256=disk_sha,
                meta={
                    "disk_weights": disk_path or "random",
                    "step": int(best_step if best_lg_sd is not None and best_step > 0 else step),
                    "final_step": int(step),
                    "seen": int(seen),
                    "best_score": float(best_score),
                    "val_metrics": last_val_metrics,
                    "config_sha256": config_sha256(cfg),
                },
                ckpt_mgr=ckpt_mgr,
            )
            print(
                f"[train_lightglue] exported production LightGlue -> {export_pt} "
                f"(sha256={sha256_file(export_pt)[:12]}, disk_sha={disk_sha[:12]})",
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
