"""Unified configuration dataclasses, hardware presets, serialization, and local checkpointing.

Hardware-agnostic and dataset-agnostic by construction: every training track
(CAEVL, MixVPR, DISK, LightGlue) shares one typed configuration schema that
merges defaults -> hardware preset -> TOML file -> CLI overrides and freezes
to a canonical SHA-256 manifest digest.
"""
from __future__ import annotations

import contextlib
import copy
import dataclasses
import datetime as _dt
import hashlib
import json
import math
import os
import random
import signal
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Sequence, Tuple, Type, TypeVar

if TYPE_CHECKING:
    import numpy as np
    import torch

T = TypeVar("T")


# ---- Sub-configs ---------------------------------------------------------------------------------

@dataclass
class DataPrepConfig:
    """Data preparation, pyramid caching, spatial anchor grid, and raw-patch shard cache settings."""

    gsd_levels: Tuple[float, ...] = (
        0.57, 0.8, 1.13, 1.6, 2.26, 3.2, 4.5, 6.4, 9.0, 12.8, 18.0, 25.6, 36.0,
    )
    pyramid_factors: Tuple[int, ...] = (4, 8, 16, 32, 64, 128, 256)
    cell_spacing_m: float = 250.0
    val_block_km: float = 18.0
    val_fraction: float = 0.10
    min_valid_fine: float = 0.92
    min_valid_coarse: float = 0.60
    min_edge_density: float = 0.006
    max_cloud_bright_frac: float = 0.25
    max_open_files: int = 32
    gdal_cache_mb: int = 128
    num_prep_workers: int = 8
    storage_mode: str = "shard_cache"  # "shard_cache" (default, zero random GeoTIFF reads) | "streaming"
    shard_cache_gb: float = 64.0
    shard_size: int = 512
    shard_target_count: int = 40_000
    shard_patch_px: int = 512
    use_shm_if_fits_gb: float = 8.0
    copy_maps: bool = True
    region_cluster_gap_km: float = 25.0
    dem_mosaic_res_m: float = 30.0
    anchor_eval_gsd_m: float = 6.4


@dataclass
class PhysicsConfig:
    """Procedural, hardware-agnostic 3D DEM perspective & LWIR thermal synthesis settings."""

    alt_min_m: float = 100.0
    alt_max_m: float = 3000.0
    alt_high_boost_prob: float = 0.35
    alt_low_boost_prob: float = 0.20
    roll_nominal_std_deg: float = 4.0
    pitch_nominal_std_deg: float = 3.0
    steep_bank_prob: float = 0.25
    steep_bank_range_deg: Tuple[float, float] = (12.0, 22.0)
    yaw_err_coarse_deg: float = 25.0
    yaw_err_fine_deg: float = 6.0
    yaw_storm_prob: float = 0.15
    yaw_storm_deg: float = 22.0
    # Each entry: (width_px, height_px, hfov_min_deg, hfov_max_deg)
    camera_profiles: Tuple[Tuple[int, int, float, float], ...] = (
        (320, 256, 45.0, 76.0),
        (640, 512, 45.0, 76.0),
    )
    use_dem_raymarch: bool = True
    dem_solar_heating: bool = True
    dem_lapse_rate: bool = True
    atm_beta_range_km: Tuple[float, float] = (0.02, 0.35)
    narcissus_quartic_prob: float = 0.75
    polarity_flip_prob: float = 0.45
    local_polarity_prob: float = 0.35
    prnu_stripe_prob: float = 0.65
    dead_pixel_frac: float = 0.0005
    partial_cloud_prob: float = 0.18
    partial_cloud_area_range: Tuple[float, float] = (0.10, 0.45)
    thin_haze_prob: float = 0.25
    airframe_strut_prob: float = 0.10
    cloud_pos_max_alpha: float = 0.15
    cloud_occ_min_alpha: float = 0.95
    lg_neg_pair_prob: float = 0.05
    lg_hard_distractor_frac: float = 1.0
    lg_neg_loss_weight: float = 0.40
    cos4_vignette_prob: float = 0.80
    motion_blur_prob: float = 0.25
    psf_sigma_range_px: Tuple[float, float] = (0.4, 1.6)
    noise_std_range: Tuple[float, float] = (0.004, 0.035)
    imu_tilt_err_std_deg: float = 1.5
    imu_alt_err_rel_std: float = 0.05


@dataclass
class CaevlTrainConfig:
    """Coarse retrieval CAEVL CNN Stage-1 (edge autoencoder) and Stage-2 (VICRegL) training config."""

    stage1_epochs: int = 30
    stage2_epochs: int = 40
    batch_size_ae: int = 64
    batch_size_vicregl: int = 64
    lr_ae: float = 1e-3
    lr_vicregl: float = 3e-4
    warmup_epochs: int = 3
    weight_decay: float = 0.01
    exclude_bias_norm_wd: bool = True
    grad_clip: float = 1.0
    alpha_global: float = 0.75
    local_proj_dim: int = 512
    global_proj_dim: int = 4096
    perceptual_beta: float = 1.0
    tile_px: int = 256
    width: int = 64
    latent_dim: int = 1024
    canny_tile: Tuple[int, int] = (70, 200)
    canny_query_low_range: Tuple[int, int] = (20, 50)
    canny_query_high_range: Tuple[int, int] = (70, 140)
    query_blur_range: Tuple[float, float] = (0.5, 1.5)
    shift_px: int = 64
    scale_range: Tuple[float, float] = (0.75, 1.35)
    dinov2_local_path: str = ""
    resnet50_local_path: str = ""
    num_workers: int = 6
    amp_dtype: str = "bf16"
    samples_per_epoch: int = 20_000
    val_samples: int = 1_024
    val_every_epochs: int = 2


@dataclass
class MixVPRTrainConfig:
    """Coarse retrieval MixVPR (ResNet-50 + FeatureMixer) Stage-1 (AE) and Stage-2 (VICRegL) config."""

    stage1_epochs: int = 25
    stage2_epochs: int = 35
    batch_size_ae: int = 64
    batch_size_vicregl: int = 64
    lr_ae: float = 5e-4
    lr_vicregl: float = 2e-4
    warmup_epochs: int = 3
    weight_decay: float = 0.01
    exclude_bias_norm_wd: bool = True
    grad_clip: float = 1.0
    alpha_global: float = 0.75
    local_proj_dim: int = 512
    global_proj_dim: int = 4096
    perceptual_beta: float = 1.0
    tile_px: int = 256
    out_channels: int = 256
    out_rows: int = 4
    canny_tile: Tuple[int, int] = (70, 200)
    canny_query_low_range: Tuple[int, int] = (20, 50)
    canny_query_high_range: Tuple[int, int] = (70, 140)
    query_blur_range: Tuple[float, float] = (0.5, 1.5)
    shift_px: int = 64
    scale_range: Tuple[float, float] = (0.75, 1.35)
    dinov2_local_path: str = ""
    resnet50_local_path: str = ""
    num_workers: int = 6
    amp_dtype: str = "bf16"
    samples_per_epoch: int = 20_000
    val_samples: int = 1_024
    val_every_epochs: int = 2


@dataclass
class DiskTrainConfig:
    """DISK local descriptor/keypoint adaptation config (path_up decoder default or full U-Net)."""

    init_weights: str = "epipolar"
    trainable_scope: str = "path_up"  # "path_up" (decoder-only default) | "full"
    max_kp_train: int = 1536
    max_pos: int = 768
    tau: float = 0.05
    eps_px: float = 4.0
    det_distill_weight: float = 1.0
    batch_size: int = 8
    lr_decoder: float = 1e-4
    lr_encoder: float = 2e-5
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    warmup_steps: int = 500
    steps: int = 30_000
    val_every_steps: int = 2_000
    val_samples: int = 256
    views: Tuple[str, ...] = ("raw", "ff_clahe", "ff_dde", "ff")
    pass2_frac: float = 0.40
    crop_buckets: Tuple[int, ...] = (512, 640, 768)
    valid_margin_px: int = 3
    num_workers: int = 6
    amp_dtype: str = "fp16"


@dataclass
class LightGlueTrainConfig:
    """LightGlue cross-modal thermal-to-satellite matcher fine-tuning config."""

    init_weights: str = "disk_lightglue"
    disk_weights: str = "epipolar"
    max_kp_train: int = 1536
    max_kp_val: int = 2048
    th_pos_px: float = 3.0
    th_neg_px: float = 5.0
    conf_weight: float = 1.0
    batch_size: int = 16
    lr: float = 1e-4
    weight_decay: float = 1e-4
    grad_clip: float = 1.0
    warmup_steps: int = 1_500
    steps: int = 60_000
    val_every_steps: int = 2_500
    val_samples: int = 256
    val_max_hard_neg_fa: float = 0.01
    val_max_cloud_neg_fa: float = 0.01
    pass2_frac: float = 0.40
    subpixel_pass2: bool = True
    valid_margin_px: int = 3
    views: Tuple[str, ...] = ("raw", "ff_clahe", "ff_dde", "ff")
    crop_buckets: Tuple[int, ...] = (512, 640, 768)
    num_workers: int = 6
    amp_dtype: str = "fp16"


@dataclass
class CheckpointConfig:
    """Local rolling and milestone checkpoint retention settings."""

    save_every_steps: int = 1_000
    milestone_every_steps: int = 10_000
    keep_last_n: int = 3


@dataclass
class RunConfig:
    """Master configuration bundling all stages of the unified training pipeline."""

    run_name: str = "thermal_geoloc_train"
    preset: str = "auto"
    seed: int = 42
    map_dir: str = ""
    dem_dir: str = ""
    work_dir: str = ""
    models_dir: str = ""
    data_prep: DataPrepConfig = field(default_factory=DataPrepConfig)
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    caevl: CaevlTrainConfig = field(default_factory=CaevlTrainConfig)
    mixvpr: MixVPRTrainConfig = field(default_factory=MixVPRTrainConfig)
    disk: DiskTrainConfig = field(default_factory=DiskTrainConfig)
    lightglue: LightGlueTrainConfig = field(default_factory=LightGlueTrainConfig)
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)


# ---- Hardware presets ----------------------------------------------------------------------------

HARDWARE_PRESETS: Dict[str, Dict[str, Any]] = {
    "auto": {},
    "single_gpu": {
        "data_prep": {
            "num_prep_workers": 8,
            "shard_cache_gb": 64.0,
            "use_shm_if_fits_gb": 8.0,
        },
        "caevl": {
            "batch_size_ae": 64,
            "batch_size_vicregl": 64,
            "num_workers": 6,
            "amp_dtype": "bf16",
        },
        "mixvpr": {
            "batch_size_ae": 64,
            "batch_size_vicregl": 64,
            "num_workers": 6,
            "amp_dtype": "bf16",
        },
        "disk": {
            "batch_size": 8,
            "num_workers": 6,
            "amp_dtype": "fp16",
        },
        "lightglue": {
            "batch_size": 16,
            "num_workers": 6,
            "amp_dtype": "fp16",
        },
    },
    "multi_gpu_4": {
        "data_prep": {
            "num_prep_workers": 12,
            "shard_cache_gb": 64.0,
            "use_shm_if_fits_gb": 16.0,
        },
        "caevl": {
            "batch_size_ae": 64,
            "batch_size_vicregl": 64,
            "num_workers": 6,
            "amp_dtype": "bf16",
        },
        "mixvpr": {
            "batch_size_ae": 64,
            "batch_size_vicregl": 64,
            "num_workers": 6,
            "amp_dtype": "bf16",
        },
        "disk": {
            "batch_size": 8,
            "num_workers": 6,
            "amp_dtype": "fp16",
        },
        "lightglue": {
            "batch_size": 16,
            "num_workers": 6,
            "amp_dtype": "fp16",
        },
    },
    "large_1gpu": {
        "data_prep": {
            "num_prep_workers": 16,
            "shard_cache_gb": 64.0,
            "use_shm_if_fits_gb": 0.0,
        },
        "caevl": {
            "batch_size_ae": 128,
            "batch_size_vicregl": 128,
            "num_workers": 16,
            "amp_dtype": "bf16",
        },
        "mixvpr": {
            "batch_size_ae": 128,
            "batch_size_vicregl": 128,
            "num_workers": 16,
            "amp_dtype": "bf16",
        },
        "disk": {
            "batch_size": 16,
            "num_workers": 12,
            "amp_dtype": "bf16",
        },
        "lightglue": {
            "batch_size": 32,
            "num_workers": 12,
            "amp_dtype": "bf16",
        },
    },
    "multi_gpu_8": {
        "data_prep": {
            "num_prep_workers": 16,
            "shard_cache_gb": 128.0,
            "use_shm_if_fits_gb": 32.0,
        },
        "caevl": {
            "batch_size_ae": 128,
            "batch_size_vicregl": 128,
            "num_workers": 8,
            "amp_dtype": "bf16",
        },
        "mixvpr": {
            "batch_size_ae": 128,
            "batch_size_vicregl": 128,
            "num_workers": 8,
            "amp_dtype": "bf16",
        },
        "disk": {
            "batch_size": 16,
            "num_workers": 8,
            "amp_dtype": "bf16",
        },
        "lightglue": {
            "batch_size": 32,
            "num_workers": 8,
            "amp_dtype": "bf16",
        },
    },
    "smoke_cpu": {
        "data_prep": {
            "num_prep_workers": 2,
            "shard_cache_gb": 1.0,
            "shard_size": 16,
            "shard_target_count": 64,
            "shard_patch_px": 256,
            "use_shm_if_fits_gb": 0.0,
        },
        "caevl": {
            "stage1_epochs": 1,
            "stage2_epochs": 1,
            "batch_size_ae": 4,
            "batch_size_vicregl": 4,
            "warmup_epochs": 0,
            "samples_per_epoch": 32,
            "val_samples": 8,
            "val_every_epochs": 1,
            "num_workers": 0,
            "amp_dtype": "fp32",
        },
        "mixvpr": {
            "stage1_epochs": 1,
            "stage2_epochs": 1,
            "batch_size_ae": 4,
            "batch_size_vicregl": 4,
            "warmup_epochs": 0,
            "samples_per_epoch": 32,
            "val_samples": 8,
            "val_every_epochs": 1,
            "num_workers": 0,
            "amp_dtype": "fp32",
        },
        "disk": {
            "batch_size": 2,
            "warmup_steps": 2,
            "steps": 10,
            "val_every_steps": 5,
            "val_samples": 4,
            "crop_buckets": (256,),
            "num_workers": 0,
            "amp_dtype": "fp32",
        },
        "lightglue": {
            "batch_size": 2,
            "warmup_steps": 2,
            "steps": 10,
            "val_every_steps": 5,
            "val_samples": 4,
            "crop_buckets": (256,),
            "num_workers": 0,
            "amp_dtype": "fp32",
        },
        "checkpoint": {
            "save_every_steps": 5,
            "milestone_every_steps": 10,
        },
    },
}


def detect_hardware_preset() -> str:
    """Resolve 'auto' to the closest concrete hardware preset without initializing CUDA context if absent."""
    n_gpus = 0
    vram_gb = 0.0
    try:
        import torch

        if torch.cuda.is_available():
            n_gpus = int(torch.cuda.device_count())
            if n_gpus > 0:
                props = torch.cuda.get_device_properties(0)
                vram_gb = float(props.total_memory) / (1024.0 ** 3)
    except Exception:
        n_gpus = 0

    if n_gpus <= 0:
        return "smoke_cpu"
    if n_gpus >= 6 or (n_gpus >= 4 and vram_gb >= 65.0):
        return "multi_gpu_8"
    if n_gpus >= 2:
        return "multi_gpu_4"
    if vram_gb >= 65.0:
        return "large_1gpu"
    return "single_gpu"


def _coerce_value(cur_val: Any, new_val: Any) -> Any:
    """Coerce incoming dict/JSON/TOML values to match the dataclass field's existing Python type."""
    if new_val is None:
        return None
    if dataclasses.is_dataclass(cur_val):
        if isinstance(new_val, Mapping):
            return _merge_dataclass(cur_val, new_val)
        if isinstance(new_val, type(cur_val)):
            return copy.deepcopy(new_val)
        raise TypeError(f"Expected mapping or {type(cur_val).__name__}, got {type(new_val).__name__}")
    if isinstance(cur_val, tuple):
        if not isinstance(new_val, (list, tuple)):
            raise TypeError(f"Expected list/tuple for tuple field, got {type(new_val).__name__}")
        if cur_val:
            elem_sample = cur_val[0]
            if isinstance(elem_sample, tuple):
                out = []
                for item in new_val:
                    if not isinstance(item, (list, tuple)) or len(item) != len(elem_sample):
                        raise ValueError(
                            f"Expected nested sequence of length {len(elem_sample)}, got {item!r}"
                        )
                    out.append(tuple(_coerce_value(s, v) for s, v in zip(elem_sample, item)))
                return tuple(out)
            if isinstance(elem_sample, bool):
                return tuple(bool(x) for x in new_val)
            if isinstance(elem_sample, int):
                return tuple(int(x) for x in new_val)
            if isinstance(elem_sample, float):
                return tuple(float(x) for x in new_val)
            if isinstance(elem_sample, str):
                return tuple(str(x) for x in new_val)
        return tuple(new_val)
    if isinstance(cur_val, bool):
        if isinstance(new_val, str):
            low = new_val.strip().lower()
            if low in ("true", "1", "yes", "on"):
                return True
            if low in ("false", "0", "no", "off"):
                return False
            raise ValueError(f"Cannot parse boolean from {new_val!r}")
        return bool(new_val)
    if isinstance(cur_val, int):
        return int(new_val)
    if isinstance(cur_val, float):
        return float(new_val)
    if isinstance(cur_val, str):
        return str(new_val)
    return copy.deepcopy(new_val)


def _merge_dataclass(obj: T, updates: Mapping[str, Any]) -> T:
    """Return a deep copy of dataclass `obj` with validated nested updates applied."""
    out = copy.deepcopy(obj)
    valid_fields = {f.name for f in dataclasses.fields(out)}
    for k, v in updates.items():
        if k not in valid_fields:
            raise KeyError(f"Unknown field {k!r} for {type(out).__name__}")
        cur = getattr(out, k)
        setattr(out, k, _coerce_value(cur, v))
    return out


def apply_preset(cfg: RunConfig, preset_name: str) -> RunConfig:
    """Apply a named hardware preset from HARDWARE_PRESETS to `cfg`, returning a new RunConfig."""
    if preset_name not in HARDWARE_PRESETS:
        raise ValueError(
            f"Unknown hardware preset {preset_name!r}; expected one of {sorted(HARDWARE_PRESETS)}"
        )
    resolved = detect_hardware_preset() if preset_name == "auto" else preset_name
    out = _merge_dataclass(cfg, HARDWARE_PRESETS[resolved])
    out.preset = resolved

    n_cpu = max(1, os.cpu_count() or 1)
    out.data_prep.num_prep_workers = min(out.data_prep.num_prep_workers, n_cpu)
    if resolved != "smoke_cpu":
        cap = max(1, min(n_cpu, 16))
        out.caevl.num_workers = min(out.caevl.num_workers, cap)
        out.mixvpr.num_workers = min(out.mixvpr.num_workers, cap)
        out.disk.num_workers = min(out.disk.num_workers, cap)
        out.lightglue.num_workers = min(out.lightglue.num_workers, cap)
    return out


def _serialize(obj: Any) -> Any:
    if dataclasses.is_dataclass(obj):
        return {f.name: _serialize(getattr(obj, f.name)) for f in dataclasses.fields(obj)}
    if isinstance(obj, (list, tuple)):
        return [_serialize(x) for x in obj]
    if isinstance(obj, Mapping):
        return {str(k): _serialize(v) for k, v in obj.items()}
    return obj


def to_dict(cfg: Any) -> Dict[str, Any]:
    """Convert a dataclass config (e.g. RunConfig) into a JSON-serializable plain dict."""
    if not dataclasses.is_dataclass(cfg):
        raise TypeError(f"to_dict expects a dataclass instance, got {type(cfg).__name__}")
    return _serialize(cfg)


def from_dict(d: Mapping[str, Any], cls: Type[T] = RunConfig) -> T:
    """Reconstruct a typed dataclass config from a plain dict."""
    base = cls()
    return _merge_dataclass(base, d)


def config_sha256(cfg: Any) -> str:
    """Compute a deterministic SHA-256 hex digest over any dataclass config or JSON-compatible mapping."""
    payload = to_dict(cfg) if dataclasses.is_dataclass(cfg) else _serialize(cfg)
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


# ---- Local atomic I/O, checkpointing, signal handling & GPU probing ------------------------------

def sha256_file(path: str | os.PathLike[str]) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_json(path: str | os.PathLike[str], payload: Mapping[str, Any]) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".part")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str), encoding="utf-8")
    os.replace(tmp, p)


def atomic_torch_save(payload: Any, path: str | os.PathLike[str]) -> str:
    import torch

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".part")
    torch.save(payload, str(tmp))
    os.replace(tmp, p)
    return sha256_file(p)


class StopSignal:
    """Graceful SIGTERM/SIGINT catcher so trainers save an emergency checkpoint before exiting."""

    def __init__(self) -> None:
        self.reason: Optional[str] = None

    def install(self) -> None:
        def _handler(signum: int, _frame: Any) -> None:
            try:
                name = signal.Signals(signum).name
            except ValueError:
                name = str(signum)
            self.reason = f"signal:{name}"

        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                signal.signal(sig, _handler)
            except (ValueError, OSError):
                pass

    @property
    def triggered(self) -> bool:
        return self.reason is not None


class LocalCheckpointManager:
    """Atomic local rolling, milestone, and best checkpoint manager with resume support."""

    def __init__(self, run_dir: str | os.PathLike[str], keep_last_n: int = 3) -> None:
        self.run_dir = Path(run_dir).expanduser().resolve()
        self.keep_last_n = max(1, int(keep_last_n))
        self.ckpt_dir = self.run_dir / "checkpoints"
        self.milestones_dir = self.run_dir / "milestones"
        self.latest_json = self.run_dir / "latest.json"
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        self.milestones_dir.mkdir(parents=True, exist_ok=True)

    def save_checkpoint(
        self,
        payload: Dict[str, Any],
        *,
        step: int,
        seen: int = 0,
        is_best: bool = False,
        is_milestone: bool = False,
        export_payload: Optional[Dict[str, Any]] = None,
        export_name: Optional[str] = None,
        metrics: Optional[Dict[str, Any]] = None,
        extra_meta: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        ckpt_name = f"ckpt_step_{int(step):08d}.pt"
        ckpt_path = self.ckpt_dir / ckpt_name
        ckpt_sha = atomic_torch_save(payload, ckpt_path)

        # Prune older rolling checkpoints beyond keep_last_n
        existing = sorted(self.ckpt_dir.glob("ckpt_step_*.pt"))
        if len(existing) > self.keep_last_n:
            for old in existing[: len(existing) - self.keep_last_n]:
                try:
                    old.unlink()
                except OSError:
                    pass

        milestone_path: Optional[Path] = None
        if is_milestone:
            milestone_path = self.milestones_dir / ckpt_name
            atomic_torch_save(payload, milestone_path)

        best_path: Optional[Path] = None
        if is_best:
            best_path = self.run_dir / "best.pt"
            atomic_torch_save(payload, best_path)

        export_path: Optional[Path] = None
        if export_payload is not None and export_name:
            export_path = self.run_dir / export_name
            atomic_torch_save(export_payload, export_path)

        latest_doc: Dict[str, Any] = {
            "utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
            "step": int(step),
            "seen": int(seen),
            "ckpt_file": f"checkpoints/{ckpt_name}",
            "ckpt_sha256": ckpt_sha,
            "is_best": bool(is_best),
            "is_milestone": bool(is_milestone),
            "metrics": dict(metrics) if metrics else {},
        }
        if extra_meta:
            latest_doc.update(extra_meta)
        atomic_write_json(self.latest_json, latest_doc)

        return {
            "ckpt_file": str(ckpt_path),
            "ckpt_sha256": ckpt_sha,
            "milestone_path": str(milestone_path) if milestone_path else None,
            "best_path": str(best_path) if best_path else None,
            "export_path": str(export_path) if export_path else None,
        }

    def resolve_latest_checkpoint(self) -> Optional[Path]:
        if self.latest_json.is_file():
            try:
                doc = json.loads(self.latest_json.read_text(encoding="utf-8"))
                rel = doc.get("ckpt_file")
                if rel:
                    cand = self.run_dir / rel
                    if cand.is_file():
                        return cand
            except Exception:
                pass
        existing = sorted(self.ckpt_dir.glob("ckpt_step_*.pt"))
        if existing:
            return existing[-1]
        best = self.run_dir / "best.pt"
        return best if best.is_file() else None


def probe_local_gpus() -> List[Dict[str, Any]]:
    """Probe visible CUDA GPUs via nvidia-smi or torch without hard failure on CPU-only machines."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,name,memory.total", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        )
        gpus: List[Dict[str, Any]] = []
        for line in out.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 3:
                gpus.append({"index": int(parts[0]), "name": parts[1], "memory_mb": int(float(parts[2]))})
        if gpus:
            return gpus
    except Exception:
        pass
    try:
        import torch

        if torch.cuda.is_available():
            return [
                {
                    "index": i,
                    "name": torch.cuda.get_device_name(i),
                    "memory_mb": int(torch.cuda.get_device_properties(i).total_memory // (1024 * 1024)),
                }
                for i in range(torch.cuda.device_count())
            ]
    except Exception:
        pass
    return []


# ---- Shared distributed, runtime, RNG, AMP & DataLoader helpers ----------------------------------

def _init_distributed(timeout_minutes: int = 30) -> Tuple[int, int, int, torch.device]:
    import torch
    import torch.distributed as dist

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
            dist.init_process_group(
                backend=backend,
                timeout=_dt.timedelta(minutes=int(timeout_minutes)),
            )
        return rank, local_rank, world_size, device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return 0, 0, 1, device


def _cleanup_distributed() -> None:
    import torch.distributed as dist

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
    import torch
    import torch.distributed as dist

    if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
        return bool(flag)
    t = torch.tensor([1 if flag else 0], dtype=torch.int32, device=device)
    dist.broadcast(t, src=0)
    return bool(t.item())


def _broadcast_object(obj: Any) -> Any:
    import torch.distributed as dist

    if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
        return obj
    box = [obj]
    dist.broadcast_object_list(box, src=0)
    return box[0]


def _all_reduce_sum(vals: Sequence[float], device: torch.device) -> List[float]:
    import torch
    import torch.distributed as dist

    if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
        return [float(v) for v in vals]
    t = torch.tensor([float(v) for v in vals], dtype=torch.float64, device=device)
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return [float(x) for x in t.cpu().tolist()]


def _resolve_amp(amp_dtype_str: str, device: torch.device) -> Tuple[bool, torch.dtype, bool]:
    """Return (amp_enabled, autocast_dtype, use_grad_scaler)."""
    import torch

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
    import torch

    if enabled and device.type == "cuda":
        return torch.amp.autocast(device_type="cuda", dtype=dtype)
    return contextlib.nullcontext()


def _capture_rng_state() -> Dict[str, Any]:
    import numpy as np
    import torch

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
    import numpy as np
    import torch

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
    import numpy as np
    import torch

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


def _worker_init_fn(worker_id: int) -> None:
    from .prepare_data import set_single_thread_env

    set_single_thread_env(128)


def _collate_identity(batch: List[T]) -> List[T]:
    return batch


# ---- Shared fine-stage (DISK / LightGlue) geometry, bucketing & weight helpers -------------------

def _erode_mask_np(mask: np.ndarray, margin_px: int) -> np.ndarray:
    import cv2
    import numpy as np

    if margin_px <= 0:
        return np.asarray(mask, dtype=bool)
    k = np.ones((2 * int(margin_px) + 1, 2 * int(margin_px) + 1), dtype=np.uint8)
    return cv2.erode(mask.astype(np.uint8), k, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0


def _on_valid_torch(pts: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    import torch

    h, w = int(mask.shape[0]), int(mask.shape[1])
    if pts.numel() == 0:
        return torch.zeros((0,), dtype=torch.bool, device=pts.device)
    xy = pts.round().long()
    ok = (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
    out = torch.zeros((pts.shape[0],), dtype=torch.bool, device=pts.device)
    if ok.any():
        out[ok] = mask[xy[ok, 1], xy[ok, 0]]
    return out


def _to_rgb3_tensor(img: np.ndarray, mask: np.ndarray, device: torch.device) -> torch.Tensor:
    import numpy as np
    import torch
    from thermal_geoloc.disklg import fill_invalid

    filled = fill_invalid(img, mask)
    t = torch.from_numpy(np.ascontiguousarray(filled, dtype=np.float32)).to(device, non_blocking=True)
    return t.unsqueeze(0).expand(3, -1, -1).contiguous()


def _group_spatial_buckets(
    items: Sequence[Any],
    max_pad_ratio: float = 1.10,
    max_batch: int = 4,
) -> List[List[int]]:
    """Group `(3, H, W)` tensors or `(H, W)` shape tuples so every padded sub-batch has `< 10%` padding."""
    n = len(items)
    if n == 0:
        return []
    dims = [
        (int(x.shape[-2]), int(x.shape[-1])) if hasattr(x, "shape") else (int(x[0]), int(x[1]))
        for x in items
    ]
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


def resolve_disk_weights(
    spec: Optional[str],
    cfg: RunConfig,
    *,
    default_spec: Optional[str] = None,
    flag_label: str = "DISK weights",
) -> Optional[str]:
    """Resolve DISK initial weight checkpoint path (epipolar default with graceful local search)."""
    s = str(spec or default_spec or cfg.disk.init_weights or "epipolar").strip()
    low = s.lower()
    if low in ("random", "none", "scratch"):
        return None

    # Explicit filesystem path
    if os.path.sep in s or s.endswith((".pt", ".pth")):
        p = os.path.abspath(os.path.expanduser(s))
        if not os.path.isfile(p):
            raise FileNotFoundError(f"{flag_label} file not found: {p}")
        return p

    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    torch_home = os.environ.get("TORCH_HOME", os.path.expanduser("~/.cache/torch"))
    geoloc_models = os.environ.get("GEOLOC_MODELS", "")
    filenames = (
        ("epipolar-save.pth", "depth-save.pth") if low == "epipolar" else ("depth-save.pth", "epipolar-save.pth")
    )
    roots = [
        os.path.join(cfg.models_dir, "disklg") if cfg.models_dir else "",
        cfg.models_dir or "",
        os.path.join(repo_root, "models", "disklg"),
        os.path.join(geoloc_models, "disklg") if geoloc_models else "",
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


def sample_corr_map(
    corr_hw2: torch.Tensor,
    pts: torch.Tensor,
    max_corner_jump_px: float = 4.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Bilinearly sample exact 3D correspondence map `corr_hw2 (H, W, 2)` at `pts (N, 2)`.

    Returns `(proj (N, 2), valid (N,) bool)` where `valid` enforces all 4 bilinear corners are
    in-bounds, finite, and continuous (no interpolation across DEM occlusion discontinuities).
    """
    import torch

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
