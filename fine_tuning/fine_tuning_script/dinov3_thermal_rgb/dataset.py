"""Paired RGB / 16-bit raw thermal dataset with pixel-aligned (shared) geometric augmentation.

Dataset layout (paths relative to config.yaml by default):
    ../aerial_filtered/rgb/<flight>_eo-<frame>.jpg
    ../aerial_filtered/thermal_png16/<flight>_thermal-<frame>.png
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
import torchvision.transforms.functional as TF
import yaml
from PIL import Image
from torch.utils.data import Dataset

RGB_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
THERMAL_EXTS = {".png", ".tif", ".tiff", ".npy"}


# --------------------------------------------------------------------------- loading

def load_rgb(path: Path) -> torch.Tensor:
    """-> uint8 tensor (3, H, W)."""
    img = np.asarray(Image.open(path).convert("RGB"))
    return torch.from_numpy(img.copy()).permute(2, 0, 1)


def load_thermal_raw(path: Path) -> np.ndarray:
    """-> float32 array (H, W) of raw sensor counts (16-bit kept intact)."""
    if path.suffix.lower() == ".npy":
        arr = np.load(path)
    else:
        arr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if arr is None:
            raise IOError(f"Could not read thermal image: {path}")
    if arr.ndim == 3:  # some tools save single-channel data as 3 identical channels
        arr = arr[..., 0]
    return arr.astype(np.float32)


def normalize_thermal(raw: np.ndarray, cfg: dict) -> np.ndarray:
    """Map raw 16-bit counts to [0, 1]."""
    if cfg["norm_mode"] == "percentile":
        lo, hi = np.percentile(raw, [cfg["p_low"], cfg["p_high"]])
    elif cfg["norm_mode"] == "fixed":
        lo, hi = cfg["fixed_min"], cfg["fixed_max"]
        if lo is None or hi is None:
            raise ValueError("thermal.norm_mode=fixed requires fixed_min and fixed_max")
    else:
        raise ValueError(f"Unknown thermal norm_mode: {cfg['norm_mode']}")
    return np.clip((raw - lo) / max(hi - lo, 1e-6), 0.0, 1.0).astype(np.float32)


def load_config(path: str | Path, data_root: str | None = None) -> dict:
    """Resolve config paths independently of the shell's working directory."""
    path = Path(path).expanduser().resolve()
    with path.open(encoding="utf-8-sig") as handle:
        cfg = yaml.safe_load(handle)
    root = Path(data_root).expanduser().resolve() if data_root else Path(cfg["data"]["root"] or "../aerial_filtered").expanduser()
    if not root.is_absolute():
        root = path.parent / root
    cfg["data"]["root"] = str(root.resolve())
    output = Path(cfg["train"]["output_dir"]).expanduser()
    cfg["train"]["output_dir"] = str((output if output.is_absolute() else path.parent / output).resolve())
    return cfg


def pair_key(path: Path) -> str:
    return path.stem.replace("_eo-", "_pair-").replace("_thermal-", "_pair-")


def flight_key(pair) -> str:
    return pair_key(pair[0]).rsplit("_pair-", 1)[0]


def build_pair_list(root: str | Path, rgb_dir: str, thermal_dir: str) -> list[tuple[Path, Path]]:
    """Pair Caltech *_eo-N.jpg with *_thermal-N.png (also supports equal stems)."""
    root = Path(root)
    def index(folder, extensions):
        folder = root / folder
        if not folder.is_dir():
            raise FileNotFoundError(f"Dataset directory does not exist: {folder}")
        result = {}
        for path in sorted(folder.iterdir()):
            if not path.is_file() or path.suffix.lower() not in extensions:
                continue
            key = pair_key(path)
            if key in result:
                raise ValueError(f"Duplicate pair ID: {result[key]} and {path}")
            result[key] = path
        return result
    rgb, th = index(rgb_dir, RGB_EXTS), index(thermal_dir, THERMAL_EXTS)
    missing_rgb, missing_th = sorted(th.keys() - rgb.keys()), sorted(rgb.keys() - th.keys())
    if missing_rgb or missing_th:
        raise RuntimeError(f"Unpaired files: missing RGB={missing_rgb[:5]}, missing thermal={missing_th[:5]}")
    if not rgb:
        raise RuntimeError(f"No RGB/thermal pairs found under {root}")
    return [(rgb[key], th[key]) for key in sorted(rgb)]


def split_pairs(pairs: list, val_fraction: float, seed: int, split_by: str = "flight") -> tuple[list, list]:
    if not 0 < val_fraction < 1 or len(pairs) < 2:
        raise ValueError("Need at least two pairs and 0 < val_fraction < 1")
    rng = random.Random(seed)
    if split_by == "flight":
        groups = {}
        for pair in pairs:
            groups.setdefault(flight_key(pair), []).append(pair)
        names = sorted(groups)
        if len(names) < 2:
            raise ValueError("Flight split needs at least two flights; use split_by: pair explicitly if required")
        rng.shuffle(names)
        target = len(pairs) * val_fraction
        cumulative = [sum(len(groups[n]) for n in names[:i]) for i in range(1, len(names))]
        count = min(range(1, len(names)), key=lambda i: abs(cumulative[i-1] - target))
        val_names = set(names[:count])
        train = [pair for pair in pairs if flight_key(pair) not in val_names]
        val = [pair for pair in pairs if flight_key(pair) in val_names]
        rng.shuffle(train)
        return train, val
    if split_by != "pair":
        raise ValueError(f"Unknown split_by: {split_by}")
    shuffled = list(pairs)
    rng.shuffle(shuffled)
    n_val = min(len(pairs)-1, max(1, round(len(pairs)*val_fraction)))
    return shuffled[n_val:], shuffled[:n_val]


# --------------------------------------------------------------------------- transforms

class PairedTransform:
    """Shared geometry for both modalities (pixel-aligned), independent photometric aug."""

    def __init__(self, data_cfg: dict, train: bool):
        self.train = train
        self.size = data_cfg["image_size"]
        self.aug = data_cfg["aug"]
        self.rgb_mean, self.rgb_std = data_cfg["rgb_mean"], data_cfg["rgb_std"]
        self.th_mean = [data_cfg["thermal"]["mean"]] * 3
        self.th_std = [data_cfg["thermal"]["std"]] * 3
        a = self.aug
        self.color_jitter = T.RandomApply([T.ColorJitter(*a["rgb_color_jitter"])], p=a["rgb_color_jitter_p"])

    def _thermal_photometric(self, th: torch.Tensor) -> torch.Tensor:
        a = self.aug
        if random.random() < a["thermal_gamma_p"]:
            th = th.clamp(0, 1) ** random.uniform(*a["thermal_gamma"])
        if random.random() < a["thermal_contrast_p"]:
            c = random.uniform(*a["thermal_contrast"])
            b = random.uniform(-a["thermal_brightness"], a["thermal_brightness"])
            m = th.mean()
            th = (th - m) * c + m + b
        if random.random() < a["thermal_blur_p"]:
            th = TF.gaussian_blur(th, kernel_size=5, sigma=random.uniform(*a["thermal_blur_sigma"]))
        if random.random() < a["thermal_noise_p"]:
            th = th + torch.randn_like(th) * a["thermal_noise_std"]
        return th.clamp(0, 1)

    def __call__(self, rgb_u8: torch.Tensor, th: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """rgb_u8: uint8 (3,H,W); th: float (1,H,W) in [0,1]. Returns two normalized (3,S,S) tensors."""
        rgb = rgb_u8.float() / 255.0
        # Arithmetic grayscale (R + G + B) / 3, repeated for the encoder's RGB input.
        # Do this before augmentation and normalization for both train and validation.
        rgb = rgb.mean(dim=0, keepdim=True).repeat(3, 1, 1)
        s = self.size
        if self.train:
            i, j, h, w = T.RandomResizedCrop.get_params(rgb, self.aug["crop_scale"], self.aug["crop_ratio"])
            rgb = TF.resized_crop(rgb, i, j, h, w, [s, s], antialias=True)
            th = TF.resized_crop(th, i, j, h, w, [s, s], antialias=True)
            if random.random() < self.aug["hflip_p"]:
                rgb, th = TF.hflip(rgb), TF.hflip(th)
            rgb = self.color_jitter(rgb)
            th = self._thermal_photometric(th)
        else:
            rgb = TF.center_crop(TF.resize(rgb, s, antialias=True), s)
            th = TF.center_crop(TF.resize(th, s, antialias=True), s)

        rgb = TF.normalize(rgb.clamp(0, 1), self.rgb_mean, self.rgb_std)
        th = TF.normalize(th.clamp(0, 1).expand(3, -1, -1), self.th_mean, self.th_std)
        return rgb, th


# --------------------------------------------------------------------------- dataset

class ThermalRGBPairs(Dataset):
    def __init__(self, pairs: list[tuple[Path, Path]], data_cfg: dict, train: bool):
        self.pairs = pairs
        self.thermal_cfg = data_cfg["thermal"]
        self.transform = PairedTransform(data_cfg, train)

    def __len__(self) -> int:
        return len(self.pairs)

    def load_thermal(self, path: Path, target_hw: tuple[int, int]) -> torch.Tensor:
        th = torch.from_numpy(normalize_thermal(load_thermal_raw(path), self.thermal_cfg))[None]
        if tuple(th.shape[-2:]) != tuple(target_hw):  # aligned but stored at a different resolution
            th = F.interpolate(th[None], size=target_hw, mode="bilinear", align_corners=False)[0]
        return th

    def __getitem__(self, idx: int):
        rgb_path, th_path = self.pairs[idx]
        rgb = load_rgb(rgb_path)
        th = self.load_thermal(th_path, rgb.shape[-2:])
        return self.transform(rgb, th)


def compute_thermal_stats(pairs: list, thermal_cfg: dict, max_images: int = 500) -> tuple[float, float]:
    """Mean/std of thermal pixels after mapping to [0,1] (use for data.thermal.mean/std)."""
    total, total_sq, n = 0.0, 0.0, 0
    for _, th_path in pairs[:max_images]:
        x = normalize_thermal(load_thermal_raw(th_path), thermal_cfg).astype(np.float64)
        total += x.sum()
        total_sq += (x ** 2).sum()
        n += x.size
    if n == 0:
        raise ValueError("Cannot compute statistics on an empty dataset")
    mean = total / n
    return float(mean), float(np.sqrt(max(total_sq / n - mean ** 2, 0.0)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(Path(__file__).with_name("config.yaml")))
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--check", action="store_true", help="check paired files and sample transformed tensors")
    ap.add_argument("--stats", action="store_true", help="compute thermal mean/std on the train split")
    args = ap.parse_args()
    cfg = load_config(args.config, args.data_root)["data"]
    pairs = build_pair_list(cfg["root"], cfg["rgb_dir"], cfg["thermal_dir"])
    train_pairs, val_pairs = split_pairs(pairs, cfg["val_fraction"], cfg["split_seed"], cfg.get("split_by", "flight"))
    print(f"{len(pairs)} pairs -> {len(train_pairs)} train / {len(val_pairs)} val")
    print("train flights:", sorted({flight_key(p) for p in train_pairs}))
    print("val flights:", sorted({flight_key(p) for p in val_pairs}))
    if args.check:
        for training, subset in [(True, train_pairs), (False, val_pairs)]:
            ds = ThermalRGBPairs(subset, cfg, train=training)
            for i in sorted({0, len(ds)//2, len(ds)-1}):
                rgb, thermal = ds[i]
                assert rgb.shape == thermal.shape == (3, cfg["image_size"], cfg["image_size"])
                assert rgb.dtype == thermal.dtype == torch.float32
                assert torch.isfinite(rgb).all() and torch.isfinite(thermal).all()
        print("PASS: pair IDs, disjoint flight split, train/val sample shapes and finite tensors")
    if args.stats:
        m, s = compute_thermal_stats(train_pairs, cfg["thermal"])
        print(f"thermal mean: {m:.4f}  std: {s:.4f}")
