# Copied from submission/code/sd/models.py at commit e104fb3; keep the maths identical.
"""DINOv3 CLS encoder of submission/code/sd/models.py: pick_device, drop_page_cache, DinoEncoder.

XoFTR, seed_all and the torch.compile branch are not copied. Default model dir is config.DINO_DIR.
"""
import json
import os

import numpy as np
import torch

from .. import config
from . import settings


def drop_page_cache(*paths):
    """Ask the kernel to drop cached pages of files already read into memory.

    On Jetson the GPU allocator (NvMap) cannot reclaim page cache: a 1.2 GB weight file that was just read
    can make the next CUDA allocation fail ("NVML_SUCCESS == r" assert). Works on a read-only file system.
    """
    for p in paths:
        try:
            fd = os.open(p, os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
        except (OSError, AttributeError):
            pass


def pick_device(device="auto"):
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


class DinoEncoder:
    """Grey uint8 256 x 256 tiles -> L2-normalised CLS tokens (float32, (B, 1024)).

    Equivalent to pipeline/coarse_retrievel/inference.py for 256 x 256 input:
    grey -> RGB, /255, ImageNet mean/std from preprocessor_config.json,
    last_hidden_state[:, 0]. The L2 normalisation is for cosine ranking.
    """

    def __init__(self, model_dir=None, device="auto", dtype=None):
        from transformers import AutoModel

        model_dir = model_dir or config.DINO_DIR
        self.device = pick_device(device)
        # bf16 on the GPU: DINOv3 overflows to NaN in fp16 (measured on the Orin); bf16 matches fp32 to cos >= 0.9999
        gpu_dt = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[settings.DINO_DTYPE]
        self.dtype = dtype or (gpu_dt if self.device.type == "cuda" else torch.float32)
        with open(os.path.join(model_dir, "preprocessor_config.json")) as f:
            cfg = json.load(f)
        self.mean = torch.tensor(cfg["image_mean"], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(cfg["image_std"], device=self.device).view(1, 3, 1, 1)
        self.model = AutoModel.from_pretrained(model_dir, local_files_only=True)
        if self.model.config.model_type != "dinov3_vit":
            raise ValueError(f"{model_dir} is not a DINOv3 ViT checkpoint")
        # cast before the move, and drop the weight file from the page cache: both keep NvMap allocations small
        self.model.to(self.dtype)
        drop_page_cache(*(os.path.join(model_dir, f) for f in os.listdir(model_dir)))
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def __call__(self, tiles_u8):
        x = torch.from_numpy(np.ascontiguousarray(tiles_u8)).to(self.device)
        if x.ndim == 2:
            x = x[None]
        x = x.float().div_(255).unsqueeze(1).expand(-1, 3, -1, -1)
        x = ((x - self.mean) / self.std).to(self.dtype)
        cls = self.model(pixel_values=x).last_hidden_state[:, 0].float()
        if not torch.isfinite(cls).all():
            raise FloatingPointError("DINOv3 produced non-finite tokens")
        cls = torch.nn.functional.normalize(cls, dim=1)
        return cls.cpu().numpy()
