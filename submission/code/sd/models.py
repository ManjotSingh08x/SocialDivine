"""DINOv3 CLS encoder (coarse retrieval) and XoFTR matcher (fine matching).

Both load once from /data/models with no network access.
"""
import json
import os
import sys
import time

import numpy as np
import torch

from . import settings


def seed_all(seed):
    import random

    import cv2

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    cv2.setRNGSeed(seed)
    torch.backends.cudnn.benchmark = False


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

        model_dir = model_dir or settings.DINOV3_DIR
        self.device = pick_device(device)
        # bf16 on the GPU: DINOv3 overflows to NaN in fp16 (measured on the Orin); bf16 matches fp32 to cos >= 0.9999
        self.dtype = dtype or (torch.bfloat16 if self.device.type == "cuda" else torch.float32)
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


def _lower_config(c):
    from yacs.config import CfgNode

    return {k.lower(): _lower_config(v) for k, v in c.items()} if isinstance(c, CfgNode) else c


class XoFTRMatcher:
    """Pretrained XoFTR (OnderT/XoFTR, 640 checkpoint) in inference mode.

    Inputs are (H, W) float32 images in [0, 1] with validity masks, already at
    the SAME ground resolution. No resizing here: each image is only padded to
    a multiple of 8. Invalid pixels are filled with the valid mean (as in
    eo_ir_pipeline/xoftr_match.py). Returns matches in input pixel coordinates.
    """

    def __init__(self, repo_dir=None, checkpoint=None, device="auto"):
        repo_dir = os.path.abspath(repo_dir or settings.XOFTR_REPO)
        if repo_dir not in sys.path:
            sys.path.insert(0, repo_dir)
        from src.config.default import get_cfg_defaults
        from src.xoftr import XoFTR

        cfg = _lower_config(get_cfg_defaults(inference=True))["xoftr"]
        cfg["match_coarse"]["thr"] = settings.XOFTR_COARSE_THR
        cfg["fine"]["thr"] = settings.XOFTR_FINE_THR
        cfg["fine"]["denser"] = False
        model = XoFTR(config=cfg)
        # official checkpoint (trusted file); Lightning extras need weights_only=False
        ckpt = checkpoint or settings.XOFTR_CKPT
        state = torch.load(ckpt, map_location="cpu", weights_only=False)
        drop_page_cache(ckpt)
        model.load_state_dict(state["state_dict"] if "state_dict" in state else state, strict=True)
        self.device = pick_device(device)
        self.model = model.eval().to(self.device)

    def _tensor(self, image, mask):
        mask = mask & np.isfinite(image)
        if mask.sum() < 64:
            raise ValueError("no valid content")
        filled = np.array(image, np.float32, copy=True)
        filled[~mask] = float(filled[mask].mean())
        h, w = filled.shape
        ph, pw = -(-h // 8) * 8, -(-w // 8) * 8
        if (ph, pw) != (h, w):
            filled = np.pad(filled, ((0, ph - h), (0, pw - w)), mode="edge")
        return torch.from_numpy(filled)[None, None].to(self.device)

    def _run(self, batch):
        if settings.XOFTR_BF16 and self.device.type == "cuda":
            with torch.autocast("cuda", dtype=torch.bfloat16):
                self.model(batch)
        else:
            self.model(batch)

    @torch.inference_mode()
    def __call__(self, img0, mask0, img1, mask1):
        batch = {"image0": self._tensor(img0, mask0), "image1": self._tensor(img1, mask1)}
        self._run(batch)
        p0 = batch["mkpts0_f"].float().cpu().numpy().astype(np.float64)
        p1 = batch["mkpts1_f"].float().cpu().numpy().astype(np.float64)
        conf = batch["mconf_f"].float().cpu().numpy().reshape(-1)
        return p0, p1, conf

    @torch.inference_mode()
    def match_many(self, img0, mask0, others):
        """One query against several same-size images in one batched pass.

        others: list of (img1, mask1), all of the same shape. Returns a list of (p0, p1, conf) per item.
        XoFTR tags every match with its batch index (m_bids).
        """
        if not others:
            return []
        q = self._tensor(img0, mask0)
        ims = torch.cat([self._tensor(i, m) for i, m in others], 0)
        batch = {"image0": q.expand(len(others), -1, -1, -1).contiguous(), "image1": ims}
        self._run(batch)
        p0 = batch["mkpts0_f"].float().cpu().numpy().astype(np.float64)
        p1 = batch["mkpts1_f"].float().cpu().numpy().astype(np.float64)
        conf = batch["mconf_f"].float().cpu().numpy().reshape(-1)
        bids = batch.get("m_bids")
        bids = bids.cpu().numpy() if bids is not None else np.zeros(len(p0), int)
        return [(p0[bids == b], p1[bids == b], conf[bids == b]) for b in range(len(others))]


def warmup(encoder, matcher, log=print):
    t = time.time()
    encoder(np.zeros((2, settings.TILE_PX, settings.TILE_PX), np.uint8) + 128)
    rng = np.random.default_rng(0)
    a = rng.random((256, 320), dtype=np.float32)
    b = rng.random((640, 640), dtype=np.float32)
    matcher(a, np.ones(a.shape, bool), b, np.ones(b.shape, bool))
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    log(f"warm-up {time.time() - t:.1f} s")
