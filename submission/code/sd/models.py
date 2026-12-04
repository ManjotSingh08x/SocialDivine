"""DINOv3 CLS encoder (coarse retrieval) and XoFTR matcher (fine matching).

Both load once from /data/models with no network access.
"""
import json
import hashlib
import os
import sys
import tempfile
import time

import cv2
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
        gpu_dt = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[settings.DINO_DTYPE]
        self.dtype = dtype or (gpu_dt if self.device.type == "cuda" else torch.float32)
        with open(os.path.join(model_dir, "preprocessor_config.json")) as f:
            cfg = json.load(f)
        self.mean = torch.tensor(cfg["image_mean"], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(cfg["image_std"], device=self.device).view(1, 3, 1, 1)
        # Fine-tuned encoder (fine_tuning/: shared LoRA merged into the weights). Present only if
        # <model_dir>/finetune.json exists: then inputs are resized to its image_size, and queries get the
        # thermal normalisation the model was trained with. Without the file nothing below changes.
        self.ft = None
        ft_path = os.path.join(model_dir, "finetune.json")
        if os.path.isfile(ft_path):
            with open(ft_path) as f:
                self.ft = json.load(f)
        self.model = AutoModel.from_pretrained(model_dir, local_files_only=True)
        if self.model.config.model_type != "dinov3_vit":
            raise ValueError(f"{model_dir} is not a DINOv3 ViT checkpoint")
        # cast before the move, and drop the weight file from the page cache: both keep NvMap allocations small
        self.model.to(self.dtype)
        drop_page_cache(*(os.path.join(model_dir, f) for f in os.listdir(model_dir)))
        self.model.to(self.device).eval()
        self.compiled = False
        if settings.DINO_COMPILE and self.device.type == "cuda":
            try:  # fixed 256 x 256 input, batch 1 in serve: a static graph, compiled at the first call (warm-up)
                compiled = torch.compile(self.model, backend=settings.COMPILE_BACKEND)
                with torch.inference_mode():
                    x = torch.zeros(1, 3, settings.TILE_PX, settings.TILE_PX, device=self.device, dtype=self.dtype)
                    compiled(pixel_values=x)
                self.model, self.compiled = compiled, True
            except Exception as e:  # no triton / compile error: keep the eager model
                print(f"DINOv3 torch.compile unavailable, eager: {e!r}"[:300], file=sys.stderr, flush=True)

    @torch.inference_mode()
    def __call__(self, tiles_u8, valid=None, query=False):  # valid: CaevlEncoder's contract, unused here
        x = torch.from_numpy(np.ascontiguousarray(tiles_u8)).to(self.device)
        if x.ndim == 2:
            x = x[None]
        if self.ft is None:
            x = x.float().div_(255).unsqueeze(1).expand(-1, 3, -1, -1)
            x = ((x - self.mean) / self.std).to(self.dtype)
        else:
            x = self._prep_finetuned(x.float(), query)
        cls = self.model(pixel_values=x).last_hidden_state[:, 0].float()
        if not torch.isfinite(cls).all():
            raise FloatingPointError("DINOv3 produced non-finite tokens")
        cls = torch.nn.functional.normalize(cls, dim=1)
        return cls.cpu().numpy()

    def _prep_finetuned(self, x, query):
        """As fine_tuning/ trained it. Tiles (rgb modality): [0, 1], resize, ImageNet mean/std. Queries (thermal
        modality): per-image p_low-p_high percentile stretch, resize, (x - mean) / std. Grey -> 3 channels."""
        size = int(self.ft["image_size"])
        if query:
            th = self.ft["thermal"]
            flat = x.flatten(1)
            lo = torch.quantile(flat, th["p_low"] / 100.0, dim=1).view(-1, 1, 1)
            hi = torch.quantile(flat, th["p_high"] / 100.0, dim=1).view(-1, 1, 1)
            x = ((x - lo) / (hi - lo).clamp_min(1e-6)).clamp_(0, 1)
        if query:
            x = torch.nn.functional.interpolate(x.unsqueeze(1), size=(size, size), mode="bilinear",
                                                align_corners=False, antialias=True)
        else:  # training resized the uint8 tile with PIL (bilinear): do exactly that (tiles: preprocess only)
            from PIL import Image
            u8 = x.round().clamp(0, 255).to(torch.uint8).cpu().numpy()
            x = torch.from_numpy(np.stack([np.asarray(Image.fromarray(t).resize((size, size), Image.BILINEAR))
                                           for t in u8])).to(self.device).float().unsqueeze(1) / 255.0
        if query:
            x = ((x - th["mean"]) / th["std"]).expand(-1, 3, -1, -1)
        else:
            x = (x.expand(-1, 3, -1, -1) - self.mean) / self.std
        return x.to(self.dtype)


class DinoCannyEncoder(DinoEncoder):
    """Ablation: DINOv3 on the CAEVL edge maps (edges = 255, rest 0) instead of the grey image."""

    def __call__(self, tiles_u8, valid=None, query=False):
        from .caevl import edges

        tiles_u8 = np.asarray(tiles_u8)
        if tiles_u8.ndim == 2:
            tiles_u8, valid = tiles_u8[None], None if valid is None else np.asarray(valid)[None]
        thr = settings.CAEVL_CANNY_QUERY if query else settings.CAEVL_CANNY_TILE
        blur = settings.CAEVL_QUERY_BLUR if query else 0.0
        e = [edges(t, None if valid is None else valid[i], thr, blur) for i, t in enumerate(tiles_u8)]
        return super().__call__((np.stack(e) * 255).astype(np.uint8))


def make_encoder(kind=None, device="auto", **kw):
    """Retrieval encoder named by settings.RETRIEVAL_ENCODER (or `kind`)."""
    kind = kind or settings.RETRIEVAL_ENCODER
    if kind == "caevl":
        from .caevl import CaevlEncoder
        return CaevlEncoder(device=device, **kw)
    if kind == "mixvpr":
        from .caevl import CaevlEncoder
        kw.setdefault("weights", settings.MIXVPR_WEIGHTS)
        return CaevlEncoder(device=device, **kw)
    return {"dinov3": DinoEncoder, "dinov3_canny": DinoCannyEncoder}[kind](device=device, **kw)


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
        try:  # tensors only (no pickled code); older Lightning checkpoints with extras need the full loader
            state = torch.load(ckpt, map_location="cpu", weights_only=True)
        except Exception:
            state = torch.load(ckpt, map_location="cpu", weights_only=False)
        drop_page_cache(ckpt)
        state = state["state_dict"] if "state_dict" in state else state
        # Lightning-trained checkpoints (MINIMA's) prefix the model's keys with "matcher."
        state = {k[len("matcher."):] if k.startswith("matcher.") else k: v for k, v in state.items()}
        model.load_state_dict(state, strict=True)
        self.device = pick_device(device)
        self.model = model.eval().to(self.device)
        self.forward, self.backend, self.backend_info = self.model, "torch", {}
        self.set_backend(settings.XOFTR_BACKEND)

    def set_backend(self, backend):
        """settings.XOFTR_BACKEND: "torch" | "autocast_bf16" | "autocast_fp16" | "compile" | "compile_bf16" | "trt".
        A failed "trt"/"compile*" set-up falls back to torch."""
        self.forward, self.backend, self.backend_info = self.model, "torch", {}
        self.nonfinite = 0  # matches dropped for NaN/inf coordinates (fp16 overflow check)
        if backend == "torch" or self.device.type != "cuda":
            return
        if backend in ("autocast_bf16", "autocast_fp16"):
            model = self.model
            dt = torch.bfloat16 if backend == "autocast_bf16" else torch.float16

            def fwd(batch):
                with torch.autocast("cuda", dtype=dt):
                    model(batch)
            self.forward, self.backend = fwd, backend
            return
        if backend in ("compile", "compile_bf16"):
            self._set_compiled(backend)
            return
        if backend != "trt":
            raise ValueError(f"XOFTR_BACKEND {backend}")
        try:
            from .trt_xoftr import TRTForward, get_engine

            log = lambda m: print(m, file=sys.stderr, flush=True)  # noqa: E731
            path, info = get_engine(log=log)
            self.forward, self.backend, self.backend_info = TRTForward(self.model, path), "trt", info
        except Exception as e:  # no TensorRT, no ONNX, build failure: keep the validated PyTorch path
            print(f"XoFTR TensorRT unavailable, using PyTorch: {e!r}", file=sys.stderr, flush=True)
            self.backend_info = {"trt_error": repr(e)}

    def _set_compiled(self, backend):
        """torch.compile of the static part (backbone + coarse transformer), dynamic shapes; matching stays eager.

        Compiles at set-up with a test pass at the typical sizes (start-up is untimed), so the first image does not
        pay it. Any failure (no triton, compile error) restores the eager modules and keeps "torch"."""
        m = self.model
        eager = (m.backbone, m.loftr_coarse)
        try:
            opts = {"backend": settings.COMPILE_BACKEND, "dynamic": True}
            if settings.COMPILE_BACKEND == "inductor" and settings.COMPILE_MODE != "default":
                opts["mode"] = settings.COMPILE_MODE
            m.backbone = torch.compile(m.backbone, **opts)
            m.loftr_coarse = torch.compile(m.loftr_coarse, **opts)
            bf16 = backend == "compile_bf16"

            def fwd(batch):
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                    m(batch)
            t = time.time()
            with torch.inference_mode():
                for h0, w0, h1, w1 in ((448, 464, 928, 928), (416, 472, 904, 960)):  # typical query / crop sizes
                    fwd({"image0": torch.rand(1, 1, h0, w0, device=self.device),
                         "image1": torch.rand(1, 1, h1, w1, device=self.device)})
            torch.cuda.synchronize()
            self.forward, self.backend = fwd, backend
            self.backend_info = {"compile_backend": settings.COMPILE_BACKEND, "compile_mode": settings.COMPILE_MODE,
                                 "compile_s": round(time.time() - t, 1)}
            print(f"XoFTR {backend} ({settings.COMPILE_BACKEND}) ready, compile {time.time() - t:.0f} s",
                  file=sys.stderr, flush=True)
        except Exception as e:
            m.backbone, m.loftr_coarse = eager
            self.forward, self.backend = self.model, "torch"
            print(f"XoFTR {backend} unavailable, using PyTorch: {e!r}"[:400], file=sys.stderr, flush=True)
            self.backend_info = {"compile_error": repr(e)[:300]}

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

    def _forward_shared_query(self, im0, im1):
        """XoFTR.forward for one query against B crops of one size, the query's backbone computed once.

        Same maths as XoFTR.forward (eval-mode BatchNorm and the backbone are per sample), so the features are
        those of the query computed alone, expanded to the batch."""
        from einops.einops import rearrange

        m = self.model
        B = im1.shape[0]
        eps = 1e-6
        i0 = (im0 - im0.mean(dim=[2, 3], keepdim=True)) / (im0.std(dim=[2, 3], keepdim=True) + eps)
        i1 = (im1 - im1.mean(dim=[2, 3], keepdim=True)) / (im1.std(dim=[2, 3], keepdim=True) + eps)
        c0, m0, f0 = m.backbone(i0)
        c1, m1, f1 = m.backbone(i1)
        c0, m0, f0 = (x.expand(B, -1, -1, -1).contiguous() for x in (c0, m0, f0))
        data = {"image0": im0.expand(B, -1, -1, -1), "image1": im1, "bs": B,
                "hw0_i": im0.shape[2:], "hw1_i": im1.shape[2:], "hw0_c": c0.shape[2:], "hw1_c": c1.shape[2:],
                "hw0_m": m0.shape[2:], "hw1_m": m1.shape[2:], "hw0_f": f0.shape[2:], "hw1_f": f1.shape[2:]}
        c0p, c1p = c0.clone(), c1.clone()
        a = rearrange(m.pos_encoding(c0), "n c h w -> n (h w) c")
        b = rearrange(m.pos_encoding(c1), "n c h w -> n (h w) c")
        a, b = m.loftr_coarse(a, b, None, None)
        m.coarse_matching(a, b, data)
        u0, u1 = m.fine_process(f0, f1, m0, m1, a, b, c0p, c1p, data)
        m.fine_matching(u0, u1, data)
        return data

    @torch.inference_mode()
    def match_batch(self, img0, mask0, imgs1, masks1):
        """One query against several crops of the SAME size in one XoFTR call -> [(p0, p1, conf)] per crop.

        backends torch / autocast_bf16 / compile*: batched; trt (engine profile has batch 1): one at a time."""
        if self.backend == "trt" or len(imgs1) == 1:
            return [self(img0, mask0, i1, m1) for i1, m1 in zip(imgs1, masks1)]
        t0 = self._tensor(img0, mask0)
        t1 = torch.cat([self._tensor(i1, m1) for i1, m1 in zip(imgs1, masks1)], 0)
        B = t1.shape[0]
        amp = {"autocast_bf16": torch.bfloat16, "compile_bf16": torch.bfloat16,
               "autocast_fp16": torch.float16}.get(self.backend)
        if settings.XOFTR_BATCH_SHARE_QUERY:
            with torch.autocast("cuda", dtype=amp or torch.float32, enabled=amp is not None):
                data = self._forward_shared_query(t0, t1)
        else:
            data = {"image0": t0.expand(B, -1, -1, -1).contiguous(), "image1": t1}
            self.forward(data)
        p0 = data["mkpts0_f"].float().cpu().numpy().astype(np.float64)
        p1 = data["mkpts1_f"].float().cpu().numpy().astype(np.float64)
        conf = data["mconf_f"].float().cpu().numpy().reshape(-1)
        if "m_bids" in data:
            bid = data["m_bids"].cpu().numpy()
        elif len(p0) == 0:  # no coarse match at all: XoFTR returns early, without m_bids
            bid = np.zeros(0, int)
        else:
            raise RuntimeError("batched XoFTR returned matches without m_bids")
        p0, p1, conf, bid = self._finite(p0, p1, conf, bid)
        return [(p0[bid == i], p1[bid == i], conf[bid == i]) for i in range(B)]

    def _finite(self, p0, p1, conf, *rest):
        """Drop matches with non-finite coordinates (none in fp32/bf16; the fp16 overflow guard). No-op if all finite."""
        ok = np.isfinite(p0).all(1) & np.isfinite(p1).all(1)
        if ok.all():
            return (p0, p1, conf, *rest)
        self.nonfinite += int((~ok).sum())
        return (p0[ok], p1[ok], conf[ok], *(r[ok] for r in rest))

    @torch.inference_mode()
    def __call__(self, img0, mask0, img1, mask1):
        batch = {"image0": self._tensor(img0, mask0), "image1": self._tensor(img1, mask1)}
        self.forward(batch)
        p0 = batch["mkpts0_f"].float().cpu().numpy().astype(np.float64)
        p1 = batch["mkpts1_f"].float().cpu().numpy().astype(np.float64)
        conf = batch["mconf_f"].float().cpu().numpy().reshape(-1)
        return self._finite(p0, p1, conf)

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
    ma, mb = np.ones(a.shape, bool), np.ones(b.shape, bool)
    is_ttier = settings.FINE_SCHEDULE in settings.T_TIERS
    if is_ttier and hasattr(matcher, "featnet_extract") and hasattr(matcher, "match_feats"):
        amp = bool(settings.T_DISK_AMP)
        fa = matcher.featnet_extract(a, ma, subpixel=False, amp=amp)
        fb = matcher.featnet_extract(b, mb, subpixel=False, amp=amp)
        matcher.match_feats(fa, fb, filter_threshold=0.10, amp=amp)
        matcher.featnet_extract(a, ma, subpixel=True, amp=amp)
    else:
        matcher(a, ma, b, mb)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    log(f"warm-up {time.time() - t:.1f} s")


class MinimaMatcher:
    """MINIMA matchers through MINIMA's own loader (load_model.py), path based as in its demo.py."""
    CKPT = {"xoftr": "minima_xoftr.ckpt", "loftr": "minima_loftr.ckpt",
            "sp_lg": "minima_lightglue.pth", "roma": "minima_roma.pth"}

    def __init__(self, method, device="auto"):
        method = method.replace("minima_", "")
        import argparse
        repo = os.path.abspath(settings.MINIMA_REPO)
        # XoFTR's repo is also imported as the package "src": park its modules while MINIMA's own "src" loads
        # (all MINIMA imports happen inside load_model), then put XoFTR's back
        parked = {k: sys.modules.pop(k) for k in list(sys.modules) if k == "src" or k.startswith("src.")}
        if repo in sys.path:
            sys.path.remove(repo)
        sys.path.insert(0, repo)
        # offline: RoMa's DINOv2 and SuperPoint weights come from models/minima, never from the network
        os.environ.setdefault("SD_DINOV2_VITL14", os.path.join(settings.MINIMA_WEIGHTS, "dinov2_vitl14_pretrain.pth"))
        os.environ.setdefault("SD_SUPERPOINT", os.path.join(settings.MINIMA_WEIGHTS, "superpoint_v1.pth"))
        a = argparse.Namespace(match_threshold=settings.XOFTR_COARSE_THR, fine_threshold=settings.XOFTR_FINE_THR,
                               thr=0.2, ckpt=os.path.join(settings.MINIMA_WEIGHTS, self.CKPT[method]), ckpt2="large")
        cwd = os.getcwd()
        os.chdir(repo)  # MINIMA uses relative third_party paths
        try:
            from load_model import load_model
            self.m = load_model(method, a)  # path-based matcher, as in demo.py
            w = self.m.__self__          # load_model returns the bound method from_paths
            w.img0_size = None
            w.img1_size = None
            w.padding = False
            self._rbd = None
            if method == "sp_lg":  # in-memory path with the query's SuperPoint features cached (same maths)
                from third_party.LightGlue.lightglue.utils import rbd
                self._rbd, self.w = rbd, w
        finally:
            os.chdir(cwd)
            sys.path.remove(repo)
            for k in [k for k in sys.modules if k == "src" or k.startswith("src.")]:
                del sys.modules[k]
            sys.modules.update(parked)
        self.tmp = tempfile.mkdtemp()
        self.backend, self.backend_info, self.nonfinite = method, {}, 0
        self._q = None

    @staticmethod
    def _u8(img, mask):
        im = np.array(img, np.float32)
        ok = mask & np.isfinite(im)
        im[~ok] = im[ok].mean()
        return (im.clip(0, 1) * 255).astype(np.uint8)

    def _save(self, img, mask, name):
        p = os.path.join(self.tmp, name)
        cv2.imwrite(p, self._u8(img, mask))
        return p

    def _sp_lg(self, img0, mask0, img1, mask1):
        """= from_paths on the PNGs (lossless), without the disk round trip; the query's SuperPoint features are
        computed once per query image (the same for every candidate) instead of once per pair."""
        w, m = self.w, self.w.model
        a, b = self._u8(img0, mask0), self._u8(img1, mask1)
        key = (a.shape, hashlib.blake2b(a.tobytes(), digest_size=16).digest())
        t0, s0, _, _, _ = w.preprocess_image(a, w.device, resize=w.img0_size, df=w.df, padding=w.padding)
        t1, s1, _, _, _ = w.preprocess_image(b, w.device, resize=w.img1_size, df=w.df, padding=w.padding)
        with torch.no_grad():
            if self._q is None or self._q[0] != key:
                self._q = (key, m.extractor.extract(t0))
            f0, f1 = self._q[1], m.extractor.extract(t1)
            mt = m.matcher({"image0": f0, "image1": f1})
            f0, f1, mt = [self._rbd(x) for x in (f0, f1, mt)]
            idx = mt["matches"]
            p0 = f0["keypoints"][idx[..., 0]].cpu().numpy() * s0
            p1 = f1["keypoints"][idx[..., 1]].cpu().numpy() * s1
            conf = mt["matching_scores0"][idx[..., 0]].cpu().numpy()
        return (np.asarray(p0, np.float64).reshape(-1, 2), np.asarray(p1, np.float64).reshape(-1, 2),
                np.asarray(conf).reshape(-1))

    def __call__(self, img0, mask0, img1, mask1):
        if self._rbd is not None and settings.SP_LG_FAST:
            return self._sp_lg(img0, mask0, img1, mask1)
        r = self.m(self._save(img0, mask0, "a.png"), self._save(img1, mask1, "b.png"))
        return (np.asarray(r["mkpts0"], np.float64).reshape(-1, 2),
                np.asarray(r["mkpts1"], np.float64).reshape(-1, 2),
                np.asarray(r["mconf"]).reshape(-1))

    def match_batch(self, img0, mask0, imgs1, masks1):
        return [self(img0, mask0, i, m) for i, m in zip(imgs1, masks1)]
