"""DISK + LightGlue fine matcher (Akul's fine_retrieval_exp, vendored so the Orin needs no kornia >= 0.7 / lightglue).

Reference: coarse-retrieval-explore/fine_retrieval_exp/exp.py FreLG with feature "disk", the official DISK network
(frozen; weights "epipolar" or "depth"), LightGlue retrained on synthetic thermal <-> Cartosat pairs (fre/lgtrain.py),
max 2048 keypoints, LightGlue adaptive depth/width on, filter_threshold 0.1, fp32. disk.py / detector.py / nms.py /
structs.py / _unets are kornia 0.9.2's kornia.feature.disk (Apache-2.0) and lightglue.py is cvg/LightGlue's
(Apache-2.0), unchanged except for offline weight loading. scripts/disklg_parity.py checks this class against the
reference (pip kornia 0.9.2 + lightglue through fre.feats / fre.lgtrain) keypoint for keypoint.

Implementations (settings.DISK_LG_IMPL, "+"-joined flags):
  ref      the reference maths through kornia's DISK.forward, one image at a time (bit-identical to FreLG).
  exact    the same maths written out (U-Net -> heatmap_to_keypoints -> gather -> normalise -> drop invalid), so the
           U-Net call can be swapped; bit-identical to ref.
  graph    exact + the U-Net replayed as a CUDA graph per input shape (every candidate crop of a frame has the same
           shape): the same kernels without the per-layer launch cost. Bit-identical to ref (parity script).
  fp16     U-Net in float16 (channels-last). NOT bit-identical: checked on downstream decisions only.
  lg16     LightGlue in float16 autocast (its mp flag). NOT bit-identical.
  trt      the U-Net as a TensorRT fp16 engine (sd/disklg/trt_unet.py). NOT bit-identical.
  bench    torch.backends.cudnn.benchmark = True (process-wide): cuDNN picks conv algorithms by timing.
  trt32    the U-Net as a TensorRT fp32 engine. NOT bit-identical (other kernels / summation order).
  Any TensorRT failure (no tensorrt, build / load error) falls back to the PyTorch U-Net and is logged.
"""
from __future__ import annotations

import hashlib
import time

import numpy as np
import torch
import torch.nn.functional as F

from .disk import DISK
from .detector import heatmap_to_keypoints
from .lightglue import LightGlue


def fill_invalid(image, mask):
    """Invalid pixels <- mean of the valid ones (= fine_match_candidates/matchers.fill_invalid with pad_to=1)."""
    mask = mask & np.isfinite(image)
    if mask.sum() < 64:
        raise ValueError("no valid content")
    filled = np.array(image, np.float32, copy=True)
    filled[~mask] = float(filled[mask].mean())
    return filled


def drop_invalid(f, mask):
    """= fre.feats.drop_invalid: keypoints whose rounded pixel is outside the valid mask are removed."""
    kp = f["keypoints"][0]
    m = torch.from_numpy(np.ascontiguousarray(mask)).to(kp.device)
    h, w = mask.shape
    xy = kp.round().long()
    keep = m[xy[:, 1].clamp(0, h - 1), xy[:, 0].clamp(0, w - 1)]
    out = {}
    for k, v in f.items():
        if torch.is_tensor(v) and v.dim() >= 2 and v.shape[1] == kp.shape[0] and k != "image_size":
            out[k] = v[:, keep]
        else:
            out[k] = v
    return out


class _GraphedUnet:
    """CUDA-graph replay of a module for one input shape at a time (the last shape seen is kept)."""

    def __init__(self, fn):
        self.fn, self.shape, self.g, self.inp, self.out = fn, None, None, None, None
        self.captures = 0

    def __call__(self, x):
        if x.shape != self.shape:
            self.g = self.inp = self.out = None
            torch.cuda.synchronize()
            self.inp = x.clone()
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                self.fn(self.inp)              # warm-up on a side stream (cuDNN workspace, lazy init)
            torch.cuda.current_stream().wait_stream(s)
            self.g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.g):
                self.out = self.fn(self.inp)
            self.shape = x.shape
            self.captures += 1
        self.inp.copy_(x)
        self.g.replay()
        return self.out


class DiskLG:
    def __init__(self, disk_weights, lg_ckpt, device="cuda", max_kp=2048, adaptive=True, filter_threshold=0.1,
                 nms_window=5, det_thr=0.0, impl="ref", fp16=False, log=print):
        self.device = torch.device(device)
        self.max_kp, self.nms_window, self.det_thr = int(max_kp), int(nms_window), float(det_thr)
        flags = set(str(impl).split("+"))
        if fp16:
            flags.add("fp16")
        unknown = flags - {"ref", "exact", "graph", "fp16", "lg16", "trt", "trt32", "bench"}
        if unknown:
            raise ValueError(f"DISK_LG_IMPL flags {unknown}")
        self.flags = flags
        if "bench" in flags:  # cuDNN autotuned conv algorithms (process-wide); checked by scripts/disklg_parity.py
            torch.backends.cudnn.benchmark = True
        self.disk = DISK.from_pretrained(disk_weights, device=self.device).eval()
        conf = {"filter_threshold": filter_threshold, "input_dim": 128, "weights": None}
        if not adaptive:
            conf.update(depth_confidence=-1, width_confidence=-1)
        if "lg16" in flags:
            conf["mp"] = True
        self.lg = LightGlue(features=None, **conf)
        sd = torch.load(lg_ckpt, map_location="cpu", weights_only=False)
        self.lg.load_state_dict(sd["lg"] if "lg" in sd else sd)  # strict: every tensor must be the trained one
        self.lg = self.lg.to(self.device).eval()
        self.ckpt_meta = {k: v for k, v in sd.items() if not isinstance(v, dict)} if isinstance(sd, dict) else {}
        self._unet = self.disk.unet
        if "fp16" in flags:
            self._unet16 = self.disk.unet.half().to(memory_format=torch.channels_last)
            self._unet = lambda x: self._unet16(x.half().contiguous(memory_format=torch.channels_last)).float()
        self.trt_info = None
        if flags & {"trt", "trt32"} and self.device.type == "cuda":
            prec = "fp32" if "trt32" in flags else "fp16"
            try:
                from .trt_unet import make_trt_unet
                self._unet, self.trt_info = make_trt_unet(self.disk.unet, disk_weights, prec, log=log)
            except Exception as e:  # never lose the matcher to a TensorRT problem
                log(f"DISK TensorRT {prec} unavailable ({e!r}): PyTorch U-Net")
                self.trt_info = {"error": repr(e)}
        self._graph = _GraphedUnet(self._unet) if ("graph" in flags and self.device.type == "cuda") else None
        self._q = None
        self.timing = {"disk_s": 0.0, "lg_s": 0.0, "n": 0}

    # ---- extraction -----------------------------------------------------------------------------------------------
    def _image(self, img, mask):
        x = torch.from_numpy(fill_invalid(img, mask)).float().to(self.device)[None]
        return x.repeat(3, 1, 1)[None]  # (1, 3, H, W)

    @torch.no_grad()
    def extract_ref(self, img, mask):
        """= lightglue.DISK(weights, max_num_keypoints).extract(x, resize=None) then fre.feats.drop_invalid."""
        x = self._image(img, mask)
        H, W = img.shape
        feats = self.disk(x, n=self.max_kp, window_size=self.nms_window, score_threshold=self.det_thr,
                          pad_if_not_divisible=True)
        kp = torch.stack([f.keypoints for f in feats], 0)
        sc = torch.stack([f.detection_scores for f in feats], 0)
        de = torch.stack([f.descriptors for f in feats], 0)
        f = {"keypoints": kp.to(x).contiguous() + 0.0, "keypoint_scores": sc.to(x).contiguous(),
             "descriptors": de.to(x).contiguous(),
             "image_size": torch.tensor([W, H])[None].to(x).float()}
        # lightglue Extractor.scale_keypoints with scale 1 and origin "center": (kp + 0.5) / 1 - 0.5
        f["keypoints"] = (f["keypoints"] + 0.5) / torch.ones(2, device=x.device)[None] - 0.5
        return drop_invalid(f, mask)

    @torch.no_grad()
    def extract_exact(self, img, mask, unet=None):
        """kornia DISK.forward written out (pad -> U-Net -> crop -> heatmap_to_keypoints -> gather -> normalise), then
        lightglue's scale_keypoints and drop_invalid, with the U-Net call replaceable."""
        x = self._image(img, mask)
        H, W = img.shape
        ph = 16 - H % 16 if H % 16 > 0 else 0
        pw = 16 - W % 16 if W % 16 > 0 else 0
        xp = F.pad(x, (0, pw, 0, ph), value=0.0)
        out = (unet or self.disk.unet)(xp)
        desc_dense = out[:, :128][..., :H, :W]
        heat = out[:, 128:][..., :H, :W]
        k = heatmap_to_keypoints(heat, n=self.max_kp, window_size=self.nms_window, score_threshold=self.det_thr)[0]
        xx, yy = k.xys.T
        d = F.normalize(desc_dense[0][:, yy, xx].T, dim=-1)
        xys = k.xys.to(torch.promote_types(desc_dense.dtype, torch.float32))
        f = {"keypoints": xys[None].to(x).contiguous() + 0.0,
             "keypoint_scores": k.detection_logp.to(desc_dense.dtype)[None].to(x).contiguous(),
             "descriptors": d[None].to(x).contiguous(),
             "image_size": torch.tensor([W, H])[None].to(x).float()}
        f["keypoints"] = (f["keypoints"] + 0.5) / torch.ones(2, device=x.device)[None] - 0.5
        return drop_invalid(f, mask)

    def extract(self, img, mask, crop=False):
        if self.flags == {"ref"}:
            return self.extract_ref(img, mask)
        # the graph is kept for the crop shape (same for every candidate of a frame); the query runs eagerly
        unet = self._graph if (crop and self._graph is not None) else self._unet
        return self.extract_exact(img, mask, unet)

    # ---- matching -------------------------------------------------------------------------------------------------
    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @torch.no_grad()
    def __call__(self, img0, mask0, img1, mask1):
        """(query, satellite crop) -> (p0 (N,2), p1 (N,2), scores (N,)) in each image's pixel coordinates."""
        t = time.perf_counter()
        a = np.ascontiguousarray(img0, np.float32)
        key = (a.shape, hashlib.blake2b(a.tobytes() + np.packbits(mask0).tobytes(), digest_size=16).digest())
        if self._q is None or self._q[0] != key:
            self._q = (key, self.extract(img0, mask0))
        q = self._q[1]
        s = self.extract(img1, mask1, crop=True)
        self._sync()
        t1 = time.perf_counter()
        r = self.lg({"image0": q, "image1": s})
        mt = r["matches"][0]
        p0 = q["keypoints"][0][mt[:, 0]].cpu().numpy().astype(np.float64)
        p1 = s["keypoints"][0][mt[:, 1]].cpu().numpy().astype(np.float64)
        sc = r["scores"][0].float().cpu().numpy().astype(np.float32)
        t2 = time.perf_counter()
        self.timing["disk_s"] += t1 - t
        self.timing["lg_s"] += t2 - t1
        self.timing["n"] += 1
        return p0.reshape(-1, 2), p1.reshape(-1, 2), sc.reshape(-1)

    def match_batch(self, img0, mask0, imgs1, masks1):
        return [self(img0, mask0, i, m) for i, m in zip(imgs1, masks1)]
