"""DISK + LightGlue fine matcher (Akul's fine_retrieval_exp, vendored so the Orin needs no kornia >= 0.7 / lightglue).

Reference: coarse-retrieval-explore/fine_retrieval_exp/exp.py FreLG with feature "disk", the official DISK network
(frozen; weights "epipolar" or "depth"), LightGlue retrained on synthetic thermal <-> Cartosat pairs (fre/lgtrain.py),
max 2048 keypoints, LightGlue adaptive depth/width on, filter_threshold 0.1, fp32. disk.py / detector.py / nms.py /
structs.py / _unets are kornia 0.9.2's kornia.feature.disk (Apache-2.0) and lightglue.py is cvg/LightGlue's
(Apache-2.0), unchanged except for offline weight loading. tests/test_disklg.py checks this class against the
reference (pip kornia 0.9.2 + lightglue through fre.feats / fre.lgtrain) keypoint for keypoint.

Speed paths (settings.DISK_LG_IMPL):
  "ref"    the reference maths, one image at a time.
  "fast"   same results (see the parity test), less work: the query's DISK features are computed once per image,
           the descriptors are gathered at the kept keypoints only (the reference L2-normalises the whole dense map
           first then samples, which is the same per-keypoint value), and the invalid-pixel keypoints are dropped
           before the descriptor gather.
"""
from __future__ import annotations

import hashlib
import os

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


class DiskLG:
    def __init__(self, disk_weights, lg_ckpt, device="cuda", max_kp=2048, adaptive=True, filter_threshold=0.1,
                 nms_window=5, det_thr=0.0, impl="ref", fp16=False):
        self.device = torch.device(device)
        self.max_kp, self.nms_window, self.det_thr = int(max_kp), int(nms_window), float(det_thr)
        self.impl, self.fp16 = impl, bool(fp16)
        self.disk = DISK.from_pretrained(disk_weights, device=self.device).eval()
        conf = {"filter_threshold": filter_threshold, "input_dim": 128, "weights": None}
        if not adaptive:
            conf.update(depth_confidence=-1, width_confidence=-1)
        self.lg = LightGlue(features=None, **conf)
        sd = torch.load(lg_ckpt, map_location="cpu", weights_only=False)
        self.lg.load_state_dict(sd["lg"] if "lg" in sd else sd)  # strict: every tensor must be the trained one
        self.lg = self.lg.to(self.device).eval()
        self.ckpt_meta = {k: v for k, v in sd.items() if not isinstance(v, dict)} if isinstance(sd, dict) else {}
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
    def extract_fast(self, img, mask):
        """Same keypoints / scores / descriptors as extract_ref, without normalising the whole dense map."""
        x = self._image(img, mask)
        H, W = img.shape
        ph, pw = (-H) % 16, (-W) % 16
        xp = F.pad(x, (0, pw, 0, ph), value=0.0) if ph or pw else x
        if self.fp16 and self.device.type == "cuda":
            with torch.autocast("cuda", dtype=torch.float16):
                out = self.disk.unet(xp)
            out = out.float()
        else:
            out = self.disk.unet(xp)
        heat = out[:, 128:, :H, :W]
        desc = out[:, :128, :H, :W]
        k = heatmap_to_keypoints(heat, n=self.max_kp, window_size=self.nms_window, score_threshold=self.det_thr)[0]
        xy = k.xys
        m = torch.from_numpy(np.ascontiguousarray(mask)).to(xy.device)
        keep = m[xy[:, 1].clamp(0, H - 1), xy[:, 0].clamp(0, W - 1)]
        xy, sc = xy[keep], k.detection_logp[keep]
        d = desc[0][:, xy[:, 1], xy[:, 0]].T  # (N, 128) at integer pixels
        d = F.normalize(d, dim=-1)
        kpf = xy.to(x.dtype)
        return {"keypoints": ((kpf + 0.5) / torch.ones(2, device=x.device)[None] - 0.5)[None],
                "keypoint_scores": sc.to(x)[None], "descriptors": d.to(x)[None],
                "image_size": torch.tensor([W, H])[None].to(x).float()}

    def extract(self, img, mask):
        return self.extract_fast(img, mask) if self.impl == "fast" else self.extract_ref(img, mask)

    # ---- matching -------------------------------------------------------------------------------------------------
    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @torch.no_grad()
    def __call__(self, img0, mask0, img1, mask1):
        """(query, satellite crop) -> (p0 (N,2), p1 (N,2), scores (N,)) in each image's pixel coordinates."""
        import time
        t = time.perf_counter()
        a = np.ascontiguousarray(img0, np.float32)
        key = (a.shape, hashlib.blake2b(a.tobytes() + np.packbits(mask0).tobytes(), digest_size=16).digest())
        if self._q is None or self._q[0] != key:
            self._q = (key, self.extract(img0, mask0))
        q = self._q[1]
        s = self.extract(img1, mask1)
        self._sync()
        t1 = time.perf_counter()
        r = self.lg({"image0": q, "image1": s})
        mt = r["matches"][0]
        p0 = q["keypoints"][0][mt[:, 0]].cpu().numpy().astype(np.float64)
        p1 = s["keypoints"][0][mt[:, 1]].cpu().numpy().astype(np.float64)
        sc = r["scores"][0].cpu().numpy().astype(np.float32)
        t2 = time.perf_counter()
        self.timing["disk_s"] += t1 - t
        self.timing["lg_s"] += t2 - t1
        self.timing["n"] += 1
        return p0.reshape(-1, 2), p1.reshape(-1, 2), sc.reshape(-1)

    def match_batch(self, img0, mask0, imgs1, masks1):
        return [self(img0, mask0, i, m) for i, m in zip(imgs1, masks1)]
