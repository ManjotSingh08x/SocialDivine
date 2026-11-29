"""The two fine matchers under test, behind one interface. Timing only.

    m.prepare_query(qimg, qmask) -> ms        once per frame (SP+LG with cache_query: SuperPoint on the query)
    m.match_crops(sats, smasks)  -> [result]  one result per crop: p0, p1 (N, 2) float64 in image pixels,
                                              n_kp0, n_kp1, parts_ms {"feat", "match"} (CUDA-synchronised)

XoFTRMatcher is copied from submission/code/sd/models.py (3ef7cf0): the "torch" (fp32) and "autocast_fp16" paths,
mean fill of invalid pixels, pad to a multiple of 8, the non-finite guard. The checkpoint and the XoFTR sources
(not in git; submission/setup_assets.sh fills them) are passed in.
SPLGMatcher uses the vendored SuperPoint + LightGlue (vendor/lightglue).
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np
import torch

import fmc_settings as S


def pick_device(device="auto"):
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def drop_page_cache(*paths):
    """Jetson: NvMap cannot reclaim page cache of a weight file just read (copied from sd/models.py)."""
    for p in paths:
        try:
            fd = os.open(p, os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
        except (OSError, AttributeError):
            pass


def fill_invalid(image, mask, pad_to=1):
    """Invalid pixels <- mean of the valid ones (sd/models.py XoFTRMatcher._tensor), then edge-pad to /pad_to."""
    mask = mask & np.isfinite(image)
    if mask.sum() < 64:
        raise ValueError("no valid content")
    filled = np.array(image, np.float32, copy=True)
    filled[~mask] = float(filled[mask].mean())
    h, w = filled.shape
    ph, pw = -(-h // pad_to) * pad_to, -(-w // pad_to) * pad_to
    if (ph, pw) != (h, w):
        filled = np.pad(filled, ((0, ph - h), (0, pw - w)), mode="edge")
    return filled


def _lower_config(c):
    from yacs.config import CfgNode

    return {k.lower(): _lower_config(v) for k, v in c.items()} if isinstance(c, CfgNode) else c


class XoFTRMatcher:
    name = "xoftr"

    def __init__(self, repo_dir, checkpoint, backend=S.XOFTR_BACKEND, device="auto"):
        repo_dir = os.path.abspath(repo_dir)
        if repo_dir not in sys.path:
            sys.path.insert(0, repo_dir)
        from src.config.default import get_cfg_defaults
        from src.xoftr import XoFTR

        cfg = _lower_config(get_cfg_defaults(inference=True))["xoftr"]
        cfg["match_coarse"]["thr"] = S.XOFTR_COARSE_THR
        cfg["fine"]["thr"] = S.XOFTR_FINE_THR
        cfg["fine"]["denser"] = False
        model = XoFTR(config=cfg)
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)  # official checkpoint (trusted)
        drop_page_cache(checkpoint)
        model.load_state_dict(state["state_dict"] if "state_dict" in state else state, strict=True)
        self.device = pick_device(device)
        self.model = model.eval().to(self.device)
        if backend not in ("torch", "autocast_fp16"):
            raise ValueError(f"XoFTR backend {backend}: only torch | autocast_fp16 here")
        self.amp = backend == "autocast_fp16" and self.device.type == "cuda"
        self.backend = backend if self.device.type == "cuda" else "torch"
        self.nonfinite = 0
        self._q = None

    def _tensor(self, image, mask):
        return torch.from_numpy(fill_invalid(image, mask, 8))[None, None].to(self.device)

    def prepare_query(self, qimg, qmask):
        # XoFTR matches the pair jointly: nothing of the query can be cached (the serve re-sends it per candidate).
        # Only the numpy -> GPU copy is reusable; it is counted here, as the serve would do it once too.
        t = time.perf_counter()
        self._q = self._tensor(qimg, qmask)
        sync(self.device)
        return (time.perf_counter() - t) * 1e3

    @torch.inference_mode()
    def match_crops(self, sats, smasks):
        out = []
        for sat, smask in zip(sats, smasks):
            sync(self.device)
            t = time.perf_counter()
            batch = {"image0": self._q, "image1": self._tensor(sat, smask)}
            with torch.autocast("cuda", dtype=torch.float16, enabled=self.amp):
                self.model(batch)
            p0 = batch["mkpts0_f"].float().cpu().numpy().astype(np.float64)
            p1 = batch["mkpts1_f"].float().cpu().numpy().astype(np.float64)
            sync(self.device)
            ms = (time.perf_counter() - t) * 1e3
            ok = np.isfinite(p0).all(1) & np.isfinite(p1).all(1)
            self.nonfinite += int((~ok).sum())
            out.append({"p0": p0[ok], "p1": p1[ok], "n_kp0": -1, "n_kp1": -1,
                        "parts_ms": {"feat": 0.0, "match": ms}})
        return out


class SPLGMatcher:
    """SuperPoint + LightGlue.

    max_kp: SuperPoint keypoint cap per image. adaptive: LightGlue depth (early stop) + width (point pruning)
    confidence on (upstream defaults 0.95 / 0.99) or off (-1, all 9 layers on all points: the worst case).
    fp16: autocast for SuperPoint and LightGlue's "mp". cache_query: the query's SuperPoint runs once per frame
    (prepare_query); off: it runs again with every crop, as a pairwise matcher would. batch: crops per SuperPoint
    call (LightGlue still runs pair by pair). Keypoints in invalid map / query pixels are dropped before LightGlue.
    """
    name = "splg"

    def __init__(self, sp_weights, lg_weights, max_kp=2048, adaptive=True, fp16=True, cache_query=True, batch=1,
                 device="auto", detection_threshold=0.0005):
        here = os.path.dirname(os.path.abspath(__file__))
        if here not in sys.path:
            sys.path.insert(0, here)
        from vendor.lightglue import LightGlue, SuperPoint

        self.device = pick_device(device)
        self.max_kp, self.adaptive, self.cache_query, self.batch = int(max_kp), bool(adaptive), bool(cache_query), max(1, int(batch))
        self.amp = bool(fp16) and self.device.type == "cuda"
        self.sp = SuperPoint(max_num_keypoints=self.max_kp, detection_threshold=detection_threshold,
                             weights_path=sp_weights).eval().to(self.device)
        conf = {"mp": self.amp, "weights_path": lg_weights}
        if not self.adaptive:
            conf.update(depth_confidence=-1, width_confidence=-1)
        self.lg = LightGlue(features="superpoint", **conf).eval().to(self.device)
        self._q = None          # (image tensor, mask) or cached features
        self._qfeat = None
        self.keep_debug = False  # True: match_crops also returns the crop keypoints ("kp1") and match scores ("scores")

    def _img(self, image, mask):
        return torch.from_numpy(fill_invalid(image, mask, 8))[None, None].to(self.device)

    @staticmethod
    def _keep_valid(kp, mask):
        """Index of keypoints on valid pixels (mask as a bool tensor on the device)."""
        xy = kp.round().long()
        h, w = mask.shape
        x, y = xy[:, 0].clamp(0, w - 1), xy[:, 1].clamp(0, h - 1)
        return torch.nonzero(mask[y, x], as_tuple=False).squeeze(1)

    def _extract(self, imgs, masks, sizes):
        """SuperPoint over a batch of same-size images -> list of feature dicts (keypoints in image px)."""
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.amp):
            f = self.sp({"image": imgs})
        feats = []
        for i in range(imgs.shape[0]):
            kp, desc = f["keypoints"][i], f["descriptors"][i]
            keep = self._keep_valid(kp, masks[i])
            feats.append({"keypoints": kp[keep][None].float(), "descriptors": desc[keep][None].float(),
                          "image_size": torch.tensor([sizes[i]], device=self.device, dtype=torch.float32)})
        return feats

    @torch.inference_mode()
    def prepare_query(self, qimg, qmask):
        sync(self.device)
        t = time.perf_counter()
        img = self._img(qimg, qmask)
        m = torch.from_numpy(np.ascontiguousarray(qmask)).to(self.device)
        size = (qimg.shape[1], qimg.shape[0])
        self._q = (img, m, size)
        self._qfeat = self._extract(img, [m], [size])[0] if self.cache_query else None
        sync(self.device)
        return (time.perf_counter() - t) * 1e3

    @torch.inference_mode()
    def match_crops(self, sats, smasks):
        out = []
        for c0 in range(0, len(sats), self.batch):
            chunk = list(range(c0, min(c0 + self.batch, len(sats))))
            sync(self.device)
            t = time.perf_counter()
            imgs = torch.cat([self._img(sats[i], smasks[i]) for i in chunk], 0)
            ms = [torch.from_numpy(np.ascontiguousarray(smasks[i])).to(self.device) for i in chunk]
            sizes = [(sats[i].shape[1], sats[i].shape[0]) for i in chunk]
            feats = self._extract(imgs, ms, sizes)
            if not self.cache_query:  # the query's SuperPoint again, once per crop (pairwise matcher)
                qimg, qm, qsize = self._q
                for _ in chunk:
                    self._qfeat = self._extract(qimg, [qm], [qsize])[0]
            sync(self.device)
            feat_ms = (time.perf_counter() - t) * 1e3 / len(chunk)  # SuperPoint time, split evenly over the chunk
            for j, i in enumerate(chunk):
                sync(self.device)
                t = time.perf_counter()
                q, s = self._qfeat, feats[j]
                r = self.lg({"image0": q, "image1": s})
                mt = r["matches"][0]
                p0 = q["keypoints"][0][mt[:, 0]].cpu().numpy().astype(np.float64)
                p1 = s["keypoints"][0][mt[:, 1]].cpu().numpy().astype(np.float64)
                sync(self.device)
                o = {"p0": p0, "p1": p1, "n_kp0": int(q["keypoints"].shape[1]),
                     "n_kp1": int(s["keypoints"].shape[1]), "lg_layers": int(r["stop"]),
                     "parts_ms": {"feat": feat_ms, "match": (time.perf_counter() - t) * 1e3}}
                if self.keep_debug:  # after the timed region
                    o["kp1"] = s["keypoints"][0].cpu().numpy().astype(np.float64)
                    o["scores"] = r["scores"][0].float().cpu().numpy()
                out.append(o)
        return out
