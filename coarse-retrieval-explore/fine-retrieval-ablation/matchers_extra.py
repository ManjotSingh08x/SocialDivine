"""Extra inner matchers for the ablation, with the same interface as fine_match_candidates.matchers.SPLGMatcher:
prepare_query(qimg, qmask) -> ms; match_crops(sats, smasks) -> [{"p0", "p1", "n_kp0", "n_kp1", "lg_layers", "parts_ms"}].

  SPMNN        SuperPoint (same weights / settings as production) + mutual nearest neighbour on the descriptors (T1)
  SPSuperGlue  SuperPoint + SuperGlue outdoor (magicleap code + weights fetched into weights/, non-commercial: diagnostic) (T2)

Every class reuses SPLGMatcher's SuperPoint, masking (keypoints on invalid pixels dropped) and fill_invalid, so only
the matching step differs from production.
"""
from __future__ import annotations

import importlib.util
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
CRE = os.path.dirname(HERE)
for _p in (os.path.join(CRE, "fine_match_candidates"), os.path.join(CRE, "fine_sweep"), CRE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from matchers import SPLGMatcher, pick_device, sync  # noqa: E402  (fine_match_candidates/matchers.py)

WEIGHTS = os.environ.get("ABL_WEIGHTS", os.path.join(HERE, "weights"))
SUPERGLUE_REPO = "https://github.com/magicleap/SuperGluePretrainedNetwork"
SUPERGLUE_COMMIT = "ddcf11f42e7e0732a0c4607648f9448ea8d73590"   # master, pinned


def mutual_nn(d0, d1, ratio=None):
    """d0 (N, D), d1 (M, D) L2-normalised -> (i0, i1) index tensors of mutual nearest neighbours by cosine similarity.
    ratio (e.g. 0.8): also require dist(best) < ratio * dist(second best) in both directions (Lowe on L2 distance)."""
    if d0.shape[0] == 0 or d1.shape[0] == 0:
        e = torch.zeros(0, dtype=torch.long, device=d0.device)
        return e, e
    sim = d0 @ d1.T
    nn01 = sim.argmax(1)
    nn10 = sim.argmax(0)
    i0 = torch.arange(d0.shape[0], device=d0.device)
    keep = nn10[nn01] == i0
    if ratio is not None:
        dist = torch.sqrt(torch.clamp(2 - 2 * sim, min=0))      # L2 distance of unit vectors
        if dist.shape[1] >= 2:                                   # query -> crop
            t = dist.topk(2, dim=1, largest=False).values
            keep &= t[:, 0] < ratio * t[:, 1]
        if dist.shape[0] >= 2:                                   # crop -> query, looked up at each query's partner
            t = dist.topk(2, dim=0, largest=False).values
            keep &= (t[0] < ratio * t[1])[nn01]
    return i0[keep], nn01[keep]


class _SPOnly(SPLGMatcher):
    """SPLGMatcher's SuperPoint half (no LightGlue loaded). Subclasses implement _pair(q_feats, s_feats)."""
    name = "sp"

    def __init__(self, sp_weights, max_kp=2048, fp16=True, device="auto", detection_threshold=0.0005):
        here = os.path.join(CRE, "fine_match_candidates")
        if here not in sys.path:
            sys.path.insert(0, here)
        from vendor.lightglue import SuperPoint
        self.device = pick_device(device)
        self.max_kp, self.adaptive, self.cache_query, self.batch = int(max_kp), True, True, 1
        self.amp = bool(fp16) and self.device.type == "cuda"
        self.sp = SuperPoint(max_num_keypoints=self.max_kp, detection_threshold=detection_threshold,
                             weights_path=sp_weights).eval().to(self.device)
        self.lg = None
        self._q = self._qfeat = None
        self.keep_debug = False

    def _extract(self, imgs, masks, sizes):
        """As SPLGMatcher._extract, plus the keypoint scores (SuperGlue uses them)."""
        with torch.autocast("cuda", dtype=torch.float16, enabled=self.amp):
            f = self.sp({"image": imgs})
        feats = []
        for i in range(imgs.shape[0]):
            kp, desc, sc = f["keypoints"][i], f["descriptors"][i], f["keypoint_scores"][i]
            keep = self._keep_valid(kp, masks[i])
            feats.append({"keypoints": kp[keep][None].float(), "descriptors": desc[keep][None].float(),
                          "scores": sc[keep][None].float(),
                          "image_size": torch.tensor([sizes[i]], device=self.device, dtype=torch.float32)})
        return feats

    def _pair(self, q, s):
        raise NotImplementedError

    @torch.inference_mode()
    def match_crops(self, sats, smasks):
        out = []
        for i in range(len(sats)):
            sync(self.device)
            t = time.perf_counter()
            img = self._img(sats[i], smasks[i])
            m = torch.from_numpy(np.ascontiguousarray(smasks[i])).to(self.device)
            s = self._extract(img, [m], [(sats[i].shape[1], sats[i].shape[0])])[0]
            sync(self.device)
            feat_ms = (time.perf_counter() - t) * 1e3
            t = time.perf_counter()
            q = self._qfeat
            i0, i1 = self._pair(q, s)
            p0 = q["keypoints"][0][i0].cpu().numpy().astype(np.float64)
            p1 = s["keypoints"][0][i1].cpu().numpy().astype(np.float64)
            sync(self.device)
            o = {"p0": p0, "p1": p1, "n_kp0": int(q["keypoints"].shape[1]), "n_kp1": int(s["keypoints"].shape[1]),
                 "lg_layers": -1, "parts_ms": {"feat": feat_ms, "match": (time.perf_counter() - t) * 1e3}}
            if self.keep_debug:
                o["kp1"] = s["keypoints"][0].cpu().numpy().astype(np.float64)
            out.append(o)
        return out

    def features(self, img, mask):
        """SuperPoint features of one image (used by the stage funnel)."""
        with torch.inference_mode():
            t = self._img(img, mask)
            m = torch.from_numpy(np.ascontiguousarray(mask)).to(self.device)
            return self._extract(t, [m], [(img.shape[1], img.shape[0])])[0]


class SPMNN(_SPOnly):
    """T1: SuperPoint + mutual nearest neighbour (optionally + ratio test)."""
    name = "sp_mnn"

    def __init__(self, sp_weights, ratio=None, **kw):
        super().__init__(sp_weights, **kw)
        self.ratio = ratio

    def _pair(self, q, s):
        return mutual_nn(q["descriptors"][0], s["descriptors"][0], self.ratio)


def fetch_superglue(dest=None):
    """magicleap SuperGluePretrainedNetwork at a pinned commit -> dest (default weights/third_party/...). Needs network
    once; afterwards offline. -> path of models/superglue.py."""
    import subprocess
    dest = dest or os.path.join(WEIGHTS, "third_party", "SuperGluePretrainedNetwork")
    py = os.path.join(dest, "models", "superglue.py")
    if not os.path.exists(py):
        os.makedirs(dest, exist_ok=True)
        for cmd in (["git", "init", "-q"], ["git", "remote", "add", "origin", SUPERGLUE_REPO],
                    ["git", "fetch", "-q", "--depth", "1", "origin", SUPERGLUE_COMMIT], ["git", "checkout", "-q", "FETCH_HEAD"]):
            subprocess.run(cmd, cwd=dest, check=True)
    return py


class SPSuperGlue(_SPOnly):
    """T2: SuperPoint + SuperGlue (outdoor weights). match_threshold: SuperGlue's default 0.2."""
    name = "sp_superglue"

    def __init__(self, sp_weights, weights="outdoor", sinkhorn_iterations=20, match_threshold=0.2, repo_py=None, **kw):
        super().__init__(sp_weights, **kw)
        py = repo_py or fetch_superglue()
        spec = importlib.util.spec_from_file_location("sg_superglue", py)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.sg = mod.SuperGlue({"weights": weights, "sinkhorn_iterations": sinkhorn_iterations,
                                 "match_threshold": match_threshold}).eval().to(self.device)

    def _pair(self, q, s):
        n0, n1 = q["keypoints"].shape[1], s["keypoints"].shape[1]
        if n0 == 0 or n1 == 0:
            e = torch.zeros(0, dtype=torch.long, device=self.device)
            return e, e
        w0, h0 = (int(x) for x in q["image_size"][0])
        w1, h1 = (int(x) for x in s["image_size"][0])
        data = {"keypoints0": q["keypoints"], "keypoints1": s["keypoints"],
                "descriptors0": q["descriptors"].transpose(1, 2), "descriptors1": s["descriptors"].transpose(1, 2),
                "scores0": q["scores"], "scores1": s["scores"],
                "image0": torch.empty(1, 1, h0, w0, device=self.device), "image1": torch.empty(1, 1, h1, w1, device=self.device)}
        m0 = self.sg(data)["matches0"][0]
        i0 = torch.nonzero(m0 > -1, as_tuple=False).squeeze(1)
        return i0, m0[i0]


class LGPkg:
    """T7: another detector + its own LightGlue weights, from cvg's `lightglue` package (pip; weights downloaded once
    into torch hub cache, which bootstrap points at Drive). feature: "disk" | "aliked" | "sift". Same masking as
    production (keypoints on invalid pixels dropped), same image size (no resize), max_kp keypoints per image."""

    def __init__(self, feature, max_kp=2048, device="auto"):
        import lightglue as L
        self.device = pick_device(device)
        self.feature, self.max_kp = feature, int(max_kp)
        ext = {"disk": L.DISK, "aliked": L.ALIKED, "sift": L.SIFT}[feature]
        kw = {"backend": "opencv"} if feature == "sift" else {}
        self.ext = ext(max_num_keypoints=self.max_kp, **kw).eval().to(self.device)
        self.lg = L.LightGlue(features=feature).eval().to(self.device)
        self.rgb = feature in ("disk", "aliked")
        self._qfeat = None
        self.keep_debug = False

    def _features(self, img, mask):
        from matchers import fill_invalid
        x = torch.from_numpy(fill_invalid(img, mask, 1)).float().to(self.device)[None]       # (1, H, W)
        if self.rgb:
            x = x.repeat(3, 1, 1)
        f = self.ext.extract(x, resize=None)
        kp = f["keypoints"][0]
        m = torch.from_numpy(np.ascontiguousarray(mask)).to(self.device)
        xy = kp.round().long()
        h, w = mask.shape
        keep = m[xy[:, 1].clamp(0, h - 1), xy[:, 0].clamp(0, w - 1)]
        out = {}
        for k, v in f.items():
            if torch.is_tensor(v) and v.dim() >= 2 and v.shape[1] == kp.shape[0] and k != "image_size":
                out[k] = v[:, keep]
            else:
                out[k] = v
        return out

    @torch.inference_mode()
    def prepare_query(self, qimg, qmask):
        sync(self.device)
        t = time.perf_counter()
        self._qfeat = self._features(qimg, qmask)
        sync(self.device)
        return (time.perf_counter() - t) * 1e3

    @torch.inference_mode()
    def match_crops(self, sats, smasks):
        out = []
        for img, mask in zip(sats, smasks):
            sync(self.device)
            t = time.perf_counter()
            s = self._features(img, mask)
            sync(self.device)
            feat_ms = (time.perf_counter() - t) * 1e3
            t = time.perf_counter()
            q = self._qfeat
            r = self.lg({"image0": q, "image1": s})
            mt = r["matches"][0]
            p0 = q["keypoints"][0][mt[:, 0]].cpu().numpy().astype(np.float64)
            p1 = s["keypoints"][0][mt[:, 1]].cpu().numpy().astype(np.float64)
            sync(self.device)
            out.append({"p0": p0, "p1": p1, "n_kp0": int(q["keypoints"].shape[1]), "n_kp1": int(s["keypoints"].shape[1]),
                        "lg_layers": int(r.get("stop", -1)) if not torch.is_tensor(r.get("stop")) else int(r["stop"]),
                        "parts_ms": {"feat": feat_ms, "match": (time.perf_counter() - t) * 1e3}})
        return out
