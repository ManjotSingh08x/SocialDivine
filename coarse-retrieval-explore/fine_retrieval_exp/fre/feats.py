"""Keypoint extractors with a trainable descriptor and a frozen detector (stage 1), for DISK, ALIKED and SIFT.

Why not "MINIMA-train the detector": MINIMA kept SuperPoint frozen and fine-tuned only LightGlue (MINIMA supplement;
FIXES.md 5.2 shows that assumption fails for thermal <-> optical). Stage 1 here is the step MINIMA skipped: fine-tune
the *descriptor* on cross-modal pairs while the *detector* stays where it was, then (stage 2, fre.lgtrain) retrain
LightGlue on the new descriptors. SIFT has no learnable weights, so it only gets stage 2.

modes
  frozen   the official weights, untouched (the stage-2-only arm, and the reference arm).
  adapter  backbone + detector frozen; trainable part:
             DISK   a residual 3x3-conv head on the dense descriptor map (zero-initialised: starts as identity);
             ALIKED its own descriptor head (SDDH, deformable sampling) - ALIKED's detector (score head) and backbone
                    are separate modules, so this is exactly "freeze detector, train descriptor".
  full     whole network trainable, detector kept by distillation: an MSE loss between the student's detection map
           and a frozen copy of the official network (the teacher), and training keypoints come from the teacher.
           (DISK's detector and descriptor share one U-Net, so full DISK cannot freeze the detector exactly.)

Keypoints are in OpenCV pixel convention (integer = pixel centre), like the production pipeline and lightglue's
default origin "center". Descriptors are L2-normalised.
"""
from __future__ import annotations

import contextlib
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

FEATURES = ("disk", "aliked", "sift")
MODES = ("frozen", "adapter", "full")


def refine_keypoints_parabolic(heatmap, kps):
    """3x3 separable parabolic sub-pixel peak refinement on a 2D detection heatmap.

    heatmap: (H, W) float tensor; kps: (N, 2) float tensor (x, y).
    Interior keypoints (1 <= x <= W-2, 1 <= y <= H-2) with concave neighbourhood
    (l - 2c + r < -1e-6) are shifted by 0.5*(l-r)/(l-2c+r) clamped to [-0.5, 0.5]
    per axis; boundary/non-concave points keep zero offset. Clamped to [0, W-1] x [0, H-1].
    """
    h = heatmap.float()
    kps = kps.float()
    if kps.numel() == 0:
        return kps.clone()
    H, W = h.shape
    if H < 3 or W < 3:
        return torch.stack([kps[:, 0].clamp(0.0, float(max(W - 1, 0))),
                            kps[:, 1].clamp(0.0, float(max(H - 1, 0)))], dim=-1)
    xi = kps[:, 0].round().long()
    yi = kps[:, 1].round().long()
    interior = (xi >= 1) & (xi <= W - 2) & (yi >= 1) & (yi <= H - 2)
    xc = xi.clamp(1, W - 2)
    yc = yi.clamp(1, H - 2)
    c = h[yc, xc]
    l = h[yc, xc - 1]
    r = h[yc, xc + 1]
    u = h[yc - 1, xc]
    d = h[yc + 1, xc]
    denom_x = l - 2.0 * c + r
    denom_y = u - 2.0 * c + d
    vx = interior & (denom_x < -1e-6)
    vy = interior & (denom_y < -1e-6)
    safe_dx = torch.where(vx, denom_x, torch.full_like(denom_x, -1.0))
    safe_dy = torch.where(vy, denom_y, torch.full_like(denom_y, -1.0))
    dx = torch.where(vx, (0.5 * (l - r) / safe_dx).clamp(-0.5, 0.5), torch.zeros_like(c))
    dy = torch.where(vy, (0.5 * (u - d) / safe_dy).clamp(-0.5, 0.5), torch.zeros_like(c))
    out = kps + torch.stack([dx, dy], dim=-1)
    return torch.stack([out[:, 0].clamp(0.0, float(W - 1)), out[:, 1].clamp(0.0, float(H - 1))], dim=-1)


class DescAdapter(nn.Module):
    def __init__(self, dim=128, hidden=128):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(dim, hidden, 3, padding=1), nn.GELU(), nn.Conv2d(hidden, hidden, 3, padding=1),
                                 nn.GELU(), nn.Conv2d(hidden, dim, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, d):
        return d + self.net(d)


def _pad16(x):
    h, w = x.shape[-2:]
    ph, pw = (-h) % 16, (-w) % 16
    return (F.pad(x, (0, pw, 0, ph)) if ph or pw else x), (h, w)


class FeatNet(nn.Module):
    def __init__(self, feature="disk", mode="frozen", max_kp=2048, aliked_threshold=0.2,
                 subpixel=False, det_thr=None, fp16=False, disk_weights="depth"):
        super().__init__()
        import lightglue as L
        if feature not in FEATURES or mode not in MODES:
            raise ValueError(f"feature {feature} / mode {mode}")
        if feature == "sift" and mode != "frozen":
            raise ValueError("SIFT has no learnable weights: stage 1 does not apply (use mode=frozen, train only LG)")
        if disk_weights not in ("depth", "epipolar"):
            raise ValueError(f"disk_weights must be 'depth' or 'epipolar', got {disk_weights!r}")
        self.feature, self.mode, self.max_kp = feature, mode, int(max_kp)
        self.subpixel = bool(subpixel)
        self.det_thr = None if det_thr is None else float(det_thr)
        self.fp16 = bool(fp16)
        self.disk_weights = str(disk_weights)
        if feature == "disk":
            self.ext = L.DISK(max_num_keypoints=self.max_kp, weights=self.disk_weights)
        elif feature == "aliked":
            self.ext = L.ALIKED(max_num_keypoints=self.max_kp, detection_threshold=aliked_threshold)
        else:
            self.ext = L.SIFT(max_num_keypoints=self.max_kp, backend="opencv")
        self.adapter = DescAdapter(128) if (feature == "disk" and mode == "adapter") else None
        self._teacher = [copy.deepcopy(self.ext).eval().requires_grad_(False)] if mode == "full" else None
        self.register_buffer("_probe", torch.zeros(0), persistent=False)
        self.set_trainable()

    @property
    def device(self):
        return self._probe.device

    # ---- parameters ------------------------------------------------------------------------------------------------
    def set_trainable(self):
        self.ext.requires_grad_(False)
        if self.mode == "full":
            self.ext.requires_grad_(True)
        elif self.mode == "adapter" and self.feature == "aliked":
            self.ext.desc_head.requires_grad_(True)
        return self

    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    def to(self, *a, **k):
        super().to(*a, **k)
        if self._teacher:
            self._teacher[0].to(*a, **k)
        return self

    def train(self, mode=True):
        super().train(mode)
        # frozen BatchNorm statistics: never update running stats of frozen parts
        for m in self.ext.modules():
            if isinstance(m, nn.modules.batchnorm._BatchNorm) and not any(p.requires_grad for p in m.parameters()):
                m.eval()
        if self._teacher:
            self._teacher[0].eval()
        return self

    def trainable_state(self):
        """Only what differs from the official weights (adapter / desc head / full net)."""
        if self.mode == "frozen":
            return {}
        if self.adapter is not None:
            return {"adapter": self.adapter.state_dict()}
        if self.mode == "adapter":
            return {"desc_head": self.ext.desc_head.state_dict()}
        return {"ext": self.ext.state_dict()}

    def load_trainable_state(self, sd):
        if "adapter" in sd:
            self.adapter.load_state_dict(sd["adapter"])
        if "desc_head" in sd:
            self.ext.desc_head.load_state_dict(sd["desc_head"])
        if "ext" in sd:
            self.ext.load_state_dict(sd["ext"])

    # ---- dense maps --------------------------------------------------------------------------------------------------
    def _dense_of(self, ext, x, with_adapter):
        """x (B,3,H,W) [0,1] -> {"det": detection map (B,1,H,W), "desc": dense descriptor map, "hw": (H, W)}."""
        if self.feature == "disk":
            xp, (h, w) = _pad16(x)
            heat, desc = ext.model.heatmap_and_dense_descriptors(xp)
            heat, desc = heat[..., :h, :w], desc[..., :h, :w]
            if with_adapter and self.adapter is not None:
                desc = self.adapter(desc)
            return {"det": heat, "desc": desc, "hw": (h, w)}
        fmap, smap = ext.extract_dense_map(x)
        return {"det": smap, "desc": fmap, "hw": tuple(x.shape[-2:])}

    def dense(self, x):
        if self.mode == "adapter":
            with torch.no_grad():
                d = self._dense_of(self.ext, x, False)
            if self.adapter is not None:
                d["desc"] = self.adapter(d["desc"])
            return d
        return self._dense_of(self.ext, x, True)

    @torch.no_grad()
    def teacher_dense(self, x):
        return self._dense_of(self._teacher[0], x, False) if self._teacher else None

    # ---- detection / description -----------------------------------------------------------------------------------
    @torch.no_grad()
    def detect(self, dense, n=None):
        """-> list (per image) of (keypoints (N,2) px, scores (N,)) from the detection map. n: keypoint cap."""
        n = n or self.max_kp
        if self.feature == "disk":
            from kornia.feature.disk.detector import heatmap_to_keypoints
            thr = self.ext.conf.detection_threshold if self.det_thr is None else float(self.det_thr)
            det = dense["det"].float()
            kps = heatmap_to_keypoints(det, n=n, window_size=self.ext.conf.nms_window_size, score_threshold=thr)
            out = []
            for b, k in enumerate(kps):
                xy = k.xys.float()
                if self.subpixel and len(xy) > 0:
                    xy = refine_keypoints_parabolic(det[b, 0], xy)
                out.append((xy, k.detection_logp.float()))
            return out
        h, w = dense["hw"]
        dkd = self.ext.dkd
        old = dkd.n_limit
        dkd.n_limit = n
        try:
            kn, sc, _ = dkd(dense["det"].float(), image_size=None)
        finally:
            dkd.n_limit = old
        wh = torch.tensor([w - 1, h - 1], device=dense["det"].device, dtype=torch.float32)
        return [(wh * (k + 1) / 2, s) for k, s in zip(kn, sc)]

    def describe_at(self, dense, kps, b=0):
        """Descriptors (N, D), L2-normalised, sampled at arbitrary pixel positions kps (N,2) of image b (with grad)."""
        h, w = dense["hw"]
        if len(kps) == 0:
            return dense["desc"].new_zeros((0, 128))
        wh = torch.tensor([w - 1, h - 1], device=kps.device, dtype=torch.float32)
        kn = 2 * kps.float() / wh - 1
        if self.feature == "disk":
            d = F.grid_sample(dense["desc"][b:b + 1].float(), kn[None, None], mode="bilinear", align_corners=True)
            d = d[0, :, 0].T
        else:
            d = self.ext.desc_head(dense["desc"][b:b + 1], [kn])[0][0]
        return F.normalize(d, dim=-1)

    # ---- inference (eval / LightGlue training input) ---------------------------------------------------------------
    @torch.no_grad()
    def extract(self, img, mask, n=None):
        """One image (numpy float [0,1] (H,W), bool mask) -> lightglue feature dict (batch 1), keypoints on invalid
        pixels dropped. Frozen DISK/ALIKED/SIFT go through lightglue's own extract (exact parity with the ablation's
        T7 arms); trained models through dense -> detect -> describe."""
        from matchers import fill_invalid      # fine_match_candidates/matchers.py (same filling as production)
        dev = self.device
        x = torch.from_numpy(fill_invalid(img, mask, 1)).float().to(dev)[None]
        H, W = img.shape
        if self.feature != "sift":
            x = x.repeat(3, 1, 1)
        use_ext = (self.feature == "sift") or (
            self.mode == "frozen" and (n is None or n == self.max_kp)
            and not self.subpixel and self.det_thr is None and not self.fp16
        )
        if use_ext:
            f = self.ext.extract(x, resize=None)
        else:
            amp = self.fp16 and dev.type == "cuda"
            amp_ctx = torch.amp.autocast("cuda", dtype=torch.float16) if amp else contextlib.nullcontext()
            with amp_ctx:
                d = self.dense(x[None])
            kp, sc = self.detect(d, n)[0]
            amp_ctx2 = torch.amp.autocast("cuda", dtype=torch.float16) if amp else contextlib.nullcontext()
            with amp_ctx2:
                desc = self.describe_at(d, kp)
            f = {"keypoints": kp[None], "keypoint_scores": sc[None], "descriptors": desc[None],
                 "image_size": torch.tensor([[W, H]], device=dev, dtype=torch.float32)}
        return drop_invalid(f, mask)


    @torch.no_grad()
    def extract_batch(self, imgs, masks, n=None, pad_mode="replicate"):
        """Many images in one dense forward (stage-2 training input) -> list of per-image feature dicts (batch 1), as
        extract() but through dense -> detect -> describe for every mode (SIFT: per-image extract). Padding defaults
        to replicate to a common size (descloss.pad_batch); pass `pad_mode="constant"` for zero-padding. Evaluation
        always uses extract()."""
        from matchers import fill_invalid
        if self.feature == "sift":
            return [self.extract(im, m, n) for im, m in zip(imgs, masks)]
        from .descloss import pad_batch, split_dense
        dev = self.device
        # an image may already be a filled (H,W) tensor on the device (train.py gpu_query: jitter + fill on the GPU)
        xs = [(im.float() if torch.is_tensor(im) else torch.from_numpy(fill_invalid(im, m, 1)).float().to(dev))[None]
              .repeat(3, 1, 1) for im, m in zip(imgs, masks)]
        xb, sizes = pad_batch(xs, pad_mode=pad_mode)
        dense = split_dense(self.dense(xb), sizes)
        out = []
        for d, (h, w), m in zip(dense, sizes, masks):
            kp, sc = self.detect(d, n)[0]
            f = {"keypoints": kp[None], "keypoint_scores": sc[None], "descriptors": self.describe_at(d, kp)[None],
                 "image_size": torch.tensor([[w, h]], device=dev, dtype=torch.float32)}
            out.append(drop_invalid(f, m))
        return out


def drop_invalid(f, mask):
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


def save(path, net, extra=None):
    torch.save({"feature": net.feature, "mode": net.mode, "max_kp": net.max_kp,
                "disk_weights": getattr(net, "disk_weights", "depth"),
                "state": net.trainable_state(), **(extra or {})}, path)


def load(path_or_feature, max_kp=2048, device="cpu", subpixel=False, det_thr=None, fp16=False, disk_weights="depth"):
    """Checkpoint path -> trained FeatNet; a bare feature name ("disk"/"aliked"/"sift") -> official frozen FeatNet."""
    if path_or_feature in FEATURES:
        net = FeatNet(path_or_feature, "frozen", max_kp, subpixel=subpixel, det_thr=det_thr, fp16=fp16,
                      disk_weights=disk_weights)
    else:
        ck = torch.load(path_or_feature, map_location="cpu", weights_only=False)
        net = FeatNet(ck["feature"], ck["mode"], max_kp, subpixel=subpixel, det_thr=det_thr, fp16=fp16,
                      disk_weights=ck.get("disk_weights", disk_weights))
        net.load_trainable_state(ck["state"])
    return net.to(device).eval()
