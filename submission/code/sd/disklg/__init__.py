"""DISK + LightGlue fine matcher (the team's fine_retrieval_exp, vendored so the Orin needs no kornia >= 0.7 / lightglue).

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
"""
from __future__ import annotations

import contextlib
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


def refine_keypoints_parabolic(heatmap, kps):
    """= coarse-retrieval-explore/fine_retrieval_exp/fre/feats.py refine_keypoints_parabolic (copied verbatim).

    3x3 separable parabolic sub-pixel peak refinement on a 2D detection heatmap.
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
                 nms_window=5, det_thr=0.0, impl="ref", fp16=False, load_adaptive=True):
        self.device = torch.device(device)
        self.max_kp, self.nms_window, self.det_thr = int(max_kp), int(nms_window), float(det_thr)
        flags = set(str(impl).split("+"))
        if fp16:
            flags.add("fp16")
        unknown = flags - {"ref", "exact", "graph", "fp16", "lg16"}
        if unknown:
            raise ValueError(f"DISK_LG_IMPL flags {unknown}")
        self.flags = flags
        self.disk = DISK.from_pretrained(disk_weights, device=self.device).eval()
        conf = {"filter_threshold": filter_threshold, "input_dim": 128, "weights": None}
        if not adaptive:
            conf.update(depth_confidence=-1, width_confidence=-1)
        if "lg16" in flags:
            conf["mp"] = True
        sd = torch.load(lg_ckpt, map_location="cpu", weights_only=False)
        lg_sd = sd["lg"] if "lg" in sd else sd
        self.ckpt_meta = {k: v for k, v in sd.items() if not isinstance(v, dict)} if isinstance(sd, dict) else {}
        # stage-2 'up15_subpx' and T-tiers matcher: all 9 layers (adaptive=False)
        conf_full = dict(conf, depth_confidence=-1, width_confidence=-1)
        self.lg_full = LightGlue(features=None, **conf_full)
        self.lg_full.load_state_dict(lg_sd)
        self.lg_full = self.lg_full.to(self.device).eval()
        if load_adaptive:
            self.lg = LightGlue(features=None, **conf)
            self.lg.load_state_dict(lg_sd)  # strict: every tensor must be the trained one
            self.lg = self.lg.to(self.device).eval()
        else:
            self.lg = self.lg_full
        self._unet = self.disk.unet
        if "fp16" in flags:
            self._unet16 = self.disk.unet.half().to(memory_format=torch.channels_last)
            self._unet = lambda x: self._unet16(x.half().contiguous(memory_format=torch.channels_last)).float()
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

    @torch.no_grad()
    def extract_subpx(self, img, mask):
        """= fre.feats.FeatNet("disk", "frozen", subpixel=True).extract (fp32): fill -> zero-pad to /16 -> DISK
        heatmap_and_dense_descriptors -> crop -> heatmap_to_keypoints (nms 5, threshold 0) -> parabolic sub-pixel
        refinement -> descriptors bilinearly sampled (align_corners=True) at the refined points, L2-normalised ->
        drop_invalid. Keypoint scores = detection log-probabilities, as in the reference."""
        x = self._image(img, mask)
        H, W = img.shape
        ph, pw = (-H) % 16, (-W) % 16
        xp = F.pad(x, (0, pw, 0, ph)) if ph or pw else x
        heat, desc = self.disk.heatmap_and_dense_descriptors(xp)
        heat, desc = heat[..., :H, :W], desc[..., :H, :W]
        det = heat.float()
        k = heatmap_to_keypoints(det, n=self.max_kp, window_size=self.nms_window, score_threshold=self.det_thr)[0]
        xy = k.xys.float()
        if len(xy) > 0:
            xy = refine_keypoints_parabolic(det[0, 0], xy)
        sc = k.detection_logp.float()
        if len(xy) == 0:
            d = desc.new_zeros((0, 128))
        else:
            wh = torch.tensor([W - 1, H - 1], device=xy.device, dtype=torch.float32)
            kn = 2 * xy.float() / wh - 1
            d = F.grid_sample(desc[0:1].float(), kn[None, None], mode="bilinear", align_corners=True)
            d = F.normalize(d[0, :, 0].T, dim=-1)
        f = {"keypoints": xy[None], "keypoint_scores": sc[None], "descriptors": d[None],
             "image_size": torch.tensor([[W, H]], device=x.device, dtype=torch.float32)}
        return drop_invalid(f, mask)

    def _amp(self, amp):
        if amp and self.device.type == "cuda":
            return torch.amp.autocast("cuda", dtype=torch.float16)
        return contextlib.nullcontext()

    @torch.no_grad()
    def featnet_extract(self, img, mask, subpixel=False, amp=False):
        """= fre.feats.FeatNet("disk", "frozen", max_kp, subpixel=subpixel, fp16=amp).extract(img, mask) through its
        dense -> detect -> describe branch (the branch FreLG(fp16=True) always takes; the team's cascade_v2 harness):
        fill -> zero-pad to /16 -> DISK heatmap + dense descriptors (under CUDA fp16 autocast when amp) -> crop ->
        heatmap_to_keypoints on the fp32 heatmap (nms 5, threshold 0) -> optional parabolic sub-pixel refinement ->
        descriptors bilinearly sampled (align_corners=True) from the fp32-cast dense map (autocast as the reference),
        L2-normalised -> drop_invalid. amp=False, subpixel=True is extract_subpx."""
        x = self._image(img, mask)
        H, W = img.shape
        with self._amp(amp):
            ph, pw = (-H) % 16, (-W) % 16
            xp = F.pad(x, (0, pw, 0, ph)) if ph or pw else x
            heat, desc = self.disk.heatmap_and_dense_descriptors(xp)
            heat, desc = heat[..., :H, :W], desc[..., :H, :W]
        det = heat.float()
        k = heatmap_to_keypoints(det, n=self.max_kp, window_size=self.nms_window, score_threshold=self.det_thr)[0]
        xy = k.xys.float()
        if subpixel and len(xy) > 0:
            xy = refine_keypoints_parabolic(det[0, 0], xy)
        sc = k.detection_logp.float()
        with self._amp(amp):
            if len(xy) == 0:
                d = desc.new_zeros((0, 128), dtype=torch.float32)
            elif not subpixel:
                # Direct integer gather: 0.5 MB instead of an 848 MB full-image desc.float() copy (bit-identical at integer px)
                ix, iy = k.xys[:, 0].long(), k.xys[:, 1].long()
                d = F.normalize(desc[0, :, iy, ix].T.float(), dim=-1)
            else:
                wh = torch.tensor([W - 1, H - 1], device=xy.device, dtype=torch.float32)
                kn = 2 * xy.float() / wh - 1
                d = F.grid_sample(desc[0:1].float(), kn[None, None], mode="bilinear", align_corners=True)
                d = F.normalize(d[0, :, 0].T, dim=-1)
        f = {"keypoints": xy[None], "keypoint_scores": sc[None], "descriptors": d[None],
             "image_size": torch.tensor([[W, H]], device=x.device, dtype=torch.float32)}
        return drop_invalid(f, mask)

    @torch.no_grad()
    def extract_bigpatch_corners(self, img, mask, corners_xywh, amp=False, max_big_side=2560):
        """Config I single-pass Big-Patch 1x DISK: run the U-Net ONCE on the big quad patch, gather descriptors at
        integer keypoints, and slice top-max_kp features per corner (x0, y0, cw, ch) in corner-local coordinates.
        Returns None if oversized/OOM so caller falls back cleanly to per-corner extraction."""
        if img is None or mask is None or int((mask & np.isfinite(img)).sum()) < 64:
            return [None] * len(corners_xywh)
        H, W = img.shape
        if max(H, W) > int(max_big_side):
            return None
        try:
            x = self._image(img, mask)
            with self._amp(amp):
                ph, pw = (-H) % 16, (-W) % 16
                xp = F.pad(x, (0, pw, 0, ph)) if ph or pw else x
                heat, desc = self.disk.heatmap_and_dense_descriptors(xp)
                heat, desc = heat[..., :H, :W], desc[..., :H, :W]
            det = heat.float()
            k = heatmap_to_keypoints(det, n=None, window_size=self.nms_window, score_threshold=self.det_thr)[0]
            all_xy = k.xys.float()
            all_sc = k.detection_logp.float()
            if len(all_xy):
                ix, iy = k.xys[:, 0].long(), k.xys[:, 1].long()
                all_d = F.normalize(desc[0, :, iy, ix].T.float(), dim=-1)
                m_gpu = torch.from_numpy(np.ascontiguousarray(mask)).to(x.device)
                vmask = m_gpu[iy.clamp(0, H - 1), ix.clamp(0, W - 1)]
                all_xy, all_sc, all_d = all_xy[vmask], all_sc[vmask], all_d[vmask]
            else:
                all_d = torch.zeros((0, 128), device=x.device, dtype=torch.float32)
        except ValueError:
            return [None] * len(corners_xywh)
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                if self.device.type == "cuda":
                    torch.cuda.empty_cache()
                return None
            raise

        out_feats = []
        for x0, y0, cw, ch in corners_xywh:
            if len(all_xy) == 0:
                out_feats.append(None)
                continue
            in_box = (
                (all_xy[:, 0] >= x0) & (all_xy[:, 0] < x0 + cw)
                & (all_xy[:, 1] >= y0) & (all_xy[:, 1] < y0 + ch)
            )
            xy = all_xy[in_box].clone()
            sc = all_sc[in_box]
            d = all_d[in_box]
            if len(xy) == 0:
                out_feats.append(None)
                continue
            if len(xy) > self.max_kp:
                top = torch.topk(sc, self.max_kp, sorted=False).indices
                xy, sc, d = xy[top], sc[top], d[top]
            xy[:, 0] -= float(x0)
            xy[:, 1] -= float(y0)
            out_feats.append({
                "keypoints": xy[None],
                "keypoint_scores": sc[None],
                "descriptors": d[None],
                "image_size": torch.tensor([[cw, ch]], device=x.device, dtype=torch.float32),
            })
        return out_feats

    def match_feats_batch(self, q, s_list, filter_threshold=0.1, amp=False):
        """Config I batched standard LightGlue (all 9 layers, zero Flash/CL16/TRT tricks): groups crops with identical
        keypoint counts (typically all 4 quad corners at max_kp=2048 -> zero padding, mathematically identical to B=1)
        into one batched forward pass; any shorter map-border corner runs cleanly without zero-padded ghost tokens."""
        empty = lambda: {"p0": np.zeros((0, 2), np.float64), "p1": np.zeros((0, 2), np.float64),
                         "scores": np.zeros((0,), np.float32)}
        outs = [empty() for _ in s_list]
        groups = {}
        for i, sf in enumerate(s_list):
            if sf is None:
                continue
            n = int(sf["keypoints"].shape[1])
            if n < 4:
                continue
            groups.setdefault(n, []).append(i)
        if not groups:
            return outs
        lg = self.lg_full
        old_ft, old_mp = float(lg.conf.filter_threshold), lg.conf.mp
        lg.conf.filter_threshold = float(filter_threshold)
        lg.conf.mp = bool(amp and self.device.type == "cuda")
        try:
            for _n, idxs in groups.items():
                B = len(idxs)
                if B == 1:
                    i = idxs[0]
                    with torch.inference_mode(), self._amp(amp):
                        r = lg({"image0": q, "image1": s_list[i]})
                    mt = r["matches"][0]
                    outs[i] = {
                        "p0": q["keypoints"][0][mt[:, 0]].cpu().numpy().astype(np.float64),
                        "p1": s_list[i]["keypoints"][0][mt[:, 1]].cpu().numpy().astype(np.float64),
                        "scores": r["scores"][0].cpu().numpy().astype(np.float32),
                    }
                    continue
                q_b = {
                    "keypoints": q["keypoints"].expand(B, -1, -1).contiguous(),
                    "descriptors": q["descriptors"].expand(B, -1, -1).contiguous(),
                    "image_size": q["image_size"].expand(B, -1).contiguous(),
                }
                s_b = {
                    "keypoints": torch.cat([s_list[i]["keypoints"] for i in idxs], dim=0),
                    "descriptors": torch.cat([s_list[i]["descriptors"] for i in idxs], dim=0),
                    "image_size": torch.cat([s_list[i]["image_size"] for i in idxs], dim=0),
                }
                with torch.inference_mode(), self._amp(amp):
                    r = lg({"image0": q_b, "image1": s_b})
                for bi, orig_i in enumerate(idxs):
                    mt = r["matches"][bi]
                    outs[orig_i] = {
                        "p0": q["keypoints"][0][mt[:, 0]].cpu().numpy().astype(np.float64),
                        "p1": s_list[orig_i]["keypoints"][0][mt[:, 1]].cpu().numpy().astype(np.float64),
                        "scores": r["scores"][bi].cpu().numpy().astype(np.float32),
                    }
            return outs
        finally:
            lg.conf.filter_threshold, lg.conf.mp = old_ft, old_mp

    def match_feats(self, q, s, filter_threshold=0.1, amp=False):
        """LightGlue (all 9 layers) on pre-extracted feature dicts = the team's cascade_v2_engine.match_preextracted_disk
        on FreLG(adaptive=False, fp16=amp): filter_threshold set for this call, mixed precision (LightGlue's mp flag)
        and an outer CUDA fp16 autocast when amp. -> {"p0", "p1", "scores"} (float64, float64, float32)."""
        lg = self.lg_full
        old_ft, old_mp = float(lg.conf.filter_threshold), lg.conf.mp
        lg.conf.filter_threshold = float(filter_threshold)
        lg.conf.mp = bool(amp and self.device.type == "cuda")
        try:
            with torch.inference_mode(), self._amp(amp):
                r = lg({"image0": q, "image1": s})
            mt = r["matches"][0]
            p0 = q["keypoints"][0][mt[:, 0]].cpu().numpy().astype(np.float64)
            p1 = s["keypoints"][0][mt[:, 1]].cpu().numpy().astype(np.float64)
            scores = r["scores"][0].cpu().numpy().astype(np.float32)
            return {"p0": p0, "p1": p1, "scores": scores}
        finally:
            lg.conf.filter_threshold, lg.conf.mp = old_ft, old_mp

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
    def __call__(self, img0, mask0, img1, mask1, subpx=False):
        """(query, satellite crop) -> (p0 (N,2), p1 (N,2), scores (N,)) in each image's pixel coordinates.
        subpx=True: the team's stage-2 variant (sub-pixel keypoints + LightGlue with all 9 layers)."""
        t = time.perf_counter()
        a = np.ascontiguousarray(img0, np.float32)
        key = (a.shape, bool(subpx), hashlib.blake2b(a.tobytes() + np.packbits(mask0).tobytes(), digest_size=16).digest())
        if self._q is None or self._q[0] != key:
            self._q = (key, self.extract_subpx(img0, mask0) if subpx else self.extract(img0, mask0))
        q = self._q[1]
        s = self.extract_subpx(img1, mask1) if subpx else self.extract(img1, mask1, crop=True)
        self._sync()
        t1 = time.perf_counter()
        r = (self.lg_full if subpx else self.lg)({"image0": q, "image1": s})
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
