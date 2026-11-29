"""Stage 1 loss: cross-modal descriptor InfoNCE over exact homography correspondences (FIXES.md 9.2 step 1).

For each direction (0->1, 1->0): keypoints detected in the source image (by the frozen detector / the teacher) are
projected into the target with H; the source descriptor must pick the target descriptor *sampled at the projected
location* out of {all projected positives} U {all target keypoints' descriptors} (hard negatives from the same crop).
Columns within `eps` px of the true location are not counted as negatives. Sampling the positive at the projected
location (not at the nearest detected keypoint) trains the descriptor even where the detector does not repeat.

The metric logged is the fraction where the positive is the arg-max (top-1), the synthetic analogue of the funnel's
descriptor-NN precision.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .lgtrain import _on_valid, warp


def _direction(net, dsrc, dtgt, kp_src, kp_tgt, H, mask_tgt, tau, eps, max_pos, gen):
    proj = warp(H, kp_src)
    ok = _on_valid(proj, mask_tgt)
    if ok.sum() < 8:
        return None
    idx = ok.nonzero()[:, 0]
    if len(idx) > max_pos:
        idx = idx[torch.randperm(len(idx), generator=gen, device="cpu")[:max_pos].to(idx.device)]
    a = net.describe_at(dsrc, kp_src[idx])                       # (P, D)
    p = net.describe_at(dtgt, proj[idx])                         # (P, D) positives
    n = net.describe_at(dtgt, kp_tgt) if len(kp_tgt) else p[:0]  # (K, D) detected-keypoint negatives
    logits = a @ torch.cat([p, n]).T / tau                       # (P, P + K)
    pp = proj[idx]
    near = torch.cat([torch.cdist(pp, pp), torch.cdist(pp, kp_tgt) if len(kp_tgt) else pp.new_zeros(len(pp), 0)], 1)
    eye = torch.zeros_like(near, dtype=torch.bool)
    eye[torch.arange(len(pp)), torch.arange(len(pp))] = True
    logits = logits.masked_fill((near < eps) & ~eye, float("-inf"))
    target = torch.arange(len(pp), device=logits.device)
    loss = F.cross_entropy(logits, target)
    top1 = (logits.argmax(1) == target).float().mean()
    return loss, top1, len(pp)


def pair_loss(net, x0, x1, mask0, mask1, H01, tau=0.05, eps=4.0, max_pos=768, det_weight=1.0, gen=None):
    """x0/x1 (1,3,H,W) tensors; masks bool torch; H01 torch (3,3). -> (loss, stats)."""
    gen = gen or torch.Generator().manual_seed(0)
    d0, d1 = net.dense(x0), net.dense(x1)
    t0, t1 = net.teacher_dense(x0), net.teacher_dense(x1)
    det0, det1 = (t0, t1) if t0 is not None else (d0, d1)
    kp0, kp1 = net.detect(det0)[0][0], net.detect(det1)[0][0]
    kp0 = kp0[_on_valid(kp0, mask0)]
    kp1 = kp1[_on_valid(kp1, mask1)]
    parts = [_direction(net, d0, d1, kp0, kp1, H01, mask1, tau, eps, max_pos, gen),
             _direction(net, d1, d0, kp1, kp0, torch.linalg.inv(H01), mask0, tau, eps, max_pos, gen)]
    parts = [p for p in parts if p is not None]
    if not parts:
        return None, {}
    loss = torch.stack([p[0] for p in parts]).mean()
    stats = {"desc": float(loss.detach()), "top1_q2c": float(parts[0][1]), "n_pos": sum(p[2] for p in parts),
             "n_kp0": int(len(kp0)), "n_kp1": int(len(kp1))}
    if t0 is not None and det_weight > 0:                        # full mode: keep the detector where it was
        ld = (F.mse_loss(d0["det"].float(), t0["det"].float()) + F.mse_loss(d1["det"].float(), t1["det"].float())) / 2
        loss = loss + det_weight * ld
        stats["det"] = float(ld)
    return loss, stats
