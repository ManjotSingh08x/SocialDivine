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


def pair_loss_dense(net, d0, d1, t0, t1, mask0, mask1, H01, tau=0.05, eps=4.0, max_pos=768, det_weight=1.0, gen=None):
    """Loss for one pair from precomputed dense maps (student d0/d1, teacher t0/t1 or None), each a dict for that one
    image: {"det": (1,1,h,w), "desc": (1,D,h,w), "hw": (h, w)}. -> (loss, stats)."""
    gen = gen or torch.Generator().manual_seed(0)
    det0, det1 = (t0, t1) if t0 is not None else (d0, d1)
    kp0, kp1 = net.detect(det0)[0][0], net.detect(det1)[0][0]
    kp0 = kp0[_on_valid(kp0, mask0)]
    kp1 = kp1[_on_valid(kp1, mask1)]
    q2c = _direction(net, d0, d1, kp0, kp1, H01, mask1, tau, eps, max_pos, gen)
    c2q = _direction(net, d1, d0, kp1, kp0, torch.linalg.inv(H01), mask0, tau, eps, max_pos, gen)
    parts = [p for p in (q2c, c2q) if p is not None]
    if not parts:
        return None, {}
    loss = torch.stack([p[0] for p in parts]).mean()
    stats = {"desc": float(loss.detach()), "n_pos": sum(p[2] for p in parts), "n_kp0": int(len(kp0)),
             "n_kp1": int(len(kp1))}
    if q2c is not None:                        # the selection metric is query -> crop only (never mislabelled)
        stats["top1_q2c"] = float(q2c[1])
    if t0 is not None and det_weight > 0:                        # full mode: keep the detector where it was
        ld = (F.mse_loss(d0["det"].float(), t0["det"].float()) + F.mse_loss(d1["det"].float(), t1["det"].float())) / 2
        loss = loss + det_weight * ld
        stats["det"] = float(ld)
    return loss, stats


def pair_loss(net, x0, x1, mask0, mask1, H01, tau=0.05, eps=4.0, max_pos=768, det_weight=1.0, gen=None):
    """x0/x1 (1,3,H,W) tensors; masks bool torch; H01 torch (3,3). -> (loss, stats). Single-pair path (validation,
    tests); training uses batched dense maps + pair_loss_dense."""
    d0, d1 = net.dense(x0), net.dense(x1)
    t0, t1 = net.teacher_dense(x0), net.teacher_dense(x1)
    return pair_loss_dense(net, d0, d1, t0, t1, mask0, mask1, H01, tau, eps, max_pos, det_weight, gen)


# ---- batching ------------------------------------------------------------------------------------------------------

def pad_batch(xs, multiple=32, pad_mode="replicate"):
    """xs: list of (C,h,w) tensors -> ((B,C,H,W) padded to a common size rounded up to `multiple`,
    [(h, w)] original sizes). Default replicate padding keeps the border statistics close to the single-image
    path; `pad_mode="constant"` zero-pads right / bottom edges to match DISK's single-image `_pad16`."""
    H = max(x.shape[-2] for x in xs)
    W = max(x.shape[-1] for x in xs)
    H, W = -(-H // multiple) * multiple, -(-W // multiple) * multiple
    if pad_mode == "constant":
        out = [F.pad(x[None], (0, W - x.shape[-1], 0, H - x.shape[-2]), mode="constant", value=0.0)[0] for x in xs]
    else:
        out = [F.pad(x[None], (0, W - x.shape[-1], 0, H - x.shape[-2]), mode=pad_mode)[0] for x in xs]
    return torch.stack(out), [tuple(x.shape[-2:]) for x in xs]


def split_dense(d, sizes):
    """Batched dense dict -> list of per-image dicts cropped to each image's own size."""
    if d is None:
        return [None] * len(sizes)
    return [{"det": d["det"][i:i + 1, ..., :h, :w], "desc": d["desc"][i:i + 1, :, :h, :w], "hw": (h, w)}
            for i, (h, w) in enumerate(sizes)]


def dense_batch(net, xs):
    """Student and teacher dense maps for a list of (3,h,w) images in one forward each -> (students, teachers)."""
    xb, sizes = pad_batch(xs)
    return split_dense(net.dense(xb), sizes), split_dense(net.teacher_dense(xb), sizes)


def micro_batches(items, area_fn, budget):
    """Greedy grouping of `items` (sorted by area, largest first) so each group's padded area (n x max area) stays
    within `budget` pixels. -> list of lists of indices."""
    order = sorted(range(len(items)), key=lambda i: -area_fn(items[i]))
    groups, cur, cur_max = [], [], 0
    for i in order:
        a = area_fn(items[i])
        m = max(cur_max, a)
        if cur and m * (len(cur) + 1) > budget:
            groups.append(cur)
            cur, m = [], a
        cur.append(i)
        cur_max = m
    if cur:
        groups.append(cur)
    return groups
