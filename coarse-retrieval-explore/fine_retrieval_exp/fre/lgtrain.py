"""Stage 2: retrain LightGlue on (frozen) descriptors, MINIMA-style, starting from cvg's official weights for that
descriptor (disk_lightglue / aliked_lightglue / sift_lightglue).

The `lightglue` package only ships inference (no per-layer assignments), so `forward_train` re-runs the same modules
(input_proj, posenc, transformers, log_assignment, token_confidence) without pruning / early stopping and returns
the log-assignment of every layer: the deep supervision of the LightGlue paper (Lindenberger et al., ICCV 2023) as
implemented in glue-factory (NLL on the assignment with dustbins, positives and negatives balanced 50/50, averaged over
layers) plus the token-confidence BCE (does layer i already predict what the last layer predicts?), with gradients
stopped into the transformer for that term. GT matches come from the exact homography of the synthetic pair:
mutual nearest projection within th_pos px -> match; nearest projection farther than th_neg px (or projecting off
the valid image) -> unmatched (dustbin); in between -> ignored.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

TH_POS, TH_NEG = 3.0, 5.0


def warp(H, pts):
    """H (3,3) torch, pts (N,2) -> (N,2)."""
    p = torch.cat([pts, torch.ones_like(pts[:, :1])], 1) @ H.T.to(pts.dtype)
    z = p[:, 2:3]
    z = torch.where(z.abs() < 1e-8, torch.full_like(z, 1e-8), z)
    return p[:, :2] / z


def _on_valid(pts, mask):
    h, w = mask.shape
    xy = pts.round().long()
    ok = (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
    out = torch.zeros(len(pts), dtype=torch.bool, device=pts.device)
    out[ok] = mask[xy[ok, 1], xy[ok, 0]]
    return out


def gt_assignment(kp0, kp1, H01, mask0, mask1, th_pos=TH_POS, th_neg=TH_NEG):
    """-> m0 (M,) index into kp1 / -1 unmatched / -2 ignore; m1 (N,) likewise. masks: bool torch (H,W)."""
    M, N = len(kp0), len(kp1)
    m0 = torch.full((M,), -2, dtype=torch.long, device=kp0.device)
    m1 = torch.full((N,), -2, dtype=torch.long, device=kp0.device)
    if M == 0 or N == 0:
        m0[:] = -1
        m1[:] = -1
        return m0, m1
    p01 = warp(H01, kp0)
    p10 = warp(torch.linalg.inv(H01), kp1)
    d01 = torch.cdist(p01, kp1)            # (M, N) error in image1
    d10 = torch.cdist(kp0, p10)            # (M, N) error in image0
    d = torch.maximum(d01, d10)            # symmetric reprojection error
    nn0 = d.argmin(1)
    nn1 = d.argmin(0)
    ar0 = torch.arange(M, device=kp0.device)
    mutual = nn1[nn0] == ar0
    dmin0 = d[ar0, nn0]
    pos = mutual & (dmin0 <= th_pos)
    m0[pos] = nn0[pos]
    m1[nn0[pos]] = ar0[pos]
    neg0 = (dmin0 > th_neg) | ~_on_valid(p01, mask1)
    m0[neg0 & ~pos] = -1
    dmin1 = d.min(0).values
    neg1 = ((dmin1 > th_neg) | ~_on_valid(p10, mask0)) & (m1 < 0)
    m1[neg1] = -1
    return m0, m1


def forward_train(lg, f0, f1):
    """f0 / f1: lightglue feature dicts (batch 1). -> (list of log-assignments (1, M+1, N+1) per layer,
    list of (token0, token1) confidences for layers 0..n-2, list of final-layer-detached descriptors per layer)."""
    from lightglue.lightglue import normalize_keypoints
    k0 = normalize_keypoints(f0["keypoints"], f0["image_size"]).clone()
    k1 = normalize_keypoints(f1["keypoints"], f1["image_size"]).clone()
    if lg.conf.add_scale_ori:
        k0 = torch.cat([k0] + [f0[k].unsqueeze(-1) for k in ("scales", "oris")], -1)
        k1 = torch.cat([k1] + [f1[k].unsqueeze(-1) for k in ("scales", "oris")], -1)
    d0 = lg.input_proj(f0["descriptors"].detach().float().contiguous())
    d1 = lg.input_proj(f1["descriptors"].detach().float().contiguous())
    e0, e1 = lg.posenc(k0), lg.posenc(k1)
    scores, tokens = [], []
    for i in range(lg.conf.n_layers):
        d0, d1 = lg.transformers[i](d0, d1, e0, e1)
        s, _ = lg.log_assignment[i](d0, d1)
        scores.append(s)
        if i < lg.conf.n_layers - 1:
            tokens.append(lg.token_confidence[i](d0.detach(), d1.detach()))
    return scores, tokens


def nll_loss(scores, m0, m1, balance=0.5):
    """glue-factory-style NLL for one pair: scores (1, M+1, N+1) log-assignment; m0/m1 GT (-1 dustbin, -2 ignore)."""
    s = scores[0].float()
    pos = m0 >= 0
    lp = s[:-1, :-1][pos.nonzero()[:, 0], m0[pos]] if pos.any() else s.new_zeros(0)
    n0, n1 = m0 == -1, m1 == -1
    ln = torch.cat([s[:-1, -1][n0], s[-1, :-1][n1]])
    l_pos = -lp.mean() if len(lp) else s.new_zeros(())
    l_neg = -ln.mean() if len(ln) else s.new_zeros(())
    return balance * l_pos + (1 - balance) * l_neg, int(pos.sum())


def confidence_loss(scores, tokens, m_final=None):
    """BCE: token confidence at layer i should predict whether layer i's argmax match equals the final layer's."""
    if not tokens:
        return scores[0].new_zeros(())
    fin = scores[-1][0, :-1, :].argmax(-1).detach()
    fin1 = scores[-1][0, :, :-1].argmax(0).detach()
    out = []
    for i, (t0, t1) in enumerate(tokens):
        cur0 = scores[i][0, :-1, :].argmax(-1).detach()
        cur1 = scores[i][0, :, :-1].argmax(0).detach()
        out.append(F.binary_cross_entropy(t0[0].float().clamp(1e-6, 1 - 1e-6), (cur0 == fin).float()))
        out.append(F.binary_cross_entropy(t1[0].float().clamp(1e-6, 1 - 1e-6), (cur1 == fin1).float()))
    return torch.stack(out).mean()


def pair_loss(lg, f0, f1, H01, mask0, mask1, conf_weight=1.0):
    """-> (loss, stats dict) for one pair, deep supervision averaged over layers."""
    m0, m1 = gt_assignment(f0["keypoints"][0], f1["keypoints"][0], H01, mask0, mask1)
    scores, tokens = forward_train(lg, f0, f1)
    per = [nll_loss(s, m0, m1)[0] for s in scores]
    l_nll = torch.stack(per).mean()
    l_conf = confidence_loss(scores, tokens) if conf_weight > 0 else l_nll.new_zeros(())
    with torch.no_grad():
        p = scores[-1][0, :-1, :-1].exp()
        pred = torch.full_like(m0, -1)
        if p.numel():
            best0, best1 = p.argmax(1), p.argmax(0)
            ar = torch.arange(len(best0), device=p.device)
            ok = (best1[best0] == ar) & (p[ar, best0] > 0.1)        # lightglue's filter_matches, threshold 0.1
            pred[ok] = best0[ok]
        n_pred = int((pred >= 0).sum())
        n_gt = int((m0 >= 0).sum())
        correct = int(((pred >= 0) & (pred == m0)).sum())
    stats = dict(nll=float(l_nll.detach()), nll_last=float(per[-1].detach()), conf=float(l_conf.detach()), n_gt=n_gt, n_pred=n_pred,
                 correct=correct)
    return l_nll + conf_weight * l_conf, stats


def make_lg(feature, ckpt=None, device="cpu", **conf):
    import lightglue as L
    lg = L.LightGlue(features=feature, **conf)
    if ckpt:
        sd = torch.load(ckpt, map_location="cpu", weights_only=False)
        lg.load_state_dict(sd["lg"] if "lg" in sd else sd)
    return lg.to(device)


def to_torch_mask(m, device):
    return torch.from_numpy(np.ascontiguousarray(m)).to(device)
