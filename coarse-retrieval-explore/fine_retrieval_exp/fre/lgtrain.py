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


# ---- batched training forward (padded keypoint sets + attention masks) -------------------------------------------

NEG = -1e4      # logit for padded entries: finite (no NaN in unused rows / grads), ~0 probability after softmax


def _pad_feats(fs, key, n, fill=0.0):
    out = []
    for f in fs:
        v = f[key][0]
        pad = n - v.shape[0]
        if pad:
            v = torch.cat([v, v.new_full((pad, *v.shape[1:]), fill)])
        out.append(v)
    return torch.stack(out)


def _masked_assignment(la, d0, d1, m0, m1):
    """lightglue MatchAssignment with padded rows / columns pushed to NEG before both softmaxes, so each pair's valid
    block equals the unpadded computation up to ~exp(NEG). -> scores (B, M+1, N+1)."""
    md0, md1 = la.final_proj(d0), la.final_proj(d1)
    dd = md0.shape[-1]
    md0, md1 = md0 / dd ** 0.25, md1 / dd ** 0.25
    sim = torch.einsum("bmd,bnd->bmn", md0, md1).float()
    valid = m0[:, :, None] & m1[:, None, :]
    sim = sim.masked_fill(~valid, NEG)
    z0, z1 = la.matchability(d0).float(), la.matchability(d1).float()
    b, m, n = sim.shape
    cert = F.logsigmoid(z0) + F.logsigmoid(z1).transpose(1, 2)
    sc = sim.new_full((b, m + 1, n + 1), 0)
    sc[:, :m, :n] = F.log_softmax(sim, 2) + F.log_softmax(sim.transpose(-1, -2).contiguous(), 2).transpose(-1, -2) + cert
    sc[:, :-1, -1] = F.logsigmoid(-z0.squeeze(-1))
    sc[:, -1, :-1] = F.logsigmoid(-z1.squeeze(-1))
    return sc


def _attn_masks(m0, m1):
    """Self / cross attention masks (B, 1, M, M), (B, 1, M, N), (B, 1, N, N) for padded keypoint sets whose last slot
    is a padded "sink". Valid tokens see exactly the valid tokens (as unpadded); padded tokens see only padded ones
    (self) or the other side's sink (cross), so no row or column is fully masked (no NaN in forward or backward)."""
    p0, p1 = ~m0, ~m1
    s0 = torch.zeros_like(m0)
    s0[:, -1] = True
    s1 = torch.zeros_like(m1)
    s1[:, -1] = True
    o = lambda a, b: a[:, :, None] & b[:, None, :]          # noqa: E731
    self0 = o(m0, m0) | o(p0, p0)
    self1 = o(m1, m1) | o(p1, p1)
    cross = o(m0, m1) | o(p0, s1) | o(s0, p1)
    return self0[:, None], cross[:, None], self1[:, None]


def forward_train_batched(lg, f0s, f1s):
    """Lists of per-pair feature dicts (batch 1 each) -> (per-layer scores (B, M+1, N+1), per-layer token pairs,
    valid masks m0 (B, M), m1 (B, N)). Same modules as forward_train (self block, cross block, assignment, token
    confidence per layer), no pruning / early stop; keypoint sets padded to the batch max + 1 sink slot."""
    from lightglue.lightglue import normalize_keypoints
    M = max(f["keypoints"].shape[1] for f in f0s) + 1
    N = max(f["keypoints"].shape[1] for f in f1s) + 1
    dev = f0s[0]["keypoints"].device
    m0 = torch.stack([torch.arange(M, device=dev) < f["keypoints"].shape[1] for f in f0s])
    m1 = torch.stack([torch.arange(N, device=dev) < f["keypoints"].shape[1] for f in f1s])
    sz0 = torch.cat([f["image_size"] for f in f0s])
    sz1 = torch.cat([f["image_size"] for f in f1s])
    k0 = normalize_keypoints(_pad_feats(f0s, "keypoints", M), sz0).clone()
    k1 = normalize_keypoints(_pad_feats(f1s, "keypoints", N), sz1).clone()
    if lg.conf.add_scale_ori:
        k0 = torch.cat([k0] + [_pad_feats(f0s, k, M).unsqueeze(-1) for k in ("scales", "oris")], -1)
        k1 = torch.cat([k1] + [_pad_feats(f1s, k, N).unsqueeze(-1) for k in ("scales", "oris")], -1)
    d0 = lg.input_proj(_pad_feats(f0s, "descriptors", M).detach().float().contiguous())
    d1 = lg.input_proj(_pad_feats(f1s, "descriptors", N).detach().float().contiguous())
    e0, e1 = lg.posenc(k0), lg.posenc(k1)
    self0, cross, self1 = _attn_masks(m0, m1)
    scores, tokens = [], []
    for i in range(lg.conf.n_layers):
        t = lg.transformers[i]
        d0 = t.self_attn(d0, e0, self0)
        d1 = t.self_attn(d1, e1, self1)
        d0, d1 = t.cross_attn(d0, d1, cross)
        scores.append(_masked_assignment(lg.log_assignment[i], d0, d1, m0, m1))
        if i < lg.conf.n_layers - 1:
            tokens.append(lg.token_confidence[i](d0.detach(), d1.detach()))
    return scores, tokens, m0, m1


def _slice_scores(s, i, mi, ni):
    """Pair i's (1, mi+1, ni+1) block of a padded (B, M+1, N+1) score tensor (dustbins are the last row / column)."""
    top = torch.cat([s[i, :mi, :ni], s[i, :mi, -1:]], 1)
    bot = torch.cat([s[i, -1:, :ni], s[i, -1:, -1:]], 1)
    return torch.cat([top, bot], 0)[None]


def pair_losses_batched(lg, f0s, f1s, Hs, mask0s, mask1s, conf_weight=1.0):
    """Batched stage-2 forward; per-pair NLL / confidence losses on each pair's own block. -> (sum of pair losses,
    list of per-pair stats). Hs: list of (3,3) torch; masks: list of bool torch image masks."""
    scores, tokens, vm0, vm1 = forward_train_batched(lg, f0s, f1s)
    total, stats = 0.0, []
    for i, (f0, f1) in enumerate(zip(f0s, f1s)):
        mi, ni = f0["keypoints"].shape[1], f1["keypoints"].shape[1]
        g0, g1 = gt_assignment(f0["keypoints"][0], f1["keypoints"][0], Hs[i], mask0s[i], mask1s[i])
        sc = [_slice_scores(s, i, mi, ni) for s in scores]
        tk = [(t0[i:i + 1, :mi], t1[i:i + 1, :ni]) for t0, t1 in tokens]
        per = [nll_loss(x, g0, g1)[0] for x in sc]
        l_nll = torch.stack(per).mean()
        l_conf = confidence_loss(sc, tk) if conf_weight > 0 else l_nll.new_zeros(())
        total = total + l_nll + conf_weight * l_conf
        with torch.no_grad():
            p = sc[-1][0, :-1, :-1].exp()
            pred = torch.full_like(g0, -1)
            if p.numel():
                b0, b1 = p.argmax(1), p.argmax(0)
                ar = torch.arange(len(b0), device=p.device)
                ok = (b1[b0] == ar) & (p[ar, b0] > 0.1)
                pred[ok] = b0[ok]
        stats.append(dict(nll=float(l_nll.detach()), nll_last=float(per[-1].detach()), conf=float(l_conf.detach()),
                          n_gt=int((g0 >= 0).sum()), n_pred=int((pred >= 0).sum()),
                          correct=int(((pred >= 0) & (pred == g0)).sum())))
    return total, stats


def make_lg(feature, ckpt=None, device="cpu", **conf):
    import lightglue as L
    lg = L.LightGlue(features=feature, **conf)
    if ckpt:
        sd = torch.load(ckpt, map_location="cpu", weights_only=False)
        lg.load_state_dict(sd["lg"] if "lg" in sd else sd)
    return lg.to(device)


def to_torch_mask(m, device):
    return torch.from_numpy(np.ascontiguousarray(m)).to(device)
