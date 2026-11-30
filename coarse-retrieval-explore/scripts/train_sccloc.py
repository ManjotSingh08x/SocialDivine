"""Fine-tune SCC-Loc's coarse retrieval (DINOv2 ViT-L/14 + GeM, cre/ext/encoders.py) on thermal / satellite pairs.

usage: train_sccloc.py --pairs train_pairs/thermal_uav_train.npz train_pairs/pokhran_tune.npz
                       [--val-pairs train_pairs/thermal_uav_valid.npz] [--pokhran-val 20] [--mix 0.25]
                       [--blocks 4] [--epochs 8] [--batch 24] [--lr 2e-5] [--out processed_data/models/sccloc_ft.pt]

Only the last --blocks transformer blocks, the final norm and the GeM exponent train; earlier blocks run without
gradients. Loss: InfoNCE (learned temperature), query -> {all positives in the batch + K hard negatives per pair},
plus satellite -> query. Pairs come from scripts/prep_pairs.py. The Pokhran tune pairs are split: --pokhran-val of
them are held out for model selection; the test split is never used.

Evaluate the result with
  build_external_store.py --encoder sccloc --name sccloc_ft --weights <out>   and   configs/ext/x1_sccloc_ft.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

CRE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if CRE_ROOT not in sys.path:
    sys.path.insert(0, CRE_ROOT)

from cre import config  # noqa: E402
from cre.ext.encoders import SccLocNet, gem  # noqa: E402


# ---------------------------------------------------------------- data
class Pairs:
    def __init__(self, path: str, idx=None):
        z = np.load(path)
        sel = slice(None) if idx is None else idx
        self.q, self.qv, self.s, self.neg = z["q"][sel], z["qv"][sel], z["s"][sel], z["neg"][sel]
        self.ids = z["ids"][sel]
        self.name = os.path.basename(path)

    def __len__(self):
        return len(self.q)


def split_pokhran(path: str, n_val: int, seed: int = 0):
    n = len(np.load(path)["ids"])
    perm = np.random.default_rng(seed).permutation(n)
    return Pairs(path, np.sort(perm[n_val:])), Pairs(path, np.sort(perm[:n_val]))


def to_t(a: np.ndarray, dev) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(a)).to(dev).float().div_(255.0).unsqueeze(-3)


def augment_query(x: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """x (B,1,H,W) in [0,1], v valid mask. Small rotation / scale (yaw, altitude error), contrast, gamma, noise."""
    B = x.shape[0]
    ang = (torch.rand(B, device=x.device) - 0.5) * math.radians(10)
    sc = 1 + (torch.rand(B, device=x.device) - 0.5) * 0.2
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([cos, -sin, torch.zeros_like(cos)], -1),
                         torch.stack([sin, cos, torch.zeros_like(cos)], -1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, align_corners=False, padding_mode="zeros")
    vv = F.grid_sample(v.float(), grid, align_corners=False, mode="nearest", padding_mode="zeros")
    gamma = torch.exp((torch.rand(B, 1, 1, 1, device=x.device) - 0.5) * 0.6)
    x = x.clamp(1e-4, 1).pow(gamma)
    x = (x - 0.5) * (0.8 + 0.4 * torch.rand(B, 1, 1, 1, device=x.device)) + 0.5
    x = x + 0.02 * torch.randn_like(x)
    return (x.clamp(0, 1) * vv)


def augment_sat(x: torch.Tensor) -> torch.Tensor:
    B = x.shape[0]
    x = (x - 0.5) * (0.85 + 0.3 * torch.rand(B, 1, 1, 1, device=x.device)) + 0.5
    x = x + (torch.rand(B, 1, 1, 1, device=x.device) - 0.5) * 0.1
    return x.clamp(0, 1)


# ---------------------------------------------------------------- model
def embed(net: SccLocNet, x: torch.Tensor, n_train_blocks: int) -> torch.Tensor:
    bb = net.backbone
    x = net.preprocess(x)
    with torch.no_grad():
        t = bb.prepare_tokens_with_masks(x)
        for blk in bb.blocks[: len(bb.blocks) - n_train_blocks]:
            t = blk(t)
    t = t.detach()
    for blk in bb.blocks[len(bb.blocks) - n_train_blocks:]:
        t = blk(t)
    t = bb.norm(t)
    return gem(t[:, 1 + getattr(bb, "num_register_tokens", 0):], float(net.p.clamp(min=1.0)))


@torch.no_grad()
def evaluate(net: SccLocNet, ds: Pairs, dev, batch: int = 32) -> dict:
    """Recall@1/5 of each query against the gallery of all positives + all negatives of this set."""
    net.eval()
    def enc(a):
        return torch.cat([torch.from_numpy(net.encode_u8(a[i:i + batch], dtype=torch.bfloat16))
                          for i in range(0, len(a), batch)])
    q = enc(ds.q * ds.qv)
    s = enc(ds.s)
    negs = enc(ds.neg.reshape(-1, *ds.neg.shape[2:]))
    gal = torch.cat([s, negs])
    sim = q @ gal.T
    rank = (sim > sim[torch.arange(len(q)), torch.arange(len(q))][:, None]).sum(1)
    return {"n": len(q), "gallery": len(gal), "r1": float((rank < 1).float().mean()),
            "r5": float((rank < 5).float().mean()), "median_rank": float(rank.float().median() + 1)}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", nargs="+", required=True)
    ap.add_argument("--val-pairs", nargs="*", default=[])
    ap.add_argument("--pokhran-val", type=int, default=20)
    ap.add_argument("--mix", type=float, default=0.25, help="share of each batch drawn from pokhran pairs")
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--steps-per-epoch", type=int, default=300)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--learn-p", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--processed-dir", default=config.PROCESSED_DIR)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = torch.device("cuda")
    pd = a.processed_dir
    resolve = lambda p: p if os.path.isabs(p) else os.path.join(pd, p)  # noqa: E731
    out = resolve(a.out or os.path.join(config.MODELS_SUBDIR, "sccloc_ft.pt"))

    train, val = [], []
    for p in map(resolve, a.pairs):
        if "pokhran" in os.path.basename(p):
            tr, va = split_pokhran(p, a.pokhran_val, a.seed)
            train.append(tr)
            val.append(va)
        else:
            train.append(Pairs(p))
    val += [Pairs(resolve(p)) for p in a.val_pairs]
    pok = [d for d in train if "pokhran" in d.name]
    other = [d for d in train if "pokhran" not in d.name]
    print("train:", {d.name: len(d) for d in train}, "val:", {d.name: len(d) for d in val}, flush=True)

    net = SccLocNet(learn_p=a.learn_p).to(dev)
    for prm in net.backbone.parameters():
        prm.requires_grad = False
    nb = len(net.backbone.blocks)
    trainable = list(net.backbone.norm.parameters())
    for blk in net.backbone.blocks[nb - a.blocks:]:
        trainable += list(blk.parameters())
    for prm in trainable:
        prm.requires_grad = True
    log_tau = torch.nn.Parameter(torch.tensor(math.log(0.05), device=dev))
    groups = [{"params": trainable, "lr": a.lr, "weight_decay": a.wd},
              {"params": [log_tau] + ([net.p] if a.learn_p else []), "lr": 1e-3, "weight_decay": 0.0}]
    opt = torch.optim.AdamW(groups)
    total = a.epochs * a.steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / 100) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))

    def sample(n_pok: int, n_other: int):
        picks = []
        for pool, n in ((pok, n_pok), (other, n_other)):
            if not pool or n == 0:
                continue
            sizes = np.array([len(d) for d in pool], float)
            which = rng.choice(len(pool), n, p=sizes / sizes.sum())
            for k, d in enumerate(pool):
                m = int((which == k).sum())
                if m:
                    picks.append((d, rng.choice(len(d), m, replace=len(d) < m)))
        q = np.concatenate([d.q[i] for d, i in picks]); qv = np.concatenate([d.qv[i] for d, i in picks])
        s = np.concatenate([d.s[i] for d, i in picks]); ng = np.concatenate([d.neg[i] for d, i in picks])
        return q, qv, s, ng

    def score_val():
        res = {d.name: evaluate(net, d, dev) for d in val}
        key = np.mean([r["r1"] for n, r in res.items() if "pokhran" in n] or [r["r1"] for r in res.values()])
        return res, float(key)

    res0, best = score_val()
    print("epoch 0 (pretrained):", json.dumps(res0), flush=True)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    hist = [{"epoch": 0, "val": res0}]
    step = 0
    for ep in range(1, a.epochs + 1):
        net.train()
        t0, losses = time.time(), []
        for _ in range(a.steps_per_epoch):
            n_pok = int(round(a.batch * a.mix)) if pok else 0
            q, qv, s, ng = sample(n_pok, a.batch - n_pok if other else 0) if other else sample(a.batch, 0)
            B, K = len(q), ng.shape[1]
            qt = augment_query(to_t(q, dev), torch.from_numpy(qv).to(dev).unsqueeze(1))
            st = augment_sat(to_t(np.concatenate([s, ng.reshape(-1, *ng.shape[2:])]), dev))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                eq = embed(net, qt, a.blocks)
                es = embed(net, st, a.blocks)
            eq, es = F.normalize(eq.float(), dim=-1), F.normalize(es.float(), dim=-1)
            tau = log_tau.exp().clamp(0.01, 0.5)
            logits = eq @ es.T / tau                               # (B, B + B*K): positives first
            tgt = torch.arange(B, device=dev)
            loss = F.cross_entropy(logits, tgt) + F.cross_entropy((es[:B] @ eq.T) / tau, tgt)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            sched.step()
            step += 1
            losses.append(float(loss))
        res, key = score_val()
        hist.append({"epoch": ep, "loss": float(np.mean(losses)), "tau": float(log_tau.exp()), "p": float(net.p),
                     "val": res})
        print(f"epoch {ep}: loss {np.mean(losses):.4f} tau {float(log_tau.exp()):.4f} p {float(net.p):.2f} "
              f"{time.time() - t0:.0f}s val {json.dumps(res)}", flush=True)
        if key > best:
            best = key
            torch.save(net.state_dict(), out)
            print(f"  saved {out} (val key r1 {key:.3f})", flush=True)
    with open(os.path.splitext(out)[0] + "_history.json", "w") as f:
        json.dump({"args": vars(a), "history": hist, "best_key": best}, f, indent=1)
    if not os.path.exists(out):
        print("no epoch beat the pretrained weights; nothing saved")


if __name__ == "__main__":
    main()
