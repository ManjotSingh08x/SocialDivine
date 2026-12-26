#!/usr/bin/env python3
"""Standalone CAEVL retrieval encoder trainer on satellite tiles (arXiv 2512.02737, sections 3.1-3.2).

    python3 scripts/train/train_caevl.py ae      TILES_DIR OUT_DIR [--subset all|holdout]
    python3 scripts/train/train_caevl.py vicregl TILES_DIR OUT_DIR --init OUT_DIR/ae.pt [--subset]
    python3 scripts/train/train_caevl.py vicregl TILES_DIR OUT_DIR --arch dinov3 [--subset]
    python3 scripts/train/train_caevl.py selftest

Stage 1: an autoencoder rebuilds the Canny edge map of an augmented tile; loss = MSE + beta * DINOv2-B/14
perceptual loss over all 12 blocks (beta = 1).
Stage 2: decoder dropped; VICRegL between the clean tile (view 1) and an augmented copy (view 2) on the
global descriptor (projector 3 x 4096) and the 8 x 8 local feature map (projector 3 x 512, matched by
feature distance and by known geometry); alpha = 0.75.

View 2 imitates a north-up thermal query preview produced by thermal_geoloc.query: shifted up to 48 px,
rotated +-15 deg (yaw error), scaled 1/1.18-1.18 with aspect 0.92-1.09, random tone curve, contrast,
blur, noise and vignetting before Canny, and a rotated-footprint validity mask.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_SRC_DIR = os.path.join(_REPO_ROOT, "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from thermal_geoloc.caevl import Encoder, build_encoder, edges  # noqa: E402

S = 256          # tile / preview size
GRID = S // 32   # encoder feature map is GRID x GRID
CELL = np.stack(np.meshgrid(np.arange(GRID), np.arange(GRID)), -1).reshape(-1, 2) * 32 + 15.5  # (64, 2) x, y
THR = (70, 200)  # tile Canny thresholds, matching thermal_geoloc.settings.CAEVL_CANNY_TILE


# ---- augmentation -------------------------------------------------------------
def footprint_mask(rng):
    """Valid area of a north-up preview: a 320 x 256 frame rotated by yaw, its bbox stretched to S x S."""
    phi = rng.uniform(0, math.pi)
    c, s = math.cos(phi), math.sin(phi)
    pts = np.array([[x * c - y * s, x * s + y * c] for x, y in ((1.25, 1), (-1.25, 1), (-1.25, -1), (1.25, -1))])
    pts = (pts - pts.min(0)) / (pts.max(0) - pts.min(0)) * (S - 1)
    m = np.zeros((S, S), np.uint8)
    cv2.fillConvexPoly(m, np.rint(pts).astype(np.int32), 1)
    return m > 0


def photometric(img, rng):
    x = img.astype(np.float32)
    if rng.random() < 0.5:
        knots = np.clip(np.linspace(0, 255, 6) + rng.normal(0, 40, 6), 0, 255)
        x = np.interp(x, np.linspace(0, 255, 6), knots).astype(np.float32)
    x = x * rng.uniform(0.6, 1.4) + rng.uniform(-30, 30)
    x = 255 * np.clip(x / 255, 0, 1) ** rng.uniform(0.7, 1.4)
    if rng.random() < 0.5:
        yy, xx = np.mgrid[:S, :S] - (S - 1) / 2
        x = x * np.exp(-(xx ** 2 + yy ** 2) / (2 * rng.uniform(120, 300) ** 2))
    if rng.random() < 0.7:
        x = cv2.GaussianBlur(x, (0, 0), rng.uniform(0.3, 2.0))
    if rng.random() < 0.5:
        x = x + rng.normal(0, rng.uniform(1, 6), x.shape)
    return np.clip(np.rint(x), 0, 255).astype(np.uint8)


def augment(render, rng, photo=True):
    """render (R, R) uint8 -> view1 (S, S) uint8, view2 (S, S) uint8, valid2 (S, S) bool,
    loc2 (64, 2): view 2's feature-cell centres in view 1 pixel coordinates."""
    c = (render.shape[0] - 1) / 2
    ox, oy = np.rint(c - (S - 1) / 2 + rng.uniform(-48, 48, 2)).astype(int)
    v1 = render[oy:oy + S, ox:ox + S]
    th = math.radians(rng.uniform(-15, 15))
    sc, asp = math.exp(rng.uniform(-math.log(1.18), math.log(1.18))), math.exp(rng.uniform(-0.087, 0.087))
    A = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]]) @ np.diag([sc * asp, sc / asp])
    M = np.hstack([A, (np.array([c, c]) - A @ np.array([(S - 1) / 2] * 2))[:, None]])
    v2 = cv2.warpAffine(render, M, (S, S), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    valid = footprint_mask(rng) if rng.random() < 0.8 else np.ones((S, S), bool)
    if photo:
        v2 = photometric(v2, rng)
    v2 = np.where(valid, v2, 0).astype(np.uint8)
    loc2 = (CELL - (S - 1) / 2) @ A.T + c - np.array([ox, oy])
    return np.ascontiguousarray(v1), v2, valid, loc2.astype(np.float32)


class Tiles(torch.utils.data.Dataset):
    def __init__(self, tiles, idx, seed, fixed=False):
        self.tiles, self.idx, self.seed, self.fixed = tiles, idx, seed, fixed

    def __len__(self):
        return len(self.idx)

    def __getitem__(self, k):
        seed = (self.seed, int(self.idx[k])) if self.fixed else None
        rng = np.random.default_rng(seed)
        v1, v2, valid, loc2 = augment(np.asarray(self.tiles[self.idx[k]]), rng)
        e1, e2 = edges(v1, None, THR), edges(v2, valid, THR)
        return torch.from_numpy(e1)[None], torch.from_numpy(e2)[None], torch.from_numpy(loc2)


# ---- stage 1: autoencoder -----------------------------------------------------
class Decoder(nn.Module):
    """Linear to 512 x 16 x 16, 4 x ConvTranspose (x2), sigmoid (mirror of the encoder)."""

    def __init__(self, latent=1024, width=64):
        super().__init__()
        ch = [8 * width, 4 * width, 2 * width, width]
        self.ch0 = ch[0]
        self.fc = nn.Linear(latent, ch[0] * (S // 16) ** 2)
        layers = [nn.Sequential(nn.ConvTranspose2d(a, b, 2, 2), nn.BatchNorm2d(b), nn.LeakyReLU())
                  for a, b in zip(ch[:-1], ch[1:])]
        self.up = nn.Sequential(*layers, nn.ConvTranspose2d(ch[-1], 1, 2, 2), nn.Sigmoid())

    def forward(self, z):
        return self.up(self.fc(z).view(len(z), self.ch0, S // 16, S // 16))


class MixDecoder(nn.Module):
    """Mirror of thermal_geoloc.mixvpr.MixVPREncoder with sigmoid output for the Canny edge map."""

    def __init__(self, out_channels=256, out_rows=4, in_channels=1024):
        super().__init__()
        from thermal_geoloc.mixvpr import FeatureMixerLayer

        def up(a, b):
            return nn.Sequential(nn.ConvTranspose2d(a, b, 2, 2), nn.BatchNorm2d(b), nn.LeakyReLU())

        self.d, self.r, self.c, self.h = out_channels, out_rows, in_channels, S // 16
        n = self.h * self.h
        self.row_proj = nn.Linear(out_rows, n)
        self.channel_proj = nn.Linear(out_channels, in_channels)
        self.mix = nn.Sequential(*[FeatureMixerLayer(in_dim=n) for _ in range(4)])
        self.up = nn.Sequential(up(1024, 512), up(512, 256),
                                nn.Sequential(nn.Conv2d(256, 64, 3, 1, 1), nn.BatchNorm2d(64), nn.LeakyReLU()),
                                up(64, 64), nn.ConvTranspose2d(64, 1, 2, 2), nn.Sigmoid())

    def forward(self, z):
        x = self.row_proj(z.view(len(z), self.d, self.r))
        x = self.channel_proj(x.permute(0, 2, 1)).permute(0, 2, 1)
        return self.up(self.mix(x).reshape(len(z), self.c, self.h, self.h))


class Perceptual(nn.Module):
    """Mean MSE of DINOv2-B/14 tokens over its 12 blocks (grey replicated to 3 channels, 224 px)."""

    def __init__(self):
        super().__init__()
        from transformers import Dinov2Model
        self.dino = Dinov2Model.from_pretrained("facebook/dinov2-base").eval().requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def tokens(self, x):
        x = F.interpolate(x, size=224, mode="bilinear", align_corners=False).expand(-1, 3, -1, -1)
        return self.dino(pixel_values=(x - self.mean) / self.std, output_hidden_states=True).hidden_states[1:]

    def forward(self, target, recon):
        with torch.no_grad():
            ht = self.tokens(target)
        hr = self.tokens(recon)
        return sum(F.mse_loss(r.float(), t.float()) for r, t in zip(hr, ht)) / len(ht)


# ---- stage 2: VICRegL ------------------------------------------------------------
def projector(dims):
    layers = [nn.LazyLinear(dims[0]), nn.BatchNorm1d(dims[0]), nn.ReLU()]
    for a, b in zip(dims[:-2], dims[1:-1]):
        layers += [nn.Linear(a, b), nn.BatchNorm1d(b), nn.ReLU()]
    return nn.Sequential(*layers, nn.Linear(dims[-2], dims[-1]))


def off_diag_sq(c):
    return c.pow(2).sum((-2, -1)) - c.diagonal(dim1=-2, dim2=-1).pow(2).sum(-1)


def vicreg(x, y, inv=25.0, var=25.0, cov=1.0):
    """Global VICReg on (B, D)."""
    loss_inv = F.mse_loss(x, y)
    x, y = x - x.mean(0), y - y.mean(0)
    loss_var = F.relu(1 - torch.sqrt(x.var(0) + 1e-5)).mean() / 2 + F.relu(1 - torch.sqrt(y.var(0) + 1e-5)).mean() / 2
    n, d = x.shape
    loss_cov = (off_diag_sq(x.T @ x / (n - 1)) + off_diag_sq(y.T @ y / (n - 1))) / d
    return inv * loss_inv + var * loss_var + cov * loss_cov


def vicreg_maps(x, y, inv=25.0, var=25.0, cov=1.0):
    """VICRegL on matched local features (B, K, C): invariance per pair, variance/covariance across the batch."""
    loss_inv = F.mse_loss(x, y)
    loss_var = F.relu(1 - torch.sqrt(x.var(0) + 1e-5)).mean() / 2 + F.relu(1 - torch.sqrt(y.var(0) + 1e-5)).mean() / 2
    xt, yt = x.transpose(0, 1), y.transpose(0, 1)
    xt, yt = xt - xt.mean(1, keepdim=True), yt - yt.mean(1, keepdim=True)
    b, c = x.shape[0], x.shape[-1]
    loss_cov = ((off_diag_sq(xt.transpose(1, 2) @ xt / (b - 1)) + off_diag_sq(yt.transpose(1, 2) @ yt / (b - 1)))
                / (2 * c)).mean()
    return inv * loss_inv + var * loss_var + cov * loss_cov


def nn_pairs(a, b, dist, k):
    """For each row i of a (B, N, C) its nearest column j of dist (B, N, M); keep the k closest pairs."""
    d, j = dist.min(-1)
    keep = d.topk(min(k, d.shape[1]), dim=1, largest=False).indices if k else torch.arange(
        d.shape[1], device=d.device).expand(len(d), -1)
    bi = torch.arange(len(a), device=a.device)[:, None]
    return a[bi, keep], b[bi, j[bi, keep]]


def local_loss(m1, m2, loc2):
    """m1, m2 (B, 64, C) local features of views 1/2; loc2 (B, 64, 2) view-2 cells in view-1 px."""
    out = 0.0
    for d12 in (torch.cdist(m1, m2), None):
        if d12 is None:
            d12 = torch.cdist(torch.as_tensor(CELL, dtype=loc2.dtype, device=loc2.device).expand(len(loc2), -1, -1), loc2)
            k12, k21 = 20, 4
        else:
            k12 = k21 = None
        out = out + vicreg_maps(*nn_pairs(m1, m2, d12, k12)) / 2 + vicreg_maps(*nn_pairs(m2, m1, d12.transpose(1, 2), k21)) / 2
    return out


class Caevl(nn.Module):
    def __init__(self, enc, alpha=0.75):
        super().__init__()
        self.enc, self.alpha = enc, alpha
        self.glob = projector([4 * enc.latent] * 3)
        self.loc = projector([512] * 3)

    def forward(self, x1, x2, loc2):
        (f1, d1), (f2, d2) = self.enc.features(x1), self.enc.features(x2)
        g = vicreg(self.glob(d1).float(), self.glob(d2).float())
        b = len(x1)
        m1 = self.loc(f1.flatten(1)).float().view(b, -1, GRID * GRID).transpose(1, 2)
        m2 = self.loc(f2.flatten(1)).float().view(b, -1, GRID * GRID).transpose(1, 2)
        return self.alpha * g + (1 - self.alpha) * local_loss(m1, m2, loc2)


# ---- training loop ----------------------------------------------------------------
def save_encoder(path, enc, meta):
    torch.save({"config": enc.config(), "encoder": enc.state_dict(), "meta": meta}, path)


def loaders(a):
    meta = np.load(os.path.join(a.tiles, "meta.npz"))
    tiles = np.load(os.path.join(a.tiles, "tiles.npy"), mmap_mode="r")
    ok = meta["ok"] & ((meta["dist_km"] > 0) if a.subset == "holdout" else True)
    idx = np.flatnonzero(ok)
    rng = np.random.default_rng(0)
    rng.shuffle(idx)
    n_val = max(256, len(idx) // 50)
    val, train = np.sort(idx[:n_val]), idx[n_val:]
    kw = dict(batch_size=a.batch, num_workers=a.workers, pin_memory=True, persistent_workers=True, drop_last=True,
              worker_init_fn=lambda _: cv2.setNumThreads(1))
    tr = Tiles(tiles, train, a.seed)
    samp = torch.utils.data.RandomSampler(tr, num_samples=a.epoch_tiles) if a.epoch_tiles else None
    return (torch.utils.data.DataLoader(tr, shuffle=samp is None, sampler=samp, **kw),
            torch.utils.data.DataLoader(Tiles(tiles, val, 12345, fixed=True), **kw), len(train), len(val))


def run(a):
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_dl, val_dl, n_tr, n_val = loaders(a)
    if a.stage == "ae":
        enc = (build_encoder({"arch": "mixvpr"}, pretrained=True) if a.arch == "mixvpr" else Encoder()).to(dev)
        dec = (MixDecoder() if a.arch == "mixvpr" else Decoder()).to(dev)
        perc = Perceptual().to(dev)
        params = [p for p in list(enc.parameters()) + list(dec.parameters()) if p.requires_grad]

        def step(e1, e2, loc2):
            rec = dec(enc(e2))
            return F.mse_loss(rec.float(), e2) + perc(e2, rec)
        mods = (enc, dec)
    elif a.arch == "dinov3":
        enc = build_encoder({"arch": "dinov3", "rank": a.lora_rank, "alpha": 2 * a.lora_rank}).to(dev)
        enc.vit.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        ck = torch.load(a.init, map_location="cpu", weights_only=True)
        enc = build_encoder(ck["config"]).to(dev)
        enc.load_state_dict(ck["encoder"], strict=True)
    if a.stage == "vicregl":
        model = Caevl(enc).to(dev)
        with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            e1, e2, loc2 = next(iter(val_dl))
            model(e1[:4].to(dev), e2[:4].to(dev), loc2[:4].to(dev))
        params = [p for p in model.parameters() if p.requires_grad]

        def step(e1, e2, loc2):
            return model(e1, e2, loc2)
        mods = (model,)
    opt = torch.optim.AdamW(params, lr=a.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5 if a.stage == "ae" else 0.9, patience=3)
    log = open(os.path.join(a.out, f"{a.stage}_log.jsonl"), "a", encoding="utf-8")
    info = {"stage": a.stage, "subset": a.subset, "train": n_tr, "val": n_val, "args": vars(a)}
    print(json.dumps(info), file=log, flush=True)
    print(info, flush=True)
    best, bad, t0 = math.inf, 0, time.time()
    for ep in range(a.epochs):
        for m in mods:
            m.train()
        tot, n, te = 0.0, 0, time.time()
        for e1, e2, loc2 in train_dl:
            e1, e2, loc2 = e1.to(dev, non_blocking=True), e2.to(dev, non_blocking=True), loc2.to(dev, non_blocking=True)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
                loss = step(e1, e2, loc2)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at epoch {ep}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot, n = tot + loss.item(), n + 1
        for m in mods:
            m.eval()
        vt, vn = 0.0, 0
        with torch.no_grad(), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=(dev.type == "cuda")):
            for e1, e2, loc2 in val_dl:
                vt, vn = vt + step(e1.to(dev), e2.to(dev), loc2.to(dev)).item(), vn + 1
        val = vt / vn
        sched.step(val)
        rec = {"epoch": ep, "train": tot / n, "val": val, "lr": opt.param_groups[0]["lr"], "s": round(time.time() - te)}
        print(json.dumps(rec), file=log, flush=True)
        print(rec, flush=True)
        if val < best:
            best, bad = val, 0
            save_encoder(os.path.join(a.out, f"{a.stage}.pt"), enc,
                         {"stage": a.stage, "subset": a.subset, "epoch": ep, "val": val, "train_tiles": n_tr})
        else:
            bad += 1
        if bad >= a.patience or time.time() - t0 > a.hours * 3600:
            break
    log.close()
    print(f"best val {best:.4f}; encoder -> {os.path.join(a.out, a.stage + '.pt')}", flush=True)


# ---- self-test ------------------------------------------------------------------
def selftest():
    rng = np.random.default_rng(1)
    render = cv2.GaussianBlur(rng.integers(0, 255, (512, 512)).astype(np.float32), (0, 0), 3)
    render = cv2.normalize(render, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)

    def sample(img, xy):
        return cv2.remap(img.astype(np.float32), np.float32([[xy[0]]]), np.float32([[xy[1]]]), cv2.INTER_LINEAR)[0, 0]

    checked = 0
    for _ in range(20):
        v1, v2, valid, loc2 = augment(render, rng, photo=False)
        inner = cv2.erode(valid.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        for i in range(64):
            x2, y2 = CELL[i]
            if inner[int(y2), int(x2)] and 2 <= loc2[i, 0] < S - 3 and 2 <= loc2[i, 1] < S - 3:
                d = abs(sample(v2, (x2, y2)) - sample(v1, loc2[i]))
                assert d <= 3, (i, d)
                checked += 1
    assert checked > 300, checked
    x = (torch.rand(4, 1, S, S) > 0.8).float()
    for enc, dec, ch in ((Encoder(), Decoder(), 512), (build_encoder({"arch": "mixvpr"}), MixDecoder(), 1024)):
        f, d = enc.features(x)
        assert f.shape == (4, ch, GRID, GRID) and d.shape == (4, 1024), (f.shape, d.shape)
        assert dec(d).shape == (4, 1, S, S)
        enc2 = build_encoder(enc.config())
        enc2.load_state_dict(enc.state_dict(), strict=True)
        m = Caevl(enc)
        loss = m(x, torch.rand(4, 1, S, S), torch.as_tensor(np.stack([CELL] * 4), dtype=torch.float32))
        assert torch.isfinite(loss)
        loss.backward()
        print(f"selftest {enc.arch} ok")
    from thermal_geoloc import settings
    if not os.path.isdir(settings.DINOV3_DIR):
        print(f"selftest dinov3 skipped: no weights at {settings.DINOV3_DIR} (set GEOLOC_MODELS)")
        return
    enc = build_encoder({"arch": "dinov3", "rank": 4, "alpha": 8})
    f, d = enc.features(x)
    assert f.shape == (4, 1024, GRID, GRID) and d.shape == (4, 1024), (f.shape, d.shape)
    sd = enc.state_dict()
    assert sd and all(".lora_" in k for k in sd), list(sd)[:3]
    with torch.no_grad():
        for k, v in enc.named_parameters():
            if k.endswith("lora_B"):
                v.normal_(0, 0.02)
    torch.save({"config": enc.config(), "encoder": enc.state_dict()}, "/tmp/_dinoedge_selftest.pt")
    from thermal_geoloc.caevl import load_encoder
    enc2, _ = load_encoder("/tmp/_dinoedge_selftest.pt", torch.device("cpu"))
    os.remove("/tmp/_dinoedge_selftest.pt")
    with torch.no_grad():
        assert torch.allclose(enc.eval()(x), enc2(x), atol=1e-5), "LoRA checkpoint round trip changed the output"
    m = Caevl(enc.train())
    loss = m(x, torch.rand(4, 1, S, S), torch.as_tensor(np.stack([CELL] * 4), dtype=torch.float32))
    loss.backward()
    assert all(p.grad is not None for n, p in enc.named_parameters() if p.requires_grad)
    assert all(not p.requires_grad for n, p in enc.named_parameters() if ".lora_" not in n)
    print("selftest dinov3 ok")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["ae", "vicregl", "selftest"])
    ap.add_argument("tiles", nargs="?")
    ap.add_argument("out", nargs="?")
    ap.add_argument("--subset", choices=["all", "holdout"], default="all")
    ap.add_argument("--arch", choices=["cnn", "mixvpr", "dinov3"], default="cnn",
                    help="stage 1 encoder (stage 2 reads it from --init); dinov3 = stage 2 only, no --init")
    ap.add_argument("--lora-rank", type=int, default=16, help="dinov3: LoRA rank on q/v projections (alpha = 2 x rank)")
    ap.add_argument("--epoch-tiles", type=int, default=0, help="tiles per epoch, random each epoch (0 = all)")
    ap.add_argument("--init", help="stage-1 checkpoint (vicregl)")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--hours", type=float, default=3.0)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.stage == "ae" and a.arch == "dinov3":
        ap.error("dinov3 has no stage 1: run vicregl --arch dinov3")
    if a.stage == "selftest":
        return selftest()
    run(a)


if __name__ == "__main__":
    main()
