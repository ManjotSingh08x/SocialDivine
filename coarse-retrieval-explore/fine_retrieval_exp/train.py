#!/usr/bin/env python3
"""Two-stage MINIMA-style cross-modal training of DISK / ALIKED / SIFT + LightGlue on Cartosat pairs (README.md).

  python train.py sites [--buffer-m 1000] [--check 200]   100/400 split, exclusion zone, camera model (val metadata),
                                                          then draws samples and asserts none contains a query GT
  python train.py desc --feature disk --mode adapter       stage 1: descriptor (detector frozen)
  python train.py lg   --feature disk --extractor runs/desc_disk_adapter/best.pt
                                                          stage 2: LightGlue on frozen descriptors
  python train.py lg   --feature sift --extractor official   SIFT: stage 2 only
  python train.py valdesc --extractor <ckpt|disk|aliked>  synthetic gate for any extractor

Pairs are simulated on the fly (fre.camsim): a drone camera at a random altitude / attitude over the satellite map,
thermal synthesis on the raw frame, the production query preparation and matching geometry, and a production-rendered
satellite crop at the matching GSD, with the exact homography. Training positions avoid every query footprint.

Every run writes <out>/config.json, <out>/log.jsonl (one line per log step / validation), <out>/last.pt (resume:
rerun the same command) and <out>/best.pt (best validation). Validation pairs come from held-out map cells only
(never from drone frames).
Seeds are fixed (--seed); pairs are a deterministic function of (seed, epoch, index).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from fre import paths  # noqa: E402

paths.setup()

import torch  # noqa: E402

from fre import descloss, feats, lgtrain, sites, thermal  # noqa: E402


# ---- helpers -------------------------------------------------------------------------------------------------------

def pick_device(d):
    if d == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(d)


def to_x(img, mask, feature, device):
    from matchers import fill_invalid
    x = torch.from_numpy(fill_invalid(img, mask, 1)).float().to(device)[None, None]
    return x.repeat(1, 3, 1, 1) if feature != "sift" else x


def loader(ds, batch, workers):
    from torch.utils.data import DataLoader
    return DataLoader(ds, batch_size=batch, shuffle=False, num_workers=workers, collate_fn=collate,
                      persistent_workers=workers > 0, prefetch_factor=4 if workers > 0 else None)


def collate(batch):
    return batch


def infinite(ds, batch, workers):
    ep = 0
    while True:
        ds.epoch = ep
        for b in loader(ds, batch, workers):
            yield b
        ep += 1


class JLog:
    def __init__(self, out):
        self.f = open(os.path.join(out, "log.jsonl"), "a", buffering=1)

    def __call__(self, **kw):
        kw["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
        line = json.dumps(kw)
        print(line, flush=True)
        self.f.write(line + "\n")


def lr_at(step, total, base, warmup):
    if step < warmup:
        return base * (step + 1) / warmup
    return base * 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, total - warmup))))


def save_cfg(out, a):
    os.makedirs(out, exist_ok=True)
    cfg = {k: v for k, v in vars(a).items() if k != "func"}
    p = os.path.join(out, "config.json")
    if os.path.exists(p):
        old = json.load(open(p))
        diff = {k: (old.get(k), v) for k, v in cfg.items() if old.get(k) != v and k not in ("steps", "workers")}
        if diff:
            raise SystemExit(f"{p} exists with different settings {diff}; use a new --out")
    json.dump(cfg, open(p, "w"), indent=1)


def amp_ctx(device, enabled):
    dt = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    return torch.autocast(device.type, dtype=dt, enabled=enabled and device.type == "cuda")


def _sim_kw(a):
    return dict(p_visible=a.p_visible, translator=thermal.load_translator(getattr(a, "translator", None)),
                margins=a.margins.split(","), upsamples=[float(x) for x in a.upsamples.split(",")])


def dataset(a):
    return sites.SimDataset(a.sites, "train", epoch_len=a.epoch_len, seed=a.seed, **_sim_kw(a))


def val_pairs(a):
    return sites.val_samples(a.sites, a.val_n, **_sim_kw(a))


# ---- stage 1 -------------------------------------------------------------------------------------------------------

@torch.no_grad()
def val_desc(net, a, device, n=None):
    """Synthetic gate on held-out cells: mean top-1 (descriptor-NN finds the true partner among all crop keypoints)."""
    net.eval()
    tops, losses = [], []
    for d in val_pairs(a)[:n or a.val_n]:
        if d["mask0"].sum() < 64:
            continue
        x0, x1 = to_x(d["img0"], d["mask0"], net.feature, device), to_x(d["img1"], d["mask1"], net.feature, device)
        with amp_ctx(device, a.amp):
            loss, st = descloss.pair_loss(net, x0, x1, lgtrain.to_torch_mask(d["mask0"], device),
                                          lgtrain.to_torch_mask(d["mask1"], device),
                                          torch.from_numpy(d["H_0to1"]).float().to(device), tau=a.tau, eps=a.eps,
                                          det_weight=0.0)
        if loss is not None:
            tops.append(st["top1_q2c"])
            losses.append(float(loss))
    net.train()
    return {"val_top1": float(np.mean(tops)) if tops else 0.0, "val_loss": float(np.mean(losses)) if losses else 0.0,
            "val_pairs": len(tops)}


def cmd_desc(a):
    out = a.out or os.path.join(HERE, "runs", f"desc_{a.feature}_{a.mode}")
    a.out = out
    save_cfg(out, a)
    torch.manual_seed(a.seed)
    device = pick_device(a.device)
    net = feats.FeatNet(a.feature, a.mode, a.max_kp_train).to(device).train()
    params = net.trainable_parameters()
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=a.wd)
    step, best = 0, -1.0
    last = os.path.join(out, "last.pt")
    if os.path.exists(last):
        ck = torch.load(last, map_location="cpu", weights_only=False)
        net.load_trainable_state(ck["state"])
        opt.load_state_dict(ck["opt"])
        step, best = ck["step"], ck["best"]
    log = JLog(out)
    log(event="start", stage="desc", step=step, n_trainable=sum(p.numel() for p in params), device=str(device))
    if step == 0:
        log(event="val", step=0, **val_desc(net, a, device))          # official descriptor = the baseline gate
    gen = torch.Generator().manual_seed(a.seed)
    it = infinite(dataset(a), a.batch, a.workers)
    t0, acc = time.time(), []
    while step < a.steps:
        batch = next(it)
        for g in opt.param_groups:
            g["lr"] = lr_at(step, a.steps, a.lr, a.warmup)
        opt.zero_grad(set_to_none=True)
        n_ok = 0
        for d in batch:
            if d["mask0"].sum() < 64:
                continue
            x0, x1 = to_x(d["img0"], d["mask0"], a.feature, device), to_x(d["img1"], d["mask1"], a.feature, device)
            with amp_ctx(device, a.amp):
                loss, st = descloss.pair_loss(net, x0, x1, lgtrain.to_torch_mask(d["mask0"], device),
                                              lgtrain.to_torch_mask(d["mask1"], device),
                                              torch.from_numpy(d["H_0to1"]).float().to(device), tau=a.tau, eps=a.eps,
                                              det_weight=a.det_weight, gen=gen)
            if loss is None or not torch.isfinite(loss):
                continue
            (loss / len(batch)).backward()
            acc.append(st)
            n_ok += 1
        if n_ok:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        step += 1
        if step % a.log_every == 0 and acc:
            log(event="train", step=step, lr=opt.param_groups[0]["lr"], s_per_step=(time.time() - t0) / a.log_every,
                **{k: float(np.mean([s[k] for s in acc if k in s])) for k in acc[0]})
            acc, t0 = [], time.time()
        if step % a.val_every == 0 or step == a.steps:
            v = val_desc(net, a, device)
            log(event="val", step=step, **v)
            if v["val_top1"] > best:
                best = v["val_top1"]
                feats.save(os.path.join(out, "best.pt"), net, {"step": step, "val": v})
            torch.save({"state": net.trainable_state(), "opt": opt.state_dict(), "step": step, "best": best}, last + ".tmp")
            os.replace(last + ".tmp", last)
    log(event="done", step=step, best_val_top1=best)


def cmd_valdesc(a):
    device = pick_device(a.device)
    net = feats.load(a.extractor, a.max_kp_train, device)
    print(json.dumps({"extractor": a.extractor, **val_desc(net, a, device, a.val_n)}))


# ---- stage 2 -------------------------------------------------------------------------------------------------------

def _feat_pair(ext, d, n):
    f0 = ext.extract(d["img0"], d["mask0"], n)
    f1 = ext.extract(d["img1"], d["mask1"], n)
    return f0, f1


@torch.no_grad()
def val_lg(lg, ext, a, device, n=None):
    """Synthetic proxy of the protocol on held-out cells: GT-consistent predicted matches, and the share of pairs whose
    MAGSAC homography (3 px) on predicted matches has >= 30 inliers AND maps the query centre within 10 px of the truth
    (an 'answer' that would score)."""
    import cv2
    lg.eval()
    agg = {"correct": 0, "n_pred": 0, "n_gt": 0, "ok": 0, "pairs": 0, "nll": []}
    for d in val_pairs(a)[:n or a.val_n]:
        if d["mask0"].sum() < 64:
            continue
        f0, f1 = _feat_pair(ext, d, a.max_kp_train)
        H = torch.from_numpy(d["H_0to1"]).float().to(device)
        with amp_ctx(device, a.amp):
            _, st = lgtrain.pair_loss(lg, f0, f1, H, lgtrain.to_torch_mask(d["mask0"], device),
                                      lgtrain.to_torch_mask(d["mask1"], device), conf_weight=0.0)
            r = lg({"image0": f0, "image1": f1})
        agg["pairs"] += 1
        for k in ("correct", "n_pred", "n_gt"):
            agg[k] += st[k]
        agg["nll"].append(st["nll_last"])
        m = r["matches"][0].cpu().numpy()
        if len(m) >= 8:
            p0 = f0["keypoints"][0][m[:, 0]].cpu().numpy().astype(np.float64)
            p1 = f1["keypoints"][0][m[:, 1]].cpu().numpy().astype(np.float64)
            cv2.setRNGSeed(0)
            Hh, inl = cv2.findHomography(p0, p1, cv2.USAC_MAGSAC, 3.0, maxIters=10000, confidence=0.9999)
            if Hh is not None and inl is not None and inl.sum() >= 30:
                c = np.array([d["img0"].shape[1] / 2 - 0.5, d["img0"].shape[0] / 2 - 0.5, 1.0])   # query centre
                u, t = Hh @ c, d["H_0to1"] @ c
                agg["ok"] += int(np.hypot(*(u[:2] / u[2] - t[:2] / t[2])) <= 10)
    lg.train()
    P = max(agg["pairs"], 1)
    return {"val_prec": agg["correct"] / max(agg["n_pred"], 1), "val_recall": agg["correct"] / max(agg["n_gt"], 1),
            "val_answer_ok": agg["ok"] / P, "val_nll": float(np.mean(agg["nll"])) if agg["nll"] else 0.0,
            "val_pairs": agg["pairs"]}


def cmd_lg(a):
    tag = "official" if a.extractor in feats.FEATURES or a.extractor == "official" else \
        os.path.basename(os.path.dirname(os.path.abspath(a.extractor)))
    out = a.out or os.path.join(HERE, "runs", f"lg_{a.feature}_{tag}")
    a.out = out
    save_cfg(out, a)
    torch.manual_seed(a.seed)
    device = pick_device(a.device)
    ext = feats.load(a.feature if a.extractor == "official" else a.extractor, a.max_kp_train, device)
    if ext.feature != a.feature:
        raise SystemExit(f"--feature {a.feature} but the extractor checkpoint is {ext.feature}")
    lg = lgtrain.make_lg(a.feature, device=device, flash=False).train()
    opt = torch.optim.AdamW(lg.parameters(), lr=a.lr, weight_decay=a.wd)
    scaler = torch.amp.GradScaler("cuda", enabled=a.amp and device.type == "cuda" and not torch.cuda.is_bf16_supported())
    step, best = 0, -1.0
    last = os.path.join(out, "last.pt")
    if os.path.exists(last):
        ck = torch.load(last, map_location="cpu", weights_only=False)
        lg.load_state_dict(ck["lg"])
        opt.load_state_dict(ck["opt"])
        step, best = ck["step"], ck["best"]
    log = JLog(out)
    log(event="start", stage="lg", step=step, extractor=a.extractor, device=str(device))
    if step == 0:
        log(event="val", step=0, **val_lg(lg, ext, a, device))      # official LG on these descriptors = baseline
    it = infinite(dataset(a), a.batch, a.workers)
    t0, acc = time.time(), []
    while step < a.steps:
        batch = next(it)
        for g in opt.param_groups:
            g["lr"] = lr_at(step, a.steps, a.lr, a.warmup)
        opt.zero_grad(set_to_none=True)
        n_ok = 0
        for d in batch:
            if d["mask0"].sum() < 64:
                continue
            f0, f1 = _feat_pair(ext, d, a.max_kp_train)
            if f0["keypoints"].shape[1] < 8 or f1["keypoints"].shape[1] < 8:
                continue
            H = torch.from_numpy(d["H_0to1"]).float().to(device)
            with amp_ctx(device, a.amp):
                loss, st = lgtrain.pair_loss(lg, f0, f1, H, lgtrain.to_torch_mask(d["mask0"], device),
                                             lgtrain.to_torch_mask(d["mask1"], device), conf_weight=a.conf_weight)
            if not torch.isfinite(loss):
                continue
            scaler.scale(loss / len(batch)).backward()
            acc.append(st)
            n_ok += 1
        if n_ok:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(lg.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        step += 1
        if step % a.log_every == 0 and acc:
            log(event="train", step=step, lr=opt.param_groups[0]["lr"], s_per_step=(time.time() - t0) / a.log_every,
                **{k: float(np.mean([s[k] for s in acc])) for k in acc[0]})
            acc, t0 = [], time.time()
        if step % a.val_every == 0 or step == a.steps:
            v = val_lg(lg, ext, a, device)
            log(event="val", step=step, **v)
            if v["val_answer_ok"] + 1e-3 * v["val_prec"] > best:
                best = v["val_answer_ok"] + 1e-3 * v["val_prec"]
                torch.save({"lg": lg.state_dict(), "feature": a.feature, "extractor": a.extractor, "step": step,
                            "val": v}, os.path.join(out, "best.pt"))
            torch.save({"lg": lg.state_dict(), "opt": opt.state_dict(), "step": step, "best": best}, last + ".tmp")
            os.replace(last + ".tmp", last)
    log(event="done", step=step, best=best)


# ---- CLI -----------------------------------------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("sites")
    b.add_argument("--out", default=os.path.join(HERE, "runs", "sites"))
    b.add_argument("--buffer-m", type=float, default=1000.0,
                   help="min distance between any training render and any query footprint")
    b.add_argument("--check", type=int, default=200, help="samples drawn to verify exclusion / coverage (0: skip)")

    def common(p, lr, steps):
        p.add_argument("--sites", default=os.path.join(HERE, "runs", "sites"))
        p.add_argument("--epoch-len", type=int, default=10000)
        p.add_argument("--margins", default=",".join(sites.DEFAULT_MARGINS), help="crop configs sampled in training")
        p.add_argument("--upsamples", default=",".join(map(str, sites.DEFAULT_UPSAMPLES)))
        p.add_argument("--out")
        p.add_argument("--steps", type=int, default=steps)
        p.add_argument("--batch", type=int, default=8)
        p.add_argument("--lr", type=float, default=lr)
        p.add_argument("--wd", type=float, default=1e-4)
        p.add_argument("--warmup", type=int, default=500)
        p.add_argument("--workers", type=int, default=6)
        p.add_argument("--p-visible", type=float, default=0.15)
        p.add_argument("--translator", help="optional TorchScript satellite->thermal model")
        p.add_argument("--max-kp-train", type=int, default=1024)
        p.add_argument("--val-every", type=int, default=1000)
        p.add_argument("--val-n", type=int, default=300)
        p.add_argument("--log-every", type=int, default=50)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--device", default="auto")
        p.add_argument("--no-amp", dest="amp", action="store_false")

    d = sub.add_parser("desc")
    common(d, 1e-4, 20000)
    d.add_argument("--feature", choices=("disk", "aliked"), required=True)
    d.add_argument("--mode", choices=("adapter", "full"), default="adapter")
    d.add_argument("--tau", type=float, default=0.05)
    d.add_argument("--eps", type=float, default=4.0)
    d.add_argument("--det-weight", type=float, default=1.0)

    v = sub.add_parser("valdesc")
    common(v, 0, 0)
    v.add_argument("--extractor", required=True)
    v.add_argument("--tau", type=float, default=0.05)
    v.add_argument("--eps", type=float, default=4.0)

    g = sub.add_parser("lg")
    common(g, 5e-5, 30000)
    g.add_argument("--feature", choices=feats.FEATURES, required=True)
    g.add_argument("--extractor", default="official", help="stage-1 checkpoint, or 'official'")
    g.add_argument("--conf-weight", type=float, default=1.0)

    a = ap.parse_args(argv)
    if a.cmd == "sites":
        sites.build_sites(a.out, a.buffer_m)
        if a.check:
            sites.check(a.out, a.check)
    elif a.cmd == "desc":
        cmd_desc(a)
    elif a.cmd == "valdesc":
        cmd_valdesc(a)
    elif a.cmd == "lg":
        cmd_lg(a)


if __name__ == "__main__":
    main()
