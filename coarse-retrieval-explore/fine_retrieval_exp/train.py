#!/usr/bin/env python3
"""Two-stage MINIMA-style cross-modal training of DISK / ALIKED / SIFT + LightGlue on Cartosat pairs (README.md).

  python train.py sites [--buffer-m 1000] [--check 200]   exclusion zone, camera model (180 tune frames' metadata),
                                                          then draws samples and asserts none contains a query GT
  python train.py bank --n 120000 [--mirror DRIVE_DIR]    pre-render training pairs on every vCPU (resumable shards)
  python train.py desc --feature disk --mode adapter       stage 1: descriptor (detector frozen)
  python train.py lg   --feature disk --extractor runs/desc_disk_adapter/best.pt
                                                          stage 2: LightGlue on frozen descriptors
  python train.py lg   --feature sift --extractor official   SIFT: stage 2 only
  python train.py valdesc --extractor <ckpt|disk|aliked>  synthetic gate for any extractor

Pairs are simulated on the fly (fre.camsim): a drone camera at a random altitude / attitude over the satellite map,
thermal synthesis on the raw frame, the production query preparation and matching geometry, and a production-rendered
satellite crop at the matching GSD, with the exact homography. Training positions avoid every query footprint.

Hardware-adaptive (fre.autotune): precision, TF32, loader workers and the micro-batch (largest padded pixel budget whose
real forward+backward fits ~85 % of VRAM) are chosen for the GPU the run lands on; the optimiser batch follows from
that budget. A stage trains for a fixed number of pairs seen (--samples), with the LR scaled by sqrt(batch / 8) and
warmup / cosine / validation positions in samples, so an H100 and an A100 run the same schedule, the H100 sooner.

Every run writes <out>/config.json (+ "hw" / "schedule" in log.jsonl), <out>/log.jsonl, <out>/last.pt (resume: rerun
the same command, also on a different GPU: it continues at the same sample count) and <out>/best.pt (best validation).
Validation pairs come from held-out map cells only (never from drone frames).
Seeds are fixed (--seed); pairs are a deterministic function of (seed, epoch, index) (bank: of the shard order).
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

from fre import autotune, bank, descloss, feats, lgtrain, sites, thermal  # noqa: E402


# ---- helpers -------------------------------------------------------------------------------------------------------

def pick_device(d):
    if d == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(d)


def to_x(img, mask, feature, device):
    from matchers import fill_invalid
    x = torch.from_numpy(fill_invalid(img, mask, 1)).float().to(device)[None, None]
    return x.repeat(1, 3, 1, 1) if feature != "sift" else x


def collate(batch):
    return batch


def batches(a, batch, workers, start_seen=0):
    """Endless stream of training batches (lists of pair dicts): from the bank if --bank, else rendered on the fly.
    Starts at the pass containing `start_seen` (a resume restarts that pass from its beginning, in its own order)."""
    from torch.utils.data import DataLoader
    ds = bank.BankDataset(a.bank, a.seed) if a.bank else dataset(a)
    n = len(ds)
    ep = start_seen // max(n, 1)
    while True:
        ds.epoch = ep
        dl = DataLoader(ds, batch_size=batch, shuffle=False, num_workers=workers, collate_fn=collate, drop_last=True,
                        persistent_workers=False, prefetch_factor=4 if workers > 0 else None)
        for b in dl:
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
        diff = {k: (old.get(k), v) for k, v in cfg.items() if old.get(k) != v and k not in ("steps", "workers", "samples", "batch", "pixel_budget", "milestones", "no_milestone_eval",
                                                                         "probe_samples", "val_every_samples")}
        if diff:
            raise SystemExit(f"{p} exists with different settings {diff}; use a new --out")
    json.dump(cfg, open(p, "w"), indent=1)


def amp_ctx(device, enabled):
    dt = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    return torch.autocast(device.type, dtype=dt, enabled=enabled and device.type == "cuda")


def x3(img, mask, feature, device):
    """(C,h,w) float tensor on device, invalid pixels filled like production."""
    from matchers import fill_invalid
    x = torch.from_numpy(fill_invalid(img, mask, 1)).float().to(device, non_blocking=True)[None]
    return x.repeat(3, 1, 1) if feature != "sift" else x


def pair_px(d):
    return d["img0"].size + d["img1"].size


def jitter_query(x, gen):
    """Cheap per-pair photometric jitter on the GPU (gamma, gain, noise) for the thermal-side image, so repeated bank
    passes do not show the exact same pixels."""
    g = float(torch.empty(1).uniform_(0.8, 1.25, generator=gen))
    k = float(torch.empty(1).uniform_(0.9, 1.1, generator=gen))
    sd = float(torch.empty(1).uniform_(0.0, 0.02, generator=gen))
    return (x.clamp(0, 1) ** g * k + sd * torch.randn_like(x)).clamp(0, 1)


class Probe:
    """Throughput / utilisation accounting: samples/s, loader-wait share, mean GPU utilisation."""

    def __init__(self):
        self.gpu = autotune.GpuMeter()
        self.reset()

    def reset(self):
        self.t0, self.wait, self.n = time.time(), 0.0, 0

    def report(self, remaining):
        dt = max(time.time() - self.t0, 1e-9)
        r = {"samples_per_s": self.n / dt, "loader_wait_share": self.wait / dt, "gpu_util": self.gpu.mean(),
             "eta_h": remaining / max(self.n / dt, 1e-9) / 3600}
        self.reset()
        return r


def plan_batches(a, hw, step_fn, mean_px, max_px, log):
    """-> (optimiser batch B in pairs, micro-batch pixel budget). --batch > 0 fixes B (budget: one forward for the
    whole batch unless --pixel-budget); --batch 0 probes the GPU."""
    if a.batch > 0:
        return a.batch, (a.pixel_budget or float("inf")), []
    b, trace = autotune.probe_batch(step_fn, log=log)
    budget = b * max_px
    B = int(min(1024, max(8, round(budget / max(mean_px, 1.0)))))
    return B, budget, trace


def train_stage(a, out, kind, model, params, stage_fn, val_fn, save_best, sample_pairs, log):
    """Shared training loop for both stages. stage_fn(items, gen) -> (loss sum over the pairs, list of stats) or
    (None, []); val_fn() -> dict with the selection key in "_score"; save_best(step_info)."""
    device = model_device(model)
    hw = autotune.hardware()
    tcfg = autotune.configure_torch(hw)
    use_scaler = a.amp and device.type == "cuda" and not hw["bf16"]
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    workers = a.workers if a.workers >= 0 else autotune.loader_workers(hw)
    px = [pair_px(d) for d in sample_pairs] or [1]
    mean_px = float(a.mean_pair_px or np.mean(px))
    big = max(sample_pairs, key=pair_px)

    def probe_fn(b):
        with amp_ctx(device, a.amp):
            loss, _ = stage_fn([big] * b, torch.Generator().manual_seed(0))
        if loss is not None:
            loss.backward()
        for p in params:
            p.grad = None

    milestones = [float(x) for x in a.milestones.split(",") if x] if a.milestones else []
    B, budget, trace = plan_batches(a, hw, probe_fn, mean_px, pair_px(big), log=lambda m: log(event="autotune", msg=m))
    samples = a.samples or a.steps * B
    sched = autotune.Schedule(samples, B, a.lr, base_batch=8, warmup_frac=a.warmup_frac,
                              val_every_samples=a.val_every_samples or max(B, a.val_every * B))
    opt = torch.optim.AdamW(params, lr=sched.lr(0), weight_decay=a.wd)
    seen, best = 0, -1.0
    last = os.path.join(out, "last.pt")
    if os.path.exists(last):
        ck = torch.load(last, map_location="cpu", weights_only=False)
        model.load_trainable(ck["state"])
        try:
            opt.load_state_dict(ck["opt"])
        except ValueError:
            log(event="warn", msg="optimiser state not restored (parameter set changed)")
        seen, best = ck.get("seen", ck.get("step", 0) * 8), ck["best"]
    log(event="start", stage=kind, seen=seen, hw=hw, torch_cfg=tcfg, schedule=sched.as_dict(), loader_workers=workers,
        pixel_budget=None if budget == float("inf") else budget, probe=trace, mean_pair_px=mean_px,
        n_trainable=sum(p.numel() for p in params), bank=a.bank)
    if seen == 0:
        v = val_fn()
        log(event="val", seen=0, **{k: x for k, x in v.items() if k != "_score"})   # untrained = the baseline gate
    gen = torch.Generator().manual_seed(a.seed + seen)
    it = batches(a, B, workers, seen)
    pr, acc, probed, step = Probe(), [], False, 0
    while seen < sched.samples:
        tw = time.time()
        batch = next(it)
        pr.wait += time.time() - tw
        for g in opt.param_groups:
            g["lr"] = sched.lr(seen)
        opt.zero_grad(set_to_none=True)
        groups = descloss.micro_batches(batch, pair_px, budget)
        n_ok = 0
        for grp in groups:
            items = [batch[i] for i in grp if batch[i]["mask0"].sum() >= 64]
            if not items:
                continue
            with amp_ctx(device, a.amp):
                loss, st = stage_fn(items, gen)
            if loss is None or not torch.isfinite(loss):
                continue
            scaler.scale(loss / len(batch)).backward()
            acc += st
            n_ok += len(st)
        if n_ok:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
        before = seen
        seen += len(batch)
        step += 1
        pr.n += len(batch)
        pr.gpu.tick()
        if not probed and seen >= a.probe_samples:
            probed = True
            log(event="probe", seen=seen, **pr.report(sched.samples - seen))
        elif step % a.log_every == 0 and acc:
            log(event="train", seen=seen, lr=opt.param_groups[0]["lr"], **pr.report(sched.samples - seen),
                **{k: float(np.mean([x[k] for x in acc if k in x])) for k in acc[0]})
            acc = []
        if sched.crossed_val(before, seen):
            v = val_fn()
            log(event="val", seen=seen, **{k: x for k, x in v.items() if k != "_score"})
            if v["_score"] > best:
                best = v["_score"]
                save_best({"seen": seen, "val": {k: x for k, x in v.items() if k != "_score"}})
            torch.save({"state": model.trainable_state_any(), "opt": opt.state_dict(), "seen": seen, "best": best},
                       last + ".tmp")
            os.replace(last + ".tmp", last)
        for m in milestones:                      # preliminary results midway: checkpoint + background evaluation
            ck = os.path.join(out, f"ckpt_p{round(m * 100)}.pt")
            if seen >= m * sched.samples and not os.path.exists(ck):
                v = val_fn()
                vv = {k: x for k, x in v.items() if k != "_score"}
                save_best({"seen": seen, "val": vv, "milestone": m}, ck + ".tmp")
                os.replace(ck + ".tmp", ck)
                log(event="milestone", seen=seen, fraction=m, ckpt=ck, **vv)
                spawn_milestone_eval(a, kind, ck, round(m * 100), log)
    log(event="done", seen=seen, best=best)


def spawn_milestone_eval(a, kind, ck, pct, log):
    """milestone_eval.py in the background (training does not wait); its log goes next to the run on Drive."""
    import subprocess
    if a.no_milestone_eval:
        return
    cmd = [sys.executable, os.path.join(HERE, "milestone_eval.py"), "--kind", kind, "--ckpt", ck, "--pct", str(pct)]
    if kind == "lg":
        cmd += ["--extractor", a.extractor]
    lf = open(os.path.join(os.path.dirname(ck), f"milestone_p{pct}.log"), "a")
    subprocess.Popen(cmd, cwd=HERE, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
    log(event="milestone_eval_started", pct=pct, cmd=" ".join(cmd))


def model_device(m):
    return next(iter(m.parameters_any())).device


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


class _Net:
    """Adapter giving train_stage one interface over FeatNet (stage 1) and LightGlue (stage 2)."""

    def __init__(self, m, kind):
        self.m, self.kind = m, kind

    def parameters_any(self):
        return self.m.parameters()

    def trainable_state_any(self):
        return self.m.trainable_state() if self.kind == "desc" else self.m.state_dict()

    def load_trainable(self, sd):
        if self.kind == "desc":
            self.m.load_trainable_state(sd)
        else:
            self.m.load_state_dict(sd)


def cmd_desc(a):
    out = a.out or os.path.join(HERE, "runs", f"desc_{a.feature}_{a.mode}")
    a.out = out
    save_cfg(out, a)
    torch.manual_seed(a.seed)
    device = pick_device(a.device)
    net = feats.FeatNet(a.feature, a.mode, a.max_kp_train).to(device).train()
    params = net.trainable_parameters()
    log = JLog(out)
    vp = val_pairs(a)

    def stage_fn(items, gen):
        xs0 = [x3(d["img0"], d["mask0"], a.feature, device) for d in items]
        if a.bank and a.jitter:
            xs0 = [jitter_query(x, gen) for x in xs0]
        xs1 = [x3(d["img1"], d["mask1"], a.feature, device) for d in items]
        s0, t0 = descloss.dense_batch(net, xs0)
        s1, t1 = descloss.dense_batch(net, xs1)
        total, stats = None, []
        for i, d in enumerate(items):
            loss, st = descloss.pair_loss_dense(net, s0[i], s1[i], t0[i], t1[i],
                                                lgtrain.to_torch_mask(d["mask0"], device),
                                                lgtrain.to_torch_mask(d["mask1"], device),
                                                torch.from_numpy(np.asarray(d["H_0to1"])).float().to(device),
                                                tau=a.tau, eps=a.eps, det_weight=a.det_weight, gen=gen)
            if loss is None or not torch.isfinite(loss):
                continue
            total = loss if total is None else total + loss
            stats.append(st)
        return total, stats

    def val_fn():
        v = val_desc(net, a, device)
        return {**v, "_score": v["val_top1"]}

    def save_best(info, path=None):
        feats.save(path or os.path.join(out, "best.pt"), net, {"step": info["seen"], **info})

    train_stage(a, out, "desc", _Net(net, "desc"), params, stage_fn, val_fn, save_best, vp, log)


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
    params = list(lg.parameters())
    log = JLog(out)
    vp = val_pairs(a)

    def stage_fn(items, gen):
        imgs0 = [d["img0"] for d in items]
        if a.bank and a.jitter:
            imgs0 = [jitter_query(torch.from_numpy(np.asarray(im, np.float32)), gen).numpy() for im in imgs0]
        f0s = ext.extract_batch(imgs0, [d["mask0"] for d in items], a.max_kp_train)
        f1s = ext.extract_batch([d["img1"] for d in items], [d["mask1"] for d in items], a.max_kp_train)
        keep = [i for i in range(len(items)) if f0s[i]["keypoints"].shape[1] >= 8 and f1s[i]["keypoints"].shape[1] >= 8]
        if not keep:
            return None, []
        Hs = [torch.from_numpy(np.asarray(items[i]["H_0to1"])).float().to(device) for i in keep]
        return lgtrain.pair_losses_batched(lg, [f0s[i] for i in keep], [f1s[i] for i in keep], Hs,
                                           [lgtrain.to_torch_mask(items[i]["mask0"], device) for i in keep],
                                           [lgtrain.to_torch_mask(items[i]["mask1"], device) for i in keep],
                                           conf_weight=a.conf_weight)

    def val_fn():
        v = val_lg(lg, ext, a, device)
        return {**v, "_score": v["val_answer_ok"] + 1e-3 * v["val_prec"]}

    def save_best(info, path=None):
        torch.save({"lg": lg.state_dict(), "feature": a.feature, "extractor": a.extractor, "step": info["seen"],
                    **info}, path or os.path.join(out, "best.pt"))

    train_stage(a, out, "lg", _Net(lg, "lg"), params, stage_fn, val_fn, save_best, vp, log)


def cmd_bank(a):
    sim_kw = dict(p_visible=a.p_visible, margins=a.margins.split(","),
                  upsamples=[float(x) for x in a.upsamples.split(",")], translator_path=a.translator)
    part = tuple(int(x) for x in a.part.split("/"))
    bank.build(a.sites, a.out, a.n, sim_kw, seed=a.seed, shard=a.shard, workers=a.workers or None, mirror=a.mirror,
               part=part)
    js = bank.summary(a.out)
    print(json.dumps(js))
    json.dump(js, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    if a.mirror:
        json.dump(js, open(os.path.join(a.mirror, "summary.json"), "w"), indent=1)


# ---- CLI -----------------------------------------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("sites")
    b.add_argument("--out", default=os.path.join(HERE, "runs", "sites"))
    b.add_argument("--buffer-m", type=float, default=1000.0,
                   help="min distance between any training render and any query footprint")
    b.add_argument("--check", type=int, default=200, help="samples drawn to verify exclusion / coverage (0: skip)")
    b.add_argument("--alt-range", default="100,2500", help="simulated altitude range (m), log-uniform")
    b.add_argument("--high-range", default="1200,2500", help="oversampled altitude band (m)")
    b.add_argument("--p-high", type=float, default=0.35, help="share of pairs drawn uniformly from --high-range")

    k = sub.add_parser("bank")
    k.add_argument("--sites", default=os.path.join(HERE, "runs", "sites"))
    k.add_argument("--out", default=os.path.join(HERE, "runs", "bank"))
    k.add_argument("--mirror", help="copy each finished shard here (Drive); restored from here on a new runtime")
    k.add_argument("--n", type=int, default=120_000)
    k.add_argument("--shard", type=int, default=1000)
    k.add_argument("--workers", type=int, default=0, help="render processes (0: every vCPU)")
    k.add_argument("--part", default="0/1", help="i/m: render only shards k %% m == i (several runtimes, one bank)")
    k.add_argument("--seed", type=int, default=0)
    k.add_argument("--p-visible", type=float, default=0.15)
    k.add_argument("--margins", default=",".join(sites.DEFAULT_MARGINS))
    k.add_argument("--upsamples", default=",".join(map(str, sites.DEFAULT_UPSAMPLES)))
    k.add_argument("--translator", help="optional TorchScript satellite->thermal model")

    def common(p, lr, steps, samples=0):
        p.add_argument("--sites", default=os.path.join(HERE, "runs", "sites"))
        p.add_argument("--epoch-len", type=int, default=10000)
        p.add_argument("--margins", default=",".join(sites.DEFAULT_MARGINS), help="crop configs sampled in training")
        p.add_argument("--upsamples", default=",".join(map(str, sites.DEFAULT_UPSAMPLES)))
        p.add_argument("--out")
        p.add_argument("--bank", help="pre-rendered pair bank (train.py bank); default: render pairs on the fly")
        p.add_argument("--samples", type=int, default=samples,
                       help="pairs seen in this stage (0: --steps x batch); the schedule is in samples")
        p.add_argument("--steps", type=int, default=steps, help="only used when --samples 0")
        p.add_argument("--batch", type=int, default=0, help="pairs per optimiser step; 0 = from the GPU probe")
        p.add_argument("--pixel-budget", type=float, default=0, help="padded px per forward (0: probe / unlimited)")
        p.add_argument("--mean-pair-px", type=float, default=0, help="override the mean pair size used by the probe")
        p.add_argument("--lr", type=float, default=lr, help="LR at batch 8; scaled by sqrt(batch / 8)")
        p.add_argument("--wd", type=float, default=1e-4)
        p.add_argument("--warmup-frac", type=float, default=0.04, help="warmup share of the sample budget")
        p.add_argument("--val-every-samples", type=int, default=50_000)
        p.add_argument("--probe-samples", type=int, default=2000, help="log a throughput probe after this many pairs")
        p.add_argument("--no-jitter", dest="jitter", action="store_false", help="no GPU photometric jitter (bank)")
        p.add_argument("--milestones", default="0.333,0.667,1.0",
                       help="fractions of the sample budget: save ckpt_p<pct>.pt and evaluate it in the background")
        p.add_argument("--no-milestone-eval", action="store_true", help="save milestone checkpoints only")
        p.add_argument("--workers", type=int, default=-1, help="DataLoader workers (-1: from the hardware)")
        p.add_argument("--p-visible", type=float, default=0.15)
        p.add_argument("--translator", help="optional TorchScript satellite->thermal model")
        p.add_argument("--max-kp-train", type=int, default=1024)
        p.add_argument("--val-every", type=int, default=1000)
        p.add_argument("--val-n", type=int, default=300)
        p.add_argument("--log-every", type=int, default=50)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--device", default="auto")
        p.add_argument("--no-amp", dest="amp", action="store_false")

    vp = sub.add_parser("valpairs", help="render + cache the held-out-cell validation pairs (CPU)")
    common(vp, 0, 0, samples=0)

    d = sub.add_parser("desc")
    common(d, 1e-4, 20000, samples=1_600_000)
    d.add_argument("--feature", choices=("disk", "aliked"), required=True)
    d.add_argument("--mode", choices=("adapter", "full"), default="adapter")
    d.add_argument("--tau", type=float, default=0.05)
    d.add_argument("--eps", type=float, default=4.0)
    d.add_argument("--det-weight", type=float, default=1.0)

    v = sub.add_parser("valdesc")
    common(v, 0, 0, samples=0)
    v.add_argument("--extractor", required=True)
    v.add_argument("--tau", type=float, default=0.05)
    v.add_argument("--eps", type=float, default=4.0)

    g = sub.add_parser("lg")
    common(g, 5e-5, 30000, samples=2_400_000)
    g.add_argument("--feature", choices=feats.FEATURES, required=True)
    g.add_argument("--extractor", default="official", help="stage-1 checkpoint, or 'official'")
    g.add_argument("--conf-weight", type=float, default=1.0)

    a = ap.parse_args(argv)
    if a.cmd == "sites":
        f2 = lambda t: tuple(float(x) for x in t.split(","))          # noqa: E731
        sites.build_sites(a.out, a.buffer_m, f2(a.alt_range), f2(a.high_range), a.p_high)
        if a.check:
            sites.check(a.out, a.check)
    elif a.cmd == "bank":
        cmd_bank(a)
    elif a.cmd == "valpairs":
        print(json.dumps({"val_pairs": len(val_pairs(a)), "sites": a.sites, "n": a.val_n}))
    elif a.cmd == "desc":
        cmd_desc(a)
    elif a.cmd == "valdesc":
        cmd_valdesc(a)
    elif a.cmd == "lg":
        cmd_lg(a)


if __name__ == "__main__":
    main()
