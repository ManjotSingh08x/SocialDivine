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

from fre import autotune, bank, camsim, descloss, feats, lgtrain, sites, thermal  # noqa: E402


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
    """Append-and-close per line: Drive mounts through rclone upload a file only when it is closed."""

    def __init__(self, out):
        self.path = os.path.join(out, "log.jsonl")

    def __call__(self, **kw):
        kw["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
        line = json.dumps(kw, default=str)
        print(line, flush=True)
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        with open(self.path, "a") as f:
            f.write(line + "\n")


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
        legacy_defaults = {
            "crop_shift_frac": 0.125, "wide_meta_err": False, "p_neg": 0.0,
            "subpixel": False, "zero_pad": False, "thermal_aug_v2": False,
            "disk_weights": "depth",
        }
        diff = {k: (old.get(k), v) for k, v in cfg.items()
                if old.get(k) != v
                and not (k not in old and k in legacy_defaults and v == legacy_defaults[k])
                and k not in ("steps", "workers", "samples", "batch", "pixel_budget", "milestones", "no_milestone_eval", "ckpt_every",
                              "bank", "out", "sites", "device",
                              "probe_samples", "val_every_samples", "flash")}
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


def crop_pair(d, size, rng, shift_frac=0.125):
    """Training window: a random <= size x size window of the query and a window of the same size in the crop,
    centred (with +-size*shift_frac jitter) on where the query window's centre lands under the exact homography; H_0to1
    is re-expressed between the two windows (H' = T1 H T0^-1). Cuts the per-pair compute ~3x (DISK runs on both images
    at full resolution) while keeping exact correspondences and the hard negatives around them."""
    h0, w0 = d["img0"].shape
    h1, w1 = d["img1"].shape
    s0h, s0w, s1h, s1w = min(size, h0), min(size, w0), min(size, h1), min(size, w1)
    y0, x0 = int(rng.integers(0, h0 - s0h + 1)), int(rng.integers(0, w0 - s0w + 1))
    H = np.asarray(d["H_0to1"], np.float64)
    c = H @ np.array([x0 + s0w / 2 - 0.5, y0 + s0h / 2 - 0.5, 1.0])
    j = max(0, int(round(size * shift_frac)))
    x1 = int(np.clip(round(c[0] / c[2] - s1w / 2 + int(rng.integers(-j, j + 1))), 0, w1 - s1w))
    y1 = int(np.clip(round(c[1] / c[2] - s1h / 2 + int(rng.integers(-j, j + 1))), 0, h1 - s1h))
    T0 = np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], np.float64)
    T1 = np.array([[1, 0, -x1], [0, 1, -y1], [0, 0, 1]], np.float64)
    Hc = T1 @ H @ np.linalg.inv(T0)
    return {**d, "img0": d["img0"][y0:y0 + s0h, x0:x0 + s0w], "mask0": d["mask0"][y0:y0 + s0h, x0:x0 + s0w],
            "img1": d["img1"][y1:y1 + s1h, x1:x1 + s1w], "mask1": d["mask1"][y1:y1 + s1h, x1:x1 + s1w],
            "H_0to1": Hc / Hc[2, 2]}


def pair_px(d):
    return d["img0"].size + d["img1"].size


def jitter_query(x, gen):
    """Cheap per-pair photometric jitter on the GPU (gamma, gain, noise) for the thermal-side image, so repeated bank
    passes do not show the exact same pixels."""
    g = float(torch.empty(1).uniform_(0.8, 1.25, generator=gen))
    k = float(torch.empty(1).uniform_(0.9, 1.1, generator=gen))
    sd = float(torch.empty(1).uniform_(0.0, 0.02, generator=gen))
    return (x.clamp(0, 1) ** g * k + sd * torch.randn_like(x)).clamp(0, 1)


def jitter_query_v2(x, mask, gen):
    """Edge-preserving thermal-domain photometric jitter on GPU (pure PyTorch):
    - polarity flip (p=0.25)
    - 3-band piecewise linear tone remap over 4 sorted x-knots [0, k1, k2, 1] and 4 y-knots (50% monotone / 50% non-monotone)
    - contrast scaling around valid mean (c ~ U(0.60, 1.15))
    - microbolometer fixed-pattern row/col banding (a ~ U(0, 0.025))
    - additive Gaussian noise (sd ~ U(0, 0.025))
    - optional gentle 3x3 average blur (p=0.30, blend w ~ U(0.3, 0.8))
    - 2nd-98th percentile re-stretch over valid pixels to [0, 1]."""
    import torch.nn.functional as F

    x = x.float()
    dev, dt = x.device, x.dtype
    valid = mask.to(device=dev, dtype=torch.bool) & torch.isfinite(x)
    has_valid = bool(valid.any())
    if not valid.all():
        fill_v = x[valid].mean() if has_valid else x.new_tensor(0.5)
        x = torch.where(valid, x, fill_v)
    x = x.clamp(0.0, 1.0)
    gdev = gen.device if gen is not None else torch.device("cpu")

    def _u(lo, hi):
        return float(torch.empty(1, device=gdev).uniform_(lo, hi, generator=gen))

    # 1. Global polarity flip (p = 0.25)
    if _u(0.0, 1.0) < 0.25:
        x = 1.0 - x

    # 2. Edge-preserving 3-band piecewise linear tone remap
    k1 = _u(0.25, 0.45)
    k2 = _u(0.55, 0.75)
    yk = torch.empty(4, device=gdev).uniform_(0.0, 1.0, generator=gen)
    if _u(0.0, 1.0) < 0.50:
        yk, _ = torch.sort(yk)
    y0, y1, y2, y3 = (float(v) for v in yk)
    s0 = y0 + (y1 - y0) * (x / max(k1, 1e-6))
    s1 = y1 + (y2 - y1) * ((x - k1) / max(k2 - k1, 1e-6))
    s2 = y2 + (y3 - y2) * ((x - k2) / max(1.0 - k2, 1e-6))
    x = torch.where(x < k1, s0, torch.where(x < k2, s1, s2))

    # 3. Contrast scaling around valid mean
    mu = x[valid].mean() if has_valid else x.mean()
    c = _u(0.60, 1.15)
    x = mu + c * (x - mu)

    # 4. Microbolometer fixed-pattern row/col banding
    a = _u(0.0, 0.025)
    if a > 0.0:
        H, W = x.shape
        row_pat = torch.randn((H, 1), generator=gen, device=gdev).to(device=dev, dtype=dt)
        col_pat = torch.randn((1, W), generator=gen, device=gdev).to(device=dev, dtype=dt)
        x = x + a * (row_pat + col_pat)

    # 5. Additive Gaussian noise
    sd = _u(0.0, 0.025)
    if sd > 0.0:
        x = x + sd * torch.randn_like(x)

    # 6. Gentle 3x3 average blur (p = 0.30)
    if _u(0.0, 1.0) < 0.30:
        w = _u(0.3, 0.8)
        xb = F.avg_pool2d(F.pad(x[None, None], (1, 1, 1, 1), mode="replicate"), kernel_size=3, stride=1)[0, 0]
        x = (1.0 - w) * x + w * xb

    # 7. Re-stretch valid pixels using 2nd-98th percentile to [0, 1]
    vals = x[valid] if has_valid else x.reshape(-1)
    if vals.numel() > 0:
        q = torch.quantile(vals.float(), torch.tensor([0.02, 0.98], device=dev, dtype=torch.float32))
        lo, hi = q[0].to(dt), q[1].to(dt)
        if float(hi - lo) >= 1e-5:
            x = (x - lo) / (hi - lo)
    return x.clamp(0.0, 1.0)


def gpu_query(img, mask, gen, device, v2=False):
    """jitter_query (or jitter_query_v2 when v2=True) + production fill (invalid pixels <- mean of the valid ones,
    matchers.fill_invalid) on the device, in that order, as the CPU path did. -> filled (H,W) float tensor for
    feats.extract_batch."""
    x = torch.from_numpy(np.asarray(img, np.float32)).to(device, non_blocking=True)
    m = torch.from_numpy(np.ascontiguousarray(mask)).to(device) & torch.isfinite(x)
    x = jitter_query_v2(x, m, gen) if v2 else jitter_query(x, gen)
    fill = x[m].mean() if m.any() else x.new_tensor(0.0)
    return torch.where(m, x, fill)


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
    crng = np.random.default_rng(a.seed + 7)
    prep = (lambda d: crop_pair(d, a.crop, crng, shift_frac=a.crop_shift_frac)) if a.crop else (lambda d: d)
    sample_pairs = [prep(d) for d in sample_pairs]      # the probe / batch plan see the training-time pair size
    px = [pair_px(d) for d in sample_pairs] or [1]
    mean_px = float(a.mean_pair_px or np.mean(px))
    big = max(sample_pairs, key=pair_px)

    def probe_fn(b):
        with amp_ctx(device, a.amp):
            loss, _ = stage_fn([big] * b, torch.Generator().manual_seed(0))
        if loss is None:                       # no backward would run -> peak memory would be meaningless
            raise RuntimeError("probe pair produced no loss (too few keypoints)")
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
    claim_run(out, lambda **kw: log(**kw))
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
        batch = [prep(d) for d in next(it)]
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
            try:
                with amp_ctx(device, a.amp):
                    loss, st = stage_fn(items, gen)
                if loss is None or not torch.isfinite(loss):
                    continue
                scaler.scale(loss / len(batch)).backward()
            except torch.OutOfMemoryError:
                # the GPU is shared (sweep workers, other jobs): back off instead of dying
                loss = st = None
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                if budget != float("inf"):
                    budget = max(budget / 2, float(max(pair_px(d) for d in items)))
                log(event="oom_backoff", seen=seen, pixel_budget=budget)
                n_ok = 0
                break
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
        if a.ckpt_every and int(seen / (a.ckpt_every * sched.samples)) > int(before / (a.ckpt_every * sched.samples)):
            # resumable checkpoint every ckpt_every of the budget (overwrites), pushed off-machine at once, so the run
            # can continue on another machine from the latest increment
            torch.save({"state": model.trainable_state_any(), "opt": opt.state_dict(), "seen": seen, "best": best},
                       last + ".tmp")
            os.replace(last + ".tmp", last)
            log(event="checkpoint", seen=seen, fraction=round(seen / sched.samples, 3))
            sync_run(out, log)
        for m in milestones:                      # preliminary results midway: checkpoint + background evaluation
            ck = os.path.join(out, f"ckpt_p{round(m * 100)}.pt")
            if seen >= m * sched.samples and not os.path.exists(ck):
                v = val_fn()
                vv = {k: x for k, x in v.items() if k != "_score"}
                save_best({"seen": seen, "val": vv, "milestone": m}, ck + ".tmp")
                os.replace(ck + ".tmp", ck)
                log(event="milestone", seen=seen, fraction=m, ckpt=ck, **vv)
                spawn_milestone_eval(a, kind, ck, round(m * 100), log)
                sync_run(out, log)
    log(event="done", seen=seen, best=best)
    sync_run(out, log)


def sync_run(out, log):
    """Copy the run folder off-machine (config, log, last.pt, best.pt, milestone ckpts) with FRE_SYNC_CMD, e.g.
    'rclone copy {dir} gdrive:socialdivine/fre/live/{name}' ({dir} = run folder, {name} = its name). Background, so
    training never waits on the network; a slow previous copy is simply overtaken by the next."""
    cmd = os.environ.get("FRE_SYNC_CMD")
    if not cmd:
        return
    import shlex
    import subprocess
    c = cmd.format(dir=shlex.quote(out), name=shlex.quote(os.path.basename(out.rstrip("/"))))
    subprocess.Popen(c, shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)


def spawn_milestone_eval(a, kind, ck, pct, log):
    """milestone_eval.py in the background (training does not wait); its log goes next to the run on Drive."""
    import subprocess
    if a.no_milestone_eval:
        return
    cmd = [sys.executable, os.path.join(HERE, "milestone_eval.py"), "--kind", kind, "--ckpt", ck, "--pct", str(pct)]
    if kind == "lg":
        cmd += ["--extractor", a.extractor]
        if getattr(a, "subpixel", False):
            cmd += ["--subpixel"]
    if getattr(a, "disk_weights", "depth") != "depth":
        cmd += ["--disk-weights", a.disk_weights]
    lf = open(os.path.join(os.path.dirname(ck), f"milestone_p{pct}.log"), "a")
    subprocess.Popen(cmd, cwd=HERE, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
    log(event="milestone_eval_started", pct=pct, cmd=" ".join(cmd))


def claim_run(out, log):
    """Owner lock on the run's off-machine folder (FRE_LIVE_REMOTE, default gdrive:socialdivine/fre/live), so two
    machines never train the same run at once: wait while another host owns it and is active; continue when its log
    says done (resume then finishes at once) or when it has been silent for FRE_OWNER_STALE_MIN (90) minutes; then
    record this host as owner and pull the newest checkpoint. Off unless FRE_SYNC_CMD is set."""
    import socket
    import subprocess
    if not os.environ.get("FRE_SYNC_CMD"):
        return
    remote = os.environ.get("FRE_LIVE_REMOTE", "gdrive:socialdivine/fre/live")
    name, me = os.path.basename(out.rstrip("/")), socket.gethostname()
    stale_s = 60 * float(os.environ.get("FRE_OWNER_STALE_MIN", 90))

    def rc(*args):
        r = subprocess.run(["rclone", *args], capture_output=True, text=True)
        return r.stdout if r.returncode == 0 else ""
    while True:
        owner = (rc("cat", f"{remote}/{name}/OWNER").split() or [None])[0]
        if owner in (None, me, "released"):          # "released": the previous owner stopped cleanly
            break
        tail = rc("cat", f"{remote}/{name}/log.jsonl", "--tail", "4000")
        if '"event": "done"' in tail:
            log(event="owner", msg=f"{owner} finished {name}; resuming its final checkpoint")
            break
        lj = rc("lsjson", f"{remote}/{name}/log.jsonl")
        try:
            from datetime import datetime, timezone
            mt = json.loads(lj)[0]["ModTime"]
            age = (datetime.now(timezone.utc) - datetime.fromisoformat(mt.replace("Z", "+00:00"))).total_seconds()
        except Exception:  # noqa: BLE001
            age = 0.0
        if age > stale_s:
            log(event="owner", msg=f"{owner} silent for {age / 60:.0f} min on {name}; taking over")
            break
        log(event="owner", msg=f"{name} owned by {owner} (active {age / 60:.0f} min ago); waiting")
        time.sleep(300)
    subprocess.run(["rclone", "copy", f"{remote}/{name}", out, "--update"], capture_output=True)   # newest ckpt
    with open(os.path.join(out, "OWNER"), "w") as f:
        f.write(f"{me} {time.strftime('%Y-%m-%dT%H:%M:%S')}\n")
    subprocess.run(["rclone", "copyto", os.path.join(out, "OWNER"), f"{remote}/{name}/OWNER"], capture_output=True)
    log(event="owner", msg=f"{me} owns {name}")


def model_device(m):
    return next(iter(m.parameters_any())).device


def _sim_kw(a):
    kw = dict(p_visible=a.p_visible, translator=thermal.load_translator(getattr(a, "translator", None)),
              margins=a.margins.split(","), upsamples=[float(x) for x in a.upsamples.split(",")])
    if getattr(a, "wide_meta_err", False):
        kw["meta_err"] = camsim.WIDE_META_ERR
    return kw


def dataset(a):
    return sites.SimDataset(a.sites, "train", epoch_len=a.epoch_len, seed=a.seed, **_sim_kw(a))


_VAL_CACHE = {}


def val_pairs(a):
    """Held-out-cell validation pairs, loaded once per process (not re-read from Drive at every validation)."""
    key = (a.sites, a.val_n)
    if key not in _VAL_CACHE:
        _VAL_CACHE[key] = sites.val_samples(a.sites, a.val_n, **_sim_kw(a))
    return _VAL_CACHE[key]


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
    net = feats.FeatNet(a.feature, a.mode, a.max_kp_train,
                        disk_weights=getattr(a, "disk_weights", "depth")).to(device).train()
    params = net.trainable_parameters()
    log = JLog(out)
    vp = val_pairs(a)

    def stage_fn(items, gen):
        imgs0 = [d["img0"] for d in items]
        if a.bank and a.jitter:                 # 2-D grayscale jitter before invalid-pixel filling (as in stage 2)
            imgs0 = [jitter_query(torch.from_numpy(np.asarray(im, np.float32)), gen).numpy() for im in imgs0]
        xs0 = [x3(im, d["mask0"], a.feature, device) for im, d in zip(imgs0, items)]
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
    """Synthetic proxy of the protocol on held-out cells: GT-consistent predicted matches, the share of pairs whose
    MAGSAC homography (3 px) on predicted matches has >= 30 inliers AND maps the query centre within 10 px of the truth
    (an 'answer' that would score), and false-accept rate on mismatched pairs (val_neg_fa)."""
    import cv2
    lg.eval()
    agg = {"correct": 0, "n_pred": 0, "n_gt": 0, "ok": 0, "pairs": 0, "nll": []}
    cached = []
    for d in val_pairs(a)[:n or a.val_n]:
        if d["mask0"].sum() < 64:
            continue
        f0, f1 = _feat_pair(ext, d, a.max_kp_train)
        if len(cached) < 50:
            cached.append((f0, f1))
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
    neg_fa, neg_n = 0, len(cached)
    if neg_n >= 2:
        for i in range(neg_n):
            f0, f1 = cached[i][0], cached[(i + 1) % neg_n][1]
            with amp_ctx(device, a.amp):
                r = lg({"image0": f0, "image1": f1})
            m = r["matches"][0].cpu().numpy()
            if len(m) >= 8:
                p0 = f0["keypoints"][0][m[:, 0]].cpu().numpy().astype(np.float64)
                p1 = f1["keypoints"][0][m[:, 1]].cpu().numpy().astype(np.float64)
                cv2.setRNGSeed(0)
                Hh, inl = cv2.findHomography(p0, p1, cv2.USAC_MAGSAC, 3.0, maxIters=10000, confidence=0.9999)
                if Hh is not None and inl is not None and inl.sum() >= 30:
                    neg_fa += 1
    lg.train()
    P = max(agg["pairs"], 1)
    return {"val_prec": agg["correct"] / max(agg["n_pred"], 1), "val_recall": agg["correct"] / max(agg["n_gt"], 1),
            "val_answer_ok": agg["ok"] / P, "val_nll": float(np.mean(agg["nll"])) if agg["nll"] else 0.0,
            "val_neg_fa": neg_fa / neg_n if neg_n >= 2 else 0.0, "val_pairs": agg["pairs"]}


def cmd_lg(a):
    tag = "official" if a.extractor in feats.FEATURES or a.extractor == "official" else \
        os.path.basename(os.path.dirname(os.path.abspath(a.extractor)))
    out = a.out or os.path.join(HERE, "runs", f"lg_{a.feature}_{tag}")
    a.out = out
    save_cfg(out, a)
    torch.manual_seed(a.seed)
    device = pick_device(a.device)
    ext = feats.load(a.feature if a.extractor == "official" else a.extractor, a.max_kp_train, device,
                     subpixel=getattr(a, "subpixel", False), disk_weights=getattr(a, "disk_weights", "depth"))
    if ext.feature != a.feature:
        raise SystemExit(f"--feature {a.feature} but the extractor checkpoint is {ext.feature}")
    lg = lgtrain.make_lg(a.feature, device=device, flash=a.flash).train()   # fused masked attention (SDPA)
    params = list(lg.parameters())
    log = JLog(out)
    vp = val_pairs(a)
    pad_mode = "constant" if getattr(a, "zero_pad", False) else "replicate"
    v2_aug = getattr(a, "thermal_aug_v2", False)

    def stage_fn(items, gen):
        imgs0 = [d["img0"] for d in items]
        if a.bank and a.jitter:     # on the GPU (on the CPU it took ~1.5 s of a ~2.9 s A100 step at batch 32)
            imgs0 = [gpu_query(im, d["mask0"], gen, device, v2=v2_aug) for im, d in zip(imgs0, items)]
        f0s = ext.extract_batch(imgs0, [d["mask0"] for d in items], a.max_kp_train, pad_mode=pad_mode)
        f1s = ext.extract_batch([d["img1"] for d in items], [d["mask1"] for d in items], a.max_kp_train,
                                pad_mode=pad_mode)
        keep = [i for i in range(len(items)) if f0s[i]["keypoints"].shape[1] >= 8 and f1s[i]["keypoints"].shape[1] >= 8]
        if not keep:
            return None, []
        Hs = [torch.from_numpy(np.asarray(items[i]["H_0to1"])).float().to(device) for i in keep]
        kf0 = [f0s[i] for i in keep]
        kf1 = [f1s[i] for i in keep]
        km0 = [lgtrain.to_torch_mask(items[i]["mask0"], device) for i in keep]
        km1 = [lgtrain.to_torch_mask(items[i]["mask1"], device) for i in keep]
        neg_mask = None
        if a.p_neg > 0 and len(keep) >= 2:
            nm_cpu = torch.rand(len(keep), generator=gen) < a.p_neg
            if nm_cpu.any():
                orig_f1, orig_m1 = list(kf1), list(km1)
                for k in range(len(keep)):
                    if nm_cpu[k]:
                        j = (k + 1) % len(keep)
                        kf1[k] = orig_f1[j]
                        km1[k] = orig_m1[j]
                neg_mask = nm_cpu.to(device)
        return lgtrain.pair_losses_batched(lg, kf0, kf1, Hs, km0, km1,
                                           conf_weight=a.conf_weight, neg_mask=neg_mask)

    def val_fn():
        v = val_lg(lg, ext, a, device)
        return {**v, "_score": v["val_answer_ok"] + 1e-3 * v["val_prec"]}

    def save_best(info, path=None):
        torch.save({"lg": lg.state_dict(), "feature": a.feature, "extractor": a.extractor,
                    "disk_weights": getattr(a, "disk_weights", "depth"), "step": info["seen"],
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
        p.add_argument("--crop", type=int, default=0,
                       help="train on <= crop x crop windows of each pair (0: full images); validation stays full-size")
        p.add_argument("--crop-shift-frac", type=float, default=0.125,
                       help="crop_pair jitter fraction of crop size (0.125 = +-size/8)")
        p.add_argument("--wide-meta-err", action="store_true",
                       help="use WIDE_META_ERR in on-the-fly simulation (wider alt/yaw/tilt metadata error)")
        p.add_argument("--subpixel", action="store_true",
                       help="enable 3x3 parabolic sub-pixel keypoint refinement in extractor")
        p.add_argument("--zero-pad", action="store_true",
                       help="zero-pad batched extractor inputs (matches single-image _pad16 instead of replicate)")
        p.add_argument("--thermal-aug-v2", action="store_true",
                       help="enable edge-preserving thermal-domain GPU augmentation v2 on bank queries")
        p.add_argument("--disk-weights", choices=("depth", "epipolar"), default="depth",
                       help="DISK pretrained weights ('depth' or 'epipolar')")
        p.add_argument("--ckpt-every", type=float, default=0.05,
                       help="resumable checkpoint (last.pt, overwritten) every this fraction of the budget + FRE_SYNC_CMD")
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
    g.add_argument("--p-neg", type=float, default=0.0,
                   help="probability of replacing a training pair with a mismatched hard-negative pair")
    g.add_argument("--no-flash", dest="flash", action="store_false",
                   help="explicit attention matrices instead of fused SDPA (same function, ~2x slower backward)")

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
