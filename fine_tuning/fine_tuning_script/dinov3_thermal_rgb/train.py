"""LoRA-tune one shared DINOv3 ViT-L/16 on RGB/thermal pairs with symmetric InfoNCE.

Usage:
    python train.py --config config.yaml [--data-root PATH]
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from dataset import ThermalRGBPairs, build_pair_list, split_pairs, load_config, flight_key
from model import CrossModalDINO, build_param_groups, symmetric_info_nce


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id: int) -> None:
    s = torch.initial_seed() % 2 ** 32
    np.random.seed(s)
    random.seed(s)


def resolve_precision(name: str, device: torch.device) -> torch.dtype | None:
    if device.type != "cuda" or name == "fp32":
        return None
    if name == "auto":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return {"bf16": torch.bfloat16, "fp16": torch.float16}[name]


def lr_lambda(total_steps: int, warmup_steps: int, min_ratio: float):
    def fn(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))
    return fn


def recall_at_k(sim: torch.Tensor, ks=(1, 5, 10)) -> dict:
    """sim[i, j] = similarity(query i, gallery j); ground truth is j == i."""
    order = sim.argsort(dim=1, descending=True, stable=True)
    rank = (order == torch.arange(sim.shape[0], device=sim.device)[:, None]).to(torch.int64).argmax(dim=1)
    return {k: (rank < k).float().mean().item() * 100 for k in ks}


@torch.no_grad()
def evaluate(model: CrossModalDINO, loader, device, amp_dtype, use_heads: bool = True) -> dict:
    model.eval()
    zs_rgb, zs_th = [], []
    ctx = torch.autocast(device.type, dtype=amp_dtype) if amp_dtype else nullcontext()
    for rgb, th in loader:
        rgb, th = rgb.to(device, non_blocking=True), th.to(device, non_blocking=True)
        with ctx:
            if use_heads:
                z_rgb, z_th = model(rgb, th)
            else:  # raw DINOv3 CLS baseline
                z_rgb = F.normalize(model.backbone_features(rgb, "rgb").float(), dim=-1)
                z_th = F.normalize(model.backbone_features(th, "thermal").float(), dim=-1)
        zs_rgb.append(z_rgb.float())
        zs_th.append(z_th.float())
    z_rgb, z_th = torch.cat(zs_rgb), torch.cat(zs_th)
    sim = z_rgb @ z_th.t()
    r2t, t2r = recall_at_k(sim), recall_at_k(sim.t())
    metrics = {f"rgb2th_R@{k}": v for k, v in r2t.items()}
    metrics |= {f"th2rgb_R@{k}": v for k, v in t2r.items()}
    metrics["mean_R@1"] = (r2t[1] + t2r[1]) / 2
    return metrics


def fmt(metrics: dict) -> str:
    return "  ".join(f"{k}={v:.2f}" for k, v in metrics.items())


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(Path(__file__).with_name("config.yaml")))
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--num-workers", type=int, default=None)
    ap.add_argument("--max-steps", type=int, default=None, help="stop after this many optimizer steps (smoke test)")
    ap.add_argument("--data-root", default=None, help="overrides data.root")
    ap.add_argument("--modal", action="store_true", help="Run this training job on a Modal GPU function")
    args = ap.parse_args(argv)
    if args.modal:
        repo_root = str(Path(__file__).resolve().parents[3])
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)
        from fine_tuning.modal_app import dispatch_remote

        raw_argv = list(sys.argv[1:] if argv is None else argv)
        rc = dispatch_remote("dinov3", raw_argv)
        if rc != 0:
            raise SystemExit(rc)
        return

    cfg = load_config(args.config, args.data_root)
    for key, value in [("epochs", args.epochs), ("batch_size", args.batch_size)]:
        if value is not None:
            cfg["train"][key] = value
    if args.num_workers is not None:
        cfg["data"]["num_workers"] = args.num_workers
    if args.max_steps is not None and args.max_steps < 1:
        raise SystemExit("--max-steps must be positive")
    mcfg, dcfg, tcfg = cfg["model"], cfg["data"], cfg["train"]
    if not dcfg["root"]:
        raise SystemExit("Set data.root in config.yaml or pass --data-root")

    set_seed(tcfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = resolve_precision(tcfg["precision"], device)

    run_dir = Path(tcfg["output_dir"]) / time.strftime("%Y%m%d-%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    yaml.safe_dump(cfg, open(run_dir / "config.yaml", "w"), sort_keys=False)

    # ---- data
    pairs = build_pair_list(dcfg["root"], dcfg["rgb_dir"], dcfg["thermal_dir"])
    train_pairs, val_pairs = split_pairs(pairs, dcfg["val_fraction"], dcfg["split_seed"], dcfg.get("split_by", "flight"))
    with open(run_dir / "val_split.txt", "w") as f:
        f.writelines(f"{r}\t{t}\n" for r, t in val_pairs)
    print(f"[data] {len(train_pairs)} train / {len(val_pairs)} val pairs")
    for label, subset in [("train", train_pairs), ("val", val_pairs)]:
        with open(run_dir / f"{label}_split.txt", "w") as f:
            f.writelines(f"{r}\t{t}\n" for r, t in subset)
        print(f"[{label} flights] {sorted({flight_key(p) for p in subset})}")
    if not 2 <= tcfg["batch_size"] <= len(train_pairs):
        raise SystemExit("InfoNCE batch size must be >=2 and <= the training split size")

    g = torch.Generator().manual_seed(tcfg["seed"])
    loader_kw = dict(num_workers=dcfg["num_workers"], pin_memory=device.type == "cuda",
                     persistent_workers=dcfg["num_workers"] > 0, worker_init_fn=seed_worker)
    train_loader = DataLoader(ThermalRGBPairs(train_pairs, dcfg, train=True), batch_size=tcfg["batch_size"],
                              shuffle=True, drop_last=True, generator=g, **loader_kw)
    val_loader = DataLoader(ThermalRGBPairs(val_pairs, dcfg, train=False), batch_size=tcfg["batch_size"],
                            shuffle=False, **loader_kw)

    if not len(train_loader):
        raise SystemExit("No full training batches: reduce batch size")

    # ---- model / optim
    model = CrossModalDINO(mcfg).to(device)
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"[model] trainable {n_train / 1e6:.1f}M / total {n_total / 1e6:.1f}M params")

    groups = build_param_groups(model, tcfg)
    optimizer = torch.optim.AdamW(groups, betas=tuple(tcfg["betas"]),
                                  fused=device.type == "cuda")
    total_steps = tcfg["epochs"] * len(train_loader)
    if args.max_steps is not None:
        total_steps = min(total_steps, args.max_steps)
    warmup_steps = int(tcfg["warmup_frac"] * total_steps)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda(total_steps, warmup_steps, tcfg["min_lr_ratio"]))
    scaler = torch.amp.GradScaler(enabled=amp_dtype == torch.float16)
    autocast = (lambda: torch.autocast(device.type, dtype=amp_dtype)) if amp_dtype else nullcontext
    print(f"[train] {total_steps} steps ({len(train_loader)}/epoch), warmup {warmup_steps}, precision {amp_dtype}")

    # ---- logging
    step_log = open(run_dir / "train_log.csv", "w", newline="")
    step_writer = csv.writer(step_log)
    step_writer.writerow(["step", "epoch", "loss", "temperature", "lr_lora", "lr_head"])
    epoch_log = open(run_dir / "metrics.csv", "w", newline="")
    epoch_writer = None

    def log_epoch(row: dict):
        nonlocal epoch_writer
        if epoch_writer is None:
            epoch_writer = csv.DictWriter(epoch_log, fieldnames=list(row.keys()))
            epoch_writer.writeheader()
        epoch_writer.writerow(row)
        epoch_log.flush()

    lr_idx_backbone = next(i for i, gr in enumerate(groups) if gr["name"].startswith("lora/"))
    lr_idx_head = next(i for i, gr in enumerate(groups) if gr["name"].startswith("head/"))

    if tcfg.get("eval_baseline", True):
        base = evaluate(model, val_loader, device, amp_dtype, use_heads=False)
        print(f"[baseline: raw DINOv3 CLS] {fmt(base)}")
        log_epoch({"epoch": 0, "train_loss": float("nan"), "temperature": float("nan"), **base})

    best, step = -1.0, 0
    for epoch in range(1, tcfg["epochs"] + 1):
        model.train()
        t0, running, batches = time.time(), 0.0, 0
        for rgb, th in train_loader:
            rgb, th = rgb.to(device, non_blocking=True), th.to(device, non_blocking=True)
            with autocast():
                z_rgb, z_th = model(rgb, th)
            loss = symmetric_info_nce(z_rgb, z_th, model.temperature_scale())  # fp32

            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], tcfg["grad_clip"])
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            with torch.no_grad():
                model.logit_scale.clamp_(model.logit_scale_min, model.logit_scale_max)

            step += 1
            running += loss.item()
            batches += 1
            if step % tcfg["log_every"] == 0:
                temp = 1.0 / model.temperature_scale().item()
                lrs = scheduler.get_last_lr()
                step_writer.writerow([step, epoch, f"{loss.item():.5f}", f"{temp:.5f}",
                                      f"{lrs[lr_idx_backbone] if lr_idx_backbone is not None else 0.0:.3e}", f"{lrs[lr_idx_head]:.3e}"])
                step_log.flush()
                print(f"  step {step}/{total_steps}  loss {loss.item():.4f}  temp {temp:.4f}  "
                      f"lr_lora {lrs[lr_idx_backbone]:.2e}  lr_head {lrs[lr_idx_head]:.2e}")

            if args.max_steps is not None and step >= args.max_steps:
                break

        train_loss = running / batches
        metrics = evaluate(model, val_loader, device, amp_dtype)
        temp = 1.0 / model.temperature_scale().item()
        print(f"[epoch {epoch}] loss {train_loss:.4f}  temp {temp:.4f}  {fmt(metrics)}  ({time.time() - t0:.0f}s)")
        log_epoch({"epoch": epoch, "train_loss": train_loss, "temperature": temp, **metrics})

        ckpt = {"model": model.trainable_state_dict(), "config": cfg, "epoch": epoch, "metrics": metrics}
        torch.save(ckpt, run_dir / "last.pt")
        if metrics["mean_R@1"] > best:
            best = metrics["mean_R@1"]
            torch.save(ckpt, run_dir / "best.pt")
            print(f"  -> new best mean_R@1 {best:.2f}")

        if args.max_steps is not None and step >= args.max_steps:
            break

    step_log.close()
    epoch_log.close()
    print(f"[done] best mean_R@1 {best:.2f}  run dir: {run_dir}")


if __name__ == "__main__":
    main()
