"""Hardware-adaptive training configuration: fill whatever GPU Colab hands out (L4 / A100 / H100), finish the same
sample budget as fast as that GPU allows.

  hw = autotune.hardware()                     GPU name / VRAM / compute capability, vCPUs, RAM
  autotune.configure_torch(hw)                 bf16 / TF32 / cudnn.benchmark
  bs = autotune.probe_batch(step_fn, ...)      largest micro-batch whose real forward+backward fits ~85 % of VRAM
  sched = autotune.Schedule(samples, batch, base_lr, base_batch=8)   steps / LR / warmup derived from the sample budget

Everything here is deterministic given the hardware, and every decision is returned as a dict so train.py writes it to
config.json ("hw") and the log: a run on an H100 and a rerun on an A100 differ only in batch / steps, not in the number
of pairs seen or the LR schedule in sample units.
"""
from __future__ import annotations

import math
import os
import time


def hardware():
    import torch
    hw = {"cpus": os.cpu_count() or 1, "ram_gb": None, "gpu": None, "vram_gb": 0.0, "cc": None, "bf16": False}
    try:
        import psutil
        hw["ram_gb"] = round(psutil.virtual_memory().total / 2 ** 30, 1)
    except Exception:  # noqa: BLE001
        pass
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        hw.update(gpu=p.name, vram_gb=round(p.total_memory / 2 ** 30, 1), cc=f"{p.major}.{p.minor}",
                  bf16=bool(torch.cuda.is_bf16_supported()))
    return hw


def configure_torch(hw):
    """Fast numerics for training on Ampere / Ada / Hopper; returns what was set."""
    import torch
    out = {"amp_dtype": "bf16" if hw["bf16"] else ("fp16" if hw["gpu"] else "fp32"), "tf32": False,
           "cudnn_benchmark": False}
    if hw["gpu"]:
        major = int(hw["cc"].split(".")[0])
        if major >= 8:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            torch.set_float32_matmul_precision("high")
            out["tf32"] = True
        torch.backends.cudnn.benchmark = True           # bucketed shapes repeat, so autotuned kernels are reused
        out["cudnn_benchmark"] = True
    return out


def amp_dtype(hw):
    import torch
    return torch.bfloat16 if hw["bf16"] else torch.float16


def loader_workers(hw, reserve=2, cap=16):
    """DataLoader workers for the bank reader (decode only; cheap). Leaves `reserve` cores for the main process and
    the evaluation pool."""
    if os.environ.get("FRE_LOADER_WORKERS"):
        return int(os.environ["FRE_LOADER_WORKERS"])
    return int(max(1, min(cap, hw["cpus"] - reserve)))


def pixel_budget_guess(hw):
    """Starting point for the probe: padded pixels per micro-batch (query + crop) that comfortably fit."""
    v = hw["vram_gb"] or 0
    return int(max(1.0, v / 24.0) * 4.0e6)


def probe_batch(step_fn, candidates=(1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128), frac=0.85, log=print):
    """step_fn(b) runs one real forward+backward at micro-batch b on the largest bucket and frees its graph. Returns
    the largest b whose peak memory stays under `frac` of VRAM (1 on CPU). Out-of-memory ends the search."""
    import torch
    if not torch.cuda.is_available():
        return 1, []
    frac = float(os.environ.get("FRE_VRAM_FRAC", frac))      # concurrent training jobs each probe for their share
    total = torch.cuda.get_device_properties(0).total_memory
    free, _ = torch.cuda.mem_get_info()                      # other processes share this GPU (sweep, evaluations)
    budget_bytes = min(frac * total, free - 4 * 2 ** 30)     # never plan into memory someone else is using
    frac = max(budget_bytes, 0.05 * total) / total
    best, trace = None, []
    for b in candidates:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t = time.time()
        try:
            step_fn(b)
            torch.cuda.synchronize()
        except Exception as e:  # noqa: BLE001  (OOM, or an unusable probe batch: stop at the last size that worked)
            trace.append({"b": b, "error": type(e).__name__})
            torch.cuda.empty_cache()
            break
        peak = torch.cuda.max_memory_allocated()
        trace.append({"b": b, "peak_gb": round(peak / 2 ** 30, 2), "s": round(time.time() - t, 3)})
        if peak > frac * total:
            break
        best = b
    torch.cuda.empty_cache()
    if best is None:
        best = candidates[0]
    log(f"autotune: micro-batch {best} ({trace})")
    return best, trace


class Schedule:
    """Sample-budget schedule. A stage trains for `samples` pairs regardless of batch size:
      steps   = ceil(samples / batch)
      lr      = base_lr * sqrt(batch / base_batch)        (square-root scaling from the batch-8 defaults)
      warmup  = warmup_frac of the budget, linear;  then cosine to 0 over the rest
    Validation / checkpoints every `val_every_samples`. All positions are in samples, so a resume on a GPU with a
    different batch continues the same curve."""

    def __init__(self, samples, batch, base_lr, base_batch=8, warmup_frac=0.04, val_every_samples=50_000):
        self.samples, self.batch = int(samples), int(batch)
        self.lr_peak = base_lr * math.sqrt(self.batch / base_batch)
        self.warmup = max(1, int(round(warmup_frac * self.samples)))
        self.val_every = int(val_every_samples)
        self.steps = int(math.ceil(self.samples / self.batch))

    def lr(self, seen):
        if seen < self.warmup:
            return self.lr_peak * (seen + self.batch) / self.warmup
        x = min(1.0, (seen - self.warmup) / max(1, self.samples - self.warmup))
        return self.lr_peak * 0.5 * (1 + math.cos(math.pi * x))

    def crossed_val(self, before, after):
        """True if [before, after) crosses a validation point, or the run just finished."""
        return after // self.val_every > before // self.val_every or after >= self.samples

    def as_dict(self):
        return {"samples": self.samples, "batch": self.batch, "lr_peak": self.lr_peak, "warmup_samples": self.warmup,
                "val_every_samples": self.val_every, "steps": self.steps}


class GpuMeter:
    """Mean GPU utilisation between calls (nvidia-smi via NVML when available), for the throughput probe / logs."""

    def __init__(self):
        self.h = None
        try:
            import pynvml
            pynvml.nvmlInit()
            self.nv = pynvml
            self.h = pynvml.nvmlDeviceGetHandleByIndex(0)
        except Exception:  # noqa: BLE001
            pass
        self.samples = []

    def tick(self):
        if self.h is not None:
            try:
                self.samples.append(self.nv.nvmlDeviceGetUtilizationRates(self.h).gpu)
            except Exception:  # noqa: BLE001
                pass

    def mean(self, reset=True):
        m = float(sum(self.samples) / len(self.samples)) if self.samples else float("nan")
        if reset:
            self.samples = []
        return m
