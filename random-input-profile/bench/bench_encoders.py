"""Batch-1 forward-pass profile of candidate encoders on Jetson Orin NX (15 W).

Times one forward pass of each encoder on a random 3-channel tensor of the
model's native input size, already resident on the GPU (preprocessing is out
of scope). Records latency, memory, GPU/CPU utilisation, power and
temperature, and appends one row per (model, precision) to a CSV.

Weights are random by default: latency and memory do not depend on weight
values. Model code comes from local clones of the upstream repos (MODELS_DIR);
only the backbone module is imported, not hubconf.py, which in DINOv3 pulls in
the detection/segmentation/depth heads and their dependencies.

Run each model in its own process (see run_models.sh) so allocations from one
model do not affect the next.
"""
import argparse
import csv
import importlib
import os
import resource
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone

from sysfs_sampler import COLUMNS as SAMPLER_COLUMNS, SysfsSampler, ram_used_mb

# name -> (repo, backbone entry point, native input H, W)
# Native = training crop: 224 = 16 x 14 patches (DINOv2), 14 x 16 patches (DINOv3), standard ConvNeXt.
MODELS = {
    "dinov2_s14_reg": ("dinov2", "dinov2_vits14_reg", 224, 224),
    "dinov2_b14_reg": ("dinov2", "dinov2_vitb14_reg", 224, 224),
    "dinov2_l14_reg": ("dinov2", "dinov2_vitl14_reg", 224, 224),
    "dinov3_s16": ("dinov3", "dinov3_vits16", 224, 224),
    "dinov3_splus16": ("dinov3", "dinov3_vits16plus", 224, 224),
    "dinov3_b16": ("dinov3", "dinov3_vitb16", 224, 224),
    "dinov3_l16": ("dinov3", "dinov3_vitl16", 224, 224),
    "convnext_t": ("dinov3", "dinov3_convnext_tiny", 224, 224),
    "convnext_s": ("dinov3", "dinov3_convnext_small", 224, 224),
    "convnext_b": ("dinov3", "dinov3_convnext_base", 224, 224),
    "convnext_l": ("dinov3", "dinov3_convnext_large", 224, 224),
}
# ViT inputs must be divisible by the patch size; ConvNeXt accepts any size.
VIT_PATCH = {"dinov2": 14, "dinov3": 16}
PRECISIONS = ("fp32", "fp16", "bf16", "amp_fp16")
REQUIRED_POWER_MODE = "15W"

FIELDS = [
    "timestamp", "status", "error", "model", "source", "precision", "input_hw", "params_M",
    "median_ms", "p90_ms", "p99_ms", "mean_ms", "std_ms", "min_ms", "max_ms", "iters_run", "num_images", "timed_s",
    "weights_MB", "inputs_MB", "peak_alloc_MB", "activation_MB", "peak_reserved_MB", "proc_rss_peak_MB",
    "sys_ram_before_load_MB", *SAMPLER_COLUMNS, "energy_per_inf_mJ",
    "load_s", "output", "attn_backend", "weights", "device", "torch", "cuda", "cudnn",
    "l4t", "power_mode", "gpu_freq_range", "git_sha", "dinov2_ref", "dinov3_ref",
]


def load_model(key, args):
    repo, entry, _, _ = MODELS[key]
    path = os.path.join(args.models_dir, repo)
    if not os.path.isdir(path):
        raise FileNotFoundError(f"model code not found at {path}; set --models-dir / MODELS_DIR")
    if path not in sys.path:
        sys.path.insert(0, path)
    backbones = importlib.import_module(f"{repo}.hub.backbones")
    build = getattr(backbones, entry)
    if not args.use_weights:
        return build(pretrained=False), "random"
    if repo == "dinov2":
        return build(pretrained=True), "pretrained"  # public URL, cached under TORCH_HOME
    # DINOv3 weights are gated: the download URLs (or a path inside the container) come from weights.env.
    url = os.environ.get(f"WEIGHTS_{key.upper()}")
    if not url:
        raise RuntimeError(f"USE_WEIGHTS=1 but WEIGHTS_{key.upper()} is not set in weights.env")
    return build(pretrained=True, weights=url), "pretrained"


def attn_backend(repo):
    if repo != "dinov2":
        return "sdpa"
    module = sys.modules.get("dinov2.layers.attention")
    return "xformers" if getattr(module, "XFORMERS_AVAILABLE", False) else "sdpa"


def shapes(out):
    import torch
    if torch.is_tensor(out):
        return str(tuple(out.shape))
    if isinstance(out, dict):
        return ";".join(f"{k}={tuple(v.shape)}" for k, v in out.items() if torch.is_tensor(v))
    if isinstance(out, (list, tuple)):
        return ";".join(shapes(o) for o in out)
    return type(out).__name__


def platform_info():
    l4t = os.environ.get("L4T", "")
    if not l4t and os.path.exists("/etc/nv_tegra_release"):
        with open("/etc/nv_tegra_release") as f:
            l4t = f.readline().strip()
    return {
        "l4t": l4t,
        "power_mode": os.environ.get("POWER_MODE", ""),
        "gpu_freq_range": os.environ.get("GPU_FREQ_RANGE", ""),
        "git_sha": os.environ.get("GIT_SHA", ""),
        "dinov2_ref": os.environ.get("DINOV2_REF", ""),
        "dinov3_ref": os.environ.get("DINOV3_REF", ""),
    }


def say(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def percentile(sorted_values, q):
    return sorted_values[min(len(sorted_values) - 1, round(q * (len(sorted_values) - 1)))]


def mb(n_bytes):
    return round(n_bytes / 2**20, 1)


def profile(args, h, w):
    import torch

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type != "cuda" and not args.allow_cpu:
        raise RuntimeError("CUDA not available (pass --allow-cpu for a laptop dry run)")
    torch.backends.cudnn.benchmark = True
    cast = {"fp16": torch.float16, "bf16": torch.bfloat16}.get(args.precision)
    use_amp = args.precision == "amp_fp16"

    def sync():
        if dev.type == "cuda":
            torch.cuda.synchronize()

    row = {"sys_ram_before_load_MB": round(ram_used_mb() or 0, 1) or ""}
    say(f"loading {args.model} ({args.precision}, {h}x{w}) on {dev.type}")
    t0 = time.perf_counter()
    model, weights = load_model(args.model, args)
    model = model.to(dev, dtype=cast).eval() if cast else model.to(dev).eval()
    sync()
    row["load_s"] = round(time.perf_counter() - t0, 2)
    row["weights"] = weights
    row["params_M"] = round(sum(p.numel() for p in model.parameters()) / 1e6, 1)
    if dev.type == "cuda":
        row["weights_MB"] = mb(torch.cuda.memory_allocated())

    # Distinct random images, generated up front so timing excludes generation.
    gen = torch.Generator(device="cpu").manual_seed(args.seed)
    images = [torch.randn(1, 3, h, w, generator=gen).to(dev, dtype=cast or torch.float32)
              for _ in range(args.num_images)]
    fwd = getattr(model, "forward_features", model)

    def run(i):
        with torch.inference_mode(), torch.autocast(dev.type, dtype=torch.float16, enabled=use_amp):
            return fwd(images[i % len(images)])

    say(f"loaded in {row['load_s']} s, {row['params_M']} M params; warmup x{args.warmup}")
    for i in range(args.warmup):
        out = run(i)
    sync()
    row["output"] = shapes(out)
    del out
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        # Weights + input images; activations are measured on top of this.
        before_timing = torch.cuda.memory_allocated()
        row["inputs_MB"] = mb(sum(t.numel() * t.element_size() for t in images))

    times_ms = []
    target = args.iters or args.num_images
    step = max(1, target // 10)
    sampler = SysfsSampler(interval_s=args.sample_interval)
    say(f"timing {target} iterations over {args.num_images} images"
        + (f" (at least {args.min_seconds:g} s)" if args.min_seconds else ""))
    started = last_say = time.perf_counter()
    with sampler:
        while len(times_ms) < target or time.perf_counter() - started < args.min_seconds:
            i = len(times_ms)
            if dev.type == "cuda":
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                out = run(i)
                end.record()
                torch.cuda.synchronize()
                times_ms.append(start.elapsed_time(end))
            else:
                t = time.perf_counter()
                out = run(i)
                times_ms.append((time.perf_counter() - t) * 1e3)
            del out  # otherwise the previous output is alive during the next forward
            n, now = len(times_ms), time.perf_counter()
            if n % step == 0 or now - last_say >= 5:
                say(f"  {n}/{target}  last {times_ms[-1]:.1f} ms  elapsed {now - started:.1f} s")
                last_say = now
    timed_s = time.perf_counter() - started

    times_ms.sort()
    median = statistics.median(times_ms)
    row.update({
        "median_ms": round(median, 2),
        "p90_ms": round(percentile(times_ms, 0.90), 2),
        "p99_ms": round(percentile(times_ms, 0.99), 2),
        "mean_ms": round(statistics.mean(times_ms), 2),
        "std_ms": round(statistics.pstdev(times_ms), 2),
        "min_ms": round(times_ms[0], 2),
        "max_ms": round(times_ms[-1], 2),
        "iters_run": len(times_ms),
        "num_images": len(images),
        "timed_s": round(timed_s, 1),
        "proc_rss_peak_MB": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
        "attn_backend": attn_backend(MODELS[args.model][0]),
        "device": torch.cuda.get_device_name() if dev.type == "cuda" else "cpu",
        "torch": torch.__version__,
        "cuda": torch.version.cuda or "",
        "cudnn": torch.backends.cudnn.version() or "",
        **sampler.stats(),
    })
    if dev.type == "cuda":
        peak = torch.cuda.max_memory_allocated()
        row["peak_alloc_MB"] = mb(peak)
        row["activation_MB"] = mb(peak - before_timing)
        row["peak_reserved_MB"] = mb(torch.cuda.max_memory_reserved())
    if row["power_in_mean_mW"] != "":
        row["energy_per_inf_mJ"] = round(row["power_in_mean_mW"] * median / 1000, 2)
    return row


def write_row(path, row):
    new = not os.path.exists(path) or os.path.getsize(path) == 0
    with open(path, "a", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        if new:
            wr.writeheader()
        wr.writerow(row)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", required=True, choices=sorted(MODELS))
    p.add_argument("--precision", default="fp32", choices=PRECISIONS)
    p.add_argument("--hw", default="native", help="input as HxW, e.g. 336x336, or 'native'")
    p.add_argument("--num-images", type=int, default=100, help="distinct random images")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--iters", type=int, default=0, help="timed iterations (0 = one per image)")
    p.add_argument("--min-seconds", type=float, default=5, help="keep timing for at least this long")
    p.add_argument("--sample-interval", type=float, default=0.02, help="sysfs sampling period (s)")
    p.add_argument("--models-dir", default=os.environ.get("MODELS_DIR", "/opt/models"))
    p.add_argument("--use-weights", action="store_true", default=os.environ.get("USE_WEIGHTS") == "1")
    p.add_argument("--csv", default="results.csv")
    p.add_argument("--allow-any-power-mode", action="store_true", help="laptop dry runs only")
    p.add_argument("--allow-cpu", action="store_true", help="laptop dry runs only")
    p.add_argument("--mark-failed", default="", help="only append a failed row with this message")
    args = p.parse_args()

    repo, entry, h, w = MODELS[args.model]
    if args.hw != "native":
        h, w = (int(v) for v in args.hw.lower().split("x"))
    patch = None if "convnext" in entry else VIT_PATCH[repo]
    if patch and (h % patch or w % patch) and not args.mark_failed:
        p.error(f"{args.model} needs H and W divisible by its patch size {patch}, got {h}x{w}")
    if args.num_images < 1:
        p.error("--num-images must be at least 1")
    if args.warmup < 1 or args.iters < 0:
        p.error("--warmup must be at least 1 and --iters nonnegative")
    row = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": args.model, "source": f"{repo}:{entry}", "precision": args.precision,
        "input_hw": f"{h}x{w}", **platform_info(),
    }

    if args.mark_failed:
        write_row(args.csv, {**row, "status": "failed", "error": args.mark_failed})
        return 1
    if row["power_mode"] != REQUIRED_POWER_MODE and not args.allow_any_power_mode:
        print(f"refusing to run: POWER_MODE={row['power_mode']!r}, expected {REQUIRED_POWER_MODE}", file=sys.stderr)
        return 2

    try:
        row.update(profile(args, h, w), status="ok")
    except Exception as e:  # recorded so the analysis sees e.g. OOM or import failures
        row.update(status="failed", error=f"{type(e).__name__}: {e}"[:500])
    if row["status"] == "ok":
        say(f"result: {row['mean_ms']} ± {row['std_ms']} ms (median {row['median_ms']}, p99 {row['p99_ms']}), "
            f"peak {row.get('peak_alloc_MB', '-')} MB, GPU {row.get('gpu_util_mean') or '-'} %, "
            f"{row.get('power_in_mean_mW') or '-'} mW")
    else:
        say(f"FAILED: {row['error']}")
    write_row(args.csv, row)
    return 0 if row["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main())
