"""Single-image forward-pass latency of candidate encoders on Jetson Orin NX.

Times one forward pass (batch 1) of each encoder on a random 3-channel tensor
already resident on the GPU. Runtime does not depend on weight values, so
random init (default) gives the same latency as pretrained weights; pass
--weights to load a checkpoint anyway.

Run each model in its own process (see run_all.sh) so allocations from one
model do not affect the next.
"""
import argparse
import csv
import os
import statistics
import subprocess
import time

import torch

# name -> (family, hub entry point, input H, W)
# Camera frames are 320 wide x 256 tall -> NCHW (1, 3, 256, 320).
# DINOv2 /14 needs H, W divisible by 14: 252 x 322 (18 x 23 patches).
MODELS = {
    "dinov2_s14_reg": ("dinov2", "dinov2_vits14_reg", 252, 322),
    "dinov2_b14_reg": ("dinov2", "dinov2_vitb14_reg", 252, 322),
    "dinov2_l14_reg": ("dinov2", "dinov2_vitl14_reg", 252, 322),
    "dinov3_s16": ("dinov3", "dinov3_vits16", 256, 320),
    "dinov3_splus16": ("dinov3", "dinov3_vits16plus", 256, 320),
    "dinov3_b16": ("dinov3", "dinov3_vitb16", 256, 320),
    "convnext_t": ("dinov3", "dinov3_convnext_tiny", 256, 320),
    "convnext_s": ("dinov3", "dinov3_convnext_small", 256, 320),
    "convnext_b": ("dinov3", "dinov3_convnext_base", 256, 320),
    "convnext_l": ("dinov3", "dinov3_convnext_large", 256, 320),
}
TIMM_CONVNEXT = {
    "convnext_t": "convnext_tiny",
    "convnext_s": "convnext_small",
    "convnext_b": "convnext_base",
    "convnext_l": "convnext_large",
}
DTYPES = {"fp32": None, "fp16": torch.float16, "bf16": torch.bfloat16}


def load_model(key, args):
    family, entry, _, _ = MODELS[key]
    if key in TIMM_CONVNEXT and args.convnext_source == "timm":
        import timm
        model = timm.create_model(TIMM_CONVNEXT[key], pretrained=False)
        if args.weights:
            model.load_state_dict(torch.load(args.weights, map_location="cpu"))
        return model, f"timm:{TIMM_CONVNEXT[key]}"

    repo = args.dinov2_repo if family == "dinov2" else args.dinov3_repo
    source = "local" if os.path.isdir(repo) else "github"
    if family == "dinov3" and args.weights:
        model = torch.hub.load(repo, entry, source=source, weights=args.weights)
    else:
        model = torch.hub.load(repo, entry, source=source, pretrained=False)
        if args.weights:
            model.load_state_dict(torch.load(args.weights, map_location="cpu"))
    return model, f"{family}:{entry}"


def shapes(out):
    if torch.is_tensor(out):
        return str(tuple(out.shape))
    if isinstance(out, dict):
        return ";".join(f"{k}={tuple(v.shape)}" for k, v in out.items() if torch.is_tensor(v))
    if isinstance(out, (list, tuple)):
        return ";".join(shapes(o) for o in out)
    return type(out).__name__


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        return ""


def platform_info():
    jetpack = ""
    if os.path.exists("/etc/nv_tegra_release"):
        with open("/etc/nv_tegra_release") as f:
            jetpack = f.readline().strip()
    power = sh("nvpmodel -q 2>/dev/null").replace("\n", " | ")
    try:
        import xformers  # noqa: F401
        xf = "yes"
    except ImportError:
        xf = "no"
    return {"l4t": jetpack, "power_mode": power, "xformers": xf}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=sorted(MODELS))
    p.add_argument("--dtype", default="fp32", choices=sorted(DTYPES))
    p.add_argument("--warmup", type=int, default=20)
    p.add_argument("--iters", type=int, default=100)
    p.add_argument("--weights", default="", help="optional checkpoint path; latency is unaffected")
    p.add_argument("--dinov2-repo", default="facebookresearch/dinov2", help="local clone or GitHub repo")
    p.add_argument("--dinov3-repo", default="facebookresearch/dinov3", help="local clone or GitHub repo")
    p.add_argument("--convnext-source", default="dinov3", choices=["dinov3", "timm"])
    p.add_argument("--csv", default="results.csv")
    args = p.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, _, h, w = MODELS[args.model]
    autocast_dtype = DTYPES[args.dtype]

    t0 = time.perf_counter()
    model, source = load_model(args.model, args)
    model = model.to(dev).eval()
    if dev.type == "cuda":
        torch.cuda.synchronize()
    load_s = time.perf_counter() - t0
    params_m = sum(q.numel() for q in model.parameters()) / 1e6

    x = torch.randn(1, 3, h, w, device=dev)
    fwd = getattr(model, "forward_features", model)

    def run():
        with torch.inference_mode(), torch.autocast(dev.type, dtype=autocast_dtype or torch.float32,
                                                    enabled=autocast_dtype is not None):
            return fwd(x)

    for _ in range(args.warmup):
        out = run()
    if dev.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    times_ms = []
    for _ in range(args.iters):
        if dev.type == "cuda":
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            out = run()
            end.record()
            torch.cuda.synchronize()
            times_ms.append(start.elapsed_time(end))
        else:
            t = time.perf_counter()
            out = run()
            times_ms.append((time.perf_counter() - t) * 1e3)

    times_ms.sort()
    row = {
        "model": args.model,
        "source": source,
        "dtype": args.dtype,
        "input_hw": f"{h}x{w}",
        "params_M": round(params_m, 1),
        "median_ms": round(statistics.median(times_ms), 2),
        "p90_ms": round(times_ms[int(0.9 * (len(times_ms) - 1))], 2),
        "mean_ms": round(statistics.mean(times_ms), 2),
        "min_ms": round(times_ms[0], 2),
        "peak_mem_MB": round(torch.cuda.max_memory_allocated() / 2**20, 1) if dev.type == "cuda" else "",
        "load_s": round(load_s, 2),
        "output": shapes(out),
        "device": torch.cuda.get_device_name() if dev.type == "cuda" else "cpu",
        "torch": torch.__version__,
        **platform_info(),
    }
    print(", ".join(f"{k}={v}" for k, v in row.items()))

    new = not os.path.exists(args.csv)
    with open(args.csv, "a", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(row))
        if new:
            wr.writeheader()
        wr.writerow(row)


if __name__ == "__main__":
    main()
