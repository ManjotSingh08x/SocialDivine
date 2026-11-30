"""Real encoder through pipemon: a DINOv3/DINOv2/ConvNeXt backbone (random init) on the GPU.

Meant to run inside the random-input-profile image, which has torch for the Jetson and the
model code in /opt/models. Each query is a CPU tensor (as if it came from preprocessing); the
span covers host->GPU copy, forward pass and the result back on the CPU (.cpu() syncs).

The "encoder" component's load phase includes `import torch` and CUDA initialisation, because
that is real startup cost a standalone encoder pays. In a single process with several torch
components, it is attributed to whichever component loads first.

    python3 encoder_pipeline.py --model dinov3_s16 --hw 224 --precision fp16 --queries 50

The pipemon component is named <model>.<precision>.<hw> (e.g. dinov3_s16.fp16.224), so a sweep
over configurations gives one row per configuration and analyze.py draws the encoder charts.
"""
import argparse
import importlib
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
import pipemon as pm  # noqa: E402

MODELS = {  # same entries as random-input-profile/bench/bench_encoders.py
    "dinov2_s14_reg": ("dinov2", "dinov2_vits14_reg"),
    "dinov2_b14_reg": ("dinov2", "dinov2_vitb14_reg"),
    "dinov2_l14_reg": ("dinov2", "dinov2_vitl14_reg"),
    "dinov3_s16": ("dinov3", "dinov3_vits16"),
    "dinov3_splus16": ("dinov3", "dinov3_vits16plus"),
    "dinov3_b16": ("dinov3", "dinov3_vitb16"),
    "dinov3_l16": ("dinov3", "dinov3_vitl16"),
    "convnext_t": ("dinov3", "dinov3_convnext_tiny"),
    "convnext_s": ("dinov3", "dinov3_convnext_small"),
    "convnext_b": ("dinov3", "dinov3_convnext_base"),
    "convnext_l": ("dinov3", "dinov3_convnext_large"),
}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--model", default="dinov3_s16", choices=sorted(MODELS))
    p.add_argument("--hw", type=int, default=224, help="square input size")
    p.add_argument("--precision", default="fp16", choices=["fp32", "fp16"])
    p.add_argument("--queries", type=int, default=50)
    p.add_argument("--warmup", type=int, default=3, help="forward passes during loading, before ready")
    p.add_argument("--models-dir", default=os.environ.get("MODELS_DIR", "/opt/models"))
    p.add_argument("--component", default="", help="pipemon component name (default <model>.<precision>.<hw>)")
    p.add_argument("--allow-cpu", action="store_true", help="run on the CPU if CUDA is unavailable (laptop tests)")
    args = p.parse_args()

    repo, entry = MODELS[args.model]
    repo_dir = os.path.join(args.models_dir, repo)
    name = args.component or f"{args.model}.{args.precision}.{args.hw}"
    pm.register(name, paths=[repo_dir])
    pm.loading(name)
    import torch  # inside the load phase on purpose (see module docstring)

    sys.path.insert(0, repo_dir)
    model = getattr(importlib.import_module(f"{repo}.hub.backbones"), entry)(pretrained=False)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu = torch.cuda.get_device_name() if dev.type == "cuda" else "none"
    pm.mark("device", item=name, device=dev.type, gpu=gpu)
    if dev.type != "cuda" and not args.allow_cpu:
        sys.exit(f"{name}: CUDA is not available, refusing to benchmark on the CPU "
                 "(container started without --runtime nvidia? pass --allow-cpu for laptop tests)")
    dtype = torch.float16 if args.precision == "fp16" and dev.type == "cuda" else torch.float32
    model = model.to(dev, dtype).eval()
    fwd = getattr(model, "forward_features", model)

    def encode(x):
        with torch.inference_mode():
            out = fwd(x.to(dev, dtype))
        if isinstance(out, dict):
            out = out.get("x_norm_clstoken", next(v for v in out.values() if torch.is_tensor(v)))
        return out.float().cpu()

    for _ in range(args.warmup):
        encode(torch.randn(1, 3, args.hw, args.hw))
    pm.ready(name)

    times = []
    for q in range(args.queries):
        x = torch.randn(1, 3, args.hw, args.hw)  # arrives on the CPU from preprocessing; not timed
        pm.mark("query_sent", item=q)
        t = time.perf_counter()
        with pm.span(name, item=q):
            vec = encode(x)
        times.append((time.perf_counter() - t) * 1e3)
        pm.mark("result_received", item=q)
    times.sort()
    print(f"{args.model} {args.precision} {args.hw}x{args.hw} on {dev.type}: median {times[len(times) // 2]:.1f} ms "
          f"over {len(times)} queries, output {tuple(vec.shape)}; pipemon {pm.stats()}")


if __name__ == "__main__":
    main()
