#!/usr/bin/env python3
"""Verify PyTorch CUDA, cuDNN, cuBLAS, and compiled extension GPU architecture coverage.

Usage:
    python3 scripts/check_gpu.py
    python3 scripts/check_gpu.py --scan
"""
import argparse
import glob
import os
import re
import shutil
import site
import subprocess
import sys

SKIP_SCAN = ("torch", "nvidia", "triton")


def covers(arches, cap):
    """Return True if an architecture list (sm_XY / compute_XY) executes on compute capability `cap`."""
    major, minor = cap
    for a in arches:
        m = re.fullmatch(r"(sm|compute)_(\d+)(\d)([af]?)", a)
        if not m:
            continue
        kind, amaj, amin = m.group(1), int(m.group(2)), int(m.group(3))
        if m.group(4):
            if (amaj, amin) == cap:
                return True
            continue
        if kind == "sm" and amaj == major and amin <= minor:
            return True
        if kind == "compute" and (amaj, amin) <= cap:
            return True
    return False


def check_torch_arch(target=None):
    """Check PyTorch CUDA architecture support for the active (and optional target) GPU."""
    import torch

    arches = torch.cuda.get_arch_list()
    print("torch GPU code:", " ".join(arches))
    problems = []
    cap = torch.cuda.get_device_capability(0)
    if not covers(arches, cap):
        problems.append(f"this PyTorch build has no code for this GPU (sm_{cap[0]}{cap[1]})")
    if target and target != cap and not covers(arches, target):
        problems.append(f"this PyTorch build has no code for target GPU sm_{target[0]}{target[1]}")
    return problems


def scan_packages(target):
    """Inspect compiled CUDA shared libraries in site-packages using cuobjdump."""
    tool = shutil.which("cuobjdump") or (
        os.path.exists("/usr/local/cuda/bin/cuobjdump") and "/usr/local/cuda/bin/cuobjdump"
    )
    if not tool:
        print("scan: cuobjdump not found, skipped")
        return []
    roots = [p for p in site.getsitepackages() + [site.getusersitepackages()] if os.path.isdir(p)]
    problems, checked = [], 0
    for root in roots:
        for lib in glob.glob(os.path.join(root, "**", "*.so*"), recursive=True):
            rel = os.path.relpath(lib, root)
            if rel.split(os.sep)[0] in SKIP_SCAN or not os.path.isfile(lib):
                continue
            r = subprocess.run([tool, "--list-elf", "--list-ptx", lib], capture_output=True, text=True)
            arches = set(re.findall(r"\b((?:sm|compute)_\d+[af]?)\b", r.stdout))
            if not arches:
                continue
            checked += 1
            if not covers(arches, target):
                problems.append(
                    f"{rel}: GPU code only for {' '.join(sorted(arches))}, none for sm_{target[0]}{target[1]}"
                )
            elif not covers({a for a in arches if a.startswith("sm_")}, target):
                print(f"scan: {rel}: PTX only for sm_{target[0]}{target[1]} (first use will JIT-compile)")
    print(f"scan: {checked} libraries with GPU code checked")
    return problems


def _parse_arch(s):
    if not s:
        return None
    m = re.fullmatch(r"(?:sm_)?(\d+)\.?(\d)", s.strip())
    if not m:
        raise ValueError(f"invalid --target-arch {s!r}; expected e.g. 8.7 or sm_87")
    return int(m.group(1)), int(m.group(2))


def main():
    ap = argparse.ArgumentParser(description="Verify PyTorch CUDA, cuDNN, cuBLAS, and GPU arch coverage.")
    ap.add_argument("--scan", action="store_true", help="Also scan installed .so packages with cuobjdump.")
    ap.add_argument("--target-arch", default=None, help="Optional target compute capability (e.g. 8.7 or sm_87).")
    args = ap.parse_args()

    import torch

    print("torch", torch.__version__, "| cuda", torch.version.cuda, "| cudnn", torch.backends.cudnn.version())
    if not torch.cuda.is_available():
        print("FAIL: torch.cuda.is_available() is False. Ensure CUDA drivers and GPU PyTorch wheels are installed.")
        return 1
    cap = torch.cuda.get_device_capability(0)
    print("device:", torch.cuda.get_device_name(0), f"(sm_{cap[0]}{cap[1]})")

    target = _parse_arch(args.target_arch) or cap
    problems = check_torch_arch(target)
    if args.scan:
        problems += scan_packages(target)
    for p in problems:
        print("FAIL:", p)
    if problems:
        return 1

    with torch.no_grad():
        x = torch.randn(1, 3, 64, 64, device="cuda")
        y = torch.nn.Conv2d(3, 8, 3).cuda()(x)                 # cuDNN
        a = torch.randn(256, 256, device="cuda")
        (a @ a).sum().item()                                   # cuBLAS
        torch.nn.functional.interpolate(x, scale_factor=0.5)   # plain CUDA kernel
    torch.cuda.synchronize()
    if not torch.isfinite(y).all():
        print("FAIL: convolution produced non-finite values")
        return 1
    free, total = torch.cuda.mem_get_info()
    print(f"GPU OK | memory free {free / 2**30:.1f} / {total / 2**30:.1f} GiB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
