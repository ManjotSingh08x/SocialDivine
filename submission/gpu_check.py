"""GPU check for the starter image (PyTorch). Run it on the device, never during a build.

    docker run --rm --runtime nvidia --entrypoint python3 <image> /opt/starter/gpu_check.py   # Jetson
    docker run --rm --gpus all --entrypoint python3 <image> /opt/starter/gpu_check.py         # x86

It makes sure that PyTorch sees the GPU, and that real cuDNN, cuBLAS and
plain CUDA kernels run. On some images, `is_available()` alone passed, but
the first convolution then failed with a cuDNN version mismatch. If a
check fails, the exit code is not zero. The base image has its own check
for CUDA, cuDNN, TensorRT and nvcc: /opt/base/first_boot_check.py.

It also checks that the GPU code in the image can run on the evaluation
GPU, not only on the GPU of your PC:
- arm64: the Jetson Orin (compute capability 8.7, sm_87).
- x86_64: the GPU server, an NVIDIA Blackwell GPU (compute capability 12.0,
  sm_120).
A library without code for that GPU installs and runs on your PC, and then
fails on the evaluation GPU with "no kernel image is available for
execution on the device". The check looks at PyTorch, and with --scan also
at the compiled CUDA code in the other installed packages (extensions,
custom ops). --scan needs `cuobjdump`, which the base images have.
"""
import argparse
import glob
import os
import platform
import re
import shutil
import site
import subprocess
import sys

import torch

# The GPU that the image must support, for each image architecture.
TARGET = {"aarch64": (8, 7), "x86_64": (12, 0)}
# Folders whose GPU code comes from PyTorch or NVIDIA. The PyTorch check
# covers them, and their libraries are large and slow to scan.
SKIP_SCAN = ("torch", "nvidia", "triton")


def covers(arches, cap):
    """True if an arch list (sm_XY = machine code, compute_XY = PTX) runs on compute capability cap.

    Machine code runs only on the same major version and the same or a
    higher minor version. PTX runs on any later GPU, after a JIT compile
    at the first use.
    """
    major, minor = cap
    for a in arches:
        m = re.fullmatch(r"(sm|compute)_(\d+)(\d)([af]?)", a)
        if not m:
            continue
        kind, amaj, amin = m.group(1), int(m.group(2)), int(m.group(3))
        if m.group(4):                                     # sm_90a etc.: only that exact GPU
            if (amaj, amin) == cap:
                return True
            continue
        if kind == "sm" and amaj == major and amin <= minor:
            return True
        if kind == "compute" and (amaj, amin) <= cap:
            return True
    return False


def check_torch_arch(target):
    """Return a list of problems with the GPU code in the PyTorch build."""
    arches = torch.cuda.get_arch_list()
    print("torch GPU code:", " ".join(arches))
    problems = []
    cap = torch.cuda.get_device_capability(0)
    if not covers(arches, cap):
        problems.append(f"this PyTorch build has no code for this GPU (sm_{cap[0]}{cap[1]})")
    if target and target != cap and not covers(arches, target):
        problems.append(
            f"this PyTorch build has no code for the evaluation GPU (sm_{target[0]}{target[1]}). "
            "On x86, install the CUDA 12.8 wheels (download.pytorch.org/whl/cu128), as in starter/Dockerfile.")
    return problems


def scan_packages(target):
    """Check the compiled CUDA code of the installed packages. Return a list of problems."""
    tool = shutil.which("cuobjdump") or (os.path.exists("/usr/local/cuda/bin/cuobjdump") and "/usr/local/cuda/bin/cuobjdump")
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
                continue                                   # no GPU code in this library
            checked += 1
            if not covers(arches, target):
                problems.append(f"{rel}: GPU code only for {' '.join(sorted(arches))}, "
                                f"none for sm_{target[0]}{target[1]}")
            elif not covers({a for a in arches if a.startswith("sm_")}, target):
                print(f"scan: {rel}: PTX only for this GPU. It runs after a JIT compile at the "
                      "first use, which adds start-up time")
    print(f"scan: {checked} libraries with GPU code checked")
    return problems


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scan", action="store_true",
                    help="also check the compiled CUDA code of the other installed packages")
    args = ap.parse_args()

    print("torch", torch.__version__, "| cuda", torch.version.cuda, "| cudnn", torch.backends.cudnn.version())
    if not torch.cuda.is_available():
        print("FAIL: torch.cuda.is_available() is False. PyTorch runs only on the CPU. "
              "Look for a pip install that replaced the GPU wheel. Also make sure that "
              "the container started with --runtime nvidia (Jetson) or --gpus all (x86).")
        return 1
    cap = torch.cuda.get_device_capability(0)
    print("device:", torch.cuda.get_device_name(0), f"(sm_{cap[0]}{cap[1]})")

    target = TARGET.get(platform.machine())
    problems = check_torch_arch(target)
    if args.scan and target:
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
    if target and target != cap:
        print(f"note: this GPU is not the evaluation GPU (sm_{target[0]}{target[1]}). "
              "The code check passed, but only a run on that GPU proves the image.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
