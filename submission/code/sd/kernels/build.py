#!/usr/bin/env python3
"""Build lib/_sdk_sm<arch>.so from csrc/ with the torch of the interpreter that runs this script.

Run on the target (Orin: ~/uav_env/bin/python, same torch 2.8.0 / CUDA 12.6 / C++11 ABI as team4389:dev):

    TORCH_CUDA_ARCH_LIST=8.7 ~/uav_env/bin/python code/sd/kernels/build.py

setuptools build (no ninja on the Orin). No --use_fast_math: the kernels must reproduce the reference maths.
Writes lib/BUILD.json[arch] = {torch, cuda, nvcc, sha256, sources} so sd.kernels.load() refuses a mismatched torch.
"""
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "csrc")
LIB = os.path.join(HERE, "lib")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    import torch
    from setuptools import setup
    from torch.utils.cpp_extension import BuildExtension, CUDAExtension

    arch_list = os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "8.7")
    arches = [a.strip() for a in arch_list.replace(",", ";").split(";") if a.strip()]
    if len(arches) != 1:
        sys.exit(f"build one arch at a time, TORCH_CUDA_ARCH_LIST={arch_list!r}")
    tag = "sm" + arches[0].replace(".", "").replace("+PTX", "")
    sources = sorted(glob.glob(os.path.join(SRC, "*.cpp")) + glob.glob(os.path.join(SRC, "*.cu")))
    build = tempfile.mkdtemp(prefix="sdk_build_")
    t = time.time()
    ext = CUDAExtension(
        name="_sdk", sources=sources,
        # -ffp-contract=off: no fused multiply-add in host code (the CPU kernels reproduce numpy roundings);
        # -fopenmp: at::parallel_for's OpenMP backend is inline and runs serially without it
        extra_compile_args={"cxx": ["-O3", "-std=c++17", "-ffp-contract=off", "-fopenmp"],
                            "nvcc": ["-O3", "-std=c++17", "-lineinfo", "--expt-relaxed-constexpr"]},
        extra_link_args=["-fopenmp"])
    argv = sys.argv
    sys.argv = [argv[0], "build_ext", "--build-lib", build, "--build-temp", os.path.join(build, "tmp")]
    try:
        setup(name="_sdk", ext_modules=[ext], cmdclass={"build_ext": BuildExtension.with_options(use_ninja=False)},
              script_args=sys.argv[1:])
    finally:
        sys.argv = argv
    built = glob.glob(os.path.join(build, "_sdk*.so"))
    if len(built) != 1:
        sys.exit(f"expected one _sdk*.so in {build}, got {built}")
    os.makedirs(LIB, exist_ok=True)
    dst = os.path.join(LIB, f"_sdk_{tag}.so")
    shutil.copyfile(built[0], dst)
    shutil.rmtree(build, ignore_errors=True)
    nvcc = os.path.join(os.environ.get("CUDA_HOME", "/usr/local/cuda"), "bin", "nvcc")
    try:
        nvcc_v = subprocess.run([nvcc, "--version"], capture_output=True, text=True).stdout.strip().splitlines()[-1]
    except OSError:
        nvcc_v = None
    meta_path = os.path.join(LIB, "BUILD.json")
    meta = json.load(open(meta_path)) if os.path.isfile(meta_path) else {}
    meta[tag] = {"torch": torch.__version__, "cuda": torch.version.cuda, "nvcc": nvcc_v, "sha256": sha256(dst),
                 "sources": {os.path.basename(s): sha256(s) for s in sources},
                 "built": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=1, sort_keys=True)
        f.write("\n")
    print(f"built {dst} ({os.path.getsize(dst) / 1e6:.1f} MB) in {time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main()
