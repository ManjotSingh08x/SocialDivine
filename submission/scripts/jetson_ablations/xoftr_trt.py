#!/usr/bin/env python3
"""CLI around code/sd/trt_xoftr.py (the implementation the solution itself uses).

  export   ONNX of XoFTR's static part (CPU is enough):   xoftr_trt.py export OUT.onnx [--check]
  engine   engine for this GPU via the solution's get_engine():
             xoftr_trt.py engine --onnx X.onnx --precision bf16 --mode cache --cache-dir DIR
           mode cache:   reuse DIR/<key>.engine, else build it there (benchmarks outside Docker)
           mode startup: always build into /tmp, as the container does at every start-up
           Prints the engine path and the build seconds (that build happens before READY, < 10 min).
"""
import argparse
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.abspath(os.environ.get("SD_CODE") or os.path.join(HERE, "..", "..", "code"))
sys.path.insert(0, CODE)
from sd import trt_xoftr as T  # noqa: E402


def load_model(device="cpu"):
    from sd import settings
    from sd.models import XoFTRMatcher

    settings.XOFTR_BACKEND = "torch"
    return XoFTRMatcher(device=device).model.eval()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export"); e.add_argument("onnx"); e.add_argument("--check", action="store_true")
    bb = sub.add_parser("export-backbone", help="ResNet backbone only, FIXED input size (DLA needs static shapes)")
    bb.add_argument("onnx"); bb.add_argument("--h", type=int, default=928); bb.add_argument("--w", type=int, default=928)
    g = sub.add_parser("engine")
    g.add_argument("--onnx", required=True)
    g.add_argument("--precision", choices=["bf16", "fp16", "fp32"], default="bf16")
    g.add_argument("--mode", choices=["cache", "startup"], default="cache")
    g.add_argument("--cache-dir")
    a = ap.parse_args()
    if a.cmd == "export":
        t = time.time()
        s = T.export_onnx(load_model("cpu"), a.onnx)
        print(f"exported {a.onnx} ({os.path.getsize(a.onnx) / 2 ** 20:.1f} MB) in {time.time() - t:.0f} s")
        if a.check:
            import numpy as np
            import onnxruntime as ort

            sess = ort.InferenceSession(a.onnx, providers=["CPUExecutionProvider"])
            for shp0, shp1 in (((1, 1, 416, 472), (1, 1, 904, 960)), ((1, 1, 512, 408), (1, 1, 920, 824))):
                x, y = torch.rand(shp0), torch.rand(shp1)
                with torch.inference_mode():
                    ref = s(x, y)
                got = sess.run(None, {"image0": x.numpy(), "image1": y.numpy()})
                err = max(float(np.abs(o - r.numpy()).max() / (np.abs(r.numpy()).max() + 1e-9)) for o, r in zip(got, ref))
                print(f"onnxruntime vs torch at {shp0[2:]} / {shp1[2:]}: max relative error {err:.2e}")
    elif a.cmd == "export-backbone":
        bbm = load_model("cpu").backbone.eval()
        x = torch.rand(1, 1, a.h, a.w)
        with torch.inference_mode():
            torch.onnx.export(bbm, (x,), a.onnx, input_names=["image"], output_names=["feat_c", "feat_m", "feat_f"],
                              opset_version=17, do_constant_folding=True, dynamo=False)
        print(f"exported backbone {a.h}x{a.w} -> {a.onnx} ({os.path.getsize(a.onnx) / 2 ** 20:.1f} MB)")
    else:
        path, info = T.get_engine(a.onnx, a.precision, a.mode, a.cache_dir)
        print(f"ENGINE {a.precision} {path} build_s={info['build_s']:.1f} cached={info['cached']}")


if __name__ == "__main__":
    main()
