"""DISK U-Net as a TensorRT engine (settings.DISK_LG_IMPL flag "trt" = fp16 engine, "trt32" = fp32 engine).

Only the U-Net (image (1,3,H,W), H and W multiples of 16 -> (1,129,H,W): 128 descriptor channels + heatmap) goes to
TensorRT; padding, the NMS / top-k, the descriptor gather + normalisation and LightGlue stay in PyTorch exactly as in
DiskLG.extract_exact. Conventions follow sd/trt_xoftr.py: the ONNX comes from export_onnx (opset 17, TorchScript
exporter, dynamic H/W); settings.TRT_ENGINE_MODE "startup" builds into /tmp at every start, "cache" reuses
TRT_CACHE_DIR/<key>.engine; the key covers the ONNX bytes, precision, TensorRT version, GPU and shape profile.

Neither engine is bit-identical to the PyTorch U-Net (other kernels, other summation orders): scripts/disklg_parity.py
and scripts/disklg_decision_check.py measure the difference on real pipeline pairs.
"""
from __future__ import annotations

import hashlib
import json
import os
import time

import torch

from .. import settings
from ..trt_xoftr import import_trt


def _round16(x):
    return (int(x) + 15) // 16 * 16


# crops: long side <= MATCH_LONG_SIDE (1280) or MATCH_LONG_SIDE_LOW cap (960), rounding of wc/hc can add a pixel,
# then padded up to a multiple of 16; queries are ~400-700 px. min / opt / max of (1, 3, H, W).
_MAX = _round16(max(settings.MATCH_LONG_SIDE, settings.MATCH_LONG_SIDE_LOW[1]) + 16)
PROFILE = {"image": ((1, 3, 64, 64), (1, 3, 1280, 1280), (1, 3, _MAX, _MAX))}


def onnx_path_for(weights_path):
    """Where the ONNX of this DISK weights file lives: settings.DISK_LG_ONNX if it exists, else a writable cache."""
    p = settings.DISK_LG_ONNX
    if p and os.path.isfile(p):
        return p
    h = hashlib.sha256(open(weights_path, "rb").read()).hexdigest()[:12]
    d = settings.TRT_CACHE_DIR if settings.TRT_ENGINE_MODE == "cache" else "/tmp/sd_trt_startup"
    return os.path.join(d, f"disk_unet_{h}.onnx")


def export_onnx(unet, path, log=print):
    """Export the U-Net with dynamic H/W (TorchScript exporter, as trt_xoftr.export_onnx)."""
    import copy
    m = copy.deepcopy(unet).float().eval().cpu()
    x = torch.rand(1, 3, 640, 640)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + f".tmp{os.getpid()}"
    t = time.time()
    with torch.inference_mode():
        torch.onnx.export(m, (x,), tmp, input_names=["image"], output_names=["out"],
                          dynamic_axes={"image": {2: "h", 3: "w"}, "out": {2: "h", 3: "w"}},
                          opset_version=17, do_constant_folding=True, dynamo=False)
    os.replace(tmp, path)
    log(f"DISK U-Net ONNX exported in {time.time() - t:.1f} s -> {path}")
    return path


def engine_key(onnx_path, precision):
    trt = import_trt()
    h = hashlib.sha256()
    with open(onnx_path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    lvl = int(settings.TRT_OPT_LEVEL)
    h.update(json.dumps([precision, trt.__version__, gpu, PROFILE, lvl], sort_keys=True).encode())
    return f"disk_unet_{precision}_o{lvl}_{h.hexdigest()[:16]}", {
        "precision": precision, "tensorrt": trt.__version__, "gpu": gpu, "onnx": os.path.abspath(onnx_path),
        "opt_level": lvl, "profile": PROFILE}


def build_engine(onnx_path, engine_path, precision, log=print):
    trt = import_trt()
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    net = builder.create_network(0)
    parser = trt.OnnxParser(net, logger)
    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            raise RuntimeError("ONNX parse failed: " + "; ".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, int(settings.TRT_WORKSPACE_GB * 2 ** 30))
    if precision == "fp16":
        cfg.set_flag(trt.BuilderFlag.FP16)
    elif precision != "fp32":
        raise ValueError(f"precision {precision}")
    prof = builder.create_optimization_profile()
    for name, (mn, opt, mx) in PROFILE.items():
        prof.set_shape(name, mn, opt, mx)
    cfg.add_optimization_profile(prof)
    cfg.builder_optimization_level = int(settings.TRT_OPT_LEVEL)
    tc_in = os.path.join(os.path.dirname(os.path.abspath(engine_path)), f"disk_unet_{precision}.timing_cache")
    blob_tc = open(tc_in, "rb").read() if os.path.isfile(tc_in) else b""
    cache = cfg.create_timing_cache(blob_tc)
    cfg.set_timing_cache(cache, ignore_mismatch=False)
    t = time.time()
    blob = builder.build_serialized_network(net, cfg)
    if blob is None:
        raise RuntimeError("TensorRT engine build failed")
    os.makedirs(os.path.dirname(os.path.abspath(engine_path)), exist_ok=True)
    try:
        with open(tc_in, "wb") as f:
            f.write(memoryview(cfg.get_timing_cache().serialize()))
    except OSError:
        pass
    tmp = engine_path + f".tmp{os.getpid()}"
    with open(tmp, "wb") as f:
        f.write(blob)
    os.replace(tmp, engine_path)  # never leave a half-written engine
    secs = time.time() - t
    log(f"TensorRT DISK U-Net {precision} engine built in {secs:.0f} s -> {engine_path} "
        f"({os.path.getsize(engine_path) / 2 ** 20:.0f} MB; timing cache {'loaded' if blob_tc else 'new'})")
    return secs


def get_engine(onnx_path, precision, mode=None, cache_dir=None, log=print):
    mode = mode or settings.TRT_ENGINE_MODE
    key, meta = engine_key(onnx_path, precision)
    if mode == "cache":
        d = cache_dir or settings.TRT_CACHE_DIR
        path = os.path.join(d, key + ".engine")
        if os.path.isfile(path):
            log(f"TensorRT DISK engine from cache: {path}")
            return path, {**meta, "mode": mode, "cached": True, "build_s": 0.0, "path": path}
        try:
            os.makedirs(d, exist_ok=True)
            probe = os.path.join(d, f".w{os.getpid()}")
            open(probe, "w").close()
            os.remove(probe)
        except OSError:
            log(f"TensorRT cache {d} is not writable: building into /tmp instead")
            path = os.path.join("/tmp/sd_trt", key + ".engine")
    elif mode == "startup":
        path = os.path.join("/tmp/sd_trt_startup", key + ".engine")
    else:
        raise ValueError(f"TRT_ENGINE_MODE {mode}")
    secs = build_engine(onnx_path, path, precision, log)
    with open(path + ".json", "w") as f:
        json.dump({**meta, "build_s": round(secs, 1), "built": time.strftime("%Y-%m-%d %H:%M:%S")}, f, indent=1)
    return path, {**meta, "mode": mode, "cached": False, "build_s": secs, "path": path}


class TRTUnet:
    """Engine of the DISK U-Net with torch CUDA tensors as I/O (no host copies): (1,3,H,W) -> (1,129,H,W) float32."""

    def __init__(self, engine_path):
        trt = import_trt()
        self.logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as f:
            self.engine = trt.Runtime(self.logger).deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f"cannot deserialize {engine_path} (built for another GPU / TensorRT version?)")
        self.ctx = self.engine.create_execution_context()
        self.stream = torch.cuda.Stream()
        self.out_dtype = {trt.float32: torch.float32, trt.float16: torch.float16}[self.engine.get_tensor_dtype("out")]

    def __call__(self, x):
        x = x.contiguous().float()
        ctx = self.ctx
        ctx.set_input_shape("image", tuple(x.shape))
        ctx.set_tensor_address("image", x.data_ptr())
        out = torch.empty(tuple(ctx.get_tensor_shape("out")), dtype=self.out_dtype, device=x.device)
        ctx.set_tensor_address("out", out.data_ptr())
        self.stream.wait_stream(torch.cuda.current_stream())
        if not ctx.execute_async_v3(self.stream.cuda_stream):
            raise RuntimeError("TensorRT execution failed")
        torch.cuda.current_stream().wait_stream(self.stream)
        return out.float()


def make_trt_unet(unet, weights_path, precision, log=print):
    """-> (callable, info). Exports the ONNX if needed, builds / loads the engine."""
    t = time.time()
    onnx_path = onnx_path_for(weights_path)
    if not os.path.isfile(onnx_path):
        export_onnx(unet, onnx_path, log)
    path, info = get_engine(onnx_path, precision, log=log)
    r = TRTUnet(path)
    info["setup_s"] = round(time.time() - t, 1)
    return r, info
