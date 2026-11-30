"""XoFTR with its static part in TensorRT (settings.XOFTR_BACKEND = "trt").

Split: normalisation + ResNet backbone + positional encoding + coarse linear transformer are fixed-shape for
given input sizes and go to a TensorRT engine (ONNX from scripts/jetson_ablations/xoftr_trt.py export, dynamic H/W).
Coarse matching, fine process and fine matching pick a variable number of matches and stay in PyTorch,
unchanged. The maths is XoFTR.forward's, so the outputs are the same matches up to precision.

Engines: settings.TRT_ENGINE_MODE = "startup" builds one into /tmp at every start (the evaluation's rule);
"cache" reuses TRT_CACHE_DIR/<key>.engine or builds it there. The key covers the ONNX file, the precision,
the TensorRT version, the GPU and the shape profile, so a stale or foreign engine is never loaded.
"""
import hashlib
import json
import os
import sys
import time

import torch
import torch.nn as nn

from . import settings

OUTPUTS = ["feat_c0", "feat_c1", "c0_pre", "c1_pre", "m0", "m1", "f0", "f1"]
# (min, opt, max) input shapes; inputs are padded to multiples of 8 (models.XoFTRMatcher._tensor).
# query at camera GSD / MATCH_UPSAMPLE (<= ~700 px), crop <= MATCH_LONG_SIDE -> max = the cap + 64, multiple of 8.
_CROP_MAX = (max(settings.MATCH_LONG_SIDE, settings.MATCH_LONG_SIDE_LOW[1]) + 64 + 7) // 8 * 8
PROFILE = {"image0": ((1, 1, 64, 64), (1, 1, 448, 464), (1, 1, 704, 704)),
           "image1": ((1, 1, 128, 128), (1, 1, 928, 928), (1, 1, _CROP_MAX, _CROP_MAX))}
SYSTEM_TRT = "/usr/lib/python3.10/dist-packages"  # JetPack's bindings (a venv may not see them)


def import_trt():
    try:
        import tensorrt as trt
    except ImportError:
        if SYSTEM_TRT not in sys.path and os.path.isdir(SYSTEM_TRT):
            sys.path.append(SYSTEM_TRT)
        import tensorrt as trt
    return trt


class XoFTRStatic(nn.Module):
    """image0 (1,1,H0,W0), image1 (1,1,H1,W1) in [0,1] -> coarse features after the transformer + skips."""

    def __init__(self, m):
        super().__init__()
        self.backbone, self.pos, self.coarse = m.backbone, m.pos_encoding, m.loftr_coarse

    def forward(self, image0, image1):
        eps = 1e-6
        i0 = (image0 - image0.mean(dim=[2, 3], keepdim=True)) / (image0.std(dim=[2, 3], keepdim=True) + eps)
        i1 = (image1 - image1.mean(dim=[2, 3], keepdim=True)) / (image1.std(dim=[2, 3], keepdim=True) + eps)
        c0, m0, f0 = self.backbone(i0)
        c1, m1, f1 = self.backbone(i1)
        a = self.pos(c0).flatten(2).transpose(1, 2)  # n (h w) c
        b = self.pos(c1).flatten(2).transpose(1, 2)
        a, b = self.coarse(a, b, None, None)
        return a, b, c0, c1, m0, m1, f0, f1


def finish(m, im0, im1, feats):
    """The dynamic part of XoFTR.forward, unchanged, from the static part's outputs. Returns the data dict."""
    a, b, c0, c1, m0, m1, f0, f1 = feats
    data = {"image0": im0, "image1": im1, "bs": 1, "hw0_i": im0.shape[2:], "hw1_i": im1.shape[2:],
            "hw0_c": c0.shape[2:], "hw1_c": c1.shape[2:], "hw0_m": m0.shape[2:], "hw1_m": m1.shape[2:],
            "hw0_f": f0.shape[2:], "hw1_f": f1.shape[2:]}
    m.coarse_matching(a, b, data)
    u0, u1 = m.fine_process(f0, f1, m0, m1, a, b, c0, c1, data)
    m.fine_matching(u0, u1, data)
    return data


def export_onnx(model, path):
    s = XoFTRStatic(model).eval().cpu()
    im0, im1 = torch.rand(1, 1, 448, 464), torch.rand(1, 1, 928, 928)
    dyn = {"image0": {2: "h0", 3: "w0"}, "image1": {2: "h1", 3: "w1"}}
    for o, (h, w) in zip(OUTPUTS, [("L", None), ("S", None), ("h0c", "w0c"), ("h1c", "w1c"), ("h0m", "w0m"),
                                   ("h1m", "w1m"), ("h0f", "w0f"), ("h1f", "w1f")]):
        dyn[o] = {1: h} if w is None else {2: h, 3: w}
    with torch.inference_mode():
        torch.onnx.export(s, (im0, im1), path, input_names=["image0", "image1"], output_names=OUTPUTS,
                          dynamic_axes=dyn, opset_version=17, do_constant_folding=True, dynamo=False)
    return s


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
    if precision == "bf16":
        cfg.set_flag(trt.BuilderFlag.BF16)
    elif precision == "fp16":
        cfg.set_flag(trt.BuilderFlag.FP16)
    elif precision != "fp32":
        raise ValueError(f"precision {precision}")
    prof = builder.create_optimization_profile()
    for name, (mn, opt, mx) in PROFILE.items():
        prof.set_shape(name, mn, opt, mx)
    cfg.add_optimization_profile(prof)
    cfg.builder_optimization_level = int(settings.TRT_OPT_LEVEL)
    # timing cache: kernel timings from an earlier build (same GPU + TensorRT); only speeds up the build
    tc_in = settings.TRT_TIMING_CACHE
    blob_tc = b""
    if tc_in and os.path.isfile(tc_in):
        with open(tc_in, "rb") as f:
            blob_tc = f.read()
    cache = cfg.create_timing_cache(blob_tc)
    cfg.set_timing_cache(cache, ignore_mismatch=False)  # a cache from another device/version is rejected, not used
    t = time.time()
    blob = builder.build_serialized_network(net, cfg)
    if blob is None:
        raise RuntimeError("TensorRT engine build failed")
    tc_out = os.path.join(os.path.dirname(os.path.abspath(engine_path)), "xoftr_trt.timing_cache")
    try:
        with open(tc_out, "wb") as f:
            f.write(memoryview(cfg.get_timing_cache().serialize()))
    except OSError:
        pass
    log(f"timing cache: {'loaded ' + tc_in if blob_tc else 'none loaded'}; saved {tc_out} | opt level {cfg.builder_optimization_level}")
    os.makedirs(os.path.dirname(os.path.abspath(engine_path)), exist_ok=True)
    tmp = engine_path + f".tmp{os.getpid()}"
    with open(tmp, "wb") as f:
        f.write(blob)
    os.replace(tmp, engine_path)  # never leave a half-written engine for the next run
    secs = time.time() - t
    log(f"TensorRT {precision} engine built in {secs:.0f} s -> {engine_path} ({os.path.getsize(engine_path) / 2 ** 20:.0f} MB)")
    return secs


def engine_key(onnx_path, precision):
    trt = import_trt()
    h = hashlib.sha256()
    with open(onnx_path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    lvl = int(settings.TRT_OPT_LEVEL)
    # the default level 3 keeps the original key (engines built before this setting existed stay valid)
    h.update(json.dumps([precision, trt.__version__, gpu, PROFILE] + ([lvl] if lvl != 3 else []), sort_keys=True).encode())
    return f"xoftr_static_{precision}{'' if lvl == 3 else f'_o{lvl}'}_{h.hexdigest()[:16]}", {
        "precision": precision, "tensorrt": trt.__version__, "gpu": gpu, "onnx": os.path.abspath(onnx_path),
        "opt_level": int(settings.TRT_OPT_LEVEL)}


def get_engine(onnx_path=None, precision=None, mode=None, cache_dir=None, log=print):
    """Engine path per TRT_ENGINE_MODE. Returns (path, info dict with build_s / cached)."""
    onnx_path = onnx_path or settings.XOFTR_ONNX
    precision = precision or settings.TRT_PRECISION
    mode = mode or settings.TRT_ENGINE_MODE
    key, meta = engine_key(onnx_path, precision)
    if mode == "cache":
        d = cache_dir or settings.TRT_CACHE_DIR
        path = os.path.join(d, key + ".engine")
        if os.path.isfile(path):
            log(f"TensorRT engine from cache: {path}")
            return path, {**meta, "mode": mode, "cached": True, "build_s": 0.0, "path": path}
        try:
            os.makedirs(d, exist_ok=True)
            probe = os.path.join(d, f".w{os.getpid()}")
            open(probe, "w").close()
            os.remove(probe)
        except OSError:
            log(f"TensorRT cache {d} is not writable: building into /tmp instead")
            d = "/tmp/sd_trt"
            path = os.path.join(d, key + ".engine")
    elif mode == "startup":
        d = os.path.join("/tmp", "sd_trt_startup")
        path = os.path.join(d, key + ".engine")
    else:
        raise ValueError(f"TRT_ENGINE_MODE {mode}")
    secs = build_engine(onnx_path, path, precision, log)
    with open(path + ".json", "w") as f:
        json.dump({**meta, "build_s": round(secs, 1), "built": time.strftime("%Y-%m-%d %H:%M:%S")}, f, indent=1)
    return path, {**meta, "mode": mode, "cached": False, "build_s": secs, "path": path}


class TRTStatic:
    """Engine of XoFTRStatic with torch CUDA tensors as I/O (no host copies)."""

    def __init__(self, engine_path):
        trt = import_trt()
        self.trt = trt
        self.logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as f:
            self.engine = trt.Runtime(self.logger).deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f"cannot deserialize {engine_path} (built for another GPU / TensorRT version?)")
        self.ctx = self.engine.create_execution_context()
        self.stream = torch.cuda.Stream()
        self.dtypes = {n: {trt.float32: torch.float32, trt.float16: torch.float16, trt.bfloat16: torch.bfloat16}[
            self.engine.get_tensor_dtype(n)] for n in OUTPUTS}

    def __call__(self, im0, im1):
        ctx = self.ctx
        im0, im1 = im0.contiguous().float(), im1.contiguous().float()
        ctx.set_input_shape("image0", tuple(im0.shape))
        ctx.set_input_shape("image1", tuple(im1.shape))
        ctx.set_tensor_address("image0", im0.data_ptr())
        ctx.set_tensor_address("image1", im1.data_ptr())
        outs = []
        for name in OUTPUTS:
            t = torch.empty(tuple(ctx.get_tensor_shape(name)), dtype=self.dtypes[name], device="cuda")
            ctx.set_tensor_address(name, t.data_ptr())
            outs.append(t)
        self.stream.wait_stream(torch.cuda.current_stream())
        if not ctx.execute_async_v3(self.stream.cuda_stream):
            raise RuntimeError("TensorRT execution failed")
        torch.cuda.current_stream().wait_stream(self.stream)
        return [o.float() for o in outs]


class TRTForward:
    """Drop-in for XoFTR's forward(batch): fills mkpts0_f / mkpts1_f / mconf_f like the PyTorch model."""

    def __init__(self, model, engine_path):
        self.model, self.static = model, TRTStatic(engine_path)

    def __call__(self, batch):
        batch.update(finish(self.model, batch["image0"], batch["image1"], self.static(batch["image0"], batch["image1"])))
