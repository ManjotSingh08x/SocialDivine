"""Custom CUDA / C++ kernels for the per-image pipeline, registered as torch.ops.sdk.*.

The library is prebuilt (sd/kernels/build.py, on the Orin for sm_87) and shipped as lib/_sdk_sm<major><minor>.so
with lib/BUILD.json (the torch version it was built against). The image is CUDA runtime only and runs read-only
with no network, so nothing is compiled at run time.

Every call site keeps its Python reference: `enabled(name)` is True only when settings.KERNELS[name] is on AND the
library loaded. Any load failure (missing .so, other GPU arch, torch mismatch) is logged once and the Python path
runs instead.
"""
import json
import os
import sys
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
LIB_DIR = os.path.join(HERE, "lib")

_state = {"tried": False, "ops": None, "error": None}
_LOAD_LOCK = threading.Lock()


def arch_tag():
    """'sm87' for the current CUDA device, None without CUDA."""
    import torch
    if not torch.cuda.is_available():
        return None
    major, minor = torch.cuda.get_device_capability()
    return f"sm{major}{minor}"


def lib_path(arch=None):
    return os.path.join(LIB_DIR, f"_sdk_{arch or arch_tag()}.so")


def load():
    """torch.ops.sdk once the library is loaded, else None (reason in error())."""
    if _state["tried"]:
        return _state["ops"]
    with _LOAD_LOCK:
        if _state["tried"]:
            return _state["ops"]
        try:
            import torch
            arch = arch_tag()
            if arch is None:
                raise RuntimeError("no CUDA device")
            path = lib_path(arch)
            if not os.path.isfile(path):
                raise FileNotFoundError(path)
            meta_path = os.path.join(LIB_DIR, "BUILD.json")
            built = json.load(open(meta_path)).get(arch, {}) if os.path.isfile(meta_path) else {}
            if built.get("torch") != torch.__version__:
                raise RuntimeError(f"{os.path.basename(path)} built for torch {built.get('torch')}, "
                                   f"running {torch.__version__}")
            torch.ops.load_library(path)
            _state["ops"] = torch.ops.sdk
        except Exception as e:  # any failure: Python fallback
            _state["error"] = repr(e)
            print(f"sd.kernels unavailable, Python fallback: {e!r}"[:300], file=sys.stderr, flush=True)
        finally:
            _state["tried"] = True
        return _state["ops"]


def error():
    return _state["error"]


def enabled(name):
    from .. import settings
    return bool(settings.KERNELS.get(name, False)) and load() is not None
