"""Runtime control of OpenBLAS thread count for loaded NumPy/OpenCV libraries.

The coarse stage executes small matrix products concurrently across threads (map control-grid
interpolation, RIFT descriptor matching). Bounding OpenBLAS to 1 thread avoids lock contention
across worker threads without affecting numerical results.
"""
import ctypes

_SYMBOLS = ("openblas_set_num_threads64_", "openblas_set_num_threads", "scipy_openblas_set_num_threads64_")
_GET = ("openblas_get_num_threads64_", "openblas_get_num_threads", "scipy_openblas_get_num_threads64_")


def _libs():
    import numpy  # noqa: F401  (loads its OpenBLAS)
    paths = []
    try:
        with open("/proc/self/maps") as f:
            for line in f:
                p = line.split()[-1] if len(line.split()) >= 6 else ""
                if "openblas" in p.lower() and p not in paths:
                    paths.append(p)
    except OSError:
        pass
    out = []
    for p in paths:
        try:
            out.append((p, ctypes.CDLL(p)))
        except OSError:
            pass
    return out


def get_threads():
    """{library path: threads} of the loaded OpenBLAS libraries."""
    res = {}
    for p, lib in _libs():
        for s in _GET:
            if hasattr(lib, s):
                res[p] = int(getattr(lib, s)())
                break
    return res


def set_threads(n):
    """Set every loaded OpenBLAS to n threads (or, n a dict as get_threads returns, each library to its own count;
    opencv-python bundles a second OpenBLAS); returns {path: threads before}. No-op without OpenBLAS."""
    before = get_threads()
    for p, lib in _libs():
        k = n.get(p) if isinstance(n, dict) else n
        if k is None:
            continue
        for s in _SYMBOLS:
            if hasattr(lib, s):
                getattr(lib, s)(ctypes.c_int(int(k)))
                break
    return before
