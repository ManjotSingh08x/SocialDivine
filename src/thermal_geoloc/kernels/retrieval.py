"""CAEVL retrieval search with optional compiled CPU kernels, matching Localiser.candidates.

    tile_scores(toks, near, qt)        == toks[near].astype(np.float32) @ qt
    nms_topk(scores, e, n, tile_m, k)  == localise.nms_topk(scores, e, n, tile_m, k)
"""
import threading
import warnings

import numpy as np
import torch

from . import load
from .. import settings

_tls = threading.local()


def _buffer(n_floats):
    """Per-thread float32 scratch, grown on demand (a fresh 76 MB array per frame costs page faults)."""
    buf = getattr(_tls, "buf", None)
    if buf is None or buf.size < n_floats:
        buf = np.empty(max(n_floats, 1), np.float32)
        _tls.buf = buf
    return buf


def _t(a):
    with warnings.catch_warnings():   # read-only memmap slices: the kernels only read them
        warnings.simplefilter("ignore", UserWarning)
        return torch.from_numpy(a)


def usable(toks):
    return (isinstance(toks, np.ndarray) and toks.dtype == np.float16 and toks.ndim == 2
            and toks.flags["C_CONTIGUOUS"])


def tile_scores(toks, near, qt):
    near = np.ascontiguousarray(near, np.int64)
    n, D = len(near), toks.shape[1]
    B = _buffer(n * D)[: n * D].reshape(n, D)
    load().gather_f16_f32(_t(toks), _t(near), _t(B))
    return B @ qt


def nms_topk(scores, e, n, tile_m, k):
    order = np.argsort(-scores)
    r2 = (settings.NMS_RADIUS_TILES * tile_m) ** 2
    picked = load().greedy_nms(_t(np.ascontiguousarray(order, np.int64)), _t(np.ascontiguousarray(e, np.float64)),
                               _t(np.ascontiguousarray(n, np.float64)), float(r2), int(k))
    return picked.numpy()
