"""Worker-process side of sd/hh/pipeline.py (torch-free, as the reference's pool workers): candidate rendering
(online_bench.render_px, clean "ref" = fusion_sweep/match.render_task) and RIFT (fusion_sweep/match.rift_task).

start_pool() creates a spawn ProcessPoolExecutor and starts every worker at once with __main__'s file/spec hidden, so
the children do not re-import the parent's main script (scripts without a __main__ guard, e.g. scripts/run_frames.py,
would otherwise re-run in every child); the children get sys.path from the parent and import only this module.
"""
import concurrent.futures as cf
import multiprocessing
import sys
import time

import cv2
import numpy as np

from .. import geo
from . import handcrafted_ref as ref

_MAPS = None
_RIFT_Q = (None, None)


def _init_render(index, map_dir, pre_dir):
    global _MAPS
    cv2.setNumThreads(1)
    from ..mapsrc import MapSet
    _MAPS = MapSet.from_index(index, map_dir, pre_dir)


def _init_cv1():
    cv2.setNumThreads(1)


def _wait(s):
    time.sleep(s)
    return s


def render_px(job, maps=None):
    """(lat_sc, lon_sc, gsd, px, e[k], n[k]) -> gray f32 [k, px, px] in k/255 steps, valid (clean_mask 7, 3), ms."""
    lat_sc, lon_sc, gsd, px, e, n = job
    maps = maps or _MAPS
    lat, lon = geo.local_to_latlon(np.asarray(e), np.asarray(n), lat_sc, lon_sc)
    lat, lon = np.atleast_1d(lat), np.atleast_1d(lon)
    g = np.empty((len(e), px, px), np.float32)
    v = np.empty((len(e), px, px), bool)
    ms = np.empty(len(e))
    for i in range(len(e)):
        t = time.perf_counter()
        img, val = maps.render(float(lat[i]), float(lon[i]), gsd, px, px)
        g[i] = np.round(np.clip(img, 0, 1) * 255).astype(np.float32) / 255
        v[i] = ref.clean_mask(val, 7, 3)
        ms[i] = (time.perf_counter() - t) * 1e3
    return g, v, ms


def rift_task_timed(job):
    """RIFT descriptors from the GPU's PC output + rift_match against the query (query features once per worker and
    key) -> ((k, 4) inliers, matches, dx, dy; ms per candidate)."""
    global _RIFT_Q
    from .rift_cpu import rift_from_pc
    t = time.perf_counter()
    fid, qg, qv, qpc, vs, Ms, ms_, mims = job
    if _RIFT_Q[0] != fid:
        _RIFT_Q = (fid, rift_from_pc(qg, qv, qpc[0], qpc[1], qpc[2]))
    pq, dq = _RIFT_Q[1]
    out = np.empty((len(vs), 4))
    for i in range(len(vs)):
        pt, dt = rift_from_pc(None, vs[i], Ms[i], ms_[i], mims[i])
        inl, nm, sh = ref.rift_match(pq, dq, pt, dt, 3.0)
        out[i] = (inl, nm, sh[0], sh[1])
    return out, (time.perf_counter() - t) * 1e3 / max(1, len(vs))


class Inline:
    """Executor stand-in (workers = 0): runs the task in the calling process."""

    def __init__(self, fn_wrap=None):
        self.wrap = fn_wrap

    def submit(self, fn, *a):
        f = cf.Future()
        try:
            f.set_result(self.wrap(fn, *a) if self.wrap else fn(*a))
        except BaseException as e:  # noqa: BLE001
            f.set_exception(e)
        return f

    def shutdown(self, **kw):
        pass


def start_pool(n, initializer=None, initargs=()):
    """spawn ProcessPoolExecutor with all n workers started now, without re-importing the parent's __main__."""
    ex = cf.ProcessPoolExecutor(n, mp_context=multiprocessing.get_context("spawn"), initializer=initializer,
                                initargs=initargs)
    main = sys.modules.get("__main__")
    saved = {k: getattr(main, k) for k in ("__file__", "__spec__") if main is not None and hasattr(main, k)}
    try:
        if main is not None:
            main.__spec__ = None
            if "__file__" in saved:
                del main.__file__
        futs = [ex.submit(_wait, 0.3) for _ in range(n)]   # n busy tasks: one new process each
    finally:
        for k, v in saved.items():
            setattr(main, k, v)
    for f in futs:
        f.result()
    return ex
