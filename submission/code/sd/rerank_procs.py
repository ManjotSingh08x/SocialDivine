"""Worker processes for the coarse rerank's CPU work (sd/rerank.py, settings.RERANK_PROCS), torch-free.

The rerank's RIFT keypoints / descriptors / matching and the CPU share of the CFOG features used to run in threads,
which held the GIL most of the time (Orin, 30 real400 frames: the process used 1.47 of 4 cores, each task got
24-41 % of a core). Here the same functions (sd.handcrafted rift_from_pc, rift_match, cfog_features) run in
spawned processes on the same array contents, so the results are identical by construction (scripts/kernels/
equiv_rerank.py checks it). Arrays travel through shared memory, not pickles:

  per tile slot i (RERANK_N slots of TILE_PX^2):  gray f32, valid bool, M f32, m f32, mim u8   (parent writes)
  per CFOG slot s (the CPU share of each batch):  feat (9, T, T) f32, inner bool                (worker writes)
  per frame:                                      pq (K, 2) f32, dq (K, D) f32 of the query     (parent writes)

Tasks carry only indices, sizes and the budget's deadline; they return small results.
"""
import math
import time
from multiprocessing import shared_memory

import numpy as np

_A = {}        # worker side: key -> ndarray view on the parent's shared memory
_SHM = []      # keep the worker's SharedMemory handles alive


def _attach(spec):
    """Worker initializer: map the parent's shared memory blocks. spec: key -> (name, shape, dtype str)."""
    import cv2
    cv2.setNumThreads(1)
    for key, (name, shape, dtype) in spec.items():
        shm = shared_memory.SharedMemory(name=name)
        _SHM.append(shm)
        _A[key] = np.ndarray(shape, np.dtype(dtype), buffer=shm.buf)


def rift_task(i, nq, tol, norient, patch, deadline):
    """(i, RIFT inliers of tile slot i against the frame's query) as HandcraftedReranker's thread task."""
    if time.time() > deadline:
        return i, math.nan
    from . import handcrafted as hc
    pt, dt = hc.rift_from_pc(_A["gray"][i], _A["valid"][i], _A["M"][i], _A["m"][i], _A["mim"][i], norient, patch)
    return i, float(hc.rift_match(_A["pq"][:nq], _A["dq"][:nq], pt, dt, tol)[0])


def cfog_task(i, slot, n_orient, sigma, deadline):
    """CFOG features of tile slot i into feature slot `slot`: (i, done)."""
    if time.time() > deadline:
        return i, False
    from . import handcrafted as hc
    f, inner = hc.cfog_features(_A["gray"][i], _A["valid"][i], n_orient, sigma)
    _A["feat"][slot] = f
    _A["inner"][slot] = inner
    return i, True


class Procs:
    """Parent side: shared memory blocks + the spawn process pool (sd.hh.workers.start_pool)."""

    def __init__(self, n_workers, n_tiles, tile_px, n_feat, n_orient=9, max_kp=1024, desc_dim=216):
        T = tile_px
        shapes = {"gray": ((n_tiles, T, T), "float32"), "valid": ((n_tiles, T, T), "bool"),
                  "M": ((n_tiles, T, T), "float32"), "m": ((n_tiles, T, T), "float32"),
                  "mim": ((n_tiles, T, T), "uint8"), "feat": ((n_feat, n_orient, T, T), "float32"),
                  "inner": ((n_feat, T, T), "bool"), "pq": ((max_kp, 2), "float32"),
                  "dq": ((max_kp, desc_dim), "float32")}
        self.shm, self.a, spec = [], {}, {}
        for key, (shape, dtype) in shapes.items():
            nbytes = max(1, int(np.prod(shape)) * np.dtype(dtype).itemsize)
            shm = shared_memory.SharedMemory(create=True, size=nbytes)
            self.shm.append(shm)
            self.a[key] = np.ndarray(shape, np.dtype(dtype), buffer=shm.buf)
            spec[key] = (shm.name, shape, dtype)
        self.n_tiles, self.n_feat, self.max_kp, self.desc_dim = n_tiles, n_feat, max_kp, desc_dim
        from .hh.workers import start_pool
        self.pool = start_pool(n_workers, initializer=_attach, initargs=(spec,))

    def fits(self, n_tiles, n_feat, pq, dq):
        return (n_tiles <= self.n_tiles and n_feat <= self.n_feat and len(pq) <= self.max_kp
                and (len(dq) == 0 or dq.shape[1] == self.desc_dim))

    def set_query(self, pq, dq):
        n = len(pq)
        if n:
            self.a["pq"][:n] = pq
            self.a["dq"][:n] = dq
        return n

    def close(self):
        try:
            self.pool.shutdown(wait=False, cancel_futures=True)
        finally:
            for shm in self.shm:
                try:
                    shm.close()
                    shm.unlink()
                except Exception:
                    pass
