"""Resource statistics for result summaries: process peak RSS, CUDA peak allocation, store sizes on disk.

Peak RSS is the whole process's high-water mark (getrusage), so run one config per process when it must be
attributed to that config (kratos_run.sh does). Numbers are from the machine that ran the evaluation (kratos), not
the Jetson.
"""
from __future__ import annotations

import os
import resource
from typing import Dict, Iterable

import numpy as np


def reset_gpu_peak() -> None:
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:  # noqa: BLE001
        pass


def gpu_peak_mb():
    try:
        import torch
        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated() / 2 ** 20, 1)
    except Exception:  # noqa: BLE001
        pass
    return None


def rss_peak_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)   # Linux: KiB


def store_bytes(processed_dir: str, names: Iterable[str]) -> Dict[str, int]:
    """{store: bytes on disk} for store names (fused "a+b" names are split into their parts)."""
    out = {}
    for n in names:
        for part in n.split("+"):
            d = os.path.join(processed_dir, "stores", part)
            if os.path.isdir(d):
                out[part] = sum(os.path.getsize(os.path.join(d, f)) for f in os.listdir(d))
    return out


def pct(values, qs=(50, 90, 99)) -> Dict[str, float]:
    v = np.asarray([x for x in values if x is not None], np.float64)
    return {f"p{q}": (float(np.percentile(v, q)) if v.size else float("nan")) for q in qs}
