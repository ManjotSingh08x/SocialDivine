"""Host-memory policy of the serve worker on the Orin (fix-orin-issues). None of this changes a computed value.

The Orin's CPU and GPU share 16 GB. Three things made the run's memory behave badly:

  - The page cache fills with the map. Each frame reads new windows of the ~25 GB GeoTIFF map; the kernel keeps
    them cached until free memory is gone. NvMap (the GPU allocator) does not reclaim page cache well: a large
    cudaMalloc then fails (`NvMapMemAllocInternalTagged ... error 12`) until torch's caching allocator frees its own
    cached blocks and retries. MAP_PAGECACHE_DROP: after each frame the map files' cached pages are dropped
    (posix_fadvise DONTNEED; no root needed, clean pages only; the pyramid, tokens and models stay cached).
  - numpy asks for transparent huge pages (madvise MADV_HUGEPAGE) on every array >= 4 MB. With the Orin's THP
    defrag setting "madvise", the first touch of such an array may run direct compaction in the page fault, while
    the thread holds the GIL: with the page cache full and memory fragmented this is where single map reads
    (crop render, DSMAC disc) took 10-20 s and stopped every Python thread. NUMPY_HUGEPAGE = False turns numpy's
    madvise off (THP may still be used when a huge page is free, without compaction stalls).
  - torch keeps a cuFFT plan per transform size (default up to 4096). DSMAC and the rerank transform sizes change
    with every frame, so the plan cache, and the GPU/host memory the plans hold, grew for the whole run.
    CUFFT_PLAN_CACHE_MAX bounds it (a plan for a given size is rebuilt identically when needed again).
  - Stalls of 10-25 s in a single map read: the Orin's NVMe (WD Green SN350, DRAM-less) sometimes completes a read
    only after 20-24 s (/proc/diskstats: read time jumps by 20364 / 24303 ms at completion, no sector completes in
    between, no kernel timeout or reset logged; memory free 3-4 GB, CPUs idle: not memory pressure). The stalled
    thread sits in D state in wait_on_page_bit_common, page-faulting into the pyramid memmap (sd/mapsrc.py). Software
    cannot make the drive faster; PYRAMID_IN_RAM keeps the pyramid (DSMAC discs, rerank tiles, crops coarser than
    MAX_NATIVE_DECIMATION) off the disk during frames. Native GeoTIFF reads of fine crops can still wait on the drive.
  - torch's caching allocator keeps every block it ever cudaMalloc'ed; the largest crops (stage 2 at high altitude:
    single 640 MB U-Net activations) leave GBs cached. CUDA_EMPTY_CACHE_MB: between frames, release the cache when it
    holds more than this, so the next large cudaMalloc does not meet a full NvMap.
"""
import os

from . import settings


def apply_process_policy(log=print):
    out = {}
    if not settings.NUMPY_HUGEPAGE:
        try:
            import numpy.core.multiarray as ma
            ma._set_madvise_hugepage(False)
            out["numpy_hugepage"] = False
        except Exception as e:   # another numpy: leave it
            out["numpy_hugepage"] = f"unchanged ({type(e).__name__})"
    if settings.CUFFT_PLAN_CACHE_MAX is not None:
        try:
            import torch
            if torch.cuda.is_available():
                torch.backends.cuda.cufft_plan_cache.max_size = int(settings.CUFFT_PLAN_CACHE_MAX)
                out["cufft_plan_cache_max"] = int(settings.CUFFT_PLAN_CACHE_MAX)
        except Exception as e:
            out["cufft_plan_cache_max"] = f"unchanged ({type(e).__name__})"
    log(f"host-memory policy: {out}, map page-cache drop {'on' if settings.MAP_PAGECACHE_DROP else 'off'}")
    return out


def after_frame(loc):
    """Between frames (after the answer is out): drop the map's page cache, release torch's cached GPU blocks when the
    caching allocator holds more than CUDA_EMPTY_CACHE_MB. Returns what was done (for the log)."""
    out = {}
    if settings.MAP_PAGECACHE_DROP and hasattr(getattr(loc, "maps", None), "drop_page_cache"):
        loc.maps.drop_page_cache()
    if settings.CUDA_EMPTY_CACHE_MB is not None:
        try:
            import torch
            if torch.cuda.is_available():
                r = torch.cuda.memory_reserved() / 2 ** 20
                if r > settings.CUDA_EMPTY_CACHE_MB:
                    torch.cuda.empty_cache()
                    out["empty_cache_mb"] = round(r - torch.cuda.memory_reserved() / 2 ** 20)
        except Exception:
            pass
    return out


def drop_file_cache(paths):
    """posix_fadvise(DONTNEED) on whole files: the kernel drops their clean cached pages. Errors are ignored."""
    for p in paths:
        try:
            fd = os.open(p, os.O_RDONLY)
        except OSError:
            continue
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        except (OSError, AttributeError):
            pass
        finally:
            os.close(fd)
