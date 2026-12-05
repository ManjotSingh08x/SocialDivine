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
import mmap
import os

from . import settings


def raise_nofile_limit(target=65536):
    """Raise soft RLIMIT_NOFILE up to min(hard, target) to prevent EMFILE on large multi-scene maps."""
    try:
        import resource
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        if hard == resource.RLIM_INFINITY:
            new_soft = max(soft, int(target))
        else:
            new_soft = max(soft, min(hard, int(target)))
        if new_soft > soft:
            resource.setrlimit(resource.RLIMIT_NOFILE, (new_soft, hard))
            return new_soft
        return soft
    except (ImportError, OSError, ValueError):
        return None


def madvise_dontneed(arr):
    """Unmap clean file-backed PTEs from a numpy memmap before posix_fadvise so Linux actually reclaims pages."""
    mm = getattr(arr, "_mmap", None)
    if mm is None:
        return False
    try:
        mm.madvise(mmap.MADV_DONTNEED)
        return True
    except (OSError, AttributeError, ValueError):
        return False


def apply_process_policy(log=print):
    out = {}
    nofile = raise_nofile_limit()
    if nofile is not None:
        out["rlimit_nofile"] = int(nofile)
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


def _mem_available_mb():
    """Linux MemAvailable in MiB from /proc/meminfo, or None if unavailable."""
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return float(line.split()[1]) / 1024.0
    except OSError:
        return None
    return None


def after_frame(loc):
    """Between frames (after the answer is out): drop the map's page cache, evict mmap pyramid/token page cache when
    MemAvailable dips below MMAP_PAGECACHE_DROP_AVAIL_MB (10,000 km2 Orin safety), and release torch's cached GPU
    blocks when the caching allocator holds more than CUDA_EMPTY_CACHE_MB. Returns what was done (for the log)."""
    out = {}
    if settings.MAP_PAGECACHE_DROP and hasattr(getattr(loc, "maps", None), "drop_page_cache"):
        loc.maps.drop_page_cache()
    avail_thresh = getattr(settings, "MMAP_PAGECACHE_DROP_AVAIL_MB", 5120)
    if settings.MAP_PAGECACHE_DROP and avail_thresh is not None:
        avail_mb = _mem_available_mb()
        if avail_mb is not None and avail_mb < float(avail_thresh):
            madv_cnt = 0
            tok_mm = getattr(loc, "_tokens_mmap", None)
            if madvise_dontneed(tok_mm):
                madv_cnt += 1
            maps_obj = getattr(loc, "maps", None)
            if hasattr(maps_obj, "madvise_drop_pyramids"):
                madv_cnt += int(maps_obj.madvise_drop_pyramids())
            mmap_paths = []
            if hasattr(maps_obj, "mmap_pyramid_paths"):
                mmap_paths.extend(maps_obj.mmap_pyramid_paths())
            tok_p = getattr(loc, "tokens_path", None)
            if tok_p and os.path.isfile(tok_p):
                mmap_paths.append(tok_p)
            if mmap_paths:
                drop_file_cache(mmap_paths)
                out["mmap_cache_drop_files"] = len(mmap_paths)
                out["mmap_madvise_dropped"] = madv_cnt
                out["mem_avail_mb"] = round(avail_mb, 1)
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
