"""Host-memory management policy for unified-memory edge GPUs (e.g., Jetson Orin NX 16 GB).

None of these settings alter numerical outputs:
  - MAP_PAGECACHE_DROP: drops clean GeoTIFF page cache via posix_fadvise(DONTNEED) after each frame
    so OS file cache does not starve NvMap CUDA allocations.
  - NUMPY_HUGEPAGE = False: disables numpy MADV_HUGEPAGE on large arrays to prevent compaction stalls.
  - CUFFT_PLAN_CACHE_MAX: caps cuFFT plan cache growth across varying per-frame transform sizes.
  - CUDA_EMPTY_CACHE_MB: releases idle PyTorch caching-allocator blocks between frames above threshold.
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
