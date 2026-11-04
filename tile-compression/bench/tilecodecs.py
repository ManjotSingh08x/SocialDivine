"""The lossless codecs under test, all single-threaded. Shared by compress_bench.py (laptop) and decode_bench.py (Jetson).

CODECS maps a name to a factory returning (encode(buffer) -> bytes, decode(bytes) -> bytes).
"""
import zlib


def _zstd(level):
    import zstandard
    c, d = zstandard.ZstdCompressor(level=level), zstandard.ZstdDecompressor()  # threads=0: single-threaded
    return c.compress, d.decompress


def _blosc2():
    import blosc2
    blosc2.set_nthreads(1)
    enc = lambda b: blosc2.compress(b, typesize=2, clevel=5, filter=blosc2.Filter.BITSHUFFLE, codec=blosc2.Codec.ZSTD)  # noqa: E731
    return enc, blosc2.decompress


def _lz4():
    import lz4.frame
    return lz4.frame.compress, lz4.frame.decompress


def _deflate():
    return (lambda b: zlib.compress(b, 6)), zlib.decompress


CODECS = {
    "zstd-3": lambda: _zstd(3),
    "zstd-19": lambda: _zstd(19),
    "blosc2": _blosc2,      # bitshuffle (typesize 2) + zstd level 5
    "lz4": _lz4,            # lz4 frame, default level
    "deflate": _deflate,    # zlib level 6
}


def versions():
    import platform
    import numpy as np
    out = {"python": platform.python_version(), "numpy": np.__version__}
    for mod in ("zstandard", "lz4", "blosc2"):
        try:
            out[mod] = __import__(mod).__version__
        except Exception as e:  # noqa: BLE001
            out[mod] = f"missing ({e})"
    return out


def cpu_model():
    import platform
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.lower().startswith(("model name", "hardware")):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()
