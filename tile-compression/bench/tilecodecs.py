"""The codecs under test, all single-threaded. Shared by compress_bench.py (laptop) and decode_bench.py (Jetson).

CODECS maps a name to a factory: make(bits) -> (encode(tile) -> bytes, decode(blob, shape) -> buffer).
tile is a C-contiguous (bands, h, w) uint16 array; the decoded buffer (bytes or array) holds the
same shape's uint16 values. bits is the data's real bit depth (e.g. 15 for this scene, 11 for
Cartosat-3); only the lossy JPEG-XL codecs use it, so their quality is relative to the data's range
rather than the full 16-bit range. Decoding needs no bits.

Image codecs (JPEG-LS, JPEG-XL) code each band as its own grayscale image; the blob is a small
header (band count + each band's length) and the bands' codestreams.

LOSSY maps each lossy codec to its guaranteed max error in DN (None = no guarantee).
"""
import struct
import zlib

import numpy as np


def _bytes_codec(enc, dec):
    return (lambda t: enc(t.data)), (lambda b, shape: dec(b))


def _zstd(level):
    import zstandard
    c, d = zstandard.ZstdCompressor(level=level), zstandard.ZstdDecompressor()  # threads=0: single-threaded
    return _bytes_codec(c.compress, d.decompress)


def _blosc2():
    import blosc2
    blosc2.set_nthreads(1)
    return _bytes_codec(lambda b: blosc2.compress(b, typesize=2, clevel=5, filter=blosc2.Filter.BITSHUFFLE,
                                                  codec=blosc2.Codec.ZSTD), blosc2.decompress)


def _lz4():
    import lz4.frame
    return _bytes_codec(lz4.frame.compress, lz4.frame.decompress)


def _deflate():
    return _bytes_codec(lambda b: zlib.compress(b, 6), zlib.decompress)


def _per_band(enc_band, dec_band):
    """Encode each band of a (C, h, w) tile as its own image; blob = <I C> <I len>*C + codestreams."""
    def encode(tile):
        parts = [enc_band(np.ascontiguousarray(tile[i])) for i in range(tile.shape[0])]
        return struct.pack(f"<{len(parts) + 1}I", len(parts), *map(len, parts)) + b"".join(parts)

    def decode(blob, shape):
        n = struct.unpack_from("<I", blob)[0]
        lens = struct.unpack_from(f"<{n}I", blob, 4)
        out = np.empty(shape, dtype=np.uint16)
        off = 4 + 4 * n
        for i, ln in enumerate(lens):
            out[i] = dec_band(blob[off:off + ln])
            off += ln
        return out
    return encode, decode


def _jpegls(near):
    import imagecodecs
    return _per_band(lambda b: imagecodecs.jpegls_encode(b, level=near), imagecodecs.jpegls_decode)


def _jxl(distance, bits):
    import imagecodecs
    dec = lambda b: imagecodecs.jpegxl_decode(b, numthreads=1)  # noqa: E731
    if distance is None:  # lossless; effort 3: about as small as effort 7 here, ~10x faster to encode
        return _per_band(lambda b: imagecodecs.jpegxl_encode(b, lossless=True, effort=3, numthreads=1), dec)
    return _per_band(lambda b: imagecodecs.jpegxl_encode(b, distance=distance, effort=3, bitspersample=bits,
                                                         numthreads=1), dec)


CODECS = {
    "zstd-3": lambda bits=16: _zstd(3),
    "zstd-19": lambda bits=16: _zstd(19),
    "blosc2": lambda bits=16: _blosc2(),            # bitshuffle (typesize 2) + zstd level 5
    "lz4": lambda bits=16: _lz4(),                  # lz4 frame, default level
    "deflate": lambda bits=16: _deflate(),          # zlib level 6
    "jpegls": lambda bits=16: _jpegls(0),           # JPEG-LS (CharLS) lossless
    "jpegls-near1": lambda bits=16: _jpegls(1),     # JPEG-LS near-lossless: every pixel within +-1 DN
    "jpegls-near2": lambda bits=16: _jpegls(2),
    "jpegls-near3": lambda bits=16: _jpegls(3),
    "jxl": lambda bits=16: _jxl(None, bits),        # JPEG-XL lossless, effort 3
    "jxl-d0.5": lambda bits=16: _jxl(0.5, bits),    # JPEG-XL lossy, butteraugli distance 0.5 / 1 / 2, effort 3
    "jxl-d1": lambda bits=16: _jxl(1.0, bits),
    "jxl-d2": lambda bits=16: _jxl(2.0, bits),
}
LOSSY = {"jpegls-near1": 1, "jpegls-near2": 2, "jpegls-near3": 3, "jxl-d0.5": None, "jxl-d1": None, "jxl-d2": None}


def nbytes(buf):
    return buf.nbytes if isinstance(buf, np.ndarray) else len(buf)


def as_array(buf, shape):
    return buf.reshape(shape) if isinstance(buf, np.ndarray) else np.frombuffer(buf, dtype=np.uint16).reshape(shape)


def versions():
    import platform
    out = {"python": platform.python_version(), "numpy": np.__version__}
    for mod in ("zstandard", "lz4", "blosc2", "imagecodecs"):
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
