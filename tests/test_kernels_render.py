"""GPU map render (MapSet.render_gpu, thermal_geoloc/kernels/csrc/render.cu) against MapSet.render.

    GEOLOC_KERNEL_DUMPS=/dumps GEOLOC_MAP=/data/map GEOLOC_PREPROCESS=/data/preprocess \\
        python3 -m pytest -q -s tests/test_kernels_render.py

1. Experiment: which rounding of float64 interpolation (imode) and bilinear sum (rmode) reproduce
   _interp_grid and cv2.remap per map file window (report only).
2. Proof: render_gpu with mapsrc.RENDER_IMODE / RENDER_RMODE is bit-identical to render (image
   and validity) on every disc and leaves no GPU memory allocated.
"""
import glob
import os
import statistics
import time

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
torch = pytest.importorskip("torch")
pytest.importorskip("rasterio")

from thermal_geoloc import kernels, mapsrc, settings
from thermal_geoloc.mapsrc import MapSet, load_index

CUDA = torch.cuda.is_available()
OPS = kernels.load() if CUDA else None
needs_lib = pytest.mark.skipif(
    OPS is None, reason=f"thermal_geoloc.kernels library unavailable: {kernels.error()}"
)
DUMPS = sorted(
    glob.glob(
        os.path.join(
            os.path.expanduser(os.environ.get("GEOLOC_KERNEL_DUMPS", "/nonexistent")),
            "*.npz",
        )
    )
)
HAVE_MAP = os.path.isfile(os.path.join(settings.PREPROCESS_DIR, "index.json"))
needs_data = pytest.mark.skipif(not (DUMPS and HAVE_MAP), reason="needs GEOLOC_KERNEL_DUMPS + map + preprocess")
DEV = torch.device("cuda") if CUDA else None


@pytest.fixture(scope="module")
def maps():
    return MapSet.from_index(load_index(settings.PREPROCESS_DIR), settings.MAP_DIR, settings.PREPROCESS_DIR)


def discs():
    for p in DUMPS:
        d = np.load(p)
        yield os.path.basename(p)[:10], float(d["lat_sc"]), float(d["lon_sc"]), float(d["dsmac_gsd"]), int(d["dsmac_px"])


def windows(maps, lat, lon, gsd, px):
    """Per map file with a window: (plan, reference map_x, map_y, img window, cov window) as MapSource.render."""
    out = []
    for src in maps.sources:
        plan = src._plan(lat, lon, gsd, px, px)
        if plan is None or plan is mapsrc._EMPTY:
            continue
        raster, mx, my, rows, cols = plan
        s, v = (mapsrc._U8_LUT[raster[1]], raster[1] > 0) if raster[0] == "u8" else (raster[1], raster[2])
        map_x = mapsrc._interp_grid(mx, px, px, rows, cols)
        map_y = mapsrc._interp_grid(my, px, px, rows, cols)
        img = cv2.remap(s, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        cov = cv2.remap(
            v.astype(np.float32), map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0
        )
        out.append((plan, map_x, map_y, img, cov))
    return out


def kernel_window(plan, px, imode, rmode):
    raster, mx, my, (v0, v1), (u0, u1) = plan
    Ay = mapsrc._interp_weights(px, v0, v1)
    k0, aw, _ = mapsrc._interp_cols(px, u0, u1)
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).to(DEV)  # noqa: E731
    lut, tab = mapsrc._gpu_tables(DEV)
    img = torch.zeros((px, px), dtype=torch.float32, device=DEV)
    acc = torch.zeros((px, px), dtype=torch.bool, device=DEV)
    dbg = torch.empty((4, v1 - v0, u1 - u0), dtype=torch.float32, device=DEV)
    s_t, v_t = (t(raster[1]), None) if raster[0] == "u8" else (t(raster[1]), t(raster[2].astype(np.uint8)))
    OPS.render_window(
        t(Ay @ np.asarray(mx, np.float64)),
        t(Ay @ np.asarray(my, np.float64)),
        t(k0),
        t(aw),
        s_t,
        v_t,
        lut,
        tab,
        img,
        acc,
        v0,
        u0,
        imode,
        rmode,
        dbg,
    )
    return dbg.cpu().numpy()


def frac_equal(a, b):
    return float(np.mean(a.view(np.uint32) == b.view(np.uint32)))


@needs_lib
@needs_data
def test_experiment_modes(maps):
    print()
    for name, lat, lon, gsd, px in list(discs())[:6]:
        for wi, (plan, map_x, map_y, img, cov) in enumerate(windows(maps, lat, lon, gsd, px)):
            parts = []
            for im in range(3):
                d = kernel_window(plan, px, im, 0)
                parts.append(f"i{im} map {min(frac_equal(d[0], map_x), frac_equal(d[1], map_y)):7.3%}")
            for rm in range(4):
                d = kernel_window(plan, px, mapsrc.RENDER_IMODE, rm)
                parts.append(f"r{rm} img {frac_equal(d[2], img):7.3%} cov {frac_equal(d[3], cov):7.3%}")
            print(f"{name} file{wi} {plan[0][0]} {map_x.shape}  " + " | ".join(parts), flush=True)


def timed(fn, reps=3):
    fn()
    ts = []
    for _ in range(reps):
        torch.cuda.synchronize()
        t = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t)
    return statistics.median(ts) * 1e3


@needs_lib
@needs_data
def test_render_gpu_bit_identical(maps):
    rows, bad = [], []
    mapsrc._gpu_tables(DEV)   # one-time per-device LUT + weight table is a cache, not a leak
    for name, lat, lon, gsd, px in discs():
        img, val = maps.render(lat, lon, gsd, px, px)
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        gi, gv = maps.render_gpu(lat, lon, gsd, px, px, DEV)
        same_i = np.array_equal(gi.cpu().numpy().view(np.uint32), img.view(np.uint32))
        same_v = np.array_equal(gv.cpu().numpy(), val)
        del gi, gv
        torch.cuda.synchronize()
        leak = torch.cuda.memory_allocated() - base
        t_cpu = timed(
            lambda: [torch.from_numpy(np.ascontiguousarray(a, np.float32)).to(DEV) for a in maps.render(lat, lon, gsd, px, px)]
        )
        t_gpu = timed(lambda: maps.render_gpu(lat, lon, gsd, px, px, DEV))
        rows.append((name, px, gsd, same_i, same_v, leak, t_cpu, t_gpu))
        if not (same_i and same_v and leak == 0):
            bad.append(name)
    print(f"\nimode {mapsrc.RENDER_IMODE} rmode {mapsrc.RENDER_RMODE}; cv2 {cv2.__version__}")
    print(
        f"{'frame':10s} {'px':>5s} {'gsd':>5s} {'img==':>6s} {'val==':>6s} {'leak':>5s} {'cpu ms':>7s} "
        f"{'gpu ms':>7s} {'x':>5s}"
    )
    for n, px, g, a, b, lk, tc, tg in rows:
        print(f"{n:10s} {px:5d} {g:5.2f} {str(a):>6s} {str(b):>6s} {lk:5d} {tc:7.0f} {tg:7.0f} {tc / tg:5.1f}")
    tc, tg = sum(r[6] for r in rows), sum(r[7] for r in rows)
    print(
        f"{len(rows)} discs: identical {len(rows) - len(bad)}/{len(rows)}; render + upload {tc:.0f} ms -> "
        f"GPU render {tg:.0f} ms ({tc / tg:.1f}x)"
    )
    assert not bad, f"not bit-identical (or leaking): {bad}"
