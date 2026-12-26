"""Edge host-memory policy, diagnostics, LRU cache management, and runtime hardening checks.

    PYTHONPATH=src:. python3 -m pytest -q tests/test_edge_runtime.py
"""
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import types

import numpy as np
import pytest

from thermal_geoloc import diag, hostmem, serve, settings

SRC_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src"))

RUNTIME_SETTINGS_OFF = {
    "MAP_PAGECACHE_DROP": False,
    "NUMPY_HUGEPAGE": True,
    "CUFFT_PLAN_CACHE_MAX": None,
    "CUDA_EMPTY_CACHE_MB": None,
    "PYRAMID_IN_RAM": False,
    "DIAG": False,
    "DIAG_STDERR_TEE": False,
}


def _multiarray():
    try:
        import numpy._core.multiarray as ma
        return ma
    except ImportError:
        import numpy.core.multiarray as ma
        return ma


def test_drop_file_cache_is_harmless():
    with tempfile.NamedTemporaryFile() as f:
        f.write(b"x" * 100000)
        f.flush()
        hostmem.drop_file_cache([f.name, "/nonexistent/file"])
        assert open(f.name, "rb").read() == b"x" * 100000


def test_numpy_hugepage_switch_keeps_values():
    ma = _multiarray()
    if not hasattr(ma, "_set_madvise_hugepage"):
        pytest.skip("numpy build does not expose _set_madvise_hugepage")
    a = np.random.default_rng(0).random((1024, 1024)).astype(np.float32)
    ref = (a @ a[:, :8]).copy()
    old = ma._set_madvise_hugepage(False)
    try:
        b = np.array(a)
        assert np.array_equal(b @ b[:, :8], ref)
    finally:
        ma._set_madvise_hugepage(old)


def test_diag_frame_record_without_cuda():
    diag.frame_start()
    with diag.Read("render", (1.0, 4, 4)):
        pass
    info = {}
    diag.frame_end(info)
    diag.frame_idle()
    d = info["diag"]
    assert d["reads"] >= 1 and "vm" in d and "host_mb" in d


def test_pyramid_in_ram_renders_identically(tmp_path):
    """MapSource with PYRAMID_IN_RAM renders bit-identically to the memory-mapped pyramid."""
    rasterio = pytest.importorskip("rasterio")
    pytest.importorskip("cv2")
    from rasterio.transform import from_origin
    from thermal_geoloc import mapsrc

    rng = np.random.default_rng(1)
    W = H = 1024
    tif = tmp_path / "m.tif"
    with rasterio.open(
        tif, "w", driver="GTiff", width=W, height=H, count=1, dtype="uint16", nodata=0,
        crs="EPSG:32642", transform=from_origin(735400.0, 3014400.0, 0.28, 0.28), tiled=True,
    ) as d:
        d.write(rng.integers(1, 4000, (1, H, W), dtype=np.uint16))
    pyr = {}
    for f in (4, 8, 16):
        a = rng.integers(0, 256, (H // f, W // f), dtype=np.uint8)
        pyr[f] = str(tmp_path / f"p{f}.npy")
        np.save(pyr[f], a)
    old = settings.PYRAMID_IN_RAM
    try:
        out = []
        for flag in (False, True):
            settings.PYRAMID_IN_RAM = flag
            ms = mapsrc.MapSet([mapsrc.MapSource(str(tif), (100.0, 3000.0), pyr)])
            assert isinstance(ms.sources[0].pyramid[4], np.memmap) != flag
            lat0 = ms.sources[0].bounds_wgs84[1] + 0.001
            lon0 = ms.sources[0].bounds_wgs84[0] + 0.001
            out.append([ms.render(lat0, lon0, g, 200, 150) for g in (0.3, 0.8, 1.5, 2.5, 4.0)])
        for (i0, v0), (i1, v1) in zip(*out):
            assert np.array_equal(i0, i1) and np.array_equal(v0, v1)
    finally:
        settings.PYRAMID_IN_RAM = old


def test_every_runtime_setting_can_be_switched_off_by_overrides(tmp_path):
    """GEOLOC_OVERRIDES turns each edge host-memory/diagnostics setting off."""
    p = tmp_path / "ov.json"
    p.write_text(json.dumps(RUNTIME_SETTINGS_OFF))
    code = (
        "import json; from thermal_geoloc import settings as s; "
        f"print(json.dumps({{k: getattr(s, k) for k in {sorted(RUNTIME_SETTINGS_OFF)!r}}}))"
    )
    env = dict(os.environ, GEOLOC_OVERRIDES=str(p), PYTHONPATH=SRC_DIR)
    out = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True, env=env).stdout
    assert json.loads(out.strip().splitlines()[-1]) == RUNTIME_SETTINGS_OFF


def test_policy_off_changes_nothing():
    old = {k: getattr(settings, k) for k in RUNTIME_SETTINGS_OFF}
    try:
        for k, v in RUNTIME_SETTINGS_OFF.items():
            setattr(settings, k, v)
        assert "numpy_hugepage" not in hostmem.apply_process_policy(lambda *a: None)
        assert hostmem.after_frame(types.SimpleNamespace()) == {}
        info = {}
        diag.frame_end(info)
        assert info == {}
    finally:
        for k, v in old.items():
            setattr(settings, k, v)


def test_pyramid_lru_madvise_and_dataset_lru(tmp_path, monkeypatch):
    """_PyramidLRU bounds open memmaps, hostmem.after_frame triggers madvise/pagecache drop, and MapSet shares _lru."""
    pytest.importorskip("rasterio")
    pytest.importorskip("cv2")
    from thermal_geoloc import mapsrc

    paths = {}
    for i in range(10):
        p = tmp_path / f"m{i}_d4.npy"
        np.save(p, np.full((32, 32), i + 1, dtype=np.uint8))
        paths[i] = str(p)

    lru = mapsrc._PyramidLRU(max_open=3)
    lazy = mapsrc._LazyPyramid({4: paths[0], 8: paths[1]}, lru)
    assert len(lru._maps) == 0
    assert 4 in lazy and 8 in lazy and len(lazy) == 2
    assert len(lru._maps) == 0

    for i in range(10):
        arr = lru.get(paths[i])
        assert isinstance(arr, np.memmap)
        assert int(arr[0, 0]) == i + 1
        assert len(lru._maps) <= 3

    assert lru.madvise_dontneed() == 3

    tok_p = tmp_path / "tokens.npy"
    np.save(tok_p, np.ones((16, 16), dtype=np.float16))
    tok_mm = np.load(tok_p, mmap_mode="r")
    calls = []
    monkeypatch.setattr(hostmem, "_mem_available_mb", lambda: 1024.0)
    monkeypatch.setattr(hostmem, "drop_file_cache", lambda ps: calls.append(list(ps)))
    monkeypatch.setattr(settings, "MAP_PAGECACHE_DROP", True)
    monkeypatch.setattr(settings, "MMAP_PAGECACHE_DROP_AVAIL_MB", 5120)
    monkeypatch.setattr(settings, "CUDA_EMPTY_CACHE_MB", None)

    class _Maps:
        def drop_page_cache(self):
            pass

        def madvise_drop_pyramids(self):
            return lru.madvise_dontneed()

        def mmap_pyramid_paths(self):
            return [paths[0]]

    fake_loc = types.SimpleNamespace(maps=_Maps(), _tokens_mmap=tok_mm, tokens_path=str(tok_p))
    out = hostmem.after_frame(fake_loc)
    assert out["mmap_madvise_dropped"] == 4  # 1 tokens + 3 open pyramids
    assert out["mmap_cache_drop_files"] == 2
    assert len(calls) == 1
    lru.close_all()

    shared_lru = mapsrc._DatasetLRU(max_open=8)
    s1 = types.SimpleNamespace(_lru=shared_lru, _pyr_lru=None, pyramid_in_ram=True)
    ms = mapsrc.MapSet([s1], max_open_files=8)
    assert ms._lru is shared_lru


def test_disklg_extract_bigpatch_corners_sparse_mask():
    torch = pytest.importorskip("torch")
    from thermal_geoloc.disklg import DiskLG

    stub = object.__new__(DiskLG)
    stub.device = torch.device("cpu")
    img = np.ones((128, 128), dtype=np.float32) * 0.5
    mask = np.zeros((128, 128), dtype=bool)
    mask[10:15, 10:15] = True  # only 25 valid pixels (< 64)
    out = stub.extract_bigpatch_corners(img, mask, [(0, 0, 64, 64), (64, 0, 64, 64)])
    assert out == [None, None]


def test_disklg_cpu_amp_does_not_enable_lg_mp():
    torch = pytest.importorskip("torch")
    from thermal_geoloc.disklg import DiskLG

    class _DummyLG:
        def __init__(self):
            self.conf = types.SimpleNamespace(filter_threshold=0.1, mp=False)
            self.seen_mp = []

        def __call__(self, inp):
            self.seen_mp.append(self.conf.mp)
            bsz = inp["image0"]["keypoints"].shape[0]
            return {
                "matches": [torch.zeros((0, 2), dtype=torch.long) for _ in range(bsz)],
                "scores": [torch.zeros((0,), dtype=torch.float32) for _ in range(bsz)],
            }

    stub = object.__new__(DiskLG)
    stub.device = torch.device("cpu")
    stub.lg_full = _DummyLG()
    feat = {
        "keypoints": torch.zeros((1, 8, 2), dtype=torch.float32),
        "descriptors": torch.zeros((1, 8, 128), dtype=torch.float32),
        "image_size": torch.tensor([[64.0, 64.0]], dtype=torch.float32),
    }
    stub.match_feats(feat, feat, amp=True)
    stub.match_feats_batch(feat, [feat, feat], amp=True)
    assert stub.lg_full.seen_mp == [False, False]


def test_serve_flush_before_diag_bom_nan_and_delayed_fatal(monkeypatch):
    order = []

    class _Loc:
        def __init__(self):
            self.cancel = threading.Event()

        def localise(self, path, meta, t0):
            fn = meta["filename"]
            if fn == "nan.png":
                return "match", float("nan"), 71.0, 0.9, {}
            if fn == "nomatch_coords.png":
                return "no_match", 27.1, 71.2, 0.0, {}
            return "match", 27.1, 71.2, 0.8, {}

    class _Out(io.StringIO):
        def write(self, s):
            if s.startswith("RESULT,"):
                order.append(("result", s.strip()))
            return super().write(s)

    monkeypatch.setattr(diag, "frame_end", lambda info, loc: order.append(("diag_end", None)))
    monkeypatch.setattr(settings, "HARD_DEADLINE_S", 2.0)

    # BOM + filename in column 1 (not 0)
    rows = "\ufefflat_sc,filename,lon_sc\n27,ok.png,71\n27,nan.png,71\n27,nomatch_coords.png,71\n"
    out = _Out()
    serve.serve(_Loc(), io.StringIO(rows), out, lambda *a: None, exit_fn=lambda c: pytest.fail(f"exit {c}"))
    lines = [ln for ln in out.getvalue().splitlines() if ln.startswith("RESULT,")]
    assert lines == [
        "RESULT,ok.png,match,27.10000000,71.20000000,0.800",
        "RESULT,nan.png,no_match,,,",
        "RESULT,nomatch_coords.png,no_match,,,",
    ]
    # RESULT must be written BEFORE diag.frame_end on every row
    assert order[0][0] == "result" and order[1][0] == "diag_end"

    # Delayed fatal CUDA error in a cancelled row forces RESTART_EXIT before running next row
    class _DelayedFatalLoc:
        def __init__(self):
            self.cancel = threading.Event()
            self.called = []

        def localise(self, path, meta, t0):
            self.called.append(meta["filename"])
            if meta["filename"] == "poison.png":
                time.sleep(0.25)
                raise RuntimeError("CUDA error: an illegal memory access was encountered")
            return "match", 27.1, 71.2, 0.9, {}

    monkeypatch.setattr(settings, "HARD_DEADLINE_S", 0.1)
    exits = []
    loc_f = _DelayedFatalLoc()
    out_f = io.StringIO()
    serve.serve(
        loc_f,
        io.StringIO("filename,lat_sc\npoison.png,27\nnext.png,27\n"),
        out_f,
        lambda *a: None,
        exit_fn=exits.append,
    )
    assert exits == [serve.RESTART_EXIT]
    assert loc_f.called == ["poison.png"]


def test_query_fnum_nan_and_float_tiff_nan(tmp_path):
    cv2 = pytest.importorskip("cv2")
    from thermal_geoloc import query

    assert query.fnum({"a": "nan"}, "a", 5.0) == 5.0
    assert query.fnum({"a": "inf"}, "a", 5.0) == 5.0
    assert query.fnum({"a": None}, "a", 5.0) == 5.0
    assert query.fnum({"a": []}, "a", 5.0) == 5.0
    assert query.fnum({"a": "12.5"}, "a", 5.0) == 12.5

    # Read-only cached valid mask
    _, _, vm = query._undistort_maps(tuple(np.eye(3).ravel()), (0.0, 0.0, 0.0, 0.0, 0.0), 16, 16)
    assert not vm.flags.writeable

    # Float TIFF with NaN pixel should not zero out the entire normalized frame
    img = np.linspace(100.0, 200.0, 64 * 64, dtype=np.float32).reshape(64, 64)
    img[32, 32] = float("nan")
    p = tmp_path / "f32_nan.tif"
    assert cv2.imwrite(str(p), img)
    meta = {
        "cam_fx": "200", "cam_fy": "200", "cam_cx": "32", "cam_cy": "32",
        "cam_k1": "0", "cam_k2": "0", "cam_p1": "0", "cam_p2": "0", "cam_k3": "0",
        "yaw": "0", "pitch": "0", "roll": "0", "alt": "200",
    }
    q = query.prepare(meta, str(p))
    assert float(q["image"].max()) > 0.5
    assert np.isfinite(q["image"]).all()


def test_render_compare_pnp_catches_linalgerror(monkeypatch):
    pytest.importorskip("cv2")
    pytest.importorskip("scipy")
    from thermal_geoloc import query, render_compare_pnp

    def _boom(*args, **kwargs):
        raise np.linalg.LinAlgError("SVD did not converge")

    monkeypatch.setattr(render_compare_pnp, "least_squares", _boom)
    K = np.array([[400.0, 0.0, 160.0], [0.0, 400.0, 128.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    rng = np.random.default_rng(0)
    xs = rng.uniform(-60, 60, 20)
    ys = rng.uniform(-50, 50, 20)
    obj = np.stack([ys, xs, np.zeros(20)], axis=1)
    R_c2n = query.body_to_ned(0.0, 0.0, 0.0) @ query.R_BODY_FROM_CAM
    C = np.array([0.0, 0.0, -200.0])
    Xc = (obj - C[None, :]) @ R_c2n
    uv = np.stack([400.0 * Xc[:, 0] / Xc[:, 2] + 160.0, 400.0 * Xc[:, 1] / Xc[:, 2] + 128.0], axis=1)
    res = render_compare_pnp.solve_dem_map_pnp(obj, uv, K, 27.0, 71.0, 100.0, 27.0, 71.0, 0.0, 0.0, 0.0, 200.0)
    assert res.used_pnp is False and res.reason == "lsq1_failed"


def test_pyramid_resume_detects_missing_npy(tmp_path):
    pytest.importorskip("rasterio")
    from thermal_geoloc.map_proc import raster_ops

    pyr_dir = tmp_path / "pyramid"
    pyr_dir.mkdir()
    raw_p = str(tmp_path / "nonexistent_scene.tif")
    done = pyr_dir / "m0.done"
    done.write_text(json.dumps({
        "raw_path": raw_p,
        "requested_factors": [4, 8],
        "entry": {"file": "s.tif", "pyramid": {"4": "pyramid/m0_d4.npy", "8": "pyramid/m0_d8.npy"}},
    }))
    # Missing .npy must invalidate the done marker and trigger a rebuild attempt
    with pytest.raises(Exception):
        raster_ops._build_one_pyramid((0, raw_p, "s.tif", str(pyr_dir), (4, 8), 256, 256))
