"""Regression tests for pre-freeze Critical, High, and Medium hardening fixes.

    python -m pytest -q tests/test_prefreeze_fixes.py
"""
import io
import json
import math
import os
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
SUB = os.path.abspath(os.path.join(HERE, ".."))
CODE = os.path.join(SUB, "code")
if CODE not in sys.path:
    sys.path.insert(0, CODE)

from sd import diag, dsmac, hostmem, mapsrc, query, render_compare_pnp, serve, settings, t12_ops, ttiers  # noqa: E402
from sd.disklg import DiskLG  # noqa: E402
from sd.map_proc import raster_ops  # noqa: E402


def test_c1_hygiene_no_private_paths_or_institute_leaks():
    qm = json.loads(open(os.path.join(CODE, "sd", "caevl_query_mean.json")).read())
    assert "/home/" not in qm.get("weights", "")
    req = open(os.path.join(SUB, "requirements.txt")).read()
    assert "/home/box" not in req
    handoff = os.path.join(SUB, "scripts", "kernels", "HANDOFF.md")
    if os.path.isfile(handoff):
        txt = open(handoff).read().lower()
        for bad in ("interiitr", "godkey", "goose-salary", "turtle-dorian", "manjot", "mallya"):
            assert bad not in txt


def test_c2_extract_bigpatch_corners_sparse_mask_no_valueerror():
    stub = object.__new__(DiskLG)
    stub.device = torch.device("cpu")
    img = np.ones((128, 128), dtype=np.float32) * 0.5
    mask = np.zeros((128, 128), dtype=bool)
    mask[10:15, 10:15] = True  # only 25 valid pixels (< 64)
    out = stub.extract_bigpatch_corners(img, mask, [(0, 0, 64, 64), (64, 0, 64, 64)])
    assert out == [None, None]


def test_h9_disklg_cpu_amp_does_not_enable_lg_mp():
    class _DummyLG:
        def __init__(self):
            self.conf = SimpleNamespace(filter_threshold=0.1, mp=False)
            self.seen_mp = []

        def __call__(self, inp):
            self.seen_mp.append(self.conf.mp)
            B = inp["image0"]["keypoints"].shape[0]
            return {
                "matches": [torch.zeros((0, 2), dtype=torch.long) for _ in range(B)],
                "scores": [torch.zeros((0,), dtype=torch.float32) for _ in range(B)],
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


def test_c3_and_c4_and_m6_pyramid_lru_madvise_and_connected_dataset_lru(tmp_path, monkeypatch):
    # Create 10 synthetic .npy pyramid arrays and verify _PyramidLRU bounds open entries to 3
    paths = {}
    for i in range(10):
        p = tmp_path / f"m{i}_d4.npy"
        np.save(p, np.full((32, 32), i + 1, dtype=np.uint8))
        paths[i] = str(p)

    lru = mapsrc._PyramidLRU(max_open=3)
    lazy = mapsrc._LazyPyramid({4: paths[0], 8: paths[1]}, lru)
    assert len(lru._maps) == 0  # lazy: 0 open before access
    assert 4 in lazy and 8 in lazy and len(lazy) == 2
    assert len(lru._maps) == 0

    for i in range(10):
        arr = lru.get(paths[i])
        assert isinstance(arr, np.memmap)
        assert int(arr[0, 0]) == i + 1
        assert len(lru._maps) <= 3

    assert lru.madvise_dontneed() == 3

    # Verify hostmem.after_frame triggers madvise_dontneed + drop_file_cache under low MemAvailable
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

    fake_loc = SimpleNamespace(maps=_Maps(), _tokens_mmap=tok_mm, tokens_path=str(tok_p))
    out = hostmem.after_frame(fake_loc)
    assert out["mmap_madvise_dropped"] == 4  # 1 tokens + 3 open pyramids
    assert out["mmap_cache_drop_files"] == 2
    assert len(calls) == 1
    lru.close_all()

    # M6: MapSet shares _lru with its sources when passed via existing sources
    shared_lru = mapsrc._DatasetLRU(max_open=8)
    s1 = SimpleNamespace(_lru=shared_lru, _pyr_lru=None, pyramid_in_ram=True)
    ms = mapsrc.MapSet([s1], max_open_files=8)
    assert ms._lru is shared_lru


def test_h1_and_m3_fast_tier_and_overrides(monkeypatch):
    assert settings.resolve_fast_tier("t12") == "t12_fast"
    assert settings.resolve_fast_tier("t12_fast") == "t12_fast"
    assert settings.resolve_fast_tier("t11") == "t11_fast"
    assert settings.resolve_fast_tier("t11_fast") == "t11_fast"
    for frozen in ("t8", "t9", "t10"):
        assert settings.resolve_fast_tier(frozen) is None

    # verify_max_yaw_deg can be disabled via negative value in T_BLOCK_OVERRIDES
    monkeypatch.setitem(settings.T_BLOCK_OVERRIDES, "verify_max_yaw_deg", -1)
    assert settings.resolve_tier_config("t11")["verify_max_yaw_deg"] is None

    # M3: prepare_modes(q, use_fast=False) does not silently force prepare_modes_fast even if ff_norm exists
    und = np.full((32, 32), 1000.0, dtype=np.float32)
    q = {"K": np.eye(3), "und_valid": np.ones((32, 32), dtype=bool), "und": und, "ff_norm": np.ones((32, 32), np.float32)}
    _, _, _, modes = ttiers.prepare_modes(q, use_fast=False)
    assert "ff" not in modes  # standard prepare_modes returns only raw/ff_clahe/ff_dde


def test_h4_orient_scores_sweep_opt_cancel_and_shape_guard():
    I = torch.zeros((32, 32), dtype=torch.float32)
    Vi = torch.ones((32, 32), dtype=torch.float32)
    Vt = torch.ones((16, 16), dtype=torch.float32)
    Ts = [torch.zeros((16, 16), dtype=torch.float32)]

    ev = threading.Event()
    ev.set()
    s, vf, bi = t12_ops.orient_scores_sweep_opt(I, Vi, Ts, Vt, return_best_idx=True, cancel=ev)
    assert s is None and vf is None and bi is None

    with pytest.raises(ValueError):
        t12_ops.orient_scores_sweep_opt(I[:8, :8], Vi[:8, :8], Ts, Vt)

    # M3: invalid sweep_k raises ValueError
    d = dsmac.DSMAC(maps=None, device="cpu")
    with pytest.raises(ValueError):
        d({"centre_offset_m": (0.0, 0.0)}, 1.0, 27.0, 71.0, 4, sweep_k=7)


def test_h5_h6_m5_serve_flush_before_diag_bom_nan_and_delayed_fatal(monkeypatch):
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
    # H5: RESULT must be written BEFORE diag.frame_end on every row
    assert order[0][0] == "result" and order[1][0] == "diag_end"

    # H6: delayed fatal CUDA error in a cancelled row forces RESTART_EXIT before running next row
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
    serve.serve(loc_f, io.StringIO("filename,lat_sc\npoison.png,27\nnext.png,27\n"), out_f,
                lambda *a: None, exit_fn=exits.append)
    assert exits == [serve.RESTART_EXIT]
    assert loc_f.called == ["poison.png"]  # next.png never ran on the poisoned CUDA context


def test_m1_query_fnum_nan_and_float_tiff_nan(tmp_path):
    assert query.fnum({"a": "nan"}, "a", 5.0) == 5.0
    assert query.fnum({"a": "inf"}, "a", 5.0) == 5.0
    assert query.fnum({"a": None}, "a", 5.0) == 5.0
    assert query.fnum({"a": []}, "a", 5.0) == 5.0
    assert query.fnum({"a": "12.5"}, "a", 5.0) == 12.5

    # Read-only cached valid mask
    _, _, vm = query._undistort_maps(tuple(np.eye(3).ravel()), (0.0, 0.0, 0.0, 0.0, 0.0), 16, 16)
    assert not vm.flags.writeable

    # Float TIFF with NaN pixel should not zero out the entire normalized frame
    import tifffile
    img = np.linspace(100.0, 200.0, 64 * 64, dtype=np.float32).reshape(64, 64)
    img[32, 32] = float("nan")
    p = tmp_path / "f32_nan.tif"
    tifffile.imwrite(str(p), img)
    meta = {
        "cam_fx": "200", "cam_fy": "200", "cam_cx": "32", "cam_cy": "32",
        "cam_k1": "0", "cam_k2": "0", "cam_p1": "0", "cam_p2": "0", "cam_k3": "0",
        "yaw": "0", "pitch": "0", "roll": "0", "alt": "200",
    }
    q = query.prepare(meta, str(p))
    assert float(q["image"].max()) > 0.5
    assert np.isfinite(q["image"]).all()


def test_m2_render_compare_pnp_catches_linalgerror(monkeypatch):
    def _boom(*args, **kwargs):
        raise np.linalg.LinAlgError("SVD did not converge")

    monkeypatch.setattr(render_compare_pnp, "least_squares", _boom)
    K = np.array([[400.0, 0.0, 160.0], [0.0, 400.0, 128.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    # Build 20 clean synthetic points projecting from camera at (0, 0, -200) looking down
    rng = np.random.default_rng(0)
    xs = rng.uniform(-60, 60, 20)
    ys = rng.uniform(-50, 50, 20)
    obj = np.stack([ys, xs, np.zeros(20)], axis=1)  # NED (N, E, D=0)
    R_c2n = query.body_to_ned(0.0, 0.0, 0.0) @ query.R_BODY_FROM_CAM
    C = np.array([0.0, 0.0, -200.0])
    Xc = (obj - C[None, :]) @ R_c2n
    uv = np.stack([400.0 * Xc[:, 0] / Xc[:, 2] + 160.0, 400.0 * Xc[:, 1] / Xc[:, 2] + 128.0], axis=1)
    res = render_compare_pnp.solve_dem_map_pnp(obj, uv, K, 27.0, 71.0, 100.0, 27.0, 71.0, 0.0, 0.0, 0.0, 200.0)
    assert res.used_pnp is False and res.reason == "lsq1_failed"


def test_m7_pyramid_resume_detects_missing_npy(tmp_path):
    pyr_dir = tmp_path / "pyramid"
    pyr_dir.mkdir()
    raw_p = str(tmp_path / "nonexistent_scene.tif")
    done = pyr_dir / "m0.done"
    # Done marker pointing at a deleted pyramid file inside meta["entry"]["pyramid"]
    done.write_text(json.dumps({
        "raw_path": raw_p,
        "requested_factors": [4, 8],
        "entry": {"file": "s.tif", "pyramid": {"4": "pyramid/m0_d4.npy", "8": "pyramid/m0_d8.npy"}},
    }))
    # Because m0_d4.npy does not exist, _build_one_pyramid must NOT vacuously return cached=True;
    # it must attempt to rebuild (and fail trying to open raw_p).
    with pytest.raises(Exception):
        raster_ops._build_one_pyramid((0, raw_p, "s.tif", str(pyr_dir), (4, 8), 256, 256))
