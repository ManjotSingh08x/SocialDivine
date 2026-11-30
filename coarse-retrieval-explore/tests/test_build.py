"""Tile build helpers, query-feature extractor (CPU, tiny random DINOv3; no real data or weights)."""
from __future__ import annotations

import importlib.util
import os

import numpy as np
import pytest
import torch

from cre import config
from cre.extract import DinoExtractor
from cre.vendor import geo

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_spec = importlib.util.spec_from_file_location("build_tiles", os.path.join(ROOT, "scripts", "build_tiles.py"))
bt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bt)


# ---------------------------------------------------------------- disc filtering
def test_disc_filter_matches_brute_force():
    rng = np.random.default_rng(0)
    lat0, lon0 = 27.1, 71.4
    n_frames, n_cent = 40, 600
    f_lat = lat0 + rng.uniform(-0.06, 0.06, n_frames)
    f_lon = lon0 + rng.uniform(-0.06, 0.06, n_frames)
    coe = rng.uniform(-800, 800, n_frames)
    con = rng.uniform(-800, 800, n_frames)
    c_lat = lat0 + rng.uniform(-0.1, 0.1, n_cent)
    c_lon = lon0 + rng.uniform(-0.1, 0.1, n_cent)
    g = 9.0
    radii = bt.frame_radii(coe, con, g)
    got = bt.in_any_disc(c_lat, c_lon, f_lat, f_lon, radii)

    want = np.zeros(n_cent, dtype=bool)
    for f in range(n_frames):
        e, n = geo.approx_offsets_m(c_lat, c_lon, f_lat[f], f_lon[f])
        r = (config.SEARCH_RADIUS_M + config.SEARCH_MARGIN_M + np.hypot(coe[f], con[f]) + config.TILE_PX * g / 2)
        for i in range(n_cent):
            if np.hypot(e[i], n[i]) <= r:
                want[i] = True
    assert got.dtype == bool
    assert np.array_equal(got, want)
    assert 0 < want.sum() < n_cent  # the test exercises both outcomes


def test_disc_filter_empty_centres():
    out = bt.in_any_disc(np.zeros(0), np.zeros(0), np.array([27.0]), np.array([71.0]), np.array([5000.0]))
    assert out.shape == (0,)


# ---------------------------------------------------------------- dates and ordering
def test_date_from_name():
    assert bt.date_from_name("cartosat3_pan_20230310_strip17335_scene058/x.tif") == "2023-03-10"
    assert bt.date_from_name("no_date_here.tif") is None
    assert bt.date_from_name("bad_20231341_x.tif") is None  # not a real date


def test_map_date_prefers_scene_index_then_name():
    scene_dates = {"cartosat3_pan_20240316_strip23735_scene054": "2024-03-16"}
    assert bt.map_date("cartosat3_pan_20240316_strip23735_scene054/a.tif", scene_dates) == "2024-03-16"
    # folder not in the index, name carries a date
    assert bt.map_date("cartosat3_pan_20230310_strip1_scene001/b.tif", scene_dates) == "2023-03-10"
    # the file stem matches an index entry when the map is not in a sub-folder
    assert bt.map_date("cartosat3_pan_20240316_strip23735_scene056.tif",
                       {"cartosat3_pan_20240316_strip23735_scene056": "2024-03-16"}) == "2024-03-16"
    with pytest.raises(ValueError):
        bt.map_date("unknown.tif", scene_dates)


def test_order_maps_newest_first_ties_by_path():
    entries = [
        ("b/scene058.tif", "2023-03-10"),
        ("a/scene055.tif", "2024-03-16"),
        ("c/scene054.tif", "2024-03-16"),
        ("a/scene056.tif", "2024-03-16"),
    ]
    got = [p for p, _ in bt.order_maps(entries)]
    assert got == ["a/scene055.tif", "a/scene056.tif", "c/scene054.tif", "b/scene058.tif"]


# ---------------------------------------------------------------- parts: streaming writer and concatenation
def test_stream_writer_round_trip(tmp_path):
    path = str(tmp_path / "u8.npy")
    w = bt.NpyStreamWriter(path, (2, 3), np.uint8)
    a = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
    b = np.arange(6, dtype=np.uint8).reshape(1, 2, 3) + 100
    w.append(a)
    w.append(b)
    w.close()
    got = np.load(path)
    assert got.dtype == np.uint8 and got.shape == (3, 2, 3)
    assert np.array_equal(got, np.concatenate([a, b]))


def test_stream_writer_zero_rows(tmp_path):
    path = str(tmp_path / "empty.npy")
    w = bt.NpyStreamWriter(path, (4, 4), np.uint8)
    w.close()
    assert np.load(path).shape == (0, 4, 4)


def test_concat_parts_in_order(tmp_path):
    tp = 4
    rows_a = np.array([[9.0, 1.0, 2.0, 0.8, 0.0], [9.0, 1.5, 2.5, 0.7, 1.0]])
    rows_b = np.zeros((0, 5))
    rows_c = np.array([[18.0, 3.0, 4.0, 0.9, 0.0]])
    u8_a = np.full((2, tp, tp), 1, np.uint8)
    u8_b = np.zeros((0, tp, tp), np.uint8)
    u8_c = np.full((1, tp, tp), 7, np.uint8)
    paths_rows, paths_u8 = [], []
    for i, (r, u) in enumerate([(rows_a, u8_a), (rows_b, u8_b), (rows_c, u8_c)]):
        pr, pu = str(tmp_path / f"r{i}.npy"), str(tmp_path / f"u{i}.npy")
        np.save(pr, r)
        np.save(pu, u)
        paths_rows.append(pr)
        paths_u8.append(pu)
    out_r, out_u = str(tmp_path / "tiles.npy"), str(tmp_path / "tiles_u8.npy")
    n = bt.concat_parts(paths_rows, paths_u8, out_r, out_u, tile_px=tp)
    assert n == 3
    got_r = np.load(out_r)
    got_u = np.load(out_u)
    assert got_r.dtype == np.float64 and got_r.shape == (3, 5)
    assert np.array_equal(got_r, np.concatenate([rows_a, rows_c]))
    assert got_u.shape == (3, tp, tp) and got_u.dtype == np.uint8
    assert np.array_equal(got_u, np.concatenate([u8_a, u8_c]))
    assert not os.path.exists(out_r + ".tmp.npy") and not os.path.exists(out_u + ".tmp.npy")


def test_concat_parts_no_tiles(tmp_path):
    pr = str(tmp_path / "r.npy")
    pu = str(tmp_path / "u.npy")
    np.save(pr, np.zeros((0, 5)))
    np.save(pu, np.zeros((0, 4, 4), np.uint8))
    n = bt.concat_parts([pr], [pu], str(tmp_path / "t.npy"), str(tmp_path / "tu.npy"), tile_px=4)
    assert n == 0
    assert np.load(str(tmp_path / "tu.npy")).shape == (0, 4, 4)


# ---------------------------------------------------------------- DinoExtractor on a tiny DINOv3
@pytest.fixture(scope="module")
def tiny_model():
    from transformers import DINOv3ViTConfig, DINOv3ViTModel

    torch.manual_seed(0)
    cfg = DINOv3ViTConfig(hidden_size=32, num_hidden_layers=4, num_attention_heads=2, intermediate_size=64,
                          patch_size=16, num_register_tokens=4)
    model = DINOv3ViTModel(cfg).eval()
    return model


@pytest.fixture(scope="module")
def extractor(tiny_model, tmp_path_factory):
    # model_dir has no preprocessor_config.json, so ImageNet mean/std are used
    return DinoExtractor(model_dir=str(tmp_path_factory.mktemp("nomodel")), device="cpu", model=tiny_model)


def _images(seed=1, b=2, h=32, w=48):
    return np.random.default_rng(seed).integers(0, 256, size=(b, h, w), dtype=np.uint8)


def test_output_shapes(extractor):
    out = extractor(_images(), layers=[2, 4])
    assert set(out) == {2, 4}
    for l, (cls, patches) in out.items():
        assert cls.shape == (2, 32) and cls.dtype == torch.float32
        assert patches.shape == (2, 2, 3, 32) and patches.dtype == torch.float32
        assert torch.allclose(cls.norm(dim=1), torch.ones(2), atol=1e-5)


def test_layer4_cls_matches_last_hidden_state(extractor, tiny_model):
    imgs = _images()
    out = extractor(imgs, layers=[4])
    x = torch.from_numpy(imgs).float().div(255).unsqueeze(1).expand(-1, 3, -1, -1)
    mean = torch.tensor(extractor.mean.flatten().tolist()).view(1, 3, 1, 1)
    std = torch.tensor(extractor.std.flatten().tolist()).view(1, 3, 1, 1)
    x = (x - mean) / std
    with torch.no_grad():
        last = tiny_model(pixel_values=x).last_hidden_state
    want = torch.nn.functional.normalize(last[:, 0], dim=1)
    assert torch.allclose(out[4][0], want, atol=1e-5)
    # patches are the normed tokens after the 5 leading tokens, row-major
    want_p = last[:, 5:].reshape(2, 2, 3, 32)
    assert torch.allclose(out[4][1], want_p, atol=1e-5)


def test_layers_differ(extractor):
    out = extractor(_images(), layers=[2, 4])
    assert not torch.allclose(out[2][0], out[4][0])


def test_bundle_shapes_and_patch_valid_pooling(extractor):
    rng = np.random.default_rng(3)
    img = rng.integers(0, 256, size=(32, 48), dtype=np.uint8)
    valid = np.zeros((32, 48), dtype=bool)
    valid[:, :24] = True                 # patch (0, 1) is exactly half valid (cols 16..23): passes at 0.5
    valid[0:8, 24:32] = True             # ... and adds 8 more columns in its top half
    b = extractor.bundle(img, valid, layers=[4])
    assert b.grid == (2, 3)
    assert b.cls[4].shape == (32,) and b.cls[4].dtype == np.float32
    assert b.patches[4].shape == (2, 3, 32)
    assert b.patch_valid.shape == (2, 3) and b.patch_valid.dtype == bool
    # reference pooling: mean of the 16x16 block >= 0.5
    ref = valid.reshape(2, 16, 3, 16).mean(axis=(1, 3)) >= 0.5
    assert np.array_equal(b.patch_valid, ref)
    assert ref[0, 1] and not ref[1, 2] and ref[0, 0]
    assert np.isclose(np.linalg.norm(b.cls[4]), 1.0, atol=1e-5)


def test_bundle_rejects_bad_sizes(extractor):
    with pytest.raises(ValueError):
        extractor.bundle(np.zeros((30, 48), np.uint8), np.ones((30, 48), bool))
    with pytest.raises(ValueError):
        extractor.bundle(np.zeros((32, 48), np.uint8), np.ones((32, 47), bool))


def test_non_finite_output_raises(tiny_model, tmp_path):
    from transformers import DINOv3ViTConfig, DINOv3ViTModel

    torch.manual_seed(1)
    cfg = DINOv3ViTConfig(hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64,
                          patch_size=16, num_register_tokens=4)
    model = DINOv3ViTModel(cfg).eval()
    with torch.no_grad():
        (model.layer if hasattr(model, "layer") else model.model.layer)[0].attention.q_proj.weight.fill_(float("nan"))
    ex = DinoExtractor(model_dir=str(tmp_path), device="cpu", model=model)
    with pytest.raises(FloatingPointError):
        ex(_images(), layers=[2])
