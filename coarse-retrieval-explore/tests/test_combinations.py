import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import build_external_store as external
import evaluate_combinations as combo
from cre.index import FeatureStore


def test_caevl_queries_do_not_read_partial_dino_caches(tmp_path, monkeypatch):
    frame = SimpleNamespace(frame_id="a")
    old_cache = tmp_path / "queries" / "squash" / "a.npz"
    old_cache.parent.mkdir(parents=True)
    old_cache.touch()
    monkeypatch.setattr(external, "load_frames", lambda _: [frame])
    monkeypatch.setattr(external, "TileIndex", lambda _: SimpleNamespace(levels=[1.6]))
    monkeypatch.setattr(external, "prepare_frame", lambda _: {})
    preview = np.zeros((2, 2), dtype=np.uint8)
    valid = np.ones_like(preview, dtype=bool)
    monkeypatch.setattr(external, "make_query",
                        lambda *_: SimpleNamespace(preview=preview, preview_valid=valid))
    net = SimpleNamespace(encode_u8=lambda images, masks: np.ones((len(images), 3)))
    external.build_queries(net, str(tmp_path), "caevl", "squash", 1, with_valid=True)
    with np.load(tmp_path / "ext_queries" / "caevl" / "squash.npz") as z:
        assert z["frame_ids"].tolist() == ["a"]
        np.testing.assert_array_equal(z["desc"], [[1, 1, 1]])
    assert old_cache.stat().st_size == 0


def test_external_tile_batches_read_the_correct_rows(tmp_path):
    tiles = np.arange(20, dtype=np.uint8).reshape(5, 2, 2)
    np.save(tmp_path / "tiles_u8.npy", tiles)
    (tmp_path / "map_index.json").write_text("{}")
    net = SimpleNamespace(encode_u8=lambda images: images.mean(axis=(1, 2))[:, None])
    external.build_tiles(net, str(tmp_path), "fake", {"encoder": "fake"}, batch=3)
    store = FeatureStore(str(tmp_path), "ext_fake")
    np.testing.assert_array_equal(store.rows(np.arange(5)).ravel(), tiles.mean(axis=(1, 2)))


def test_interleave_suppresses_overlapping_peaks():
    xy = np.array([[0, 0], [1, 0], [20, 0], [40, 0]])
    assert combo.interleave([0, 2], [1, 3], xy, 2).tolist() == [0, 2, 3]


def test_dsmac_orientation_peak_uses_candidate_coordinates():
    torch.set_num_threads(1)
    rng = np.random.default_rng(12)
    preview = rng.integers(0, 256, size=(32, 32), dtype=np.uint8)

    def render(lat, lon, gsd, width, height):
        image = rng.random((height, width), dtype=np.float32)
        y = (height - 32) // 2 + 12
        x = (width - 32) // 2 + 16
        image[y:y + 32, x:x + 32] = preview / 255
        return image, np.ones_like(image, dtype=bool)

    maps = SimpleNamespace(render=render)
    query = SimpleNamespace(level=0.25, preview_gsd=0.25, preview=preview,
                            preview_valid=np.ones_like(preview, dtype=bool), lat_sc=27.0, lon_sc=71.0)
    field, peaks, origin = combo.dsmac_field(maps, query, 20, "cpu", 0.25)
    np.testing.assert_allclose(peaks[0], [4, -3], atol=0.25)
    assert combo.sample_field(field, origin, peaks[:1])[0] > 0.8


def test_measure_frame_scores_shared_candidates_once(monkeypatch):
    frame = SimpleNamespace(frame_id="a", lat_sc=27.0, lon_sc=71.0, lat_gt=27.0, lon_gt=71.0,
                            centre_off_e=0, centre_off_n=0)
    rng = np.random.default_rng(23)
    tile = rng.integers(0, 256, size=(256, 256), dtype=np.uint8)
    query = tile[64:192, 64:192].astype(np.float32) / 255
    prepared = {"preview": tile, "preview_gsd": 1.0, "image": query, "valid": np.ones_like(query, bool),
                "info": {"shape": query.shape, "gsd": 1.0}, "centre_offset_m": (0.0, 0.0)}
    monkeypatch.setattr(combo, "prepare_frame", lambda _: prepared)
    monkeypatch.setattr(combo, "dsmac_field",
                        lambda *_: (np.ones((401, 401)), np.array([[0.0, 0.0]]), (-200, 200, 1)))
    index = SimpleNamespace(levels=[1.0], lat=np.array([27.0]), lon=np.array([71.0]))
    result = SimpleNamespace(candidates=[SimpleNamespace(row=0, global_score=0.9)],
                             disc_rows=np.array([0]), disc_scores=np.array([0.9]))
    retriever = SimpleNamespace(retrieve=lambda *_, **__: result)
    models = {"m1": (retriever, {"a": [1.0]}), "m2": (retriever, {"a": [1.0]})}
    maps = SimpleNamespace(render=lambda *_: (tile.astype(np.float32) / 255, np.ones_like(tile, bool)))
    monkeypatch.setattr(combo, "_WORKER", {"maps": maps, "rows": np.array([[1, 27, 71, 1, 0]]),
                                         "images": tile[None]})

    def map_tasks(fn, tasks):
        tasks = list(tasks)
        assert sum(len(t[-1]) for t in tasks) == 2
        return map(fn, tasks)

    measured = combo.measure_frame(frame, index, models, maps, "cpu", 16, 2.26,
                                   SimpleNamespace(map=map_tasks), 1)
    assert measured["m1_dsmac_hit"].tolist() == [True]
    assert measured["dsmac_hit"].tolist() == [True]
    assert measured["m1_dsmac_scores"][0, 2] > 0.9
    assert measured["m1_dsmac_scores"][0, 3] > 0


def test_combinations_report_and_tune_only_weights(tmp_path):
    cache = tmp_path / "cache"
    scratch = tmp_path / "scratch"
    frames = [SimpleNamespace(frame_id=split, split=split, band="lt150") for split in ("tune", "test")]
    method = "caevl_mixvpr_all_dsmac"
    signals = np.zeros((40, 4))
    signals[20:, 0] = 1
    signals[:20, 1] = 1
    for frame, target, root in zip(frames, (20, 0), (cache, scratch)):
        hit = np.arange(40) == target
        combo.save_npz_atomic(root / f"{frame.frame_id}.npz", compressed=True,
                              **{method + "_scores": signals, method + "_hit": hit})
    assert combo.valid_cache(scratch / "test.npz", [method])
    empty = tmp_path / "empty.npz"
    empty.touch()
    assert not combo.valid_cache(empty, [method])
    frame_paths = {f.frame_id: combo.cached_frame(f.frame_id, scratch, cache, [method]) for f in frames}
    assert frame_paths == {"tune": cache / "tune.npz", "test": scratch / "test.npz"}
    combo.report(frames, [method], frame_paths, tmp_path, "all", 40)
    for split in ("test", "tune"):
        report = json.loads((tmp_path / split / "caevl_combinations" / "summary.json").read_text())
        methods = {row["variant"]: row for row in report["methods"]}
        assert "rrf(cosine+dsmac+cfog+rift)" in methods
        assert "z(cosine+cfog+rift)" in methods
        assert len(methods) == 38
        weighted = methods["zw(cosine+dsmac)"]
        assert weighted["weights"][0] > weighted["weights"][1]
        assert weighted["hit_at"]["1"] == float(split == "tune")
        assert weighted["hit_at"]["200"] == 1.0
