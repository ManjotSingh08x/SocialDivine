"""live.py override plumbing with a stubbed matcher and renderer (no GPU, no data)."""
import types

import numpy as np
import pytest
import torch

import fine_matchers as FM
import live
from cre.vendor import query as vquery

GM_SHAPE = (200, 300)


def _conf(**kw):
    return types.SimpleNamespace(**kw)


class StubInner:
    """SP+LG look-alike: its output depends on the runtime attributes live.py patches."""

    def __init__(self):
        self.sp = types.SimpleNamespace(conf=_conf(max_num_keypoints=2048, detection_threshold=0.0005))
        self.lg = types.SimpleNamespace(conf=_conf(depth_confidence=0.95, width_confidence=0.99, filter_threshold=0.1))
        self.max_kp = 2048
        self.keep_debug = False
        self._qfeat = {"keypoints": torch.zeros(1, 7, 2)}
        self.seen = []

    def prepare_query(self, qimg, qmask):
        return 0.0

    def match_crops(self, sats, masks):
        rng = np.random.default_rng(0)
        c = self.lg.conf
        n = int(round(150 * (1 - c.filter_threshold))) if c.depth_confidence > 0 else 140
        self.seen.append((self.sp.conf.max_num_keypoints, self.sp.conf.detection_threshold, c.depth_confidence,
                          c.width_confidence, c.filter_threshold))
        p0 = np.c_[rng.uniform(20, 420, n), rng.uniform(20, 280, n)]
        p1 = p0 + [200.0, 150.0]
        p1[: n // 6] = rng.uniform(0, 600, (n // 6, 2))   # outliers
        out = {"p0": p0, "p1": p1, "n_kp0": 7, "n_kp1": min(2048, self.sp.conf.max_num_keypoints), "lg_layers": 3,
               "parts_ms": {"feat": 1.0, "match": 2.0}}
        if self.keep_debug:
            out["kp1"] = rng.uniform(0, 600, (5, 2))
            out["scores"] = np.full(n, 0.5)
        return [out]


@pytest.fixture
def env(monkeypatch, tmp_path):
    inner = StubInner()
    m = FM.FeatureFineMatcher("minimalg2048", inner, torch.device("cpu"))
    ctx = {"frame_id": "ab" * 16, "filename": "f.png", "image_path": "f.png", "meta": {}, "alt": 300.0, "cam_fx": 200.0,
           "band": "300-500", "lat_sc": 27.0, "lon_sc": 72.0, "lat_gt": 27.0, "lon_gt": 72.0, "true_e": 0.0, "true_n": 0.0,
           "tile_m": 256.0}
    monkeypatch.setattr(live, "get_matcher", lambda name, device="auto": (m, 0.0))
    monkeypatch.setattr(live, "contexts", lambda *a, **k: [ctx])
    monkeypatch.setattr(live, "coarse_positions",
                        lambda ctx, coarse, k, fr, split, ov: (np.array([0.0, 400.0, 800.0]), np.zeros(3)))

    class Ren:
        crops = []

        def begin_frame(self, *a):
            pass

        def __call__(self, lat, lon, spec):
            c = FM.Crop(lat, lon, np.zeros((spec["h"], spec["w"]), np.float32), np.ones((spec["h"], spec["w"]), bool), 1.0)
            self.crops.append(c)
            return c

    ren = Ren()
    monkeypatch.setattr(live, "get_renderer", lambda *a: (setattr(ren, "crops", []), ren)[1])
    monkeypatch.setattr(vquery, "prepare", lambda meta, path: {
        "image": np.zeros(GM_SHAPE, np.float32), "valid": np.ones(GM_SHAPE, bool),
        "info": {"shape": GM_SHAPE, "gsd": 1.0, "uav_px": (150.0, 100.0)}})
    return types.SimpleNamespace(inner=inner, m=m, tmp=str(tmp_path))


def run(env, **ov):
    return live.run_query("abab", "test", "minimalg2048", "I_heldout", 3, results_root=env.tmp, **ov)


def test_defaults_and_table(env):
    r = run(env)
    assert len(r.table) == 3 and list(r.table["rank"]) == [1, 2, 3]
    t = r.table.iloc[0]
    assert t.accepted and t.inliers >= 90 and t.n_raw == t.n_masked == 135 and t.n_kp_crop == 2048
    assert t.hit and r.answers["max_inliers"]["i"] in (0, 1, 2)
    assert r.crops[0]["kp"].shape == (5, 2) and r.crops[0]["inl"].sum() == t.inliers and r.query["kp"].shape == (7, 2)
    assert env.inner.seen[0] == (2048, 0.0005, 0.95, 0.99, 0.1)


def test_overrides_reach_models_and_are_restored(env):
    S = FM.S
    before = (S.RANSAC_PX, S.VALID_MARGIN_PX, FM.SCALE_RANGE, FM.MAX_ROT_DEG, FM.PRIOR_M, S.CROP_MARGIN_TILES, env.m.min_inliers)
    r = run(env, max_kp=4096, detection_threshold=0.01, adaptive=False, filter_threshold=0.01, min_inliers=10 ** 4)
    assert env.inner.seen[-1] == (4096, 0.01, -1, -1, 0.01)
    assert r.table.n_kp_crop.iloc[0] == 2048 and r.table.n_raw.iloc[0] == 140
    assert not r.table.accepted.any() and (r.table.fail.iloc[0] & FM.B_INLIERS)
    assert r.answers["max_inliers"] is None and r.answers["first_accepted"] is None
    after = (S.RANSAC_PX, S.VALID_MARGIN_PX, FM.SCALE_RANGE, FM.MAX_ROT_DEG, FM.PRIOR_M, S.CROP_MARGIN_TILES, env.m.min_inliers)
    assert before == after
    assert env.inner.sp.conf.max_num_keypoints == 2048 and env.inner.lg.conf.depth_confidence == 0.95
    assert env.inner.lg.conf.filter_threshold == 0.1 and env.inner.max_kp == 2048
    assert env.m.debug is False and env.inner.keep_debug is False


def test_verdict_overrides(env):
    assert run(env).table.accepted.all()
    assert not run(env, scale_range=(1.2, 1.4)).table.accepted.any()          # scale 1.0 out of range
    assert not run(env, prior_m=1.0).table.accepted.iloc[1:].any()            # 400 m / 800 m from the prior
    r = run(env, valid_margin=10 ** 4)                                         # the eroded mask is empty
    assert (r.table.fail == FM.F_NOFIT).all() and (r.table.n_masked == 0).all()
    r = run(env, ransac_px=1e-6)
    assert r.table.inliers.max() < run(env).table.inliers.min()
    r = run(env, crop_margin=0.0)                                              # smaller crop: render spec changes
    assert r.info["geo"]["wc"] < run(env).info["geo"]["wc"]


def test_bad_overrides(env):
    with pytest.raises(ValueError, match="unknown override"):
        run(env, nonsense=1)
    env.m.inner = types.SimpleNamespace()     # XoFTR-like: no SuperPoint / LightGlue
    with pytest.raises(ValueError, match="SuperPoint"):
        run(env, max_kp=100)


def test_fail_reason_and_parse_set():
    assert live.fail_reason(0) == "accepted" and "skipped" in live.fail_reason(-1)
    assert live.fail_reason(FM.B_INLIERS | FM.B_ROT) == "inliers<thr + rotation"
    assert live.parse_set(["max_kp=4096", "adaptive=false", "scale_range=(0.5, 2)", "render_impl=s0"]) == {
        "max_kp": 4096, "adaptive": False, "scale_range": (0.5, 2), "render_impl": "s0"}


def test_select_candidates_dedupe(tmp_path):
    pos, rows, ranks = live.select_candidates([0, 0.5, 100, 100.2, 300], [0, 0, 0, 0, 0], str(tmp_path), "test", "x" * 32)
    assert len(pos) == 3 and list(rows) == [-1, -1, -1] and list(ranks) == [1, 3, 5]


def _fake_result(inliers, accepted, overrides=None, hit=None, ranks=None):
    import pandas as pd
    n = len(inliers)
    t = pd.DataFrame({"rank": ranks or list(range(1, n + 1)), "hit": hit or [i == 0 for i in range(n)],
                      "e": [100.0 * i for i in range(n)], "n": [0.0] * n, "n_kp_crop": [2048] * n, "n_raw": inliers,
                      "n_masked": inliers, "inliers": inliers, "accepted": accepted,
                      "err_sigma": [0.5] * n})
    ans = {r: None for r in live.RULES}
    return live.LiveResult(t, {"frame_id": "abcdef0123"}, ans, {}, [None] * n, {}, dict(overrides or {}),
                           dict(split="test", matcher="minimalg2048", coarse="I_heldout", k=n, render_impl="s4_512",
                                crops="single"))


def test_compare_runs_flags_material_changes_only():
    base = _fake_result([0, 40, 10], [False, True, False])
    new = _fake_result([71, 43, 3], [True, True, False], overrides={"crop_margin": 0.1})
    cmp = live.compare_runs(base, new)
    assert cmp.real.tolist() == [True, False, True]          # flip; +3 (minor); -7 (> 5)
    assert cmp.d_inliers.tolist() == [71, 3, -7]
    s = live.compare_summary(base, new)
    assert "laptop DEFAULT run" in s and "truth inliers 0 -> 71" in s


def test_baseline_memory_is_defaults_only():
    live._BASE.clear()
    assert live.remember_baseline(_fake_result([1], [False])) is True
    assert live.remember_baseline(_fake_result([1], [False], overrides={"max_kp": 4096})) is False
    assert len(live._BASE) == 1
    assert live.baseline("abcdef", k=1) is next(iter(live._BASE.values()))   # prefix lookup, no rerun
    with pytest.raises(ValueError):
        live.baseline("abcdef", max_kp=4096)
    live._BASE.clear()
