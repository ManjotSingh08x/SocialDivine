"""FINE_SCHEDULE "legacy_final" building blocks == the code the team's / the team's numbers were computed with:

- sd.localise.match_geom == fine_match_candidates/geometry.match_geometry (crop margin / upsample / long side patched)
  and fine_sweep/live.gsd_margin_geometry (XoFTR's m0.05_g0.50), exactly, on random query geometries;
- sd.localise.tier2_pick == fine_retrieval_exp/cascade.select_stage1_tier2 on random result sets.

    python -m pytest -q tests/test_legacy_final.py
"""
import importlib
import math
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "..", "..")
sys.path.insert(0, os.path.join(HERE, "..", "code"))
CRE = os.path.join(REPO, "coarse-retrieval-explore")
if not os.path.isfile(os.path.join(CRE, "fine_retrieval_exp", "cascade.py")):
    pytest.skip("coarse-retrieval-explore not in this checkout", allow_module_level=True)
for p in (os.path.join(CRE, "fine_retrieval_exp"), os.path.join(CRE, "fine_match_candidates")):
    sys.path.insert(0, p)
import cascade  # noqa: E402
import fmc_settings as S  # noqa: E402
import geometry as AG  # noqa: E402  (fine_match_candidates/geometry.py)

from sd import settings  # noqa: E402
from sd.localise import match_geom, tier2_pick  # noqa: E402

GATES = ["ratio", "scale", "rot", "inside", "prior"]


def _legacy_geometry(qi, g, margin, upsample, long_side, gsd_margin=None):
    """the team's functions with fmc_settings patched as live.patched does."""
    old = (S.CROP_MARGIN_TILES, S.MATCH_UPSAMPLE, S.MATCH_LONG_SIDE)
    try:
        S.CROP_MARGIN_TILES, S.MATCH_UPSAMPLE, S.MATCH_LONG_SIDE = margin, upsample, long_side
        if gsd_margin is None:
            return AG.match_geometry(qi, g)
        # = fine_sweep/live.gsd_margin_geometry(gsd_margin)(qi, g)
        S.CROP_MARGIN_TILES = gsd_margin
        g_m = AG.match_geometry(qi, g)["g_m"]
        S.CROP_MARGIN_TILES = margin
        ho, wo = qi["shape"]
        gq = qi["gsd"]
        margin_m = margin * S.TILE_PX * g
        wc_m, hc_m = wo * gq + 2 * margin_m, ho * gq + 2 * margin_m
        wc, hc = int(round(wc_m / g_m)), int(round(hc_m / g_m))
        rw, rh = max(16, int(round(wo * gq / g_m))), max(16, int(round(ho * gq / g_m)))
        ux, uy = qi["uav_px"]
        return {"g_m": g_m, "wc": wc, "hc": hc, "rw": rw, "rh": rh,
                "quav": ((ux + 0.5) * rw / wo - 0.5, (uy + 0.5) * rh / ho - 0.5)}
    finally:
        S.CROP_MARGIN_TILES, S.MATCH_UPSAMPLE, S.MATCH_LONG_SIDE = old


def test_live_gsd_margin_formula_is_the_one_copied():
    src = open(os.path.join(CRE, "fine_sweep", "live.py")).read()
    assert "quav = ((ux + 0.5) * rw / wo - 0.5, (uy + 0.5) * rh / ho - 0.5)" in src
    assert "margin_m = crop_margin * S.TILE_PX * level_gsd" in src


@pytest.mark.parametrize("geom", ["LEGACY_S1_GEOM", "LEGACY_S2_GEOM", "LEGACY_S3_GEOM", "REFIT_GEOM"])
def test_match_geom_equals_legacy(geom):
    assert settings.TILE_PX == S.TILE_PX
    kw = getattr(settings, geom)
    rng = np.random.default_rng(0)
    for _ in range(3000):
        ho, wo = int(rng.integers(200, 700)), int(rng.integers(200, 900))
        qi = {"shape": (ho, wo), "gsd": float(rng.uniform(0.1, 12.0)),
              "uav_px": (float(rng.uniform(-50, wo + 50)), float(rng.uniform(-50, ho + 50)))}
        g = float(rng.choice([0.57, 0.8, 1.13, 1.6, 2.26, 3.2, 4.5, 6.4, 9.0, 12.8, 18.0]))
        ours = match_geom(qi, g, **kw)
        ref = _legacy_geometry(qi, g, **kw)
        assert ours == (ref["g_m"], ref["wc"], ref["hc"], ref["rw"], ref["rh"], ref["quav"]), (qi, g, kw)


def _to_cache(results):
    fail, inl, lat, lon = [], [], [], []
    for r in results:
        if "fail" not in r:
            fail.append(-1 if r.get("unrendered") else 1 << 6), inl.append(r["inliers"]), lat.append(np.nan), lon.append(np.nan)
            continue
        b = 0
        for f in r["fail"]:
            b |= 1 if f == "inliers" else 1 << (1 + GATES.index(f))
        fail.append(b), inl.append(r["inliers"]), lat.append(r["lat"]), lon.append(r["lon"])
    return {"fail": np.array(fail), "inliers": np.array(inl, float), "est_lat": np.array(lat),
            "est_lon": np.array(lon)}


@pytest.mark.parametrize("seed", range(20))
def test_tier2_equals_cascade(seed):
    rng = np.random.default_rng(100 + seed)
    for _ in range(500):
        n = int(rng.integers(1, 17))
        res = []
        for _ in range(n):
            inl = int(rng.choice([rng.integers(0, 120), rng.integers(30, 90), 40, 39, 80, 20]))
            if rng.random() < 0.1:
                res.append({"matches": inl, "inliers": inl, "ok": False})
                continue
            fails = [gt for gt in GATES if rng.random() < 0.15]
            if inl < 80:
                fails = ["inliers"] + fails
            res.append({"matches": inl, "inliers": inl, "ok": not fails, "fail": fails,
                        "lat": 27.0 + rng.random(), "lon": 71.0 + rng.random()})
        ours, ratio = tier2_pick(res, 40, 2.0)
        ref = cascade.select_stage1_tier2(_to_cache(res), k_cap=n, thr=40, min_ratio=2.0)
        assert (ours is None) == (ref is None), (res, ours, ref)
        if ref is not None:
            assert ours == ref.cand_index and math.isclose(ratio, ref.top1_top2_ratio)
