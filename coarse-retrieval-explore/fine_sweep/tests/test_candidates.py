import numpy as np
import pytest

import candidates as C

CTX = {"frame_id": "0123abcd" + "0" * 24, "true_e": 1200.0, "true_n": -800.0, "tile_m": 578.56, "alt": 300.0,
       "cam_fx": 202.4, "lat_gt": 27.0, "lon_gt": 71.0, "band": "150-300"}


def test_oracle_truth_in_first16_and_exclusion():
    for fid in ("0123abcd", "ffffffff", "00000000", "deadbeef", "12345678"):
        ctx = dict(CTX, frame_id=fid + "0" * 24)
        for seed in range(5):
            e, n = C.oracle_list(ctx, 64, seed)
            assert len(e) == len(n) == 64
            d = np.hypot(e - ctx["true_e"], n - ctx["true_n"])
            at_truth = np.where(d < 1e-9)[0]
            assert len(at_truth) == 1 and at_truth[0] < 16
            assert (np.delete(d, at_truth[0]) >= ctx["tile_m"]).all()
            assert (np.hypot(e, n) <= C.ORACLE_R_M + 1e-6).all()
            h = C.hit(e, n, ctx)
            assert h.sum() == 1
            for k in C.KS:
                assert h[:k].any()  # nesting: truth in every prefix


def test_oracle_deterministic_and_frame_dependent():
    a = C.oracle_list(CTX, 64, 0)
    b = C.oracle_list(CTX, 64, 0)
    c = C.oracle_list(dict(CTX, frame_id="99999999" + "0" * 24), 64, 0)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    assert not np.array_equal(a[0], c[0])
    assert not np.array_equal(a[0], C.oracle_list(CTX, 64, 1)[0])


def test_oracle_truth_slot_varies():
    slots = set()
    for i in range(40):
        ctx = dict(CTX, frame_id=f"{i:08x}" + "0" * 24)
        e, n = C.oracle_list(ctx, 64, 0)
        slots.add(int(np.argmax(C.hit(e, n, ctx))))
    assert len(slots) > 5


def test_union_dedupe_first_wins():
    lists = {"A": (np.array([0.0, 100.0, 200.0]), np.array([0.0, 0.0, 0.0])),
             "B": (np.array([100.5, 300.0, 0.0]), np.array([0.0, 0.0, 5.0])),
             "oracle": (np.array([200.0]), np.array([0.4]))}
    pos, idx = C.union(lists)
    assert pos.shape == (5, 2)
    assert list(idx["A"]) == [0, 1, 2]
    assert list(idx["B"]) == [1, 3, 4]   # 100.5 merges with 100; (0,5) is 5 m away -> new
    assert list(idx["oracle"]) == [2]
    assert pos[1, 0] == 100.0            # first occurrence kept


def test_save_load_roundtrip(tmp_path):
    lists = {"A": (np.array([0.0, 2000.0]), np.array([0.0, 0.0])),
             "oracle": C.oracle_list(CTX, 64, 0)}
    pos, idx = C.union(lists)
    C.save_lists(str(tmp_path), CTX, pos, idx, lists)
    d = C.load_lists(str(tmp_path), CTX["frame_id"])
    assert np.allclose(d["pos"], pos) and d["band"] == "150-300" and d["tile_m"] == CTX["tile_m"]
    assert set(d["idx"]) == {"A", "oracle"} and np.array_equal(d["idx"]["oracle"], idx["oracle"])
    assert d["hit"].sum() == 1


def test_oracle_per_k_orders():
    slots = {k: [] for k in C.KS}
    for i in range(300):
        ctx = dict(CTX, frame_id=f"{i * 7919:08x}" + "0" * 24)
        base_e, base_n = C.oracle_list(ctx, 64, 0)
        t = C.hit(base_e, base_n, ctx)
        neg = {(round(a, 6), round(b, 6)) for a, b in zip(base_e[~t], base_n[~t])}
        for k in C.KS:
            e, n = C.oracle_list_k(ctx, k)
            assert len(e) == k
            h = C.hit(e, n, ctx)
            assert h.sum() == 1                      # truth present in every Oracle@k
            slots[k].append(int(np.argmax(h)))
            got = {(round(a, 6), round(b, 6)) for a, b in zip(e[~h], n[~h])}
            assert got <= neg                        # same positions across k
            e2, n2 = C.oracle_list_k(ctx, k)
            assert np.array_equal(e, e2)
    for k in C.KS:
        assert np.mean(slots[k]) == pytest.approx((k - 1) / 2, rel=0.2)
        assert max(slots[k]) > 0.8 * k               # reaches the back of the list


def test_coarse_lists_union_adds_no_positions_for_oracle_k():
    lists = {"oracle": C.oracle_list(CTX, 64, 0)}
    for k in C.KS:
        lists[f"oracle@{k}"] = C.oracle_list_k(CTX, k)
    pos, idx = C.union(lists)
    assert len(pos) == 64
