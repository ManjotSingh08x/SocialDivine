"""Unit tests for fine_retrieval_v2 infrastructure (kratos_monitor.py).

Pure Python, zero GPU, zero network calls — safe to run via pytest on Kratos.
"""
from __future__ import annotations

import os
import re
import sys
from datetime import datetime, timedelta, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
V2_DIR = os.path.dirname(HERE)
if V2_DIR not in sys.path:
    sys.path.insert(0, V2_DIR)

import kratos_monitor as km  # noqa: E402


def _sample_milestone_v2() -> dict:
    return {
        "arm": "MS_lg_disk_p67_v2_p33",
        "run": "lg_disk_p67_v2",
        "kind": "lg",
        "pct": 33,
        "created": "2026-12-01T05:00:00",
        "minutes": 14.2,
        "funnel": {
            "rep6": 0.4820,
            "nnprec6": 0.3650,
            "match_gt12": 248.0,
            "inl_gt12": 215.0,
            "accept_like": 0.780,
            "by_band_inl_gt12": {"<300": 90.0, "300-800": 180.0, "800-1200": 240.0, ">=1200": 310.0},
        },
        "funnel_ref_F_disk": {
            "rep6": 0.4500,
            "nnprec6": 0.3120,
            "match_gt12": 148.0,
            "inl_gt12": 70.0,
            "accept_like": 0.520,
            "by_band_inl_gt12": {"<300": 55.0, "300-800": 95.0, "800-1200": 80.0, ">=1200": 80.5},
        },
        "protocol": {
            "frames": 180,
            "points_thr30": 6.210,
            "best_thr": 90,
            "points_best_thr": 6.680,
            "safe_thr": 120,
            "points_safe_thr": 6.550,
            "ms_per_cand": 112.4,
            "t30": {
                "answered": 0.810,
                "wrong": 0.0111,
                "by_band": {"<300": 4.20, "300-800": 6.10, "800-1200": 6.80, ">=1200": 7.40},
            },
            "t90": {"answered": 0.770, "wrong": 0.0056},
            "t120": {"answered": 0.740, "wrong": 0.0000, "points": 6.550},
        },
        "protocol_ref_F_disk": {
            "frames": 180,
            "points_thr30": 5.410,
            "best_thr": 45,
            "points_best_thr": 5.480,
            "safe_thr": 45,
            "points_safe_thr": 5.480,
            "ms_per_cand": 118.0,
            "t30": {
                "answered": 0.650,
                "wrong": 0.0000,
                "by_band": {"<300": 3.80, "300-800": 5.50, "800-1200": 5.90, ">=1200": 5.00},
            },
            "t45": {"answered": 0.640, "wrong": 0.0000, "points": 5.480},
        },
    }


def test_compute_milestone_deltas_explicit_safe_thr_and_latency():
    d = km.compute_milestone_deltas(_sample_milestone_v2())

    assert d["title"] == "LightGlue v2 on 67%-Trained DISK"
    assert d["gate_1b"] == "PASS"
    assert abs(d["delta_nnprec6"] - 0.0530) < 1e-6
    assert abs(d["delta_match_gt12"] - 100.0) < 1e-6
    assert abs(d["delta_inl_gt12"] - 145.0) < 1e-6
    assert abs(d["delta_by_band_inl_gt12"][">=1200"] - 229.5) < 1e-6
    assert abs(d["delta_pts_thr30"] - 0.800) < 1e-6
    assert abs(d["delta_pts_best_thr"] - 1.200) < 1e-6
    assert d["safe_thr"] == 120
    assert abs(d["delta_pts_safe"] - 1.070) < 1e-6
    assert d["safe_guard_ok"] is True
    assert d["wrong_t30_guard_ok"] is False
    assert d["wrong_best_guard_ok"] is False
    assert abs(d["ms_per_cand"] - 112.4) < 1e-6
    assert abs(d["delta_ms_per_cand"] - (-5.6)) < 1e-6
    assert d["jetson_budget_ok"] is True


def test_compute_milestone_deltas_inferred_safe_thr_and_gate_fail():
    ms = {
        "arm": "MS_lg_disk_official_v2_p33",
        "run": "lg_disk_official_v2",
        "pct": 33,
        "funnel": {"nnprec6": 0.310, "match_gt12": 140.0, "inl_gt12": 65.0},
        "funnel_ref_F_disk": {"nnprec6": 0.312, "match_gt12": 148.0, "inl_gt12": 70.0},
        "protocol": {
            "points_thr30": 5.100,
            "best_thr": 60,
            "points_best_thr": 5.300,
            "t30": {"answered": 0.60, "wrong": 0.015},
            "t60": {"answered": 0.58, "wrong": 0.008},
            "t160": {"answered": 0.52, "wrong": 0.004, "points": 5.050},
            "t220": {"answered": 0.45, "wrong": 0.000, "points": 4.800},
        },
        "protocol_ref_F_disk": {
            "points_thr30": 5.410,
            "best_thr": 45,
            "points_best_thr": 5.480,
            "t30": {"answered": 0.65, "wrong": 0.000},
            "t45": {"answered": 0.64, "wrong": 0.000},
        },
    }
    d = km.compute_milestone_deltas(ms)

    assert d["title"] == "LightGlue v2 on Base Official DISK"
    assert d["gate_1b"] == "FAIL"
    assert d["delta_inl_gt12"] == -5.0
    # Inferred safe_thr should choose t160 (highest points among wrong <= 0.005)
    assert d["safe_thr"] == 160
    assert d["safe_guard_ok"] is True
    assert abs(d["delta_pts_safe"] - (5.050 - 5.480)) < 1e-6


def test_plain_english_rendering_deltas_only_no_standalone_scores():
    d = km.compute_milestone_deltas(_sample_milestone_v2())
    run_rows = [
        {
            "run": "lg_disk_pilot_p67",
            "title": "LightGlue v1 on 67%-Trained DISK (Control)",
            "recipe": "v1",
            "gpu": "A100",
            "status": "RUNNING",
            "seen": 150_000,
            "target": 300_000,
            "pct": 50.0,
            "sps": 45.2,
            "gpu_util": 98.0,
            "last_log_ist": "04:30:00 IST",
            "last_log_age": "1.2m",
            "last_ckpt_age": "8.5m",
            "pending_evals": "-",
            "eta_ist": "05:25 IST",
        },
        {
            "run": "lg_disk_p67_v2",
            "title": "LightGlue v2 on 67%-Trained DISK",
            "recipe": "v2",
            "gpu": "A100",
            "status": "RUNNING",
            "seen": 100_000,
            "target": 300_000,
            "pct": 33.3,
            "sps": 31.4,
            "gpu_util": 96.0,
            "last_log_ist": "04:31:00 IST",
            "last_log_age": "0.5m",
            "last_ckpt_age": "5.0m",
            "pending_evals": "-",
            "eta_ist": "06:15 IST",
        },
        {
            "run": "lg_disk_official_v2",
            "title": "LightGlue v2 on Base Official DISK",
            "recipe": "v2",
            "gpu": "H100",
            "status": "RUNNING",
            "seen": 60_000,
            "target": 300_000,
            "pct": 20.0,
            "sps": 52.0,
            "gpu_util": 99.0,
            "last_log_ist": "04:31:10 IST",
            "last_log_age": "0.3m",
            "last_ckpt_age": "4.0m",
            "pending_evals": "-",
            "eta_ist": "05:50 IST",
        },
    ]
    frames_csv = {
        "frames_MS_lg_disk_p67_v2_p33.csv": {"size": 24500, "rows": 180, "source": "results/milestones"},
    }
    md = km.render_status_markdown(
        now_ist_str="2026-12-01 04:32:00 IST",
        sessions=[{"name": "fre-colab-pilot", "endpoint": "ep1", "hardware": "A100"}],
        keeper={"ok": True, "pid": "1234", "tmux": "UP", "tmux_name": "pilot_keeper_v2", "gpu": "RTX 5070 Ti, 2%, 500 MiB, 16384 MiB"},
        run_rows=run_rows,
        milestones={"MS_lg_disk_p67_v2_p33": d},
        frames_csv=frames_csv,
        history=[],
        alerts=[],
        all_genuinely_done=False,
    )

    # Plain-English titles present; cryptic session prefixes are NOT used as run titles
    assert "LightGlue v1 on 67%-Trained DISK (Control)" in md
    assert "LightGlue v2 on 67%-Trained DISK" in md
    assert "LightGlue v2 on Base Official DISK" in md
    assert "fre-colab-p33" not in md
    assert "fre-colab-2b-r1" not in md

    # Signed deltas, safe_thr, ms/cand, and frames_*.csv row count present
    assert "+145.0" in md
    assert "+229.5" in md
    assert "+1.070" in md
    assert "112.4 ms" in md
    assert "180 rows" in md

    # Standalone raw trained accuracy numbers from the sample payload MUST NOT appear
    for raw_trained_val in ("6.210", "6.680", "6.550", "0.3650", "215.0"):
        assert re.search(rf"(?<![+-])\b{re.escape(raw_trained_val)}\b", md) is None


def test_detect_anomalies_premature_done_and_orphan_vm():
    now = datetime(2026, 12, 1, 0, 0, 0, tzinfo=timezone.utc)
    snaps = [
        {
            "run": "lg_disk_p67_v2",
            "title": "LightGlue v2 on 67%-Trained DISK",
            "target": 300_000,
            "seen": 45_000,
            "done_marker": True,
            "genuinely_done": False,
            "matched_sess": None,
            "last_log_t": now - timedelta(minutes=5),
            "last_ckpt_t": now - timedelta(minutes=10),
            "pending_eval_ages": {},
            "relaunches": 0,
        },
        {
            "run": "lg_disk_official_v2",
            "title": "LightGlue v2 on Base Official DISK",
            "target": 300_000,
            "seen": 300_000,
            "done_marker": True,
            "genuinely_done": True,
            "matched_sess": {"name": "fre-colab-2b-r1", "endpoint": "ep2", "hardware": "H100"},
            "last_log_t": now - timedelta(minutes=15),
            "last_ckpt_t": now - timedelta(minutes=15),
            "pending_eval_ages": {},
            "relaunches": 0,
        },
    ]
    alerts = km.detect_anomalies(
        now=now,
        run_snapshots=snaps,
        milestones={},
        done_first_seen_utc={
            "lg_disk_p67_v2": (now - timedelta(minutes=2)).isoformat(),
            "lg_disk_official_v2": (now - timedelta(minutes=15)).isoformat(),
        },
        keeper={"ok": True, "pid": "999", "tmux": "UP"},
        sess_ok=True,
        all_genuinely_done=False,
    )

    assert any(a.startswith("PREMATURE_DONE [LightGlue v2 on 67%-Trained DISK]") for a in alerts)
    assert any(a.startswith("ORPHAN_VM [LightGlue v2 on Base Official DISK]") for a in alerts)
    assert not any(a.startswith("KEEPER_DEAD") for a in alerts)


def test_detect_anomalies_stall_sync_lag_vm_missing_eval_hang_keeper_dead_wrong_rate():
    now = datetime(2026, 12, 1, 0, 0, 0, tzinfo=timezone.utc)
    snaps = [
        {
            "run": "lg_disk_p67_v2",
            "title": "LightGlue v2 on 67%-Trained DISK",
            "target": 300_000,
            "seen": 100_000,
            "done_marker": False,
            "genuinely_done": False,
            "matched_sess": None,
            "last_log_t": now - timedelta(minutes=30),
            "last_ckpt_t": now - timedelta(minutes=50),
            "pending_eval_ages": {33: 52.0},
            "relaunches": 1,
        }
    ]
    ms_delta = km.compute_milestone_deltas(_sample_milestone_v2())
    alerts = km.detect_anomalies(
        now=now,
        run_snapshots=snaps,
        milestones={"MS_lg_disk_p67_v2_p33": ms_delta},
        done_first_seen_utc={},
        keeper={"ok": True, "pid": "", "tmux": "DOWN"},
        sess_ok=True,
        all_genuinely_done=False,
    )

    prefixes = {a.split(" ", 1)[0].rstrip(":") for a in alerts}
    assert {"STALL", "SYNC_LAG", "VM_MISSING", "EVAL_HANG", "KEEPER_DEAD", "WRONG_RATE_WARN"}.issubset(prefixes)


def test_detect_anomalies_healthy_produces_no_alerts():
    now = datetime(2026, 12, 1, 0, 0, 0, tzinfo=timezone.utc)
    snaps = [
        {
            "run": "lg_disk_p67_v2",
            "title": "LightGlue v2 on 67%-Trained DISK",
            "target": 300_000,
            "seen": 120_000,
            "done_marker": False,
            "genuinely_done": False,
            "matched_sess": {"name": "fre-colab-p33", "endpoint": "ep1", "hardware": "A100"},
            "last_log_t": now - timedelta(minutes=3),
            "last_ckpt_t": now - timedelta(minutes=12),
            "pending_eval_ages": {33: 10.0},
            "relaunches": 0,
        }
    ]
    alerts = km.detect_anomalies(
        now=now,
        run_snapshots=snaps,
        milestones={},
        done_first_seen_utc={},
        keeper={"ok": True, "pid": "1234", "tmux": "UP"},
        sess_ok=True,
        all_genuinely_done=False,
    )
    assert alerts == []
