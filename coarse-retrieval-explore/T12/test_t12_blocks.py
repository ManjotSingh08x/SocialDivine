#!/usr/bin/env python3
"""Unit test suite for sandboxed T12 candidate blocks (B1-B4, B7, OPT-1..5, GEN-1..4).

Runs strictly read-only against submission/code/sd/ with single-thread BLAS/OMP/CV2/Torch discipline
and verifies numerical parity, geometric accuracy, rollback guards, and zero personal names across T12/.
"""
from __future__ import annotations

import os

for _ev in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "GDAL_NUM_THREADS",
):
    os.environ[_ev] = "1"

import base64
import math
import re
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import List, Tuple

import cv2
import numpy as np
import torch

cv2.setNumThreads(1)
torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

T12_DIR = Path(__file__).resolve().parent
REPO_ROOT = T12_DIR.parents[1]
SUBMISSION_CODE = REPO_ROOT / "submission" / "code"
for _p in (str(T12_DIR), str(SUBMISSION_CODE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from sd import blas as sd_blas
from sd import dsmac as sd_dsmac
from sd import geo as sd_geo
from sd import query as sd_query
from sd import settings as sd_settings
from sd import ttiers
from sd.dem import FlatDem
from sd.pnp_pose import R_BODY_FROM_CAM, body_to_ned
from sd.render_compare_pnp import (
    render_dem_perspective,
    wgs84_latlon_to_local,
    wgs84_local_to_latlon,
)
from sd.thermal_preproc import restore_thermal_frame
import t12_blocks as t12

sd_blas.set_threads(1)


# ---------------------------------------------------------------------------
# Synthetic Helpers (Deterministic, Self-Contained)
# ---------------------------------------------------------------------------

class _ValleyRidgeDem:
    """Synthetic DEM: ~200 m valley floor on west/center, 600 m flanking ridge (+400 m) on east."""

    def __init__(self, lat0: float, lon0: float, half_span_deg: float = 0.12):
        self.lat0 = float(lat0)
        self.lon0 = float(lon0)
        self.is_flat = False
        self.bounds = (
            lon0 - half_span_deg,
            lat0 - half_span_deg,
            lon0 + half_span_deg,
            lat0 + half_span_deg,
        )

    def sample(self, lats, lons):
        la = np.asarray(lats, dtype=np.float64)
        lo = np.asarray(lons, dtype=np.float64)
        scalar = (la.ndim == 0 and lo.ndim == 0)
        la_b, lo_b = np.broadcast_arrays(la, lo)
        e, n = sd_geo.approx_offsets_m(la_b, lo_b, self.lat0, self.lon0)
        # Flanking 400 m mountain ridge for east > 1300 m (~35% of 5.5 km disc), 200 m +/- 6 m valley elsewhere
        valley = 200.0 + 6.0 * np.sin(e / 1200.0) * np.cos(n / 1200.0)
        z = np.where(e > 1300.0, 600.0, valley)
        return float(z.reshape(())) if scalar else z


class _ConstantDem:
    """Synthetic bounded constant-elevation DEM for sanity-clamp and flyable-ground edge tests."""

    def __init__(self, lat0: float, lon0: float, elev_m: float, half_span_deg: float = 0.12):
        self.elev_m = float(elev_m)
        self.is_flat = False
        self.bounds = (
            lon0 - half_span_deg,
            lat0 - half_span_deg,
            lon0 + half_span_deg,
            lat0 + half_span_deg,
        )

    def sample(self, lats, lons):
        a = np.broadcast(np.asarray(lats), np.asarray(lons))
        out = np.full(a.shape, self.elev_m, dtype=np.float64)
        return float(out) if out.ndim == 0 else out


class _SyntheticHillDem:
    """Smooth 3D rolling hill DEM with real non-planar relief (~ +/-45 m) for 3D ray-DEM render tests."""

    def __init__(self, lat0: float, lon0: float, base_elev_m: float = 200.0, half_span_deg: float = 0.12):
        self.lat0 = float(lat0)
        self.lon0 = float(lon0)
        self.base_elev_m = float(base_elev_m)
        self.is_flat = False
        self.bounds = (
            lon0 - half_span_deg,
            lat0 - half_span_deg,
            lon0 + half_span_deg,
            lat0 + half_span_deg,
        )

    def sample(self, lats, lons):
        la = np.asarray(lats, dtype=np.float64)
        lo = np.asarray(lons, dtype=np.float64)
        scalar = (la.ndim == 0 and lo.ndim == 0)
        la_b, lo_b = np.broadcast_arrays(la, lo)
        e, n = sd_geo.approx_offsets_m(la_b, lo_b, self.lat0, self.lon0)
        z = (
            self.base_elev_m
            + 30.0 * np.sin(2.0 * math.pi * e / 1400.0) * np.cos(2.0 * math.pi * n / 1600.0)
            + 18.0 * np.cos(2.0 * math.pi * (0.7 * e + 0.5 * n) / 1800.0)
        )
        return float(z.reshape(())) if scalar else z


class _SyntheticTexturedMap:
    """World-coordinate-consistent multi-orientation textured orthophoto renderer."""

    def __init__(self, lat0: float, lon0: float):
        self.lat0 = float(lat0)
        self.lon0 = float(lon0)

    def _texture(self, e_m: np.ndarray, n_m: np.ndarray) -> np.ndarray:
        # Rich non-periodic multi-scale landscape edges (roads, fields, ridges, irregular landmarks)
        tex = np.full(e_m.shape, 0.5, dtype=np.float64)
        # Non-commensurate spatial frequencies so patches are globally unique with crisp edges
        freqs = [
            (0.023, 0.017, 0.3, 0.16),
            (-0.019, 0.031, 1.1, 0.14),
            (0.047, -0.029, 2.2, 0.12),
            (0.061, 0.053, 0.7, 0.10),
            (-0.073, -0.041, 1.9, 0.09),
            (0.011, -0.067, 2.8, 0.08),
        ]
        for ke, kn, ph, amp in freqs:
            w = np.sin(ke * e_m + kn * n_m + ph)
            tex += amp * np.tanh(3.5 * w)
        # Localized Gaussian/step structures at asymmetric positions
        rng = np.random.RandomState(1234)
        cx = rng.uniform(-1200.0, 1200.0, size=60)
        cy = rng.uniform(-1200.0, 1200.0, size=60)
        rr = rng.uniform(25.0, 85.0, size=60)
        sg = rng.choice([-1.0, 1.0], size=60)
        for x0, y0, rad, s in zip(cx, cy, rr, sg):
            d2 = (e_m - x0) ** 2 + (n_m - y0) ** 2
            tex += 0.25 * s * (d2 < (rad * rad)).astype(np.float64)
        tex = np.clip(0.5 + 0.35 * (tex - np.mean(tex)) / max(float(np.std(tex)), 1e-6), 0.0, 1.0)
        return tex.astype(np.float32)

    def render(self, lat_c: float, lon_c: float, g_m: float, w: int, h: int) -> Tuple[np.ndarray, np.ndarray]:
        e0, n0 = wgs84_latlon_to_local(float(lat_c), float(lon_c), self.lat0, self.lon0)
        xs = (np.arange(w, dtype=np.float64) - (w * 0.5 - 0.5)) * float(g_m)
        ys = ((h * 0.5 - 0.5) - np.arange(h, dtype=np.float64)) * float(g_m)
        eg, ng = np.meshgrid(e0 + xs, n0 + ys)
        img = self._texture(eg, ng)
        valid = np.ones((h, w), dtype=bool)
        return img, valid


# ---------------------------------------------------------------------------
# Test 1: B1 + GEN-4 Border Erosion
# ---------------------------------------------------------------------------

def test_b1_gen4_border_erosion():
    """Verify border erosion removes zero-pad cliff on rotated templates and adapts safely on tiny 14x14 masks."""
    h, w = 80, 96
    base_mask = np.ones((h, w), dtype=np.uint8)
    base_img = np.full((h, w), 0.8, dtype=np.float32)
    c = ((w - 1) * 0.5, (h - 1) * 0.5)
    A = cv2.getRotationMatrix2D(c, 27.0, 0.85)
    T_rot = cv2.warpAffine(base_img, A, (w, h), flags=cv2.INTER_LINEAR, borderValue=0.0).astype(np.float32)
    Vt_rot = cv2.warpAffine(base_mask, A, (w, h), flags=cv2.INTER_NEAREST, borderValue=0) > 0

    gx, gy = sd_dsmac._grad(torch.from_numpy(T_rot))
    gmag = torch.sqrt(gx * gx + gy * gy).numpy()

    raw_border_l1 = float((gmag * Vt_rot.astype(np.float32)).sum())
    raw_border_e2 = float(((gmag * Vt_rot.astype(np.float32)) ** 2).sum())
    assert raw_border_l1 > 10.0, f"Expected strong artificial zero-pad cliff without erosion, got {raw_border_l1}"

    er = t12.erode_template_mask(Vt_rot)
    eroded_l1 = float((gmag * er.astype(np.float32)).sum())
    eroded_e2 = float(((gmag * er.astype(np.float32)) ** 2).sum())
    # ks=5 (2-px inward erosion) removes >95% of L1 and >99% of L2 (e_t) zero-pad cliff from 7x7 Gauss + 3x3 Sobel
    assert eroded_l1 < 0.05 * raw_border_l1, (
        f"Expected >95% L1 cliff reduction, got raw={raw_border_l1:.3f} vs eroded={eroded_l1:.3f}"
    )
    assert eroded_e2 < 0.01 * raw_border_e2, (
        f"Expected >99% squared energy (e_t) cliff reduction, got raw={raw_border_e2:.3f} vs eroded={eroded_e2:.5f}"
    )
    # On raw 3x3 Sobel without 7x7 Gaussian tail, 2-px erosion eliminates 100% of the zero-pad cliff
    sx_raw = cv2.Sobel(T_rot, cv2.CV_32F, 1, 0, ksize=3) * 0.125
    sy_raw = cv2.Sobel(T_rot, cv2.CV_32F, 0, 1, ksize=3) * 0.125
    sobel_eroded = float((np.hypot(sx_raw, sy_raw) * er.astype(np.float32)).sum())
    assert sobel_eroded < 1e-5, f"Expected exact zero 3x3 Sobel border cliff after erosion, got {sobel_eroded}"
    assert int(er.sum()) >= 64 and int(er.sum()) < int(Vt_rot.sum())

    # Sweep templates with B1 erosion should also suppress >99% of border cliff e_t across all k=9 warps
    Ts_9, M_9 = t12.build_sweep_templates(T_rot, Vt_rot, t12.SWEEP_GRIDS[9], erode_border=True)
    assert len(Ts_9) == 9
    for idx, tk in enumerate(Ts_9):
        tx, ty = sd_dsmac._grad(torch.from_numpy(tk))
        tmag = torch.sqrt(tx * tx + ty * ty).numpy()
        e2_k = float(((tmag * M_9.astype(np.float32)) ** 2).sum())
        assert e2_k < 0.01 * raw_border_e2, f"Sweep template {idx} still has high border cliff e_t={e2_k}"

    # Tiny 14x14 template (extreme altitude): uses ks=3 -> leaves 12x12 = 144 valid pixels (>= 64)
    m14 = np.ones((14, 14), dtype=bool)
    er14 = t12.erode_template_mask(m14)
    assert er14.shape == (14, 14)
    assert int(er14.sum()) == 144, f"Expected 12x12=144 pixels on 14x14 mask, got {int(er14.sum())}"
    assert not er14[0, :].any() and not er14[-1, :].any() and not er14[:, 0].any() and not er14[:, -1].any()

    # Sparse 14x14 mask where ks=3 erosion leaves < 64 pixels -> safe fallback to original mask
    m14_small = np.zeros((14, 14), dtype=bool)
    m14_small[3:11, 3:11] = True  # 64 pixels -> eroded 6x6=36 < 64 -> must fall back
    er14_small = t12.erode_template_mask(m14_small)
    assert np.array_equal(er14_small, m14_small), "Expected safe fallback when eroded count < 64"

    # Sub-12px template -> safe identity fallback
    m10 = np.ones((10, 10), dtype=bool)
    assert np.array_equal(t12.erode_template_mask(m10), m10)
    print(
        f"[PASS] B1+GEN-4 border erosion: L1 {raw_border_l1:.2f}->{eroded_l1:.2f} "
        f"({100.0 * (1.0 - eroded_l1 / raw_border_l1):.1f}% cut), "
        f"e_t {raw_border_e2:.2f}->{eroded_e2:.4f} ({100.0 * (1.0 - eroded_e2 / raw_border_e2):.2f}% cut), "
        f"3x3 Sobel={sobel_eroded:.1e}, 14x14->144px, <64px fallback verified"
    )


# ---------------------------------------------------------------------------
# Test 2: B2 + OPT-4 Single-Buffer FFT Orientation Correlation Parity
# ---------------------------------------------------------------------------

def test_b2_opt4_orient_scores_sweep_parity():
    """Verify orient_scores_sweep_opt matches sd_dsmac.orient_scores to <1e-5 for k=1 and elementwise max for k=3,6,9."""
    rng = np.random.RandomState(42)
    H, W = 128, 128
    h, w = 32, 32
    I_np = cv2.GaussianBlur(rng.rand(H, W).astype(np.float32), (5, 5), 1.2)
    Vi_np = np.ones((H, W), dtype=np.float32)
    Vi_np[:4, :] = 0.0
    Vi_np[:, -3:] = 0.0
    T_np = cv2.GaussianBlur(rng.rand(h, w).astype(np.float32), (3, 3), 0.8)
    Vt_np = np.ones((h, w), dtype=bool)
    Vt_np[:2, :2] = False

    devices: List[torch.device] = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda:0"))

    max_diff_all = 0.0
    for dev in devices:
        to_t = lambda a: torch.from_numpy(np.ascontiguousarray(a, np.float32)).to(dev)  # noqa: E731
        I_t, Vi_t = to_t(I_np), to_t(Vi_np)
        T_t, Vt_t = to_t(T_np), to_t(Vt_np)

        # k=1 exact parity with naive sd_dsmac.orient_scores
        S_ref, vf_ref = sd_dsmac.orient_scores(I_t, Vi_t, T_t, Vt_t)
        S_opt, vf_opt, bidx = t12.orient_scores_sweep_opt(I_t, Vi_t, [T_t], Vt_t, return_best_idx=True)
        d_s1 = float((S_opt - S_ref).abs().max().item())
        d_v1 = float((vf_opt - vf_ref).abs().max().item())
        max_diff_all = max(max_diff_all, d_s1, d_v1)
        assert S_opt.shape == S_ref.shape
        assert d_s1 < 1e-5, f"[{dev}] k=1 score diff {d_s1} >= 1e-5"
        assert d_v1 < 1e-5, f"[{dev}] k=1 valid_frac diff {d_v1} >= 1e-5"
        assert bidx is not None and bool((bidx == 0).all().item())

        # k in {3, 6, 9} elementwise max parity with individual sd_dsmac.orient_scores calls
        for k in (3, 6, 9):
            Ts_np, M_np = t12.build_sweep_templates(T_np, Vt_np, t12.SWEEP_GRIDS[k], erode_border=True)
            M_t = to_t(M_np)
            Ts_t = [to_t(x) for x in Ts_np]
            refs = [sd_dsmac.orient_scores(I_t, Vi_t, tk, M_t) for tk in Ts_t]
            S_stack = torch.stack([r[0] for r in refs], dim=0)
            S_max_ref, idx_ref = torch.max(S_stack, dim=0)
            vf_ref_k = refs[0][1]

            S_opt_k, vf_opt_k, bidx_k = t12.orient_scores_sweep_opt(I_t, Vi_t, Ts_t, M_t, return_best_idx=True)
            d_sk = float((S_opt_k - S_max_ref).abs().max().item())
            d_vk = float((vf_opt_k - vf_ref_k).abs().max().item())
            max_diff_all = max(max_diff_all, d_sk, d_vk)
            assert d_sk < 1e-5, f"[{dev}] k={k} max-sweep score diff {d_sk} >= 1e-5"
            assert d_vk < 1e-5, f"[{dev}] k={k} valid_frac diff {d_vk} >= 1e-5"

            # Verify best_idx matches argmax on all strictly non-tied pixels
            top2 = torch.topk(S_stack, k=2, dim=0).values
            strict = (top2[0] - top2[1]) > 1e-4
            assert bidx_k is not None
            assert bool((bidx_k[strict].long() == idx_ref[strict]).all().item()), f"[{dev}] k={k} best_idx mismatch"

    print(
        f"[PASS] B2+OPT-4 orient_scores_sweep_opt parity (devices={[str(d) for d in devices]}, "
        f"k=1,3,6,9): max_abs_diff={max_diff_all:.2e} (< 1e-5)"
    )


# ---------------------------------------------------------------------------
# Test 3: B3 + OPT-2 Shared Flat-Field & prepare_modes_fast Parity
# ---------------------------------------------------------------------------

def test_b3_opt2_prepare_modes_fast_parity():
    """Verify prepare_modes_fast is bit-identical / <1e-6 to verbatim ttiers.prepare_modes (cold & warm)."""
    rng = np.random.RandomState(7)
    h, w = 256, 320
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, h), np.linspace(-1.0, 1.0, w), indexing="ij")
    # Synthetic LWIR frame with strong radial narcissus glow + crisp terrain edges
    glow = 450.0 * (xx * xx + yy * yy) + 120.0 * xx - 80.0 * yy
    scene = 200.0 * np.sin(8.0 * xx) * np.cos(6.0 * yy) + 140.0 * (xx + 0.3 * yy > 0.1).astype(np.float32)
    und = (28000.0 + glow + scene + rng.normal(0.0, 15.0, (h, w))).astype(np.float32)
    valid = (xx * xx + yy * yy) <= 1.25
    und[~valid] = 0.0
    K = np.array([[220.0, 0.0, 160.0], [0.0, 220.0, 128.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    meta = {"yaw": "15.0", "pitch": "3.0", "roll": "-2.0", "alt": "400.0"}
    R = sd_query.body_to_ned(15.0, 3.0, -2.0) @ sd_query.R_BODY_FROM_CAM
    raw_n = restore_thermal_frame(und, valid, mode="raw")
    img_nu, mask_nu, info_nu = sd_query.north_up(raw_n, valid, K, R, 400.0)
    q_base = {
        "image": img_nu.copy(),
        "valid": mask_nu.copy(),
        "info": info_nu,
        "agl": 400.0,
        "und": und.copy(),
        "und_valid": valid.copy(),
        "K": K.copy(),
    }

    K_ref, v_ref, u_ref, m_ref = ttiers.prepare_modes(q_base)

    # Case A: Cold q (no precomputed ff_norm)
    q_cold = dict(q_base)
    K_c, v_c, u_c, m_c = t12.prepare_modes_fast(q_cold)
    assert np.array_equal(K_c, K_ref) and np.array_equal(v_c, v_ref) and np.array_equal(u_c, u_ref)
    max_diff_cold = 0.0
    for key in ("raw", "ff_clahe", "ff_dde"):
        d = float(np.max(np.abs(m_c[key] - m_ref[key])))
        max_diff_cold = max(max_diff_cold, d)
        assert d < 1e-6, f"Cold prepare_modes_fast mismatch on {key}: {d}"

    # Case B: Warm q after ensure_shared_flatfield (must keep q['image'] raw for CAEVL!)
    q_warm = dict(q_base, image=q_base["image"].copy())
    q_ff = t12.ensure_shared_flatfield(q_warm, meta)
    assert np.array_equal(q_warm["image"], q_base["image"]), "ensure_shared_flatfield must NOT mutate raw q['image']"
    assert float(np.max(np.abs(q_ff["image"] - q_base["image"]))) > 1e-2, "q_ff should differ from raw vignetted frame"

    K_w, v_w, u_w, m_w = t12.prepare_modes_fast(q_warm)
    max_diff_warm = 0.0
    for key in ("raw", "ff_clahe", "ff_dde"):
        d = float(np.max(np.abs(m_w[key] - m_ref[key])))
        max_diff_warm = max(max_diff_warm, d)
        assert d < 1e-6, f"Warm prepare_modes_fast mismatch on {key}: {d}"
    ff_ref = restore_thermal_frame(und, valid, mode="flatfield")
    d_ff = float(np.max(np.abs(m_w["ff"] - ff_ref)))
    assert d_ff < 1e-6, f"Cached ff mode mismatch: {d_ff}"

    # Case C: Empty valid mask edge case
    q_empty = dict(q_base, und_valid=np.zeros_like(valid, dtype=bool))
    _, _, _, m_emp_ref = ttiers.prepare_modes(q_empty)
    _, _, _, m_emp_f = t12.prepare_modes_fast(q_empty)
    for key in ("raw", "ff_clahe", "ff_dde"):
        assert np.array_equal(m_emp_f[key], m_emp_ref[key])

    print(
        f"[PASS] B3+OPT-2 prepare_modes_fast parity: cold_max_diff={max_diff_cold:.2e}, "
        f"warm_max_diff={max_diff_warm:.2e}, ff_diff={d_ff:.2e}, raw CAEVL image immutable"
    )


# ---------------------------------------------------------------------------
# Test 4: B4 + GEN-3 Physically Flyable-Ground Median-DEM AGL Correction
# ---------------------------------------------------------------------------

def test_b4_gen3_flyable_dem_agl():
    """Verify B4 ignores a flanking 400 m ridge, applies a 40 m deadband, falls back when takeoff_dem is missing, and guards edge cases."""
    lat_sc, lon_sc = 27.10, 71.45
    dem = _ValleyRidgeDem(lat_sc, lon_sc)

    # Mode 2 (active): takeoff=150 m ASL, valley floor ~200 m ASL -> |datum_diff| ~ 50 m > 40 m deadband!
    # Flanking east ridge is 600 m ASL (unflyable: 150 m above drone at 450 m ASL).
    meta = {"alt": "300.0", "alt_takeoff_pt_dem": "150.0", "lat_sc": str(lat_sc), "lon_sc": str(lon_sc)}
    meta_eff, to_eff, info = t12.apply_b4_flyable_dem_agl(meta, dem, lat_sc, lon_sc)

    assert info["b4_active"] is True and info["reason"] == "datum_jump_corrected", f"Expected B4 active, got {info}"
    assert to_eff is not None
    # Ridge is 600 m (> 450 - 20 = 430 m), so z_fly_med must be strictly on the ~200 m valley floor!
    assert abs(to_eff - 200.0) < 6.0, f"Flanking 400 m ridge leaked into z_fly_med={to_eff}"
    alt_eff = float(meta_eff["alt"])
    assert abs(alt_eff - 250.0) < 6.0, f"Expected agl_eff ~ 250 m, got {alt_eff}"
    # Exact ASL invariant: alt_eff + takeoff_dem_eff == z_uav_asl (450.0 m)
    z_uav_asl = 150.0 + 300.0
    asl_err = abs((alt_eff + to_eff) - z_uav_asl)
    assert asl_err < 1e-3, f"ASL invariant broken: alt_eff({alt_eff}) + to_eff({to_eff}) != {z_uav_asl}"
    assert meta["alt"] == "300.0", "Original meta dict must not be mutated"

    # Mode 2 (within deadband): flat/rolling site like Pokhran where |z_fly_med - takeoff_dem| = 12 m <= 40 m -> NO-OP!
    meta_flat = {"alt": "300.0", "alt_takeoff_pt_dem": "188.0", "lat_sc": str(lat_sc), "lon_sc": str(lon_sc)}
    m_db, t_db, i_db = t12.apply_b4_flyable_dem_agl(meta_flat, dem, lat_sc, lon_sc, deadband_m=40.0)
    assert i_db["b4_active"] is False and i_db["reason"] == "within_deadband", f"Expected within_deadband no-op, got {i_db}"
    assert t_db is None and m_db["alt"] == "300.0" and m_db["alt_takeoff_pt_dem"] == "188.0"

    # Mode 1 (fallback): missing or non-numeric alt_takeoff_pt_dem -> disc median fallback, alt_raw preserved
    for bad_to in ("", None, "nan", "abc"):
        m_bad = dict(meta, alt_takeoff_pt_dem=bad_to)
        m_o, t_o, i_o = t12.apply_b4_flyable_dem_agl(m_bad, dem, lat_sc, lon_sc)
        assert i_o["b4_active"] is True and i_o["reason"] == "missing_takeoff_fallback", f"Expected fallback for {bad_to!r}, got {i_o}"
        assert t_o is not None and math.isfinite(t_o) and m_o["alt"] == "300.0"

    # GEN-3 fallback 2: FlatDem or None DEM
    for bad_dem in (None, FlatDem()):
        m_o, t_o, i_o = t12.apply_b4_flyable_dem_agl(meta, bad_dem, lat_sc, lon_sc)
        assert i_o["b4_active"] is False and t_o is None and i_o["reason"] == "missing_dem"

    # GEN-3 fallback 3: out-of-bounds (lat_sc, lon_sc) outside DEM bounds
    m_o, t_o, i_o = t12.apply_b4_flyable_dem_agl(meta, dem, lat_sc + 2.0, lon_sc + 2.0)
    assert i_o["b4_active"] is False and t_o is None and i_o["reason"] == "missing_dem"

    # GEN-3 fallback 4: sanity clamp [0.25, 4.0] rejection (both too low and too high)
    # Low ratio: takeoff=100, alt=1000 -> z_uav_asl=1100, ground=1050 -> agl_eff=50 -> ratio=0.05 < 0.25
    dem_high = _ConstantDem(lat_sc, lon_sc, 1050.0)
    m_lo, t_lo, i_lo = t12.apply_b4_flyable_dem_agl({"alt": "1000.0", "alt_takeoff_pt_dem": "100.0"}, dem_high, lat_sc, lon_sc)
    assert i_lo["b4_active"] is False and t_lo is None and i_lo["reason"] == "sanity_clamp_rejected"

    # High ratio: takeoff=600, alt=100 -> z_uav_asl=700, ground=100 -> agl_eff=600 -> ratio=6.0 > 4.0
    dem_low = _ConstantDem(lat_sc, lon_sc, 100.0)
    m_hi, t_hi, i_hi = t12.apply_b4_flyable_dem_agl({"alt": "100.0", "alt_takeoff_pt_dem": "600.0"}, dem_low, lat_sc, lon_sc)
    assert i_hi["b4_active"] is False and t_hi is None and i_hi["reason"] == "sanity_clamp_rejected"

    # GEN-3 fallback 5: insufficient flyable ground (entire disc above UAV)
    dem_wall = _ConstantDem(lat_sc, lon_sc, 900.0)
    m_w, t_w, i_w = t12.apply_b4_flyable_dem_agl(meta, dem_wall, lat_sc, lon_sc)
    assert i_w["b4_active"] is False and t_w is None and i_w["reason"] == "insufficient_flyable_ground"

    print(
        f"[PASS] B4+GEN-3 flyable-ground DEM AGL (40 m deadband + missing-takeoff fallback): "
        f"z_fly_med={to_eff:.2f} m (ridge 600 m ignored), agl_eff={alt_eff:.2f} m, "
        f"asl_err={asl_err:.2e} m, deadband no-op & all fallbacks verified"
    )


# ---------------------------------------------------------------------------
# Test 5: B7 + GEN-1 Synthetic 3D-DEM Sub-Patch Pose Polish & Rollback Guards
# ---------------------------------------------------------------------------

def test_b7_gen1_synthetic_3d_dem_patch_polish():
    """Inject a 15 m / 4.5 px shift on a 3D hill render; verify B7 recovers <1.5 m and rollback guards work."""
    lat_gt, lon_gt = 27.1000, 71.4500
    dem = _SyntheticHillDem(lat_gt, lon_gt, base_elev_m=200.0)
    maps = _SyntheticTexturedMap(lat_gt, lon_gt)

    w_s, h_s = 320, 256
    fx, fy = 360.0, 360.0
    K = np.array([[fx, 0.0, w_s * 0.5], [0.0, fy, h_s * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)
    yaw_gt, pitch_gt, roll_gt = 22.0, 4.5, -3.0
    R_gt = body_to_ned(yaw_gt, pitch_gt, roll_gt) @ R_BODY_FROM_CAM

    # 800 m AGL above ground -> ~2.22 m/px -> 15.0 m camera offset ~ 6.75 native px (~10.1 rendered px at up=1.5)
    z_g_gt = float(dem.sample(lat_gt, lon_gt))
    alt_gt = 800.0
    z_cam_gt = z_g_gt + alt_gt

    d_ax = R_gt[:, 2]
    lam_ax = alt_gt / max(float(d_ax[2]), 0.3)
    lat_fp_gt, lon_fp_gt = wgs84_local_to_latlon(float(lam_ax * d_ax[1]), float(lam_ax * d_ax[0]), lat_gt, lon_gt)
    z_fp_gt = float(dem.sample(lat_fp_gt, lon_fp_gt))
    e_c, n_c = wgs84_latlon_to_local(lat_gt, lon_gt, lat_fp_gt, lon_fp_gt)
    C_fp_gt = np.array([n_c, e_c, -(z_cam_gt - z_fp_gt)], dtype=np.float64)

    # Render ground-truth thermal query through the real 3D hill DEM (and invert polarity to test polarity invariance!)
    sat_gt, sat_v = maps.render(lat_fp_gt, lon_fp_gt, 1.0, 1600, 1600)
    I_true, q_valid, _ = render_dem_perspective(
        sat_gt, sat_v, 1.0, lat_fp_gt, lon_fp_gt, K, w_s, h_s, R_gt, C_fp_gt, dem, z_fp_gt, up=1.0, n_iters=6
    )
    assert float(q_valid.mean()) > 0.99
    q_thermal = np.where(q_valid, 1.0 - I_true, 0.0).astype(np.float32)  # polarity-inverted thermal!

    cfg = ttiers.tier_cfg(dict(sd_settings.T_TIERS["t11"]))
    cfg.takeoff_dem_m = None  # datum-free frozen T11 default

    # Subtest A: 15.0 m camera offset (+12 m East, -9 m North)
    lat_init, lon_init = wgs84_local_to_latlon(12.0, -9.0, lat_gt, lon_gt)
    err_init_m = ttiers.geodesic_m(lat_init, lon_init, lat_gt, lon_gt)
    assert abs(err_init_m - 15.0) < 0.05

    init_pose = SimpleNamespace(
        used_pnp=True,
        est_lat=lat_init,
        est_lon=lon_init,
        z_cam_asl_m=z_cam_gt,
        yaw_pnp_deg=yaw_gt,
        pitch_pnp_deg=pitch_gt,
        roll_pnp_deg=roll_gt,
    )

    p_out, info = t12.run_b7_dem_patch_polish(
        maps, dem, q_thermal, q_valid, K,
        yaw_gt, pitch_gt, roll_gt, alt_gt,
        lat_gt, lon_gt, init_pose, cfg,
        up=1.5, grid_n=5, patch_frac=0.22, search_px_base=14.0,
        min_patch_score=0.20, min_valid_patches=12, min_inlier_frac=0.55,
    )
    assert info["b7_applied"] is True, f"Expected B7 polish to apply on 15 m offset, got {info}"
    err_after_m = ttiers.geodesic_m(p_out.est_lat, p_out.est_lon, lat_gt, lon_gt)
    assert err_after_m < 1.5, f"Expected B7 to recover <1.5 m from 15 m shift, got {err_after_m:.3f} m ({info})"

    # Subtest B: Exact 4.5 px lateral shift at 400 m AGL (~1.11 m/px -> ~5.0 m)
    dx_m = 4.5 * (alt_gt / fx)
    lat_init_45, lon_init_45 = wgs84_local_to_latlon(dx_m, 0.0, lat_gt, lon_gt)
    init_pose_45 = SimpleNamespace(
        used_pnp=True,
        est_lat=lat_init_45,
        est_lon=lon_init_45,
        z_cam_asl_m=z_cam_gt,
        yaw_pnp_deg=yaw_gt,
        pitch_pnp_deg=pitch_gt,
        roll_pnp_deg=roll_gt,
    )
    p_out_45, info_45 = t12.run_b7_dem_patch_polish(
        maps, dem, q_thermal, q_valid, K,
        yaw_gt, pitch_gt, roll_gt, alt_gt,
        lat_gt, lon_gt, init_pose_45, cfg,
    )
    assert info_45["b7_applied"] is True, f"Expected B7 polish to apply on 4.5 px shift, got {info_45}"
    err_after_45 = ttiers.geodesic_m(p_out_45.est_lat, p_out_45.est_lon, lat_gt, lon_gt)
    assert err_after_45 < 1.5, f"Expected B7 to recover <1.5 m from 4.5 px shift, got {err_after_45:.3f} m"

    # Subtest C: Mandatory rollback guard — corrupted random-noise query must be REJECTED
    rng = np.random.RandomState(99)
    q_corrupt = rng.rand(h_s, w_s).astype(np.float32)
    p_corr, info_corr = t12.run_b7_dem_patch_polish(
        maps, dem, q_corrupt, q_valid, K,
        yaw_gt, pitch_gt, roll_gt, alt_gt,
        lat_gt, lon_gt, init_pose, cfg,
    )
    assert info_corr["b7_applied"] is False, f"Rollback guard MUST reject corrupted query, got {info_corr}"
    assert p_corr is init_pose, "Rollback guard must return init_pose unchanged on corrupted input"

    # Subtest D: Mandatory rollback guard — low-occupancy mask (only left 42% valid -> occ <= 0.50 < min_occ=0.60)
    q_low_occ = np.zeros_like(q_valid, dtype=bool)
    q_low_occ[:, : int(w_s * 0.42)] = True
    p_lo, info_lo = t12.run_b7_dem_patch_polish(
        maps, dem, q_thermal, q_low_occ, K,
        yaw_gt, pitch_gt, roll_gt, alt_gt,
        lat_gt, lon_gt, init_pose, cfg,
        grid_n=7, patch_frac=0.14, min_valid_patches=8, min_occ=0.60,
    )
    assert info_lo["b7_applied"] is False and info_lo["reason"] == "low_occ", (
        f"Rollback guard MUST reject low occupancy with reason='low_occ', got {info_lo}"
    )
    assert p_lo is init_pose, "Rollback guard must return init_pose unchanged on low occupancy"

    # Subtest E: Mandatory rollback guard — search-disc boundary guard (>5.5 km from lat_sc, lon_sc)
    lat_far, lon_far = wgs84_local_to_latlon(6200.0, 0.0, lat_gt, lon_gt)
    p_oob, info_oob = t12.run_b7_dem_patch_polish(
        maps, dem, q_thermal, q_valid, K,
        yaw_gt, pitch_gt, roll_gt, alt_gt,
        lat_far, lon_far, init_pose, cfg,
    )
    assert info_oob["b7_applied"] is False and info_oob["reason"] == "outside_search_disc"
    assert p_oob is init_pose

    print(
        f"[PASS] B7+GEN-1 3D-DEM patch polish: 15.0 m -> {err_after_m:.2f} m (inl={info['n_inl']}/{info['n_valid']}, "
        f"reproj={info['reproj_px']:.2f} px), 4.5 px -> {err_after_45:.2f} m; "
        f"rollback guards rejected corrupt ({info_corr['reason']}), low_occ ({info_lo['reason']}), oob ({info_oob['reason']})"
    )


# ---------------------------------------------------------------------------
# Test 6: Zero-Personal-Name Linter Across All .py Files in T12/
# ---------------------------------------------------------------------------

def test_zero_personal_names_in_t12():
    """Assert ZERO prohibited personal or AI-model names appear anywhere in coarse-retrieval-explore/T12/*.py."""
    # Encoded list so no prohibited token exists in plain text inside this test file itself
    encoded_tokens = [
        "bWFuam90",
        "YWt1bA==",
        "dmFydW4=",
        "Z2VtaW5p",
        "Y2xhdWRl",
        "YW50aHJvcGlj",
        "b3BlbmFp",
        "Y2hhdGdwdA==",
        "Z3B0LTQ=",
        "Y29waWxvdA==",
    ]
    banned = [base64.b64decode(tok).decode("ascii") for tok in encoded_tokens]
    pattern = re.compile("|".join(re.escape(b) for b in banned), re.IGNORECASE)

    py_files = sorted(T12_DIR.glob("*.py"))
    assert len(py_files) >= 2, f"Expected T12 python files in {T12_DIR}"
    hits: List[str] = []
    for pf in py_files:
        text = pf.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), 1):
            m = pattern.search(line)
            if m:
                hits.append(f"{pf.name}:{lineno}: matched forbidden token")
    assert not hits, "Prohibited personal/model name(s) detected:\n  " + "\n  ".join(hits)
    print(f"[PASS] Zero-personal-name linter: scanned {len(py_files)} files ({[p.name for p in py_files]}), 0 violations")


# ---------------------------------------------------------------------------
# Test 7: Speedup-Kernels Toggle & T9 / T9+ / T12 / T12+ Presets
# ---------------------------------------------------------------------------

def test_kernel_mode_and_quad_presets():
    """Verify set_kernel_mode toggles all 4 settings.KERNELS cleanly and T9/T9+/T11/T11+/T12/T12+ presets match spec."""
    orig_kernels = dict(getattr(sd_settings, "KERNELS", {})) if isinstance(getattr(sd_settings, "KERNELS", None), dict) else None
    all_k = ("retrieval", "dsmac_peaks", "dsmac_grad", "render")
    try:
        st_off = t12.set_kernel_mode(False)
        required_keys = {"requested", "loaded", "arch", "retrieval_active", "dsmac_peaks_active", "dsmac_grad_active", "render_active", "error"}
        assert required_keys.issubset(st_off.keys()), f"Missing telemetry keys: {required_keys - set(st_off.keys())}"
        assert st_off["requested"] is False
        for kn in all_k:
            assert st_off[f"{kn}_active"] is False and sd_settings.KERNELS[kn] is False

        st_on = t12.set_kernel_mode(True)
        assert required_keys.issubset(st_on.keys())
        assert st_on["requested"] is True
        for kn in all_k:
            assert sd_settings.KERNELS[kn] is True
            assert st_on[f"{kn}_active"] == bool(st_on["loaded"])

        # Toggle back off to verify clean round-trip
        st_off2 = t12.set_kernel_mode(False)
        assert st_off2["requested"] is False
        for kn in all_k:
            assert sd_settings.KERNELS[kn] is False
    finally:
        if orig_kernels is not None:
            sd_settings.KERNELS = orig_kernels

    # Verify [0, 360) wrapped pitch/roll (as in Dahisar metadata) equals [-180, +180) in body_to_ned & north_up
    R_wrap = sd_query.body_to_ned(84.8, 352.44, 354.10)
    R_sgn = sd_query.body_to_ned(84.8, -7.56, -5.90)
    assert float(np.max(np.abs(R_wrap - R_sgn))) < 1e-12, "360-deg wrapped pitch/roll mismatch in body_to_ned!"
    K_d = np.array([[200.275, 0.0, 158.88], [0.0, 200.204, 131.69], [0.0, 0.0, 1.0]], dtype=np.float64)
    img_d = np.linspace(0.0, 1.0, 256 * 320, dtype=np.float32).reshape(256, 320)
    val_d = np.ones((256, 320), dtype=bool)
    nu_w, mw, _ = sd_query.north_up(img_d, val_d, K_d, R_wrap @ sd_query.R_BODY_FROM_CAM, 150.0)
    nu_s, ms, _ = sd_query.north_up(img_d, val_d, K_d, R_sgn @ sd_query.R_BODY_FROM_CAM, 150.0)
    assert np.array_equal(mw, ms) and float(np.max(np.abs(nu_w - nu_s))) < 1e-6, "Wrapped pitch/roll mismatch in north_up!"

    expected = {
        "T9": {
            "base_tier": "t9", "use_kernels": False,
            "b1_erode": False, "b2_sweep_k": 1, "b3_flatfield": False, "b4_flyable_dem": False,
            "b6_stage2e": False, "b7_patch_polish": False, "b11_polish_view_carryover": False,
            "opt_rc_qfeat_cache": False, "opt_share_b7_render": False,
        },
        "T9+": {
            "base_tier": "t9", "use_kernels": True,
            "b1_erode": False, "b2_sweep_k": 1, "b3_flatfield": False, "b4_flyable_dem": False,
            "b6_stage2e": False, "b7_patch_polish": False, "b11_polish_view_carryover": False,
            "opt_rc_qfeat_cache": True, "opt_share_b7_render": False,
        },
        "T11": {
            "base_tier": "t11", "use_kernels": False,
            "b1_erode": False, "b2_sweep_k": 1, "b3_flatfield": False, "b4_flyable_dem": False,
            "b6_stage2e": False, "b7_patch_polish": False, "b11_polish_view_carryover": False,
            "opt_rc_qfeat_cache": False, "opt_share_b7_render": False,
        },
        "T11+": {
            "base_tier": "t11", "use_kernels": True,
            "b1_erode": False, "b2_sweep_k": 1, "b3_flatfield": False, "b4_flyable_dem": False,
            "b6_stage2e": False, "b7_patch_polish": False, "b11_polish_view_carryover": False,
            "opt_rc_qfeat_cache": True, "opt_share_b7_render": False,
        },
        "T12": {
            "base_tier": "t11", "use_kernels": False,
            "b1_erode": True, "b2_sweep_k": 9, "b3_flatfield": True, "b4_flyable_dem": True,
            "b4_deadband_m": 40.0,
            "b6_stage2e": True, "b7_patch_polish": False, "b11_polish_view_carryover": True,
            "opt_rc_qfeat_cache": False, "opt_share_b7_render": False,
        },
        "T12+": {
            "base_tier": "t11", "use_kernels": True,
            "b1_erode": True, "b2_sweep_k": 9, "b3_flatfield": True, "b4_flyable_dem": True,
            "b4_deadband_m": 40.0,
            "b6_stage2e": True, "b7_patch_polish": False, "b11_polish_view_carryover": True,
            "opt_rc_qfeat_cache": True, "opt_share_b7_render": False,
        },
    }
    for name, exp_flags in expected.items():
        cfg = t12.make_config(name)
        assert cfg["id"] == name
        for k, v in exp_flags.items():
            assert cfg[k] == v, f"Preset {name}: expected {k}={v!r}, got {cfg[k]!r}"

    # Verify overrides still work cleanly on top of quad presets
    cfg_ov = t12.make_config("T12+", b2_sweep_k=6, b6_max_try=2)
    assert cfg_ov["use_kernels"] is True and cfg_ov["base_tier"] == "t11"
    assert cfg_ov["b2_sweep_k"] == 6 and cfg_ov["b6_max_try"] == 2

    print(
        f"[PASS] Kernel mode & T9/T9+/T12/T12+ presets: toggle False->True->False verified "
        f"(arch={st_on['arch']}, loaded={st_on['loaded']}), all 4 quad presets exact"
    )


def main():
    tests = [
        test_b1_gen4_border_erosion,
        test_b2_opt4_orient_scores_sweep_parity,
        test_b3_opt2_prepare_modes_fast_parity,
        test_b4_gen3_flyable_dem_agl,
        test_b7_gen1_synthetic_3d_dem_patch_polish,
        test_zero_personal_names_in_t12,
        test_kernel_mode_and_quad_presets,
    ]
    failed: List[Tuple[str, Exception]] = []
    for fn in tests:
        try:
            fn()
        except Exception as exc:
            print(f"[FAIL] {fn.__name__}: {type(exc).__name__}: {exc}", flush=True)
            failed.append((fn.__name__, exc))
    passed = len(tests) - len(failed)
    print(f"\nSUMMARY: {passed}/{len(tests)} T12 UNIT TESTS PASSED.", flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
