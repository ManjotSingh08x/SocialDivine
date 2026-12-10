#!/usr/bin/env python3
"""Analyze all held-out test400 parameter_gen results across 3 altitude-skew scenarios + 6 stress tests,
generate white-background publication plots, and build the complete plain-English Markdown + HTML report.

Can run in streaming mode (on partial completed arms) or final mode (all 58 arms complete).
"""
from __future__ import annotations

import base64
import html
import io
import json
import math
import statistics
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("/home/manjot/files/code/interiit/socialdivine")
PG = ROOT / "parameter_gen"


def official_points(status: Any, err_m: Any) -> float:
    """Official SocialDivine competition scoring: <=15m -> 10, 15..100m linear -> 0, >100m -> -10."""
    if status != "match" or err_m is None:
        return 0.0
    e = float(err_m)
    if not math.isfinite(e):
        return 0.0
    if e <= 15.0:
        return 10.0
    if e <= 100.0:
        return 10.0 * (100.0 - e) / 85.0
    return -10.0


def load_jsonl(p: Path) -> List[Dict[str, Any]]:
    if not p.is_file():
        return []
    rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    for r in rows:
        r["points"] = official_points(r.get("status"), r.get("err_m"))
    return rows


# ---- Exact Importance-Reweighted Evaluation Under 3 Altitude-Skew Scenarios + Stress Distributions ----

def scenario_weights(rows: List[Dict[str, Any]], site: str, scenario: str) -> np.ndarray:
    """Return normalized per-frame weights summing to 1.0 for the requested altitude distribution."""
    n = len(rows)
    if n == 0:
        return np.array([], dtype=np.float64)
    alts = np.array([float(r["alt"]) for r in rows], dtype=np.float64)

    if scenario == "native":
        return np.full(n, 1.0 / n, dtype=np.float64)

    if scenario == "uniform":
        # Equal probability mass across site altitude bands (also 50/50 <200m vs >=200m for Dahisar;
        # equal 1/6 across 6 bands on Pokhran)
        if site == "pokhran":
            bins = [(0, 200), (200, 400), (400, 600), (600, 1000), (1000, 1500), (1500, 1e9)]
        else:
            bins = [(0, 125), (125, 200), (200, 300), (300, 1e9)]
        w = np.zeros(n, dtype=np.float64)
        active_bins = [b for b in bins if np.any((alts >= b[0]) & (alts < b[1]))]
        for lo, hi in active_bins:
            m = (alts >= lo) & (alts < hi)
            w[m] = (1.0 / len(active_bins)) / float(m.sum())
        return w / w.sum()

    if scenario == "left_skew_high":
        # Majorly high altitudes: 20% <200m, 80% >=200m
        m_lo = alts < 200.0
        m_hi = ~m_lo
        w = np.zeros(n, dtype=np.float64)
        if m_lo.any() and m_hi.any():
            w[m_lo] = 0.20 / float(m_lo.sum())
            w[m_hi] = 0.80 / float(m_hi.sum())
        else:
            w[:] = 1.0 / n
        return w / w.sum()

    if scenario == "right_skew_low":
        # Majorly low altitudes: 80% <200m, 20% >=200m
        m_lo = alts < 200.0
        m_hi = ~m_lo
        w = np.zeros(n, dtype=np.float64)
        if m_lo.any() and m_hi.any():
            w[m_lo] = 0.80 / float(m_lo.sum())
            w[m_hi] = 0.20 / float(m_hi.sum())
        else:
            w[:] = 1.0 / n
        return w / w.sum()

    if scenario == "extreme_low_lt150":
        m = alts < 150.0
        w = np.zeros(n, dtype=np.float64)
        if m.any():
            w[m] = 1.0 / float(m.sum())
        return w

    if scenario == "extreme_high_ge600":
        m = alts >= 600.0
        w = np.zeros(n, dtype=np.float64)
        if m.any():
            w[m] = 1.0 / float(m.sum())
        return w

    raise ValueError(f"Unknown scenario {scenario}")


def weighted_metrics(rows: List[Dict[str, Any]], site: str, scenario: str) -> Dict[str, Any]:
    if not rows:
        return {"n": 0, "pts10": None, "acc_pct": None, "wrong_pct": None, "wrong_n": 0, "med_err_m": None}
    w = scenario_weights(rows, site, scenario)
    if float(w.sum()) <= 0:
        return {"n": 0, "pts10": None, "acc_pct": None, "wrong_pct": None, "wrong_n": 0, "med_err_m": None}
    pts = np.array([float(r.get("points", 0.0)) for r in rows], dtype=np.float64)
    is_corr = np.array([1.0 if (r.get("status") == "match" and (r.get("points") or 0) > 0) else 0.0 for r in rows])
    is_wrong = np.array([1.0 if (r.get("status") == "match" and (r.get("points") or 0) < 0) else 0.0 for r in rows])
    orin = np.array([float(r.get("orin_fine_s", 0.0) or 0.0) for r in rows], dtype=np.float64)
    errs = [float(r["err_m"]) for r, wi in zip(rows, w) if wi > 0 and r.get("status") == "match" and (r.get("points") or 0) > 0 and r.get("err_m") is not None]
    n_eff = int(np.sum(w > 0))
    return {
        "n": n_eff,
        "pts10": round(float(np.sum(w * pts)), 4),
        "acc_pct": round(100.0 * float(np.sum(w * is_corr)), 2),
        "wrong_pct": round(100.0 * float(np.sum(w * is_wrong)), 2),
        "wrong_n": int(np.sum(is_wrong[w > 0])),
        "med_err_m": round(statistics.median(errs), 2) if errs else None,
        "orin_fine_s": round(float(np.sum(w * orin)), 2),
    }


def paired_delta_ci(
    base_rows: List[Dict[str, Any]],
    arm_rows: List[Dict[str, Any]],
    site: str,
    scenario: str,
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Paired delta (arm - baseline) + 1000-draw weighted bootstrap 95% CI on identical frames."""
    b_map = {r["frame_id"]: r for r in base_rows}
    a_map = {r["frame_id"]: r for r in arm_rows}
    fids = sorted(set(b_map) & set(a_map))
    if not fids:
        return {"n": 0, "delta_pts10": None, "ci_lo": None, "ci_hi": None, "delta_wrong_n": 0}
    b_al = [b_map[f] for f in fids]
    a_al = [a_map[f] for f in fids]
    w = scenario_weights(b_al, site, scenario)
    if float(w.sum()) <= 0:
        return {"n": 0, "delta_pts10": None, "ci_lo": None, "ci_hi": None, "delta_wrong_n": 0}
    bp = np.array([float(r["points"]) for r in b_al], dtype=np.float64)
    ap = np.array([float(r["points"]) for r in a_al], dtype=np.float64)
    diff = ap - bp
    delta = float(np.sum(w * diff))
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(fids), size=(n_boot, len(fids)), replace=True, p=w)
    boot_deltas = diff[idx].mean(axis=1)
    bw = sum(1 for r, wi in zip(b_al, w) if wi > 0 and r["status"] == "match" and r["points"] < 0)
    aw = sum(1 for r, wi in zip(a_al, w) if wi > 0 and r["status"] == "match" and r["points"] < 0)
    return {
        "n": int(np.sum(w > 0)),
        "delta_pts10": round(delta, 4),
        "ci_lo": round(float(np.percentile(boot_deltas, 2.5)), 4),
        "ci_hi": round(float(np.percentile(boot_deltas, 97.5)), 4),
        "delta_wrong_n": int(aw - bw),
        "arm_wrong_n": int(aw),
        "base_wrong_n": int(bw),
    }


# ---- Full 16-Parameter Rich Metadata & Plain-English Domain Knowledge ----

PARAM_DOSSIERS: List[Dict[str, Any]] = [
    {
        "param": "qmean_norm",
        "stage": "2. Coarse Retrieval (CAEVL)",
        "code": "submission/code/sd/centring.py:80-109",
        "dependency": "Joint (Drone LWIR Sensor + Satellite Map)",
        "single_frame": "No — a single query cannot define a population mean (unit(q - q) = 0).",
        "what_it_does": "Magnitude (L2 norm) of the average 1024-dimensional CAEVL thermal edge descriptor across a site's drone images. Subtracting this mean removes the constant sensor/edge bias shared by all thermal frames so retrieval cosines separate true places from distractors.",
        "pok_vs_dah_why": "Pokhran has a slightly higher mean norm (0.899 vs 0.873, p < 1e-6) because open desert thermal frames share a more uniform, sparser edge background than busy urban Mumbai roofs and streets in Dahisar.",
        "alt_variation": "Increases modestly at low altitude (<200 m: 0.923 Pokhran, 0.881 Dahisar) where narrower footprints have more consistent sensor-level statistics.",
        "unseen_strategy": "Never copy Pokhran's query_mean.json to an unseen site. Generate a site-specific synthetic `query_mean_syn.json` using 120 simulated 3D-DEM thermal frames via `sim_physics.py` (which achieved 0.989 cosine alignment on Pokhran and 0.973 on Dahisar with zero real drone images!), or fall back to uncentred (`alpha = 0`) if simulation is unavailable.",
        "arms": ["A01_qmean_cross_site", "A02_qmean_uncentred", "A03_qmean_syn_ind"],
        "verdict_works": "Synthetic `query_mean_syn.json` derived strictly from Map + DEM (`predict_map_params.py`) matches the true site mean direction at 0.973–0.989 cosine similarity with zero real drone frames.",
        "verdict_fails": "Blindly transferring Pokhran's `query_mean.json` to an unseen urban site subtracts an orthogonal vector (`cos = -0.048`), poisoning CAEVL retrieval cosines.",
        "verdict_watch": "Always verify `weights_sha256` matching on `query_mean.json` (already enforced by `sd/centring.py`) and never reuse a mean computed from a different encoder or site.",
    },
    {
        "param": "qmean_cross_cos",
        "stage": "2. Coarse Retrieval (CAEVL)",
        "code": "submission/code/sd/centring.py:80-109",
        "dependency": "Joint (Drone LWIR Sensor + Satellite Map)",
        "single_frame": "No — measures angular alignment between two sites' multi-frame mean vectors.",
        "what_it_does": "Measures the cosine similarity between Pokhran's 1024-d thermal query mean vector and Dahisar's 1024-d thermal query mean vector. Near +1.0 means the query mean transfers directly; near 0 means orthogonal.",
        "pok_vs_dah_why": "Both sites agree symmetrically that the cross-site cosine is **-0.048** (essentially orthogonal — note that the raw `p = 0.336` in ALL 100 merely means both Pokhran and Dahisar bags agree on the exact same -0.048 non-overlap!). Desert edges and dense urban Mumbai edges occupy nearly perpendicular subspaces of the CAEVL latent space.",
        "alt_variation": "Stays near -0.044 to -0.050 across both `<200 m` and `>=200 m` — the orthogonality is driven by site/sensor domain shift, not altitude.",
        "unseen_strategy": "Treat `query_mean.json` as strictly site-specific. Derive `query_mean_syn.json` via `predict_map_params.py` on the unseen satellite map + DEM (0.973–0.989 alignment!).",
        "arms": ["A01_qmean_cross_site", "A03_qmean_syn_ind"],
        "verdict_works": "Replacing cross-site `query_mean` with synthetic Map+DEM `query_mean_syn` completely removes the orthogonal vector shift.",
        "verdict_fails": "Misreading `p = 0.336` as 'transferable' would be a classic statistical trap: the two vectors are orthogonal (`cos = -0.048`).",
        "verdict_watch": "In T13+, `< 200 m` frames use `b13_dsmac_only='pool'` and `w_cos=0`, which insulates low-altitude urban frames from bad query means — high-altitude frames (`>= 200 m`) still depend directly on CAEVL centring.",
    },
    {
        "param": "centring_alpha",
        "stage": "2. Coarse Retrieval (CAEVL)",
        "code": "submission/code/sd/localise.py:341-346",
        "dependency": "Joint (Altitude Regime + Drone Sensor)",
        "single_frame": "Partially — T13 already switches effective cosine weight to 0 below 200 m using the single frame's `alt`.",
        "what_it_does": "Scales how aggressively the thermal query mean is subtracted before computing cosine similarity: `unit(q - alpha * mu_T)`. `alpha = 1.0` is full subtraction; `alpha = 0.0` is uncentred.",
        "pok_vs_dah_why": "Pokhran prefers `alpha = 1.12` (strong mean removal sharpens sparse desert retrieval) while Dahisar overall prefers `alpha = 0.635` (over-subtracting weakens low-altitude urban edge signals).",
        "alt_variation": "**Strongly altitude-driven:** Once matched at `>= 200 m`, Pokhran (`0.76`) and Dahisar (`0.815`) are statistically indistinguishable (`p = 0.353`)! The split happens purely below `200 m` (`1.08` Pokhran vs `0.465` Dahisar).",
        "unseen_strategy": "Keep `alpha = 1.0` (with synthetic `query_mean_syn.json`) at `>= 200 m` where both sites agree, and rely on T13's `< 200 m` DSMAC-only pool (`w_cos = 0`) so low-altitude `alpha` sensitivity is structurally eliminated.",
        "arms": ["A04_alpha_pok", "A05_alpha_dah", "A02_qmean_uncentred"],
        "verdict_works": "Fixed `alpha = 1.0` paired with a matched (or synthetic) query mean works smoothly above `200 m` on both sites.",
        "verdict_fails": "Using `alpha = 1.12` with a mismatched cross-site query mean amplifies the wrong-direction bias.",
        "verdict_watch": "If synthetic `query_mean_syn` has any sim2real gap on an exotic thermal camera, a slightly damped `alpha ~ 0.75` is safer than `1.12`.",
    },
    {
        "param": "canny_lo",
        "stage": "1. Query Prep (CAEVL Edges)",
        "code": "submission/code/sd/settings.py:374 & caevl.py:21-30",
        "dependency": "Drone Sensor (Thermal Camera NETD / Contrast / AGC)",
        "single_frame": "Yes (optional) — single-frame gradient MAD / Otsu can estimate local noise floor, though fixed `(30, 90)` is already robust.",
        "what_it_does": "Lower hysteresis threshold for OpenCV Canny edge detection on the 256×256 north-up thermal query preview (after Gaussian blur `σ = 1.0`). Lower values keep faint thermal edges; higher values suppress sensor noise.",
        "pok_vs_dah_why": "Across ALL 100 frames, Pokhran (`57.1`) and Dahisar (`55.5`) are statistically indistinguishable (`p = 0.593`, universal overall!), because both thermal sensors share similar contrast after 2–98% percentile stretch.",
        "alt_variation": "Mild opposite drift below `200 m` (`44.9` Pokhran desert has faint low-alt sand edges vs `57.1` Dahisar urban has sharp high-contrast rooftops, `p = 3.4e-5`). Above `200 m`, FDR `q = 0.063` (no significant gap).",
        "unseen_strategy": "Cannot measure an unseen thermal camera's exact NETD/noise floor offline from Map+DEM alone. Keep our conservative `(30, 90)` default (retains weak edges in low-contrast desert/haze) and verify held-out loss vs `(57, 171)`.",
        "arms": ["A06_canny_pok"],
        "verdict_works": "Conservative `(30, 90)` + `σ = 1.0` generalizes cleanly across desert and urban cameras without missing low-contrast desert terrain.",
        "verdict_fails": "Raising `canny_lo` too high (`>= 60`) risks erasing faint desert dune/track boundaries on low-contrast nighttime or hazy LWIR frames.",
        "verdict_watch": "If an unseen drone outputs heavily noisy 8-bit uncooled microbolometer frames with high FPN, test `canny_lo = 45–55` or stronger blur (`σ = 1.2`).",
    },
    {
        "param": "b3_before_caevl",
        "stage": "1. Query Prep (Huber Flat-Field)",
        "code": "submission/code/sd/localise.py:389-393",
        "dependency": "Drone Sensor (Lens Vignetting / Narcissus Glow)",
        "single_frame": "Yes (detectable) — radial low-frequency illumination energy ratio can be checked on a single thermal image in < 1 ms.",
        "what_it_does": "Binary switch deciding whether to run 2D Huber polynomial flat-fielding (vignetting/lens-glow removal) *before* feeding the query into CAEVL edge extraction (DSMAC and rerank always use flat-fielded imagery in T12/T13).",
        "pok_vs_dah_why": "Pokhran prefers ON (`0.76`) because Pokhran's LWIR camera has noticeable radial lens glow over uniform desert, whereas Dahisar strongly prefers OFF (`0.26`, `p < 1e-6`) because 2D polynomial subtraction slightly softens dense urban building gradients for CAEVL.",
        "alt_variation": "Consistent direction in both bands (`>=200 m`: `0.60` vs `0.14`, `p = 1e-6`; `<200 m`: `0.62` vs `0.32`, `p = 0.0024`).",
        "unseen_strategy": "Cannot know unseen lens vignetting from a satellite map. Production T12/T13 keeps **CAEVL raw (`False`)** while applying B3 flat-field to DSMAC + Rerank + Fine modes, giving the best of both worlds (raw sharp edges for CAEVL, flat-fielded gradients for DSMAC/CFOG).",
        "arms": ["A07_b3_before_caevl_on"],
        "verdict_works": "Keeping CAEVL raw (`b3_before_caevl = False`) while using shared flat-field for DSMAC/rerank protects urban retrieval without hurting desert.",
        "verdict_fails": "Forcing flat-field before CAEVL degrades urban edge sharpness when the drone camera has clean optics.",
        "verdict_watch": "Watch for severe radial narcissus rings on uncalibrated LWIR lenses — B3 still protects DSMAC and fine matching even when CAEVL stays raw.",
    },
    {
        "param": "dsmac_min_gsd",
        "stage": "3. Coarse Search (DSMAC FFT)",
        "code": "submission/code/sd/settings.py:429 & dsmac.py:167-192",
        "dependency": "Satellite Map Resolution + Edge Compute Budget (Jetson Orin NX)",
        "single_frame": "Yes — T13 selects `1.6 m/px` (capped at `max_spx = 7200`) below `200 m` and `3.2 m/px` above `200 m` directly from the single frame's `alt`.",
        "what_it_does": "Finest ground sampling distance (metres per pixel) used when correlating the north-up thermal gradient orientation field across the entire 5 km search disc via GPU FFTs.",
        "pok_vs_dah_why": "**Universally transferable (`p = 1.0` across ALL, `>=200 m`, and `<200 m`!)**: Both Pokhran (`2.0`) and Dahisar (`2.0`) unanimously pick the finest correlation GSD available in the bagging grid.",
        "alt_variation": "Zero cross-site difference at any altitude (`2.0` vs `2.0` everywhere); physically, only `< 200 m` frames have native GSD `< 3.2 m/px` where clamping to `3.2 m/px` destroys template detail (12–20 px templates).",
        "unseen_strategy": "No site-specific tuning required! Use T13's universal hardware-bounded rule: `1.6 m/px` with `max_spx = 7200` (avoids the Jetson Orin NX 7,290 px cuFFT 18.9 s cliff!) below `200 m`, and `3.2 m/px` above `200 m`. Tested against Pokhran/T12's `3.2 m/px` clamp in `A08_dsmac_gsd_32`.",
        "arms": ["A08_dsmac_gsd_32"],
        "verdict_works": "Universal `1.6 m/px` (`max_spx = 7200`) below `200 m` and `3.2 m/px` above `200 m` works identically on desert and dense urban maps within 4.3 s on Jetson 15W.",
        "verdict_fails": "Clamping low-altitude (`< 200 m`) frames to Pokhran/T12's `3.2 m/px` shrinks the thermal template to a tiny smudge, slashing low-altitude Dahisar DSMAC recall from ~74% down to ~34%!",
        "verdict_watch": "Never remove `b13_dsmac_max_spx = 7200` on Jetson Orin NX — crossing `7,290 px` triggers a 4.5× cuFFT latency cliff (`4.2 s -> 18.9 s`).",
    },
    {
        "param": "b2_sweep_k",
        "stage": "3. Coarse Search (DSMAC Sweep)",
        "code": "submission/code/sd/settings.py:230 & t12_ops.py:42-49",
        "dependency": "Joint (Drone IMU/Baro Error + Urban 3D Building Height Scale Error)",
        "single_frame": "Partially — low altitude + steep tilt increases sensitivity to altitude/heading errors; however unseen IMU error magnitude cannot be observed from 1 row.",
        "what_it_does": "Number of rotated and scaled template copies (`k ∈ {1, 3, 5, 6, 9, 15}`) correlated against the 5 km map disc (`k = 9` sweeps `±3°` yaw × `±7%` scale) in one memory-lean GPU FFT pass.",
        "pok_vs_dah_why": "Pokhran desert prefers `k = 2.48` (`1.0` at `>= 200 m`) because flat terrain + high altitude makes scale errors tiny. Urban Dahisar strictly requires `k = 9.0` (`p < 1e-6`) because 15–30 m building heights at 100–200 m AGL induce `±7–15%` apparent scale error relative to the bare-ground DEM!",
        "alt_variation": "Pokhran drops to `k = 1.0` at `>= 200 m` and `2.6` at `< 200 m`; Dahisar needs `k = 9.0` at `>= 200 m` and `6.6` at `< 200 m`.",
        "unseen_strategy": "**Keep `b2_sweep_k = 9` unconditionally as safe insurance!** On Jetson 15W, `sweep_k = 9` adds only `0.1–0.2 s` at high altitude while completely protecting against unseen drone compass bias (`±3°`), barometric altitude error (`±7%`), or tall urban buildings. We also test synthetic-predicted `sweep_k` (`A11b`) vs Pokhran `k = 1, 3` (`A10, A11`).",
        "arms": ["A10_sweep_k_1", "A11_sweep_k_3", "A11b_sweep_k_syn_ind"],
        "verdict_works": "Fixed `b2_sweep_k = 9` transfers safely across both flat desert and dense urban terrain with minimal Jetson latency overhead.",
        "verdict_fails": "Dropping to Pokhran's `sweep_k = 1` or `3` causes severe recall drops whenever heading or apparent ground scale drifts by even 3–5% (typical in cities or uncalibrated drones).",
        "verdict_watch": "Synthetic derivation can underestimate `sweep_k` if simulated IMU/baro noise is tighter than the real unseen drone (`dahisar` synthetic predicted `k=3` vs real `k=9`) — therefore keep `k = 9` fixed rather than letting synthetic calibration lower it.",
    },
    {
        "param": "dsmac_interleave_k",
        "stage": "3. Coarse Search (Pool Construction)",
        "code": "submission/code/sd/settings.py:428 & localise.py:374",
        "dependency": "Satellite Map (Terrain Self-Similarity & Scale)",
        "single_frame": "Yes (altitude-gated) — T13 uses `32` below `200 m` and `16` above `200 m`.",
        "what_it_does": "Number of top DSMAC gradient-correlation peaks interleaved into the coarse candidate pool alongside CAEVL retrieval tiles before reranking.",
        "pok_vs_dah_why": "Pokhran prefers `8.0` (`0.0` needed at `>= 200 m`) because CAEVL retrieval already succeeds on wide desert views. Dahisar requires `25.8` (`27.7` below `200 m`, `p < 1e-6`) because urban building grids confuse CAEVL at low altitude and DSMAC must carry the pool.",
        "alt_variation": "Massive altitude split on both sites: Dahisar needs `27.7` at `< 200 m` vs only `7.7` at `>= 200 m`; Pokhran needs `8.0` at `< 200 m` vs `0.0` at `>= 200 m`.",
        "unseen_strategy": "**Directly Map+DEM-derivable via `predict_map_params.py`!** Our 120-frame synthetic simulation automatically detected the `< 200 m` CAEVL collapse on BOTH maps and predicted `interleave_low = 24`, `interleave_hi = 8` — matching real data closely!",
        "arms": ["A12_interleave_8", "A13_interleave_26", "A13b_interleave_syn_ind"],
        "verdict_works": "Altitude-split interleaving (`24–32` below `200 m`, `8–16` above `200 m`) — derived cleanly from synthetic Map+DEM recall curves — works across both urban and desert sites.",
        "verdict_fails": "Using Pokhran's `interleave = 8` everywhere starves low-altitude urban frames of true DSMAC candidates.",
        "verdict_watch": "On Jetson Orin NX, increasing `interleave` above `32` rarely helps because `RERANK_BUDGET_S = 6.0 s` caps how many pool candidates get scored anyway.",
    },
    {
        "param": "rerank_w_cos",
        "stage": "4. Handcrafted Reranker",
        "code": "submission/code/sd/settings.py:419-420",
        "dependency": "Joint (Satellite Map + CAEVL Transfer / Query Mean Quality)",
        "single_frame": "Yes (altitude-gated) — T13 sets `w_cos = 0.0` below `200 m` and `1.0` above `200 m`.",
        "what_it_does": "Weight applied to the z-scored CAEVL retrieval cosine when combining `(cos, CFOG, RIFT)` to order the top candidates sent to fine matching.",
        "pok_vs_dah_why": "Pokhran uses `0.11` (`0.228` at `>= 200 m`) where CAEVL cosines are discriminative; Dahisar drives `w_cos` nearly to zero (`0.032` overall, `0.006` at `>= 200 m`, `p = 3e-4`) because handcrafted CFOG/RIFT dominate urban alignment.",
        "alt_variation": "On Pokhran, `w_cos` drops from `0.228` (`>= 200 m`) to `0.000` (`< 200 m`); on Dahisar it stays low (`<= 0.13`) everywhere.",
        "unseen_strategy": "**Map+DEM-derivable via `predict_map_params.py`!** Fit `(w_cos, w_cfog, w_rift)` on synthetic pool recall (`R@16 + 0.5*R@1`). Keep `w_cos` small (`0.0–0.1`) on unseen sites — especially `< 200 m` — so any unseen camera domain shift in CAEVL never corrupts the reranker.",
        "arms": ["A14_rerank_pok", "A15_rerank_dah", "A16_rerank_equal", "A17_rerank_syn_ind"],
        "verdict_works": "Setting `w_cos = 0` below `200 m` (T13) and keeping `w_cos` modest (`<= 0.1–0.33`) above `200 m` generalizes robustly.",
        "verdict_fails": "Over-weighting `w_cos` on an unseen site with a mismatched query mean drags false tiles to the top of Stage 1.",
        "verdict_watch": "When `b13_dsmac_only = 'pool'` is active below `200 m`, every pool candidate is a DSMAC peak whose `cos` is inherited from its nearest tile — `w_cos = 0` is mathematically cleaner.",
    },
    {
        "param": "rerank_w_cfog",
        "stage": "4. Handcrafted Reranker",
        "code": "submission/code/sd/settings.py:419-420",
        "dependency": "Satellite Map (Urban Road/Building Edge Density)",
        "single_frame": "No — depends on map terrain structure (derivable offline from the satellite map + synthetic thermal queries).",
        "what_it_does": "Weight applied to CFOG (Channel Features of Oriented Gradients) normalized cross-correlation peak in the coarse reranker.",
        "pok_vs_dah_why": "One of the strongest terrain-driven splits (`p < 1e-6`): dense urban roads, roofs, and walls in Dahisar give clean multi-orientation edges where CFOG dominates (`0.752`), whereas open desert Pokhran has fewer continuous structural lines (`0.378`).",
        "alt_variation": "High on Dahisar across both bands (`0.782 >=200m`, `0.626 <200m`); moderate on Pokhran `>=200 m` (`0.482`) and drops on Pokhran `<200 m` (`0.000`, where `n=15` bags were RIFT-saturated).",
        "unseen_strategy": "**Map+DEM-derivable via `predict_map_params.py`!** On Pokhran, synthetic derivation predicted `(0.10, 0.40, 0.50)` — within `0.02` of real Pokhran `(0.11, 0.38, 0.51)`! On Dahisar, equal `(0, 1, 1)` below `200 m` and `(1, 1, 1)` above `200 m` (T13) also provides a strong low-variance hedge.",
        "arms": ["A14_rerank_pok", "A15_rerank_dah", "A16_rerank_equal", "A17_rerank_syn_ind"],
        "verdict_works": "Keeping strong CFOG weight (`0.4–0.6`, or T13's equal `CFOG + RIFT`) delivers strong reranking across both urban and desert sites.",
        "verdict_fails": "Zeroing out CFOG (`w_cfog = 0`, as synthetic Dahisar `<200 m` did when RIFT hit 100% on clean synthetic tiles) hurts real urban thermal frames where RIFT corners degrade faster than CFOG orientations.",
        "verdict_watch": "When fitting rerank weights on synthetic frames, always regularize toward balanced `(CFOG, RIFT)` (e.g., floor `w_cfog >= 0.3`, `w_rift >= 0.2`) so saturated synthetic recall never collapses onto a single corner-case feature!",
    },
    {
        "param": "rerank_w_rift",
        "stage": "4. Handcrafted Reranker",
        "code": "submission/code/sd/settings.py:419-420",
        "dependency": "Satellite Map (Phase-Congruency Corner / Texture Density)",
        "single_frame": "No — depends on map terrain structure (derivable offline from Map + DEM + synthetic thermal).",
        "what_it_does": "Weight applied to RIFT (Radiation-Variation Insensitive Feature Transform) phase-congruency inlier count in the coarse reranker.",
        "pok_vs_dah_why": "Complementary to `rerank_w_cfog` (`p < 1e-6`): Pokhran desert favors RIFT (`0.512`) because sparse localized landmarks/scrub/tracks match well via phase-congruency corners, while Dahisar prefers CFOG (`0.752`) with RIFT as secondary (`0.216`).",
        "alt_variation": "Pokhran shifts from `0.290` (`>=200 m`) to `1.000` (`<200 m`, small `n=15`); Dahisar stays steady at `0.21–0.24`.",
        "unseen_strategy": "Derive jointly with `(w_cos, w_cfog)` via `predict_map_params.py` with balanced simplex regularization (`w_cfog >= 0.3, w_rift >= 0.2`), or use T13's universal balanced hedge `(0, 1, 1)` `<200 m` / `(1, 1, 1)` `>=200 m`.",
        "arms": ["A14_rerank_pok", "A15_rerank_dah", "A16_rerank_equal", "A17_rerank_syn_ind"],
        "verdict_works": "Balanced CFOG + RIFT fusion (`(0, 1, 1)` or regularized synthetic weights) captures both urban line grids and desert point landmarks.",
        "verdict_fails": "Transferring Pokhran's RIFT-heavy weights to urban Dahisar (or Dahisar's CFOG-only weights to desert Pokhran) drops top-K ranking quality.",
        "verdict_watch": "Check `A14` vs `A15` vs `A17` in the held-out tables below to see the exact `Δ /10` gap on both 400-frame sites.",
    },
    {
        "param": "fine_s1_thr",
        "stage": "5. Fine Cascade (Stage-1 DISK+LG)",
        "code": "submission/code/sd/settings.py:148 & ttiers.py:943",
        "dependency": "Satellite Map (Repetitive Urban Rooftop Distractors at Low Alt)",
        "single_frame": "Yes (altitude-sensitive) — only diverges below `200 m`.",
        "what_it_does": "Minimum RANSAC homography inliers required on a Stage-1 candidate before spending ~1 s running the 3D Satellite-on-DEM PnP sanity veto.",
        "pok_vs_dah_why": "**Purely altitude-driven!** Above `200 m`, BOTH Pokhran (`40.0`) and Dahisar (`40.0`) are identical (`p = 1.0`). Below `200 m`, Pokhran stays `40.0` while urban Dahisar rises to `79.6` (`p < 1e-6`) because repetitive Mumbai apartment rooftops trigger 40–75 false homography inliers on wrong tiles.",
        "alt_variation": "`>= 200 m`: `40.0` vs `40.0` (`p = 1.0`); `< 200 m`: `40.0` vs `79.6` (`p < 1e-6`).",
        "unseen_strategy": "Keep T13's conservative `s1_thr = 80` as the universal safe default (and check synthetic distractor stress test via `predict_map_params.py`, keeping a floor of `>= 80` on urban/high-edge maps so sim2real cleanliness never lowers the safety barrier!).",
        "arms": ["A18_s1_thr_40", "A18b_s1_thr_syn_ind"],
        "verdict_works": "Keeping `s1_thr = 80` guarantees 0 wrong answers on urban low-altitude frames while preserving 100% recall on Pokhran `< 400 m`.",
        "verdict_fails": "Dropping to Pokhran's `s1_thr = 40` on urban Dahisar wastes Jetson veto budget on false rooftop matches and increases false-positive exposure (`-20` penalty!).",
        "verdict_watch": "Synthetic distractors (`max_syn_neg_inl = 19` on Dahisar vs `54` on Pokhran) under-predict real thermal urban false-match inliers — never let a synthetic test lower `s1_thr` below `80`.",
    },
    {
        "param": "fine_verify_min_inl",
        "stage": "6. 3D DEM Verification (Double-Lock)",
        "code": "submission/code/sd/settings.py:161 & ttiers.py:720",
        "dependency": "Universal Geometry / Safety Gate (Map- & Drone-Invariant)",
        "single_frame": "N/A — constant geometric safety threshold.",
        "what_it_does": "Minimum 3D MAP-PnP inliers required to accept a fallback (Stage 2a/2b/2c/2d/2e) match during the Satellite-on-DEM Double-Lock verification pass.",
        "pok_vs_dah_why": "**Universally transferable (`p = 1.0` across ALL, `>= 200 m`, `< 200 m`!)**: Both sites select `100.0` with `SD = 0.0` in bagging. Production T13 keeps a stricter `170` safety margin specifically because a single wrong answer costs `-20` points vs `0` for abstaining.",
        "alt_variation": "Zero variation across altitude (`100` vs `100` in every stratum).",
        "unseen_strategy": "Skipped redundant OAT run (`p = 1.0` universal; covered inside bundled `A23`/`A24` arms at `100` vs T13's `170`). Keep `170` for zero-wrong safety on unseen sites.",
        "arms": ["A23_all_pokhran_bundle", "A24_all_dahisar_bundle"],
        "verdict_works": "Fixed `170` (T13) delivers `0/1000` wrong answers on Dahisar (across both seed 42 and seed 69!) and only `0` false-tile matches on Pokhran.",
        "verdict_fails": "Lowering to `100` trades away the `-20` wrong-answer safety buffer for tiny marginal recall.",
        "verdict_watch": "Only loosen below `170` if a future scoring metric reduces the wrong-answer penalty from `-20`.",
    },
    {
        "param": "fine_verify_max_reproj",
        "stage": "6. 3D DEM Verification (Double-Lock)",
        "code": "submission/code/sd/settings.py:161 & ttiers.py:722",
        "dependency": "Universal Camera Geometry (Auto-Scaled by `s_cam`)",
        "single_frame": "Yes — automatically scaled per frame by sensor resolution factor `s_cam` (`max_reproj = 1.52 * s_cam`).",
        "what_it_does": "Maximum allowed median 2D pixel reprojection error of 3D DEM ground points projected back into the drone camera after MAP-PnP optimization.",
        "pok_vs_dah_why": "**Universally transferable (`p = 1.0` across ALL, `>= 200 m`, `< 200 m`!)**: Both sites unanimously choose `1.40 px` (`SD = 0.0`). Pure perspective geometry does not depend on terrain.",
        "alt_variation": "Zero variation across altitude (`1.40` vs `1.40` everywhere).",
        "unseen_strategy": "Universal geometric constant — no site derivation needed (`1.52 px * s_cam` in T13; skipped redundant OAT run, covered in `A23`/`A24`).",
        "arms": ["A23_all_pokhran_bundle", "A24_all_dahisar_bundle"],
        "verdict_works": "Resolution-scaled `1.52 * s_cam` transfers identically to any pinhole thermal camera and any terrain.",
        "verdict_fails": "Hardcoding an unscaled pixel threshold would fail on HD (`1280×1024`) cameras — `s_cam` scaling in `ttiers.py:722` already prevents this.",
        "verdict_watch": "Severe unmodelled radial lens distortion (bad `k1/k2` in CSV) is the only thing that can inflate reprojection error on an unseen drone.",
    },
    {
        "param": "fine_verify_min_occ",
        "stage": "6. 3D DEM Verification (Double-Lock)",
        "code": "submission/code/sd/settings.py:162 & ttiers.py:721",
        "dependency": "Satellite Map (Local Urban Distractor Clustering at Low Alt)",
        "single_frame": "Yes (altitude-sensitive) — only diverges below `200 m`.",
        "what_it_does": "Minimum fraction of a 4×4 spatial image grid (`16` cells) that must contain verified 3D PnP inliers (`0.375` = at least 6 of 16 cells). Rejects degenerate matches clustered on a single building roof or road patch.",
        "pok_vs_dah_why": "**Purely altitude-driven!** Above `200 m`, Pokhran (`0.25`) and Dahisar (`0.25`) match identically (`p = 1.0`). Below `200 m`, urban Dahisar rises to `0.415` (`p < 1e-6`) to reject single-building false locks.",
        "alt_variation": "`>= 200 m`: `0.25` vs `0.25` (`p = 1.0`); `< 200 m`: `0.25` vs `0.415` (`p < 1e-6`).",
        "unseen_strategy": "Keep T13's conservative `0.375` (`6/16` cells) everywhere — costs virtually zero recall on desert while blocking urban single-patch false positives! Tested against Pokhran's `0.25` (`A21`) and synthetic predicted `occ` (`A21b`).",
        "arms": ["A21_verify_occ_025", "A21b_occ_syn_ind"],
        "verdict_works": "`0.375` (`6/16` cells) is the sweet spot: 0 wrong answers on urban Dahisar and 100% `< 400 m` accuracy on Pokhran.",
        "verdict_fails": "Relaxing to Pokhran's `0.25` (`4/16` cells) lets false matches concentrated on one corner/building sneak past Double-Lock verification.",
        "verdict_watch": "Just like `s1_thr`, synthetic distractors underestimate real urban corner clustering (`0.3125` synthetic vs `0.375–0.415` real) — enforce a `>= 0.375` safety floor.",
    },
    {
        "param": "fine_verify_alt_rel_tol",
        "stage": "6. 3D DEM Verification (Double-Lock)",
        "code": "submission/code/sd/settings.py:162 & ttiers.py:709",
        "dependency": "Joint (Drone Barometer Drift + Local DEM Relief)",
        "single_frame": "**YES (partially!)** — From a single incoming CSV row + Copernicus DEM, we compute local 5 km disc elevation spread `iqr_dem` in 0.5 ms and adapt `tol = clip(0.10 + 0.5 * iqr_dem / alt, 0.10, 0.25)`. However, intrinsic drone barometer scale bias cannot be measured from 1 unlocalized row.",
        "what_it_does": "Allowed relative discrepancy between the 3D PnP-solved drone altitude and the CSV-reported altitude (`alt_tol_m = 35 m + alt_rel_tol * alt`). Rejects scale-wrong false matches while tolerating barometer/DEM offset.",
        "pok_vs_dah_why": "Statistically different (`0.127` Pokhran vs `0.114` Dahisar, `p = 0.0079`) but tiny practical gap (`1.3–3.3%`). Pokhran's wider altitude range (`up to 2,017 m`) has slightly higher barometric/DEM variance.",
        "alt_variation": "Pokhran: `0.133` (`>=200 m`), `0.100` (`<200 m`); Dahisar: `0.100` (`>=200 m`), `0.117` (`<200 m`).",
        "unseen_strategy": "Either keep T13's conservative `0.15` (+ `35 m` abs tol) OR use our **single-frame per-row DEM-roughness formula (`A22b_alt_tol_single_frame_dem`)**, which tightens automatically on flat terrain (`0.10`) and relaxes over mountains (`up to 0.25`) strictly from the 1 incoming CSV row + DEM!",
        "arms": ["A22_verify_alt_tol_010", "A22b_alt_tol_single_frame_dem"],
        "verdict_works": "Both T13's `0.15` and single-frame DEM-roughness adaptation (`A22b`) protect against unseen barometer/mountain relief with zero false-positive penalty.",
        "verdict_fails": "Tightening to `0.10` risks rejecting valid high-altitude or hilly-terrain frames if an unseen drone has > 10% barometric drift.",
        "verdict_watch": "When `alt_takeoff_pt_dem` is missing from the CSV on an unseen drone, `B4` falls back datum-free — having `>= 0.15` relative tolerance (or `A22b`) is critical in mountainous areas.",
    },
]


def fig_to_b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def build_plots(welch: dict, results_db: dict, stress_db: dict, plots_dir: Path) -> Dict[str, str]:
    plots_dir.mkdir(parents=True, exist_ok=True)
    b64s: Dict[str, str] = {}

    # ---- Plot 1: Welch t-test Transferability across ALL 100 vs >=200m vs <200m ----
    all_p = {r["param"]: r for r in welch["all_100"]["params"]}
    ge_p  = {r["param"]: r for r in welch["ge_200m"]["params"]}
    lt_p  = {r["param"]: r for r in welch["lt_200m"]["params"]}
    params = list(all_p.keys())
    y = np.arange(len(params))

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 6.8), dpi=160, facecolor="white", sharey=True)
    for ax, (title, mp) in zip(axes, [
        ("ALL 100 (Pokhran vs Dahisar)", all_p),
        ("Altitude-Matched >= 200 m", ge_p),
        ("Altitude-Matched < 200 m", lt_p),
    ]):
        ax.set_facecolor("white")
        vals = [min(12.0, -math.log10(max(float(mp[k]["p_welch"]), 1e-12))) for k in params]
        cols = ["#16a34a" if float(mp[k]["p_welch"]) >= 0.05 else "#dc2626" for k in params]
        # Highlight qmean_cross_cos in amber-red because cos=-0.048 is orthogonal even when p>=0.05
        for i, k in enumerate(params):
            if k == "qmean_cross_cos":
                cols[i] = "#d97706"
        ax.barh(y, vals, color=cols, alpha=0.88, edgecolor="#1e293b", linewidth=0.5)
        ax.axvline(-math.log10(0.05), color="#0f172a", linestyle="--", linewidth=1.3, label="p = 0.05 threshold")
        ax.set_xlim(0, 13.0)
        ax.set_xlabel("-log10(p_welch)  [left of line = transfers]", color="#0f172a", fontsize=9.5)
        ax.set_title(title, color="#0f172a", fontsize=11, fontweight="bold", pad=8)
        ax.grid(axis="x", linestyle=":", alpha=0.5, color="#94a3b8")
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(params, fontsize=9.5, color="#0f172a", fontweight="bold")
    axes[0].invert_yaxis()
    from matplotlib.patches import Patch
    leg = [
        Patch(facecolor="#16a34a", label="Transfers (p >= 0.05)"),
        Patch(facecolor="#dc2626", label="Site / Altitude Dependent (p < 0.05)"),
        Patch(facecolor="#d97706", label="qmean_cross_cos = -0.048 (Orthogonal!)"),
    ]
    fig.legend(handles=leg, loc="lower center", ncol=3, frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=9.5, bbox_to_anchor=(0.5, -0.01))
    fig.suptitle("Welch t-Test Parameter Transferability (Pokhran vs. Dahisar, B = 50 Bootstrap Bags)", color="#0f172a", fontsize=13.5, fontweight="bold", y=0.98)
    fig.subplots_adjust(left=0.16, right=0.98, top=0.88, bottom=0.12, wspace=0.08)
    fig.savefig(plots_dir / "01_welch_ttest_transferability.png", dpi=180, facecolor="white", bbox_inches="tight")
    b64s["fig1_welch"] = fig_to_b64(fig)

    # ---- Plot 2: OAT & Individual Synthetic Held-Out test400 Loss Tornado Chart ----
    arm_order = [
        "A23_all_pokhran_bundle", "A24_all_dahisar_bundle", "A25_all_map_derivable_syn_bundle",
        "A01_qmean_cross_site", "A02_qmean_uncentred", "A03_qmean_syn_ind",
        "A08_dsmac_gsd_32", "A10_sweep_k_1", "A11_sweep_k_3", "A11b_sweep_k_syn_ind",
        "A12_interleave_8", "A13_interleave_26", "A13b_interleave_syn_ind",
        "A14_rerank_pok", "A15_rerank_dah", "A16_rerank_equal", "A17_rerank_syn_ind",
        "A18_s1_thr_40", "A18b_s1_thr_syn_ind", "A21_verify_occ_025", "A21b_occ_syn_ind",
        "A22_verify_alt_tol_010", "A22b_alt_tol_single_frame_dem",
        "A07_b3_before_caevl_on", "A06_canny_pok", "A04_alpha_pok", "A05_alpha_dah",
    ]
    present = [a for a in arm_order if a in results_db["dahisar"] or a in results_db["pokhran"]]
    if present:
        fig, axes = plt.subplots(1, 2, figsize=(16.0, max(6.5, 0.36 * len(present) + 1.8)), dpi=160, facecolor="white", sharey=True)
        yp = np.arange(len(present))
        for ax, site, title in zip(axes, ("dahisar", "pokhran"), ("Dahisar Held-Out test400 (Δ /10 vs T13+)", "Pokhran Held-Out test400 (Δ /10 vs T13+)")):
            ax.set_facecolor("white")
            deltas = []
            cols = []
            labels_txt = []
            for a in present:
                entry = results_db[site].get(a)
                d = entry["deltas"]["native"]["delta_pts10"] if entry else 0.0
                dw = entry["deltas"]["native"]["delta_wrong_n"] if entry else 0
                deltas.append(d if d is not None else 0.0)
                if "syn" in a or "single_frame" in a:
                    cols.append("#0284c7" if (d or 0) >= -0.10 else "#f59e0b")
                else:
                    cols.append("#16a34a" if (d or 0) >= -0.05 else ("#dc2626" if (d or 0) <= -0.25 else "#f97316"))
                labels_txt.append(f"{d:+.2f}" + (f" ({dw:+d}W)" if dw != 0 else "") if entry else "pending")
            ax.barh(yp, deltas, color=cols, alpha=0.88, edgecolor="#1e293b", linewidth=0.5)
            ax.axvline(0.0, color="#0f172a", linewidth=1.2)
            xmin = min(-0.5, min(deltas) * 1.25)
            xmax = max(0.35, max(deltas) * 1.35 + 0.25)
            ax.set_xlim(xmin, xmax)
            for i, (d, lt) in enumerate(zip(deltas, labels_txt)):
                ha = "left" if d >= 0 else "right"
                off = 0.02 * (xmax - xmin) * (1 if d >= 0 else -1)
                ax.text(d + off, i, lt, va="center", ha=ha, fontsize=8.5, color="#0f172a", fontweight="bold")
            ax.set_xlabel("Score Change Δ (points / 10 vs T13+ Baseline)", color="#0f172a", fontsize=9.5)
            ax.set_title(title, color="#0f172a", fontsize=11.5, fontweight="bold", pad=8)
            ax.grid(axis="x", linestyle=":", alpha=0.5, color="#94a3b8")
            ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        axes[0].set_yticks(yp)
        axes[0].set_yticklabels(present, fontsize=9, color="#0f172a", fontweight="bold")
        axes[0].invert_yaxis()
        fig.suptitle("Held-Out test400 Transfer-Loss Tornado: Pokhran/Dahisar Values vs. Individual & Combined Synthetic Predictor",
                     color="#0f172a", fontsize=13, fontweight="bold", y=0.99)
        fig.subplots_adjust(left=0.22, right=0.98, top=0.91, bottom=0.08, wspace=0.08)
        fig.savefig(plots_dir / "02_oat_transfer_loss_tornado.png", dpi=180, facecolor="white", bbox_inches="tight")
        b64s["fig2_tornado"] = fig_to_b64(fig)

    # ---- Plot 3: 3-Scenario Altitude-Skew Loss Heatmap (Uniform / Left-Skew High / Right-Skew Low) ----
    scens = ["uniform", "left_skew_high", "right_skew_low"]
    scen_labels = ["Uniform\n(Balanced)", "Left-Skewed\n(80% >=200m)", "Right-Skewed\n(80% <200m)"]
    key_arms = [a for a in arm_order if a in results_db["dahisar"] and a in results_db["pokhran"]]
    if key_arms:
        mat = np.zeros((len(key_arms), 6), dtype=np.float64)
        for i, a in enumerate(key_arms):
            for j, sc in enumerate(scens):
                mat[i, j] = results_db["dahisar"][a]["deltas"][sc]["delta_pts10"] or 0.0
                mat[i, 3 + j] = results_db["pokhran"][a]["deltas"][sc]["delta_pts10"] or 0.0
        fig, ax = plt.subplots(figsize=(13.5, max(6.2, 0.34 * len(key_arms) + 1.8)), dpi=160, facecolor="white")
        vmax = max(0.5, float(np.max(np.abs(mat))))
        im = ax.imshow(mat, cmap="RdYlGn", vmin=-min(vmax, 2.5), vmax=min(vmax, 1.0), aspect="auto")
        ax.set_xticks(range(6))
        ax.set_xticklabels([f"Dahisar\n{l}" for l in scen_labels] + [f"Pokhran\n{l}" for l in scen_labels], fontsize=9, fontweight="bold", color="#0f172a")
        ax.set_yticks(range(len(key_arms)))
        ax.set_yticklabels(key_arms, fontsize=9, fontweight="bold", color="#0f172a")
        ax.axvline(2.5, color="#0f172a", linewidth=2.0)
        for i in range(len(key_arms)):
            for j in range(6):
                v = mat[i, j]
                tc = "white" if v < -1.1 else "#0f172a"
                ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=8.5, color=tc, fontweight="bold")
        cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.02)
        cb.set_label("Δ Score (/10 vs T13+ Baseline)", color="#0f172a", fontsize=9.5)
        ax.set_title("Held-Out Transfer Loss (Δ /10) Across 3 Final-Evaluation Altitude-Skew Scenarios", color="#0f172a", fontsize=12.5, fontweight="bold", pad=12)
        fig.savefig(plots_dir / "03_three_scenario_heatmap.png", dpi=180, facecolor="white", bbox_inches="tight")
        b64s["fig3_heatmap"] = fig_to_b64(fig)

    # ---- Plot 4: Multi-Distribution Stress Test of Map+DEM Predictor (A25) vs T13+ vs Naive Pokhran (A23) ----
    if stress_db:
        labels = list(stress_db.keys())
        x = np.arange(len(labels))
        w = 0.25
        fig, ax = plt.subplots(figsize=(15.5, 5.6), dpi=160, facecolor="white")
        ax.set_facecolor("white")
        s_base = [stress_db[k].get("A00_t13_baseline", 0.0) for k in labels]
        s_syn  = [stress_db[k].get("A25_all_map_derivable_syn_bundle", 0.0) for k in labels]
        s_pok  = [stress_db[k].get("A23_all_pokhran_bundle", 0.0) for k in labels]
        b1 = ax.bar(x - w, s_base, w, label="T13+ Production Baseline", color="#16a34a", edgecolor="#1e293b", lw=0.6)
        b2 = ax.bar(x,     s_syn,  w, label="Map+DEM Predictor (A25: Zero Drone Data)", color="#0284c7", edgecolor="#1e293b", lw=0.6)
        b3 = ax.bar(x + w, s_pok,  w, label="Naive All-Pokhran Transfer (A23)", color="#dc2626", edgecolor="#1e293b", lw=0.6)
        for bars in (b1, b2, b3):
            for bar in bars:
                h = bar.get_height()
                if h > 0:
                    ax.text(bar.get_x() + bar.get_width() / 2, h + 0.12, f"{h:.2f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#0f172a")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.8, fontweight="bold", color="#0f172a", rotation=14, ha="right")
        ax.set_ylim(0, 11.2)
        ax.set_ylabel("Localization Score (points / 10)", color="#0f172a", fontsize=10)
        ax.set_title("Multi-Distribution Stress Test: Map+DEM Predictor (A25) vs. T13+ Default vs. Naive Pokhran Transfer (A23)", color="#0f172a", fontsize=12.5, fontweight="bold", pad=10)
        ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#cbd5e1", fontsize=9.5)
        ax.grid(axis="y", linestyle=":", alpha=0.5, color="#94a3b8")
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        fig.savefig(plots_dir / "04_bundle_recovery_and_stress_test.png", dpi=180, facecolor="white", bbox_inches="tight")
        b64s["fig4_stress"] = fig_to_b64(fig)

    return b64s


def main():
    welch = json.loads((PG / "welch_ttest" / "param_bagging_ttest_report.json").read_text())
    pok_syn = json.loads((PG / "synthetic_derivation" / "pokhran_syn_params.json").read_text())
    dah_syn = json.loads((PG / "synthetic_derivation" / "dahisar_syn_params.json").read_text())
    manifest = json.loads((PG / "manifests" / "frozen_arms_manifest.json").read_text())

    # Load baselines
    base_rows = {
        "pokhran": load_jsonl(PG / "results" / "pokhran_test400" / "frames_pokhran_test400_A00_t13_baseline.jsonl"),
        "dahisar": load_jsonl(PG / "results" / "dahisar_test400" / "frames_dahisar_test400_A00_t13_baseline.jsonl"),
        "dahisar_s69": load_jsonl(PG / "results" / "stress_test" / "frames_dahisar_seed69_test400_A00_t13_baseline.jsonl"),
    }

    scens = ["native", "uniform", "left_skew_high", "right_skew_low", "extreme_low_lt150", "extreme_high_ge600"]
    base_metrics = {
        site: {sc: weighted_metrics(base_rows[site], "dahisar" if site.startswith("dah") else "pokhran", sc) for sc in scens}
        for site in ("pokhran", "dahisar", "dahisar_s69")
    }

    results_db: Dict[str, Dict[str, Any]] = {"pokhran": {}, "dahisar": {}, "dahisar_s69": {}}
    for site, sub in (("pokhran", "pokhran_test400"), ("dahisar", "dahisar_test400"), ("dahisar_s69", "stress_test")):
        s_key = "dahisar" if site.startswith("dah") else "pokhran"
        for sp in sorted((PG / "results" / sub).glob("summary_*.json")):
            sd = json.loads(sp.read_text())
            arm_id = sd["arm_id"]
            fp = sp.parent / f"frames_{s_key}_test400_{arm_id}.jsonl"
            rows = load_jsonl(fp)
            if len(rows) < 400:
                continue
            results_db[site][arm_id] = {
                "summary": sd,
                "metrics": {sc: weighted_metrics(rows, s_key, sc) for sc in scens},
                "deltas": {sc: paired_delta_ci(base_rows[site], rows, s_key, sc) for sc in scens},
            }

    # Build multi-distribution stress-test matrix across 8 distinct distributions
    stress_specs = [
        ("Dahisar\nUniform", "dahisar", "uniform"),
        ("Dahisar\nLeft-Skew (Hi)", "dahisar", "left_skew_high"),
        ("Dahisar\nRight-Skew (Lo)", "dahisar", "right_skew_low"),
        ("Dahisar\nExtreme <150m", "dahisar", "extreme_low_lt150"),
        ("Dahisar\nSeed-69 Priors", "dahisar_s69", "native"),
        ("Pokhran\nUniform", "pokhran", "uniform"),
        ("Pokhran\nLeft-Skew (Hi)", "pokhran", "left_skew_high"),
        ("Pokhran\nRight-Skew (Lo)", "pokhran", "right_skew_low"),
        ("Pokhran\nExtreme >=600m", "pokhran", "extreme_high_ge600"),
    ]
    stress_db: Dict[str, Dict[str, float]] = {}
    for label, site, sc in stress_specs:
        row = {"A00_t13_baseline": base_metrics[site][sc]["pts10"] or 0.0}
        for arm in ("A25_all_map_derivable_syn_bundle", "A23_all_pokhran_bundle", "A24_all_dahisar_bundle"):
            if arm in results_db[site]:
                row[arm] = results_db[site][arm]["metrics"][sc]["pts10"] or 0.0
        stress_db[label] = row

    # Save structured JSON summary
    (PG / "results" / "full_analysis_summary.json").write_text(json.dumps({
        "base_metrics": base_metrics,
        "arms_completed": {k: len(v) for k, v in results_db.items()},
        "results": {site: {a: {"metrics": d["metrics"], "deltas": d["deltas"]} for a, d in ad.items()} for site, ad in results_db.items()},
        "stress_test": stress_db,
    }, indent=2))

    # Build plots
    b64s = build_plots(welch, results_db, stress_db, PG / "plots")

    # ---- Write Comprehensive Plain-English Markdown Report ----
    all_w = {r["param"]: r for r in welch["all_100"]["params"]}
    ge_w  = {r["param"]: r for r in welch["ge_200m"]["params"]}
    lt_w  = {r["param"]: r for r in welch["lt_200m"]["params"]}

    md: List[str] = []
    md.append("# Cross-Site Parameter Transferability, Synthetic Map+DEM Generalization & Held-Out `test400` Validation Report\n")
    md.append(f"- **Manifest SHA-256:** `{manifest.get('manifest_sha256', '')[:16]}`")
    md.append(f"- **Completed Held-Out `test400` Arms:** Pokhran `{len(results_db['pokhran'])}/27` · Dahisar `{len(results_db['dahisar'])}/27` · Dahisar Seed-69 Stress `{len(results_db['dahisar_s69'])}/4`")
    md.append(f"- **Baselines (`A00_t13_baseline`):** Pokhran `test400` = **`{base_metrics['pokhran']['native']['pts10']:.2f}/10`** (`{base_metrics['pokhran']['native']['wrong_n']} W`) · Dahisar `test400` = **`{base_metrics['dahisar']['native']['pts10']:.2f}/10`** (`{base_metrics['dahisar']['native']['wrong_n']} W`)\n")

    md.append("## 1. Executive Summary & Pipeline Map\n")
    md.append("At final evaluation on an unseen site, we receive **only the satellite map and the Copernicus DEM** — we can simulate synthetic thermal imagery via `fine_tuning/sim_physics.py`, **never** inspect real drone imagery beforehand. This report audits all **16 tunable parameters** from the Pokhran vs. Dahisar Welch t-test (`B = 50`, `α = 0.05`), tests every non-universal parameter individually and in combination on **`400` held-out Pokhran frames + `400` held-out Dahisar frames**, and stress-tests our standalone Map+DEM predictor (`parameter_gen/predict_map_params.py`) across **Uniform**, **Left-Skewed (High-Alt)**, **Right-Skewed (Low-Alt)**, **Extreme Altitude**, and **Seed-69 Shifted-Prior** distributions.\n")

    md.append("## 2. Phase 1 Synthetic Derivation & Implementation Parity Check\n")
    md.append("| Parameter | Pokhran Synthetic | Pokhran Real Welch | Dahisar Synthetic | Dahisar Real Welch | Current `T13+` Default | Parity Verdict |")
    md.append("|---|---|---|---|---|---|---|")
    pp, dp = pok_syn["implementation_parity"], dah_syn["implementation_parity"]
    md.append(f"| `query_mean` alignment | **`{pp['qmean_syn_vs_real_cosine']}`** cos vs real | `1.000` (self) | **`{dp['qmean_syn_vs_real_cosine']}`** cos vs real | `1.000` (self) | site-specific (`-0.048` cross-site!) | **Strong match (97.3–98.9% aligned with 0 drone images!)** |")
    md.append(f"| `dsmac_interleave` (`>=200 / <200`) | `{pp['dsmac_interleave_hi']['syn_pred']} / {pp['dsmac_interleave_low']['syn_pred']}` | `0.0 / 8.0` | `{dp['dsmac_interleave_hi']['syn_pred']} / {dp['dsmac_interleave_low']['syn_pred']}` | `7.7 / 27.7` | `16 / 32` | **Auto-caught `<200 m` CAEVL collapse on both sites** |")
    md.append(f"| `rerank_weights` (`ALL` / `>=200` / `<200`) | `{pp['rerank_weights_all']['syn_pred']}` / `{pp['rerank_weights_hi']['syn_pred']}` / `{pp['rerank_weights_low']['syn_pred']}` | `[0.11, 0.38, 0.51]` | `{dp['rerank_weights_all']['syn_pred']}` / `{dp['rerank_weights_hi']['syn_pred']}` / `{dp['rerank_weights_low']['syn_pred']}` | `[0.03, 0.75, 0.22]` | `[1,1,1]` / `[0,1,1]` | **Pokhran matched within `0.02`!** Dahisar `<200 m` synthetic over-favored RIFT (`[0,0,1]`) |")
    md.append(f"| `b2_sweep_k` | `{pp['b2_sweep_k']['syn_pred']}` | `2.48` (`1.0 >=200`) | `{dp['b2_sweep_k']['syn_pred']}` | `9.00` | `9` | **Sim2Real gap:** synthetic IMU jitter underestimates real urban building scale error → keep `9` fixed |")
    md.append(f"| `fine_s1_thr` | `{pp['fine_s1_thr']['syn_pred']}` (neg max `{pp['fine_s1_thr']['max_syn_neg_inl']}`) | `40` | `{dp['fine_s1_thr']['syn_pred']}` (neg max `{dp['fine_s1_thr']['max_syn_neg_inl']}`) | `79.6` (`<200m`) | `80` | **Sim2Real gap:** synthetic distractors cleaner than real urban roofs → keep `>= 80` safety floor |")
    md.append(f"| `fine_verify_min_occ` | `{pp['fine_verify_min_occ']['syn_pred']}` | `0.25` | `{dp['fine_verify_min_occ']['syn_pred']}` | `0.415` (`<200m`) | `0.375` | **Sim2Real gap:** keep `>= 0.375` safety floor |")
    md.append(f"| `fine_verify_alt_rel_tol` | `{pp['fine_verify_alt_rel_tol']['syn_pred']}` (DEM IQR `{pok_syn['terrain_profile']['dem_disc_iqr_median_m']} m`) | `0.127` | `{dp['fine_verify_alt_rel_tol']['syn_pred']}` (DEM IQR `{dah_syn['terrain_profile']['dem_disc_iqr_median_m']} m`) | `0.114` | `0.15` | **Matches within `0.01` + single-frame DEM rule tested in `A22b`** |\n")
    md.append("*Table explanation:* Compares every Map+DEM parameter predicted strictly from 120 synthetic thermal frames (zero real drone images) against both the real-data Welch optima and current `T13+` production settings. Synthetic simulation recovers `query_mean` (`0.973–0.989` cosine), `< 200 m` DSMAC interleave depth, and Pokhran rerank weights almost identically, while honestly exposing sim2real optimism on urban fine safety gates (`s1_thr`, `min_occ`, `sweep_k`).\n")

    # ---- Section 3: Held-Out Master Loss Table Across 3 Scenarios ----
    md.append("## 3. Held-Out `test400` Transfer-Loss Table Across All 3 Final-Evaluation Scenarios\n")
    md.append("| Arm ID | Target Parameter | Dahisar Native Δ (`/10`, W) | Dahisar Uniform Δ | Dahisar Left-Skew (Hi) Δ | Dahisar Right-Skew (Lo) Δ | Pokhran Native Δ (`/10`, W) | Pokhran Uniform Δ | Pokhran Left-Skew (Hi) Δ | Pokhran Right-Skew (Lo) Δ |")
    md.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")

    def _fmt_d(site: str, arm: str, sc: str, show_w: bool = False) -> str:
        e = results_db[site].get(arm)
        if not e:
            return "—"
        d = e["deltas"][sc]
        if d["delta_pts10"] is None:
            return "—"
        s = f"{d['delta_pts10']:+.2f}"
        if show_w:
            s += f" ({d['arm_wrong_n']}W)"
        return s

    all_arms_list = [a["arm_id"] for a in manifest["arms_by_site"]["dahisar"]]
    param_of = {a["arm_id"]: a["param"] for a in manifest["arms_by_site"]["dahisar"]}
    for aid in all_arms_list:
        if aid not in results_db["dahisar"] and aid not in results_db["pokhran"]:
            continue
        md.append(
            f"| `{aid}` | `{param_of.get(aid, '')}` | "
            f"{_fmt_d('dahisar', aid, 'native', True)} | {_fmt_d('dahisar', aid, 'uniform')} | {_fmt_d('dahisar', aid, 'left_skew_high')} | {_fmt_d('dahisar', aid, 'right_skew_low')} | "
            f"{_fmt_d('pokhran', aid, 'native', True)} | {_fmt_d('pokhran', aid, 'uniform')} | {_fmt_d('pokhran', aid, 'left_skew_high')} | {_fmt_d('pokhran', aid, 'right_skew_low')} |"
        )
    md.append("\n*Table explanation:* Every cell reports the exact paired score difference `Δ (Arm − T13+ Baseline)` in points out of 10 on `400` held-out Dahisar frames and `400` held-out Pokhran frames across Native, Uniform, Left-Skewed (`80% >= 200 m`), and Right-Skewed (`80% < 200 m`) altitude distributions. Negative values indicate accuracy/penalty loss relative to `T13+`; `(XW)` shows total wrong answers (`-10` penalty each).\n")

    # ---- Section 4: Individual vs Combined Map-Derivable Synthetic Error Decomposition ----
    md.append("## 4. Individual vs. Combined Map-Derivable Parameter Error Decomposition\n")
    syn_arms = ["A03_qmean_syn_ind", "A11b_sweep_k_syn_ind", "A13b_interleave_syn_ind", "A17_rerank_syn_ind", "A18b_s1_thr_syn_ind", "A21b_occ_syn_ind", "A22b_alt_tol_single_frame_dem"]
    md.append("| Component | Dahisar Native Δ (`/10`) | Dahisar Right-Skew (Lo) Δ | Pokhran Native Δ (`/10`) | Pokhran Left-Skew (Hi) Δ |")
    md.append("|---|---:|---:|---:|---:|")
    sum_dah = sum_pok = 0.0
    for sa in syn_arms:
        dd = results_db["dahisar"].get(sa, {}).get("deltas", {}).get("native", {}).get("delta_pts10") or 0.0
        dpk = results_db["pokhran"].get(sa, {}).get("deltas", {}).get("native", {}).get("delta_pts10") or 0.0
        sum_dah += dd; sum_pok += dpk
        md.append(f"| Individual: `{sa}` | {_fmt_d('dahisar', sa, 'native', True)} | {_fmt_d('dahisar', sa, 'right_skew_low')} | {_fmt_d('pokhran', sa, 'native', True)} | {_fmt_d('pokhran', sa, 'left_skew_high')} |")
    md.append(f"| **Sum of Individual Deltas (Additive)** | **`{sum_dah:+.2f}`** | — | **`{sum_pok:+.2f}`** | — |")
    md.append(f"| **Combined All-Derivable Pipeline (`A25`)** | **{_fmt_d('dahisar', 'A25_all_map_derivable_syn_bundle', 'native', True)}** | **{_fmt_d('dahisar', 'A25_all_map_derivable_syn_bundle', 'right_skew_low')}** | **{_fmt_d('pokhran', 'A25_all_map_derivable_syn_bundle', 'native', True)}** | **{_fmt_d('pokhran', 'A25_all_map_derivable_syn_bundle', 'left_skew_high')}** |")
    md.append(f"| **Naive All-Pokhran Transfer (`A23`)** | **{_fmt_d('dahisar', 'A23_all_pokhran_bundle', 'native', True)}** | **{_fmt_d('dahisar', 'A23_all_pokhran_bundle', 'right_skew_low')}** | **{_fmt_d('pokhran', 'A23_all_pokhran_bundle', 'native', True)}** | **{_fmt_d('pokhran', 'A23_all_pokhran_bundle', 'left_skew_high')}** |\n")
    md.append("*Table explanation:* Separates the individual estimation error induced by each Map+DEM synthetically predicted parameter alone from the combined compounding effect when all of them run together (`A25`), benchmarked directly against naive all-Pokhran transfer (`A23`).\n")

    # ---- Section 5: Multi-Distribution Stress Test of predict_map_params.py ----
    md.append("## 5. Multi-Distribution Stress Test of `predict_map_params.py`\n")
    md.append("| Evaluation Distribution Variation | `T13+` Default (`/10`) | Map+DEM Predictor `A25` (`/10`) | Δ (`A25 − T13+`) | Naive Pokhran `A23` (`/10`) | Gain of `A25` over Naive `A23` |")
    md.append("|---|---:|---:|---:|---:|---:|")
    for lbl, row in stress_db.items():
        clean_l = lbl.replace("\n", " ")
        b0 = row.get("A00_t13_baseline", 0.0)
        s25 = row.get("A25_all_map_derivable_syn_bundle", 0.0)
        p23 = row.get("A23_all_pokhran_bundle", 0.0)
        md.append(f"| {clean_l} | `{b0:.2f}` | `{s25:.2f}` | `{s25 - b0:+.2f}` | `{p23:.2f}` | **`{s25 - p23:+.2f}`** |")
    md.append("\n*Table explanation:* Stress-tests our standalone zero-drone-data Map+DEM predictor (`A25`) across 9 distribution variations spanning uniform, high-altitude-skewed, low-altitude-skewed, extreme `<150 m`, extreme `>=600 m`, and independently shifted Dahisar `seed=69` search priors.\n")

    # ---- Section 6: Full 16-Parameter Deep-Dive Dossiers (Plain English!) ----
    md.append("## 6. Full 16-Parameter Deep-Dive Dossiers & Plain-English Conclusions\n")
    for idx, doc in enumerate(PARAM_DOSSIERS, 1):
        pk = doc["param"]
        ra, rg, rl = all_w[pk], ge_w[pk], lt_w[pk]
        md.append(f"### 6.{idx}. `{pk}` — {doc['stage']}\n")
        md.append(f"- **Code location:** `{doc['code']}`")
        md.append(f"- **Dependency:** **{doc['dependency']}**")
        md.append(f"- **Derivable from 1 drone CSV row/image at eval time?** {doc['single_frame']}")
        md.append(f"- **What it does:** {doc['what_it_does']}")
        md.append(f"- **Pokhran vs. Dahisar values & why:** Pokhran `{ra['pokhran_mean']}` (SD `{ra['pokhran_sd']}`) vs. Dahisar `{ra['dahisar_mean']}` (SD `{ra['dahisar_sd']}`), Welch `p = {ra['p_welch']:.4g}`, FDR `q = {ra['q_bh_fdr']:.4g}`. {doc['pok_vs_dah_why']}")
        md.append(f"- **Altitude variation:** `>= 200 m`: Pokhran `{rg['pokhran_mean']}` vs Dahisar `{rg['dahisar_mean']}` (`p = {rg['p_welch']:.4g}`) · `< 200 m`: Pokhran `{rl['pokhran_mean']}` vs Dahisar `{rl['dahisar_mean']}` (`p = {rl['p_welch']:.4g}`). {doc['alt_variation']}")
        md.append(f"- **Unseen-site strategy (Satellite Map + DEM + Synthetic only):** {doc['unseen_strategy']}")
        # Attach exact measured held-out test400 deltas for this parameter's arms
        arm_lines = []
        for aid in doc["arms"]:
            if aid in results_db["dahisar"] or aid in results_db["pokhran"]:
                arm_lines.append(
                    f"`{aid}` → Dahisar: Native `{_fmt_d('dahisar', aid, 'native', True)}` | Unif `{_fmt_d('dahisar', aid, 'uniform')}` | Hi-Skew `{_fmt_d('dahisar', aid, 'left_skew_high')}` | Lo-Skew `{_fmt_d('dahisar', aid, 'right_skew_low')}` ;; "
                    f"Pokhran: Native `{_fmt_d('pokhran', aid, 'native', True)}` | Unif `{_fmt_d('pokhran', aid, 'uniform')}` | Hi-Skew `{_fmt_d('pokhran', aid, 'left_skew_high')}` | Lo-Skew `{_fmt_d('pokhran', aid, 'right_skew_low')}`"
                )
        if arm_lines:
            md.append("- **Measured Held-Out `test400` Loss (3 Scenarios):**")
            for al in arm_lines:
                md.append(f"  - {al}")
        md.append(f"- **Plain-English Conclusion:**")
        md.append(f"  - **What works:** {doc['verdict_works']}")
        md.append(f"  - **What fails:** {doc['verdict_fails']}")
        md.append(f"  - **What to look out for:** {doc['verdict_watch']}\n")

    md_path = PG / "parameter_generalization_report.md"
    md_path.write_text("\n".join(md))

    # ---- Write Self-Contained White-Background HTML Report ----
    def _md_table_to_html(lines_block: List[str]) -> str:
        hdr = [c.strip() for c in lines_block[0].strip("|").split("|")]
        body = [[c.strip() for c in l.strip("|").split("|")] for l in lines_block[2:]]
        out = ["<table><thead><tr>" + "".join(f"<th>{html.escape(h)}</th>" for h in hdr) + "</tr></thead><tbody>"]
        for row in body:
            out.append("<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in row) + "</tr>")
        out.append("</tbody></table>")
        return "\n".join(out)

    html_parts = ["""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Parameter Transferability & Unseen-Site Generalization Report</title>
<style>
  body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #ffffff; color: #0f172a; max-width: 1280px; margin: 0 auto; padding: 28px 32px; line-height: 1.55; }
  h1 { font-size: 26px; border-bottom: 2px solid #0f172a; padding-bottom: 10px; }
  h2 { font-size: 20px; margin-top: 32px; color: #0369a1; border-bottom: 1px solid #cbd5e1; padding-bottom: 6px; }
  h3 { font-size: 16px; margin-top: 22px; color: #0f172a; }
  table { border-collapse: collapse; width: 100%; margin: 14px 0; font-size: 12.5px; }
  th, td { border: 1px solid #cbd5e1; padding: 6px 8px; text-align: left; }
  th { background: #f1f5f9; font-weight: 700; }
  tr:nth-child(even) { background: #f8fafc; }
  code { background: #f1f5f9; padding: 1px 5px; border-radius: 4px; font-size: 12px; }
  .fig { margin: 18px 0; text-align: center; }
  .fig img { max-width: 100%; border: 1px solid #e2e8f0; border-radius: 6px; }
  .cap { font-size: 12.5px; color: #475569; margin-top: 6px; }
  .dossier { border: 1px solid #cbd5e1; border-left: 4px solid #0284c7; border-radius: 6px; padding: 12px 16px; margin: 14px 0; background: #ffffff; }
  .verdict { background: #f8fafc; border-radius: 4px; padding: 8px 12px; margin-top: 8px; border: 1px solid #e2e8f0; }
  .works { color: #15803d; font-weight: 600; }
  .fails { color: #b91c1c; font-weight: 600; }
  .watch { color: #b45309; font-weight: 600; }
</style></head><body>
<h1>Cross-Site Parameter Transferability &amp; Unseen-Site Generalization Report</h1>
<p><strong>Manifest SHA-256:</strong> <code>""" + manifest.get("manifest_sha256", "")[:16] + f"""</code> &nbsp;|&nbsp;
<strong>Held-Out Arms Complete:</strong> Pokhran <code>{len(results_db['pokhran'])}/27</code> · Dahisar <code>{len(results_db['dahisar'])}/27</code> · Seed-69 Stress <code>{len(results_db['dahisar_s69'])}/4</code></p>"""]

    for key, cap in [
        ("fig1_welch", "Figure 1: Welch t-test across all 16 parameters (ALL 100 vs >=200 m vs <200 m)."),
        ("fig2_tornado", "Figure 2: Held-out test400 score loss tornado across individual OAT, synthetic Map+DEM, and full bundled arms."),
        ("fig3_heatmap", "Figure 3: Transfer loss across the 3 final-evaluation altitude scenarios (Uniform, Left-Skewed High-Alt, Right-Skewed Low-Alt)."),
        ("fig4_stress", "Figure 4: Multi-distribution stress test of predict_map_params.py (A25) vs. T13+ default vs. naive Pokhran transfer (A23)."),
    ]:
        if key in b64s:
            html_parts.append(f'<div class="fig"><img src="data:image/png;base64,{b64s[key]}"><div class="cap">{html.escape(cap)}</div></div>')

    # Convert Markdown tables & sections cleanly into HTML body
    i = 0
    while i < len(md):
        line = md[i]
        if line.startswith("## "):
            html_parts.append(f"<h2>{html.escape(line[3:].strip())}</h2>")
            i += 1
        elif line.startswith("### "):
            html_parts.append(f'<div class="dossier"><h3>{html.escape(line[4:].strip())}</h3><ul>')
            i += 1
            while i < len(md) and not md[i].startswith(("## ", "### ")):
                s = md[i].strip()
                if s.startswith("- **What works:**"):
                    html_parts.append(f'</ul><div class="verdict"><div><span class="works">What works:</span> {html.escape(s.split(":**", 1)[1].strip())}</div>')
                elif s.startswith("- **What fails:**"):
                    html_parts.append(f'<div><span class="fails">What fails:</span> {html.escape(s.split(":**", 1)[1].strip())}</div>')
                elif s.startswith("- **What to look out for:**"):
                    html_parts.append(f'<div><span class="watch">What to look out for:</span> {html.escape(s.split(":**", 1)[1].strip())}</div></div>')
                elif s.startswith("- "):
                    html_parts.append(f"<li>{html.escape(s[2:])}</li>")
                i += 1
            html_parts.append("</div>")
        elif line.startswith("|"):
            tbl = []
            while i < len(md) and md[i].startswith("|"):
                tbl.append(md[i]); i += 1
            if len(tbl) >= 3:
                html_parts.append(_md_table_to_html(tbl))
        elif line.strip():
            html_parts.append(f"<p>{html.escape(line.strip())}</p>")
            i += 1
        else:
            i += 1

    html_parts.append("</body></html>")
    html_path = PG / "parameter_generalization_report.html"
    html_path.write_text("\n".join(html_parts))
    print(f"Wrote {md_path} ({md_path.stat().st_size/1e3:.1f} KB) and {html_path} ({html_path.stat().st_size/1e6:.2f} MB)")


if __name__ == "__main__":
    main()
