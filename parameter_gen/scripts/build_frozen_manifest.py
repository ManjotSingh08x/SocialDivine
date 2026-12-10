#!/usr/bin/env python3
"""Freeze all Phase-2 held-out test400 experiment arms into a SHA-256 manifest before running test400."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


def build_arms(pok_syn: dict, dah_syn: dict, pok_qmean_real: str, dah_qmean_real: str) -> dict:
    """Return site -> list of arm definitions (all 28 arms, OAT + individual synthetic + single-frame + bundles)."""
    out = {}
    for site in ("pokhran", "dahisar"):
        syn = pok_syn if site == "pokhran" else dah_syn
        po = syn["predicted_overrides"]
        syn_qm = syn["query_mean_syn_path"]
        cross_qm = dah_qmean_real if site == "pokhran" else pok_qmean_real

        w_syn_hi = po["RERANK_WEIGHTS"]
        w_syn_lo = po["T_BLOCK_OVERRIDES.b13_rerank_weights"]
        il_syn_hi = po["DSMAC_INTERLEAVE"]
        il_syn_lo = po["T_BLOCK_OVERRIDES.b13_dsmac_interleave"]
        sk_syn = po["T_BLOCK_OVERRIDES.b2_dsmac_sweep_k"]
        s1_syn = po["T_BLOCK_OVERRIDES.s1_thr"]
        occ_syn = po["T_BLOCK_OVERRIDES.verify_min_grid_occ"]
        alt_syn = po["T_BLOCK_OVERRIDES.verify_alt_rel_tol"]

        arms = [
            # --- Group 1: Query Mean & Centring ---
            {"arm_id": "A01_qmean_cross_site", "group": "1_centring", "param": "qmean_cross_cos",
             "desc": "Force opposite site's real query_mean.json (Pokhran<->Dahisar, cos=-0.048)",
             "sd_overrides": {}, "hooks": {"query_mean_path": cross_qm}},
            {"arm_id": "A02_qmean_uncentred", "group": "1_centring", "param": "qmean_norm",
             "desc": "Disable query-side thermal mean subtraction (centring_alpha=0.0 safe fallback on pre-centred stores)",
             "sd_overrides": {}, "hooks": {"centring_alpha": 0.0}},
            {"arm_id": "A03_qmean_syn_ind", "group": "1_centring", "param": "qmean_syn",
             "desc": "Individual Map+DEM synthetic query_mean_syn.json from sim_physics.py",
             "sd_overrides": {}, "hooks": {"query_mean_path": syn_qm}},
            {"arm_id": "A04_alpha_pok", "group": "1_centring", "param": "centring_alpha",
             "desc": "Pokhran optimal centring_alpha = 1.12",
             "sd_overrides": {}, "hooks": {"centring_alpha": 1.12}},
            {"arm_id": "A05_alpha_dah", "group": "1_centring", "param": "centring_alpha",
             "desc": "Dahisar optimal centring_alpha = 0.635",
             "sd_overrides": {}, "hooks": {"centring_alpha": 0.635}},

            # --- Group 2: Query Canny & Flat-Field ---
            {"arm_id": "A06_canny_pok", "group": "2_query_prep", "param": "canny_lo",
             "desc": "Pokhran Welch optimal CAEVL_CANNY_QUERY = (57, 171) vs T13 (30, 90)",
             "sd_overrides": {"CAEVL_CANNY_QUERY": [57, 171]}, "hooks": {}},
            {"arm_id": "A07_b3_before_caevl_on", "group": "2_query_prep", "param": "b3_before_caevl",
             "desc": "Apply Huber flat-field before CAEVL query descriptor (Pokhran pref 0.76)",
             "sd_overrides": {}, "hooks": {"b3_before_caevl": True}},

            # --- Group 3: DSMAC Search (Pokhran vs Dahisar vs Individual Synthetic) ---
            # Note: dsmac_min_gsd=2.0 is skipped (Welch p=1.0 universal); we keep A08_dsmac_gsd_32 to measure the 3.2 m/px low-alt cliff.
            {"arm_id": "A08_dsmac_gsd_32", "group": "3_dsmac", "param": "dsmac_min_gsd",
             "desc": "Coarse DSMAC_MIN_GSD = 3.2 m/px everywhere (T12/Pokhran high-alt default)",
             "sd_overrides": {"DSMAC_MIN_GSD": 3.2, "T_BLOCK_OVERRIDES.b13_dsmac_gsd": 3.2}, "hooks": {}},
            {"arm_id": "A10_sweep_k_1", "group": "3_dsmac", "param": "b2_sweep_k",
             "desc": "Pokhran >=200m optimal b2_dsmac_sweep_k = 1 (no yaw/scale sweep)",
             "sd_overrides": {"T_BLOCK_OVERRIDES.b2_dsmac_sweep_k": 1}, "hooks": {}},
            {"arm_id": "A11_sweep_k_3", "group": "3_dsmac", "param": "b2_sweep_k",
             "desc": "Pokhran ALL optimal b2_dsmac_sweep_k = 3 (yaw-only sweep)",
             "sd_overrides": {"T_BLOCK_OVERRIDES.b2_dsmac_sweep_k": 3}, "hooks": {}},
            {"arm_id": "A11b_sweep_k_syn_ind", "group": "3_dsmac", "param": "b2_sweep_k_syn",
             "desc": f"Individual Map+DEM synthetic predicted b2_dsmac_sweep_k = {sk_syn}",
             "sd_overrides": {"T_BLOCK_OVERRIDES.b2_dsmac_sweep_k": int(sk_syn)}, "hooks": {}},
            {"arm_id": "A12_interleave_8", "group": "3_dsmac", "param": "dsmac_interleave_k",
             "desc": "Pokhran optimal dsmac_interleave = 8 everywhere",
             "sd_overrides": {"DSMAC_INTERLEAVE": 8, "T_BLOCK_OVERRIDES.b13_dsmac_interleave": 8}, "hooks": {}},
            {"arm_id": "A13_interleave_26", "group": "3_dsmac", "param": "dsmac_interleave_k",
             "desc": "Dahisar ALL optimal dsmac_interleave = 26 everywhere",
             "sd_overrides": {"DSMAC_INTERLEAVE": 26, "T_BLOCK_OVERRIDES.b13_dsmac_interleave": 26}, "hooks": {}},
            {"arm_id": "A13b_interleave_syn_ind", "group": "3_dsmac", "param": "dsmac_interleave_syn",
             "desc": f"Individual Map+DEM synthetic predicted interleave (hi={il_syn_hi}, low={il_syn_lo})",
             "sd_overrides": {"DSMAC_INTERLEAVE": int(il_syn_hi), "T_BLOCK_OVERRIDES.b13_dsmac_interleave": int(il_syn_lo)}, "hooks": {}},

            # --- Group 4: Rerank Fusion Weights ---
            {"arm_id": "A14_rerank_pok", "group": "4_rerank", "param": "rerank_weights",
             "desc": "Pokhran ALL optimal rerank weights (0.11, 0.38, 0.51) everywhere",
             "sd_overrides": {"RERANK_WEIGHTS": [0.11, 0.38, 0.51], "T_BLOCK_OVERRIDES.b13_rerank_weights": [0.11, 0.38, 0.51]}, "hooks": {}},
            {"arm_id": "A15_rerank_dah", "group": "4_rerank", "param": "rerank_weights",
             "desc": "Dahisar ALL optimal rerank weights (0.03, 0.75, 0.22) everywhere",
             "sd_overrides": {"RERANK_WEIGHTS": [0.03, 0.75, 0.22], "T_BLOCK_OVERRIDES.b13_rerank_weights": [0.03, 0.75, 0.22]}, "hooks": {}},
            {"arm_id": "A16_rerank_equal", "group": "4_rerank", "param": "rerank_weights",
             "desc": "Equal rerank weights (1.0, 1.0, 1.0) everywhere (T12 default)",
             "sd_overrides": {"RERANK_WEIGHTS": [1.0, 1.0, 1.0], "T_BLOCK_OVERRIDES.b13_rerank_weights": [1.0, 1.0, 1.0]}, "hooks": {}},
            {"arm_id": "A17_rerank_syn_ind", "group": "4_rerank", "param": "rerank_weights_syn",
             "desc": f"Individual Map+DEM synthetic predicted rerank weights (hi={w_syn_hi}, low={w_syn_lo})",
             "sd_overrides": {"RERANK_WEIGHTS": list(w_syn_hi), "T_BLOCK_OVERRIDES.b13_rerank_weights": list(w_syn_lo)}, "hooks": {}},

            # --- Group 5: Fine Verification Gates & Single-Frame Per-Row DEM Rule ---
            {"arm_id": "A18_s1_thr_40", "group": "5_fine_gates", "param": "fine_s1_thr",
             "desc": "Pokhran optimal s1_thr = 40 (vs T13/Dahisar 80)",
             "sd_overrides": {"T_BLOCK_OVERRIDES.s1_thr": 40}, "hooks": {}},
            {"arm_id": "A18b_s1_thr_syn_ind", "group": "5_fine_gates", "param": "fine_s1_thr_syn",
             "desc": f"Individual Map+DEM synthetic predicted s1_thr = {s1_syn}",
             "sd_overrides": {"T_BLOCK_OVERRIDES.s1_thr": int(s1_syn)}, "hooks": {}},
            # Note: fine_verify_min_inl (p=1.0) & fine_verify_max_reproj (p=1.0) are universal across sites/altitudes and skipped as redundant OAT runs.
            {"arm_id": "A21_verify_occ_025", "group": "5_fine_gates", "param": "fine_verify_min_occ",
             "desc": "Pokhran optimal verify_min_grid_occ = 0.25 (vs T13 0.375 / Dahisar 0.415)",
             "sd_overrides": {"T_TIERS.t13.verify_min_grid_occ": 0.25, "T_TIERS.t13.s2cd_verify_min_grid_occ": 0.25}, "hooks": {}},
            {"arm_id": "A21b_occ_syn_ind", "group": "5_fine_gates", "param": "fine_verify_min_occ_syn",
             "desc": f"Individual Map+DEM synthetic predicted verify_min_grid_occ = {occ_syn}",
             "sd_overrides": {"T_TIERS.t13.verify_min_grid_occ": float(occ_syn), "T_TIERS.t13.s2cd_verify_min_grid_occ": float(occ_syn)}, "hooks": {}},
            {"arm_id": "A22_verify_alt_tol_010", "group": "5_fine_gates", "param": "fine_verify_alt_rel_tol",
             "desc": "Tight verify_alt_rel_tol = 0.10 (Dahisar >=200m / Pokhran <200m Welch opt vs T13 0.15)",
             "sd_overrides": {"T_TIERS.t13.verify_alt_rel_tol": 0.10}, "hooks": {}},
            {"arm_id": "A22b_alt_tol_single_frame_dem", "group": "5_fine_gates", "param": "fine_verify_alt_rel_tol_sf",
             "desc": "Single-frame per-row DEM-roughness adaptive alt_rel_tol = clip(0.10 + 0.5*iqr_dem/alt, 0.10, 0.25)",
             "sd_overrides": {}, "hooks": {"single_frame_dem_alt_tol": True}},

            # --- Group 6: Full Bundled Pipelines ---
            {"arm_id": "A23_all_pokhran_bundle", "group": "6_bundles", "param": "ALL_POKHRAN",
             "desc": "Naive transfer: apply ALL Pokhran Welch optima simultaneously (cross-site qmean on Dahisar)",
             "sd_overrides": {
                 "CAEVL_CANNY_QUERY": [57, 171],
                 "DSMAC_MIN_GSD": 3.2,
                 "DSMAC_INTERLEAVE": 8,
                 "RERANK_WEIGHTS": [0.11, 0.38, 0.51],
                 "T_BLOCK_OVERRIDES.b13_dsmac_gsd": 3.2,
                 "T_BLOCK_OVERRIDES.b13_dsmac_interleave": 8,
                 "T_BLOCK_OVERRIDES.b13_rerank_weights": [0.11, 0.38, 0.51],
                 "T_BLOCK_OVERRIDES.b2_dsmac_sweep_k": 3,
                 "T_BLOCK_OVERRIDES.s1_thr": 40,
                 "T_TIERS.t13.verify_min_pnp_inliers": 100,
                 "T_TIERS.t13.s2cd_verify_min_pnp_inliers": 100,
                 "T_TIERS.t13.verify_max_reproj_px": 1.40,
                 "T_TIERS.t13.verify_min_grid_occ": 0.25,
                 "T_TIERS.t13.s2cd_verify_min_grid_occ": 0.25,
                 "T_TIERS.t13.verify_alt_rel_tol": 0.127,
             },
             "hooks": {"query_mean_path": pok_qmean_real, "centring_alpha": 1.12, "b3_before_caevl": True}},

            {"arm_id": "A24_all_dahisar_bundle", "group": "6_bundles", "param": "ALL_DAHISAR",
             "desc": "Reverse transfer: apply ALL Dahisar Welch optima simultaneously",
             "sd_overrides": {
                 "CAEVL_CANNY_QUERY": [56, 168],
                 "DSMAC_MIN_GSD": 2.0,
                 "DSMAC_INTERLEAVE": 26,
                 "RERANK_WEIGHTS": [0.03, 0.75, 0.22],
                 "T_BLOCK_OVERRIDES.b13_dsmac_gsd": 2.0,
                 "T_BLOCK_OVERRIDES.b13_dsmac_interleave": 26,
                 "T_BLOCK_OVERRIDES.b13_rerank_weights": [0.03, 0.75, 0.22],
                 "T_BLOCK_OVERRIDES.b2_dsmac_sweep_k": 9,
                 "T_BLOCK_OVERRIDES.s1_thr": 80,
                 "T_TIERS.t13.verify_min_pnp_inliers": 100,
                 "T_TIERS.t13.s2cd_verify_min_pnp_inliers": 100,
                 "T_TIERS.t13.verify_max_reproj_px": 1.40,
                 "T_TIERS.t13.verify_min_grid_occ": 0.415,
                 "T_TIERS.t13.s2cd_verify_min_grid_occ": 0.415,
                 "T_TIERS.t13.verify_alt_rel_tol": 0.114,
             },
             "hooks": {"query_mean_path": dah_qmean_real, "centring_alpha": 0.635, "b3_before_caevl": False}},

            {"arm_id": "A25_all_map_derivable_syn_bundle", "group": "6_bundles", "param": "ALL_SYN_DERIVABLE",
             "desc": "Full unseen-site predictor: ALL Map+DEM synthetic-derived params + single-frame DEM alt_tol (ZERO real drone data)",
             "sd_overrides": {
                 "DSMAC_INTERLEAVE": int(il_syn_hi),
                 "RERANK_WEIGHTS": list(w_syn_hi),
                 "T_BLOCK_OVERRIDES.b2_dsmac_sweep_k": int(sk_syn),
                 "T_BLOCK_OVERRIDES.b13_dsmac_interleave": int(il_syn_lo),
                 "T_BLOCK_OVERRIDES.b13_rerank_weights": list(w_syn_lo),
                 "T_BLOCK_OVERRIDES.s1_thr": int(s1_syn),
                 "T_TIERS.t13.verify_min_grid_occ": float(occ_syn),
                 "T_TIERS.t13.s2cd_verify_min_grid_occ": float(occ_syn),
             },
             "hooks": {"query_mean_path": syn_qm, "single_frame_dem_alt_tol": True}},
        ]
        out[site] = arms
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pok-syn", required=True)
    ap.add_argument("--dah-syn", required=True)
    ap.add_argument("--pok-qmean-real", required=True)
    ap.add_argument("--dah-qmean-real", required=True)
    ap.add_argument("--pok-test400-csv", required=True)
    ap.add_argument("--dah-test400-csv", required=True)
    ap.add_argument("--out-manifest", required=True)
    args = ap.parse_args()

    pok_syn = json.loads(Path(args.pok_syn).read_text())
    dah_syn = json.loads(Path(args.dah_syn).read_text())
    arms_by_site = build_arms(pok_syn, dah_syn, args.pok_qmean_real, args.dah_qmean_real)

    payload = {
        "schema": "parameter_gen_frozen_manifest_v1",
        "splits": {
            "pokhran_test400": {"csv": args.pok_test400_csv, "sha256": sha256_file(Path(args.pok_test400_csv))},
            "dahisar_test400": {"csv": args.dah_test400_csv, "sha256": sha256_file(Path(args.dah_test400_csv))},
        },
        "arms_by_site": arms_by_site,
    }
    raw = json.dumps(payload, indent=2, sort_keys=True)
    payload["manifest_sha256"] = hashlib.sha256(raw.encode()).hexdigest()
    out_p = Path(args.out_manifest)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2))
    print(f"Froze {len(arms_by_site['pokhran'])} Pokhran + {len(arms_by_site['dahisar'])} Dahisar arms -> {out_p} (sha256={payload['manifest_sha256'][:12]})")


if __name__ == "__main__":
    main()
