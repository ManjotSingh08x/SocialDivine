#!/usr/bin/env python3
"""Strictly TUNE-ONLY (180 frames) verification of the combined zero-retraining winner:
s3 (adaptive=False, full 9 LightGlue layers) + fp16 (+ nadir_m005 refinement on v1_p100)
across F_disk, lg_disk_pilot_p67 (v1 p33/p100), and lg_disk_p67_v2 (v2 p33/p100).

ZERO training, ZERO test-320 access, ZERO edits to submission/code/sd/.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import eval_test320_and_tune_opt as E


def main() -> None:
    mods = E._load_mods()
    fre = mods["fre"]
    out_dir = HERE / "results" / "s3_fp16_combo_tune"
    out_dir.mkdir(parents=True, exist_ok=True)

    ext_p67 = str(fre / "runs" / "desc_disk_adapter" / "ckpt_p67.pt")
    v1_p33 = str(fre / "runs" / "lg_disk_pilot_p67" / "ckpt_p33.pt")
    v1_p100 = str(fre / "runs" / "lg_disk_pilot_p67" / "ckpt_p100.pt")
    v2_p33 = str(fre / "runs" / "lg_disk_p67_v2" / "ckpt_p33.pt")
    v2_p100 = str(fre / "runs" / "lg_disk_p67_v2" / "ckpt_p100.pt")

    # setting=3 sets adaptive=False (full 9 LightGlue layers, 2048 kp)
    specs = [
        ("F_disk (official DISK+LG) s3+fp16", "COMBO_F_disk_fp16", "official", "official", {"fp16": True}, "m0.10", 3, 20),
        ("v1_p33 s3+fp16", "COMBO_v1_p33_fp16", ext_p67, v1_p33, {"fp16": True}, "m0.10", 3, 120),
        ("v1_p100 s3+fp16", "COMBO_v1_p100_fp16", ext_p67, v1_p100, {"fp16": True}, "m0.10", 3, 120),
        ("v2_p33 s3+fp16", "COMBO_v2_p33_fp16", ext_p67, v2_p33, {"subpixel": True, "fp16": True}, "m0.10", 3, 80),
        ("v2_p100 s3+fp16", "COMBO_v2_p100_fp16", ext_p67, v2_p100, {"subpixel": True, "fp16": True}, "m0.10", 3, 30),
    ]

    res = {"split": "tune", "variants": [], "refine_nadir_m005": {}}
    for label, arm, ext, ckpt, kw, margin, setting, fthr in specs:
        if ckpt != "official" and not os.path.exists(ckpt):
            print(f"[SKIP] {label}: missing {ckpt}", flush=True)
            continue
        E._register_custom(mods, arm, ext, ckpt, **kw)
        print(f"\n=== [s3+fp16 combo] {label} (arm={arm}, {margin}, s{setting}) ===", flush=True)
        proto, _ = E._score_arm_split(mods, arm, "tune", margin, setting, fthr)
        funnel = E._funnel_from_cache(mods, arm, "tune", margin, setting, out_dir / f"funnel_{arm}_s{setting}.csv")
        entry = {"label": label, "arm": arm, "margin": margin, "setting": setting, "protocol": proto, "funnel": funnel}
        res["variants"].append(entry)
        E.atomic_write_json(out_dir / "s3_fp16_combo_results.json", res)
        so = proto["safe_oracle"]
        print(
            f"  -> {label}: safe(t={so['thr']})={so['avg_pts']:.3f} (wrong={so['wrong_pct']:.2f}%, "
            f"<=1s={so['le1s_pct']:.1f}%, >=1200={so['by_band'].get('>=1200', float('nan')):.2f}, "
            f"inl>0={funnel['nonzero_cnt']}/{funnel['n_paired']} ({funnel['nonzero_pct']:.1f}%), "
            f"{proto['ms_per_cand']:.1f} ms/cand)",
            flush=True,
        )

    # Also test nadir_m005 tight-crop refinement on v1_p100 s3+fp16 (since nadir_m005 gave +0.117 to v1_p100 s0)
    import refine as REF
    for arm_ref in ("COMBO_v1_p100_fp16", "COMBO_v1_p33_fp16"):
        ent = next((v for v in res["variants"] if v["arm"] == arm_ref), None)
        if ent is None:
            continue
        r_base_thr = int(ent["protocol"]["safe_oracle"]["thr"])
        print(f"\n=== [s3+fp16 combo] nadir_m005 refinement on {arm_ref} (base thr={r_base_thr}) ===", flush=True)
        REF.run("tune", arm_ref, "m0.10", 3, r_base_thr, rmargin="m0.05", log=print)
        A, MS, SC = mods["A"], mods["MS"], mods["SC"]
        ref_scores = {}
        for rthr in (30, 60, 80, 100):
            pts_b, pts_r, wr_r, le1_r, rep, n_ans = [], [], [], [], 0, 0
            for ctx, L in MS.frames("tune"):
                fid = str(ctx["frame_id"])
                sigma = float(SC.reference_sigma(float(ctx["alt"]), float(ctx["cam_fx"])))
                glat, glon = float(ctx["lat_gt"]), float(ctx["lon_gt"])
                cp = REF.cache_path("tune", arm_ref, "m0.10", 3, r_base_thr, "m0.05", fid)
                rec = json.loads(str(np.load(cp, allow_pickle=True)["rec"]))
                for c in MS.COARSES:
                    if c not in rec:
                        pts_b.append(0.0); pts_r.append(0.0); wr_r.append(False); le1_r.append(False)
                        continue
                    n_ans += 1
                    r = rec[c]
                    eb = float(np.asarray(SC.geodesic_m(r["base_lat"], r["base_lon"], glat, glon)).reshape(-1)[0])
                    pts_b.append(float(SC.points(eb, sigma)))
                    if REF.accepted_refit(r, rthr):
                        er = float(np.asarray(SC.geodesic_m(r["lat"], r["lon"], glat, glon)).reshape(-1)[0])
                        rep += 1
                    else:
                        er = eb
                    pts_r.append(float(SC.points(er, sigma)))
                    wr_r.append(er > 8.0 * sigma)
                    le1_r.append(er <= sigma)
            ref_scores[str(rthr)] = {
                "base_pts": round(float(np.mean(pts_b)), 3),
                "refined_pts": round(float(np.mean(pts_r)), 3),
                "delta": round(float(np.mean(pts_r) - np.mean(pts_b)), 3),
                "le1s_pct": round(float(np.mean(le1_r) * 100.0), 2),
                "wrong_pct": round(float(np.mean(wr_r) * 100.0), 2),
                "replaced_pct": round(100.0 * rep / max(n_ans, 1), 1),
            }
        res["refine_nadir_m005"][arm_ref] = ref_scores
        E.atomic_write_json(out_dir / "s3_fp16_combo_results.json", res)

    # Render concise markdown summary
    lines = [
        "# Tune-Only `s3 (adaptive=False) + fp16` Combined Stack Verification (`180` Tune Frames, `[-20, +10]`)",
        "",
        "Baselines on `tune`: `SP+LG prod (m0.50) = 2.953`, `SP+LG m0.10 = 3.880`, `SP+LG tuned best = 5.050`.",
        "",
        "| Model (`s3 + fp16`) | Safe Thr | Avg Pts `[-20,+10]` | Δ vs `SP+LG` Prod (`2.953`) | Δ vs `SP+LG` Tuned (`5.050`) | `≤1σ` | Wrong % | `<300` | `300–800` | `800–1200` | `≥1200` | `inl_gt12 > 0` | ms/cand |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for v in res["variants"]:
        p = v["protocol"]
        so = p["safe_oracle"]
        bb = so["by_band"]
        fn = v["funnel"]
        lines.append(
            f"| {v['label']} | `{so['thr']}` | **{so['avg_pts']:.3f}** | `{so['avg_pts'] - 2.953:+.3f}` | "
            f"`{so['avg_pts'] - 5.050:+.3f}` | {so['le1s_pct']:.1f}% | {so['wrong_pct']:.2f}% | "
            f"{bb.get('<300', float('nan')):.2f} | {bb.get('300-800', float('nan')):.2f} | "
            f"{bb.get('800-1200', float('nan')):.2f} | {bb.get('>=1200', float('nan')):.2f} | "
            f"{fn['nonzero_cnt']}/{fn['n_paired']} ({fn['nonzero_pct']:.1f}%) | {p['ms_per_cand']:.1f} |"
        )
    if res["refine_nadir_m005"]:
        lines += ["", "## Tight-Crop `nadir_m005` Refinement on `v1` (`s3 + fp16`)", ""]
        for arm, rdict in res["refine_nadir_m005"].items():
            for rt, stats in sorted(rdict.items(), key=lambda kv: int(kv[0])):
                lines.append(
                    f"- `{arm}` (`refine_thr={rt}`): `{stats['base_pts']:.3f}` -> "
                    f"**`{stats['refined_pts']:.3f}`** (`{stats['delta']:+.3f}`, "
                    f"`<=1s={stats['le1s_pct']:.1f}%`, `wrong={stats['wrong_pct']:.2f}%`, "
                    f"replaced `{stats['replaced_pct']:.1f}%`)"
                )
    E.atomic_write_text(out_dir / "S3_FP16_COMBO_SUMMARY.md", "\n".join(lines) + "\n")
    print("\n=== DONE S3+FP16 COMBO ===", flush=True)


if __name__ == "__main__":
    main()
