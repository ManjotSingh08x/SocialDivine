#!/usr/bin/env python3
"""Single-file Held-Out Test-320 Benchmark & Tune-Only Optimization Explorer for LightGlue v2.

Subcommands:
  1. test320  - Evaluates baselines (A0/SP+LG, F_disk), LightGlue v1 on 67%-DISK
                (p33, p67, p100), and LightGlue v2 on 67%-DISK (p33, best, p67, p100)
                on the 320-frame held-out test split (640 runs = H_heldout + I_heldout).
                Reports [-20, +10] avg points at both tune-frozen safe thresholds and
                oracle-safe (wrong <= 0.5%) test thresholds, deltas vs SP+LG, paired
                bootstrap 95% CIs (2000 resamples over 320 frames), and non-zero true-point
                inlier frame coverage (inl_gt12 > 0) overall and per altitude band.
  2. tune_opt - Strictly TUNE-ONLY (180 frames, never touches test) optimization sweep on
                lg_disk_p67_v2:
                  (a) Settings & detector sweep: s0 (2048), s1 (1024), s2 (4096),
                      s3 (adaptive=False), det_thr=-1e9 (no >0 cut), fp16=True
                  (b) Margin sweep: m0.05, m0.10, m0.15, m0.20, m0.05_g0.50, m0.10_g0.50
                  (c) Tight-crop refinement: nadir_m005 (+1 cand on answered frames)
                  (d) Zero-extra-GPU selection / consensus & 5-fold CV altitude-banded
                      thresholds (first_accepted vs max_inliers vs spatial consensus)
  3. all      - Runs test320 followed by tune_opt.

Every checkpoint/step writes incremental atomic JSON + Markdown under:
  fine_retrieval_v2/results/test320_and_opt/
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

ALT_BANDS = ("<300", "300-800", "800-1200", ">=1200")


def _load_mods():
    here = Path(__file__).resolve().parent
    cre_root = here.parent
    fre_dir = cre_root / "fine_retrieval_exp"
    for p in (str(fre_dir), str(cre_root)):
        if p not in sys.path:
            sys.path.insert(0, p)
    import exp  # noqa: E402
    import live  # noqa: E402
    import run as R  # noqa: E402
    import fine_matchers as FM  # noqa: E402
    import milestone_eval as ME  # noqa: E402
    from cre.vendor import geo, query as vquery  # noqa: E402
    from fine_match_candidates import geometry as FMG  # noqa: E402
    return {
        "here": here, "cre": cre_root, "fre": fre_dir,
        "exp": exp, "A": exp.A, "MS": exp.MS, "SC": exp.MS.SC,
        "live": live, "R": R, "FM": FM, "ME": ME,
        "geo": geo, "vquery": vquery, "FMG": FMG,
    }


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def atomic_write_json(path: Path, obj: dict) -> None:
    atomic_write_text(path, json.dumps(obj, indent=2, default=str))


def paired_bootstrap_frame_diff(pts_a: np.ndarray, pts_b: np.ndarray, n_boot: int = 2000, seed: int = 42) -> dict:
    """Paired bootstrap over frames (pts_a, pts_b shaped (N_frames,) mean across coarse lists)."""
    diff = np.asarray(pts_a, dtype=np.float64) - np.asarray(pts_b, dtype=np.float64)
    n = len(diff)
    if n == 0:
        return {"mean": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0, "p_gt0": 0.5}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "mean": round(float(diff.mean()), 3),
        "ci95_lo": round(float(lo), 3),
        "ci95_hi": round(float(hi), 3),
        "p_ge0": round(float((means >= 0.0).mean()), 4),
    }


def _funnel_from_cache(mods, arm: str, split: str, margin: str, setting: int, out_csv: Path) -> dict:
    """Read true-tile funnel metrics (inl_gt12 > 0, rep6, nnprec6) directly from A.run() cached .npz files (0 GPU cost)."""
    import pandas as pd

    A, MS = mods["A"], mods["MS"]
    rows = []
    for ctx, L in MS.frames(split):
        fid = str(ctx["frame_id"])
        p = A.cache_file(split, arm, margin, setting, fid)
        if not os.path.exists(p):
            continue
        Z = MS.load_npz(p)
        fj = Z.get("funnel")
        if fj is None:
            continue
        fdict = json.loads(str(fj))
        tr = fdict.get("truth")
        if not tr:
            continue
        rows.append({"arm": arm, "frame_id": fid, "group": MS.GROUPS[ctx["band"]], **tr})
    df = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    if not df.empty:
        df.to_csv(out_csv, index=False)

    n = len(df)
    nz = int((df["inl_gt12"] > 0).sum()) if (n and "inl_gt12" in df) else 0
    ge30 = int((df["inl_gt12"] >= 30).sum()) if (n and "inl_gt12" in df) else 0
    by_band = {}
    for b in ALT_BANDS:
        sub = df[df["group"] == b] if n else df
        nb = len(sub)
        if nb == 0:
            continue
        nzb = int((sub["inl_gt12"] > 0).sum())
        ge30b = int((sub["inl_gt12"] >= 30).sum())
        by_band[b] = {
            "n": nb,
            "nonzero_cnt": nzb,
            "nonzero_pct": round(100.0 * nzb / nb, 1),
            "ge30_cnt": ge30b,
            "ge30_pct": round(100.0 * ge30b / nb, 1),
            "med_inl_gt12": round(float(sub["inl_gt12"].median()), 1),
        }
    return {
        "n_paired": n,
        "nonzero_cnt": nz,
        "nonzero_pct": round(100.0 * nz / max(n, 1), 1),
        "ge30_cnt": ge30,
        "ge30_pct": round(100.0 * ge30 / max(n, 1), 1),
        "med_inl_gt12": round(float(df["inl_gt12"].median()), 1) if (n and "inl_gt12" in df) else 0.0,
        "med_rep6": round(float(df["rep6"].median()), 4) if ("rep6" in df and n) else None,
        "med_nnprec6": round(float(df["nnprec6"].median()), 4) if ("nnprec6" in df and n) else None,
        "by_band": by_band,
    }


def _score_arm_split(mods, arm: str, split: str, margin: str, setting: int, frozen_thr: int, rule: str = "first_accepted") -> tuple[dict, dict]:
    """Run (using cache if present) and score arm on split. Returns (summary_dict, per_frame_pts_at_frozen_thr)."""
    A, MS = mods["A"], mods["MS"]
    t0 = time.time()
    A.run(split, [arm], [margin], settings={arm: [setting]}, log=print, allow_test=(split == "test"))
    df = A.score(split, arm, margin, settings=[setting])
    d = df[(df.rule == rule) & (df.k == MS.OBJ_K)].copy()

    per_thr = d.groupby("thr")["points"].mean()
    wrong_by_thr = d.assign(_w=d["err_sigma"] > 8).groupby("thr")["_w"].mean()

    def _at_thr(t: int) -> dict:
        x = d[d.thr == t]
        if x.empty:
            return {}
        return {
            "thr": int(t),
            "avg_pts": round(float(x["points"].mean()), 3),
            "ans_pct": round(float(x["answered"].mean() * 100.0), 2),
            "le1s_pct": round(float((x["err_sigma"] <= 1).mean() * 100.0), 2),
            "le2s_pct": round(float((x["err_sigma"] <= 2).mean() * 100.0), 2),
            "wrong_pct": round(float((x["err_sigma"] > 8).mean() * 100.0), 2),
            "med_err_m": round(float(x.loc[x["answered"], "err_m"].median()), 2) if x["answered"].any() else float("nan"),
            "by_band": {b: round(float(x.loc[x["group"] == b, "points"].mean()), 2) for b in ALT_BANDS if (x["group"] == b).any()},
        }

    safe_cands = [int(t) for t in per_thr.index if float(wrong_by_thr.loc[t]) <= 0.005]
    safe_thr = max(safe_cands, key=lambda t: (round(float(per_thr.loc[t]), 9), t)) if safe_cands else int(per_thr.idxmax())
    best_thr = int(per_thr.idxmax())
    ms_cand = round(float(d["t_ms_per_cand"].mean()), 2) if ("t_ms_per_cand" in d and d["t_ms_per_cand"].notna().any()) else None

    # Per-frame mean points across coarse lists at frozen_thr (for paired bootstrap)
    xf = d[d.thr == frozen_thr]
    frame_pts = xf.groupby("frame_id")["points"].mean().to_dict() if not xf.empty else {}

    summary = {
        "arm": arm,
        "split": split,
        "margin": margin,
        "setting": setting,
        "rule": rule,
        "n_frames": int(d["frame_id"].nunique()),
        "n_runs": int(len(xf)),
        "ms_per_cand": ms_cand,
        "elapsed_s": round(time.time() - t0, 1),
        "frozen": _at_thr(frozen_thr),
        "safe_oracle": _at_thr(safe_thr),
        "best_any": _at_thr(best_thr),
        "at_t30": _at_thr(30),
        "at_t80": _at_thr(80),
        "at_t120": _at_thr(120),
    }
    return summary, frame_pts


def _register_custom(mods, arm: str, ext: str, lg: str, **extra_kw) -> str:
    A, exp = mods["A"], mods["exp"]
    inner = f"fre|disk|{ext}|{lg}"
    sets = exp._settings_with(**extra_kw) if extra_kw else exp.SETTINGS
    A.ARMS[arm] = (inner, sets, f"custom {arm} ({extra_kw})")
    A.ARM_DOCS[arm] = ("custom eval", "", "", "", "")
    return arm


# ---------------------------------------------------------------------------
# Subcommand 1: test320
# ---------------------------------------------------------------------------

def run_test320(mods, out_dir: Path) -> dict:
    fre = mods["fre"]
    ext_p67 = str(fre / "runs" / "desc_disk_adapter" / "ckpt_p67.pt")
    v1_dir = fre / "runs" / "lg_disk_pilot_p67"
    v2_dir = fre / "runs" / "lg_disk_p67_v2"

    # Specs: (label, arm_name, reg_fn_or_None, margin, setting, tune_frozen_thr)
    specs = [
        ("SP+LG (A0, m0.50 prod)", "A0", None, "m0.50", 0, 30),
        ("SP+LG (A0, m0.10)", "A0", None, "m0.10", 0, 30),
        ("Base DISK + Official LG (F_disk)", "F_disk", None, "m0.10", 0, 20),
        ("LG v1 on 67%-DISK @ 33%", "T320_v1_p33", lambda: _register_custom(mods, "T320_v1_p33", ext_p67, str(v1_dir / "ckpt_p33.pt")), "m0.10", 0, 120),
        ("LG v1 on 67%-DISK @ 67%", "T320_v1_p67", lambda: _register_custom(mods, "T320_v1_p67", ext_p67, str(v1_dir / "ckpt_p67.pt")), "m0.10", 0, 120),
        ("LG v1 on 67%-DISK @ 100%", "T320_v1_p100", lambda: _register_custom(mods, "T320_v1_p100", ext_p67, str(v1_dir / "ckpt_p100.pt")), "m0.10", 0, 120),
        ("LG v2 on 67%-DISK @ 33%", "T320_v2_p33", lambda: _register_custom(mods, "T320_v2_p33", ext_p67, str(v2_dir / "ckpt_p33.pt"), subpixel=True), "m0.10", 0, 80),
        ("LG v2 on 67%-DISK best.pt", "T320_v2_best", lambda: _register_custom(mods, "T320_v2_best", ext_p67, str(v2_dir / "best.pt"), subpixel=True), "m0.10", 0, 80),
        ("LG v2 on 67%-DISK @ 67%", "T320_v2_p67", lambda: _register_custom(mods, "T320_v2_p67", ext_p67, str(v2_dir / "ckpt_p67.pt"), subpixel=True), "m0.10", 0, 60),
        ("LG v2 on 67%-DISK @ 100%", "T320_v2_p100", lambda: _register_custom(mods, "T320_v2_p100", ext_p67, str(v2_dir / "ckpt_p100.pt"), subpixel=True), "m0.10", 0, 30),
    ]

    results = {"split": "test", "n_frames_expected": 320, "models": [], "bootstrap": {}}
    frame_pts_map = {}

    for label, arm, reg_fn, margin, setting, f_thr in specs:
        # Check if checkpoint exists for custom models
        if reg_fn is not None:
            reg_fn()
            inner = mods["A"].ARMS[arm][0]
            parts = inner.split("|")
            if os.sep in parts[3] and not os.path.exists(parts[3]):
                print(f"[SKIP] {label}: missing {parts[3]}", flush=True)
                continue
        print(f"\n=== [test320] Running {label} (arm={arm}, margin={margin}, s{setting}, frozen_thr={f_thr}) ===", flush=True)
        # For A0, use setting 0 on m0.50/m0.10; note A0 caches may already exist under fine_retrieval_exp/results/test/A0
        try:
            proto, fpts = _score_arm_split(mods, arm, "test", margin, setting, f_thr)
        except Exception as e:
            print(f"[ERROR] {label}: {e!r}", flush=True)
            continue
        gate_csv = out_dir / f"gate_test_{arm}_{margin}_s{setting}.csv"
        funnel = _funnel_from_cache(mods, arm, "test", margin, setting, gate_csv)
        entry = {"label": label, "arm": arm, "margin": margin, "setting": setting, "frozen_thr": f_thr,
                 "protocol": proto, "funnel": funnel}
        results["models"].append(entry)
        frame_pts_map[f"{arm}_{margin}"] = fpts
        # Save incrementally after every model!
        atomic_write_json(out_dir / "test320_results.json", results)
        atomic_write_text(out_dir / "TEST320_SUMMARY.md", _render_test320_md(results))
        print(f"  -> {label}: frozen(t={f_thr})={proto['frozen']['avg_pts']:.3f} (wrong={proto['frozen']['wrong_pct']:.2f}%) | "
              f"safe(t={proto['safe_oracle']['thr']})={proto['safe_oracle']['avg_pts']:.3f} | "
              f"inl_gt12>0={funnel['nonzero_cnt']}/{funnel['n_paired']} ({funnel['nonzero_pct']:.1f}%)", flush=True)

    # Paired bootstrap over the 320 frames
    fids = sorted(set.intersection(*(set(v.keys()) for v in frame_pts_map.values()))) if frame_pts_map else []
    if fids:
        def _vec(k): return np.array([frame_pts_map[k][fid] for fid in fids], dtype=np.float64)
        pairs = [
            ("T320_v2_p33_m0.10", "A0_m0.50", "v2_p33 vs SP+LG prod"),
            ("T320_v2_p100_m0.10", "A0_m0.50", "v2_p100 vs SP+LG prod"),
            ("T320_v1_p100_m0.10", "A0_m0.50", "v1_p100 vs SP+LG prod"),
            ("T320_v2_p33_m0.10", "F_disk_m0.10", "v2_p33 vs Base DISK+LG"),
            ("T320_v2_p100_m0.10", "F_disk_m0.10", "v2_p100 vs Base DISK+LG"),
            ("T320_v1_p100_m0.10", "F_disk_m0.10", "v1_p100 vs Base DISK+LG"),
            ("T320_v2_p33_m0.10", "T320_v1_p100_m0.10", "v2_p33 vs v1_p100"),
            ("T320_v2_p100_m0.10", "T320_v1_p100_m0.10", "v2_p100 vs v1_p100"),
        ]
        for ka, kb, name in pairs:
            if ka in frame_pts_map and kb in frame_pts_map:
                results["bootstrap"][name] = paired_bootstrap_frame_diff(_vec(ka), _vec(kb))

    atomic_write_json(out_dir / "test320_results.json", results)
    atomic_write_text(out_dir / "TEST320_SUMMARY.md", _render_test320_md(results))
    return results


def _render_test320_md(res: dict) -> str:
    models = res.get("models", [])
    splg_prod = next((m["protocol"]["frozen"]["avg_pts"] for m in models if m["arm"] == "A0" and m["margin"] == "m0.50"), None)
    splg_m010 = next((m["protocol"]["frozen"]["avg_pts"] for m in models if m["arm"] == "A0" and m["margin"] == "m0.10"), None)
    splg_nz = next((m["funnel"]["nonzero_cnt"] for m in models if m["arm"] == "A0" and m["margin"] == "m0.50"), None)

    lines = ["# Held-Out Test-320 Results (`640` Runs, `[-20, +10]` Scale)\n"]
    lines.append("## 1. Overall Score at Tune-Frozen Safe Thresholds & Deltas vs `SP+LG`\n")
    lines.append("| Model | Margin | Frozen Thr | Avg Pts `[-20,+10]` | Δ vs `SP+LG` Prod | Δ vs `SP+LG` `m0.10` | Ans % | `≤1σ (+10)` | Wrong % | `<300` | `300–800` | `800–1200` | `≥1200` | Safe-Oracle Pts (`thr`) | ms/cand |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for m in models:
        fr = m["protocol"]["frozen"]
        so = m["protocol"]["safe_oracle"]
        bb = fr.get("by_band", {})
        dp = f"{fr['avg_pts'] - splg_prod:+.3f}" if splg_prod is not None else "—"
        dm = f"{fr['avg_pts'] - splg_m010:+.3f}" if splg_m010 is not None else "—"
        ms = f"{m['protocol']['ms_per_cand']:.1f}" if m["protocol"]["ms_per_cand"] is not None else "—"
        lines.append(
            f"| {m['label']} | `{m['margin']}` | `{fr['thr']}` | **{fr['avg_pts']:.3f}** | `{dp}` | `{dm}` | "
            f"{fr['ans_pct']:.1f}% | {fr['le1s_pct']:.1f}% | {fr['wrong_pct']:.2f}% | "
            f"{bb.get('<300', float('nan')):.2f} | {bb.get('300-800', float('nan')):.2f} | "
            f"{bb.get('800-1200', float('nan')):.2f} | {bb.get('>=1200', float('nan')):.2f} | "
            f"{so['avg_pts']:.3f} (`t={so['thr']}`) | {ms} |"
        )

    lines.append("\n## 2. Non-Zero True-Point Inlier Frame Coverage (`inl_gt12 > 0`) on Test-320 True Tiles\n")
    lines.append("| Model | Overall `inl_gt12 > 0` | Δ Frames vs `SP+LG` | `inl_gt12 ≥ 30` | `<300 m` | `300–800 m` | `800–1200 m` | `≥1,200 m` |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for m in models:
        f = m["funnel"]
        dnz = f"{f['nonzero_cnt'] - splg_nz:+d}" if splg_nz is not None else "—"
        bb = f.get("by_band", {})
        def _bf(b):
            x = bb.get(b)
            return f"{x['nonzero_cnt']}/{x['n']} ({x['nonzero_pct']:.1f}%)" if x else "—"
        lines.append(
            f"| {m['label']} | **{f['nonzero_cnt']}/{f['n_paired']} ({f['nonzero_pct']:.1f}%)** | `{dnz}` | "
            f"{f['ge30_cnt']}/{f['n_paired']} ({f['ge30_pct']:.1f}%) | {_bf('<300')} | {_bf('300-800')} | {_bf('800-1200')} | {_bf('>=1200')} |"
        )

    if res.get("bootstrap"):
        lines.append("\n## 3. Paired Bootstrap Over 320 Test Frames (2,000 Resamples, Frozen Thresholds)\n")
        lines.append("| Comparison | Mean Δ Pts | 95% CI | `P(Δ ≥ 0)` |")
        lines.append("|---|---:|---:|---:|")
        for k, v in res["bootstrap"].items():
            lines.append(f"| {k} | **{v['mean']:+.3f}** | `[{v['ci95_lo']:+.3f}, {v['ci95_hi']:+.3f}]` | `{v['p_ge0']:.4f}` |")
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Subcommand 2: tune_opt (Strictly TUNE-ONLY optimization discovery on LG v2)
# ---------------------------------------------------------------------------

def _eval_consensus_and_banded_thr(mods, arm: str, margin: str, setting: int) -> dict:
    """Zero-extra-GPU offline exploration on cached tune predictions:
    1) first_accepted vs max_inliers
    2) Spatial consensus (r*sigma agreement cluster across top-32 candidates -> safer lower thresholds!)
    3) 5-fold out-of-fold CV altitude-banded threshold (<800 m vs >=800 m)
    """
    A, MS, SC = mods["A"], mods["MS"], mods["SC"]
    fr = MS.frames("tune")
    # Load raw cached candidates per frame once
    cache = []
    for ctx, L in fr:
        fid = str(ctx["frame_id"])
        Z = MS.load_npz(A.cache_file("tune", arm, margin, setting, fid))
        sigma = float(SC.reference_sigma(float(ctx["alt"]), float(ctx["cam_fx"])))
        cache.append((ctx, L, Z, sigma))

    def _pts(err, sig):
        return 0.0 if (err is None or not math.isfinite(err)) else float(SC.points(float(err), float(sig)))

    def _run_rule(rule: str, thr: int, consensus_r: float = 0.0, consensus_min_cands: int = 2, strong_thr: int = 120):
        pts_all, wrong_all, ans_all, le1_all = [], [], [], []
        for ctx, L, Z_raw, sigma in cache:
            Z = A.with_threshold(Z_raw, thr)
            U = len(L["pos"])
            acc = np.zeros(U, bool); inl = np.full(U, -1.0); lat = np.full(U, np.nan); lon = np.full(U, np.nan)
            acc[Z["rows"]], inl[Z["rows"]] = Z["accepted"], Z["inliers"]
            lat[Z["rows"]], lon[Z["rows"]] = Z["est_lat"], Z["est_lon"]
            glat, glon = float(ctx["lat_gt"]), float(ctx["lon_gt"])
            for c in MS.COARSES:
                sel = SC._select(L, c, MS.OBJ_K)
                if rule in ("first_accepted", "max_inliers"):
                    j = SC.choose(rule, sel, acc, inl, np.isfinite(lat))
                    if j is None:
                        elat, elon = float("nan"), float("nan")
                    else:
                        r = int(sel[j]); elat, elon = float(lat[r]), float(lon[r])
                elif rule == "consensus_or_strong":
                    # Accept immediately if any candidate passes strong_thr; else require >=2 distinct accepted cands within r*sigma!
                    ok_rows = [int(r) for r in sel if acc[r] and np.isfinite(lat[r])]
                    elat, elon = float("nan"), float("nan")
                    # First check strong single candidate in coarse order
                    strong = [r for r in ok_rows if inl[r] >= strong_thr]
                    if strong:
                        elat, elon = float(lat[strong[0]]), float(lon[strong[0]])
                    elif len(ok_rows) >= consensus_min_cands:
                        rad_m = consensus_r * sigma
                        best_cl = []
                        for r0 in ok_rows:
                            cl = [r1 for r1 in ok_rows if float(np.asarray(SC.geodesic_m(lat[r0], lon[r0], lat[r1], lon[r1])).reshape(-1)[0]) <= rad_m]
                            if len(cl) > len(best_cl) or (len(cl) == len(best_cl) and sum(inl[x] for x in cl) > sum(inl[x] for x in best_cl)):
                                best_cl = cl
                        if len(best_cl) >= consensus_min_cands:
                            # Pick highest-inlier member of consensus cluster
                            rm = max(best_cl, key=lambda x: inl[x])
                            elat, elon = float(lat[rm]), float(lon[rm])
                else:
                    raise ValueError(rule)

                if np.isfinite(elat):
                    err = float(np.asarray(SC.geodesic_m(elat, elon, glat, glon)).reshape(-1)[0])
                    p = _pts(err, sigma)
                    pts_all.append(p); wrong_all.append(err > 8.0 * sigma); ans_all.append(True); le1_all.append(err <= sigma)
                else:
                    pts_all.append(0.0); wrong_all.append(False); ans_all.append(False); le1_all.append(False)
        return {
            "avg_pts": round(float(np.mean(pts_all)), 3),
            "ans_pct": round(float(np.mean(ans_all) * 100.0), 2),
            "le1s_pct": round(float(np.mean(le1_all) * 100.0), 2),
            "wrong_pct": round(float(np.mean(wrong_all) * 100.0), 2),
        }

    out = {"rules": {}, "consensus": {}, "cv5_banded_thr": {}}
    for rule in ("first_accepted", "max_inliers"):
        best_safe = None
        for thr in (15, 20, 25, 30, 40, 60, 80, 100, 120, 150):
            r = _run_rule(rule, thr)
            if r["wrong_pct"] <= 0.5 and (best_safe is None or r["avg_pts"] > best_safe["avg_pts"]):
                best_safe = {"thr": thr, **r}
        out["rules"][rule] = best_safe

    for low_thr in (15, 20, 25, 30, 40):
        for r_sig in (1.0, 2.0):
            r = _run_rule("consensus_or_strong", low_thr, consensus_r=r_sig, strong_thr=80)
            if r["wrong_pct"] <= 0.5:
                out["consensus"][f"low{low_thr}_r{r_sig}_strong80"] = r

    # 5-fold CV altitude-banded threshold (<800m vs >=800m)
    thrs = (15, 20, 25, 30, 40, 60, 80, 100, 120, 150)
    # Precompute (frame_idx, is_high, thr) -> (pts_sum_2coarse, wrong_cnt_2coarse)
    f_table = {}
    for fi, (ctx, L, Z_raw, sigma) in enumerate(cache):
        is_hi = float(ctx["alt"]) >= 800.0
        glat, glon = float(ctx["lat_gt"]), float(ctx["lon_gt"])
        U = len(L["pos"])
        f_table[fi] = {"hi": is_hi, "by_t": {}}
        for thr in thrs:
            Z = A.with_threshold(Z_raw, thr)
            acc = np.zeros(U, bool); inl = np.full(U, -1.0); lat = np.full(U, np.nan); lon = np.full(U, np.nan)
            acc[Z["rows"]], inl[Z["rows"]] = Z["accepted"], Z["inliers"]
            lat[Z["rows"]], lon[Z["rows"]] = Z["est_lat"], Z["est_lon"]
            ps, wc = [], []
            for c in MS.COARSES:
                sel = SC._select(L, c, MS.OBJ_K)
                j = SC.choose("first_accepted", sel, acc, inl, np.isfinite(lat))
                if j is None:
                    ps.append(0.0); wc.append(0)
                else:
                    r = int(sel[j])
                    err = float(np.asarray(SC.geodesic_m(float(lat[r]), float(lon[r]), glat, glon)).reshape(-1)[0])
                    ps.append(_pts(err, sigma)); wc.append(int(err > 8.0 * sigma))
            f_table[fi]["by_t"][thr] = (ps, wc)

    oof_pts, oof_wrong = [], []
    chosen_folds = []
    n_f = len(cache)
    for fold in range(5):
        val_idx = [i for i in range(n_f) if i % 5 == fold]
        tr_idx = [i for i in range(n_f) if i % 5 != fold]
        best_t = {}
        for hi_flag in (False, True):
            sub = [i for i in tr_idx if f_table[i]["hi"] == hi_flag]
            cand = []
            for thr in thrs:
                ps = [p for i in sub for p in f_table[i]["by_t"][thr][0]]
                wc = [w for i in sub for w in f_table[i]["by_t"][thr][1]]
                if np.mean(wc) <= 0.005:
                    cand.append((np.mean(ps), thr))
            best_t[hi_flag] = max(cand)[1] if cand else 120
        chosen_folds.append({"low_thr": best_t[False], "high_thr": best_t[True]})
        for i in val_idx:
            t_use = best_t[f_table[i]["hi"]]
            ps, wc = f_table[i]["by_t"][t_use]
            oof_pts.extend(ps); oof_wrong.extend(wc)
    out["cv5_banded_thr"] = {
        "oof_avg_pts": round(float(np.mean(oof_pts)), 3),
        "oof_wrong_pct": round(float(np.mean(oof_wrong) * 100.0), 2),
        "fold_thresholds": chosen_folds,
    }
    return out


def run_tune_opt(mods, out_dir: Path) -> dict:
    """Strictly TUNE-ONLY (180 frames) optimization sweep on lg_disk_p67_v2."""
    import torch

    fre = mods["fre"]
    ext_p67 = str(fre / "runs" / "desc_disk_adapter" / "ckpt_p67.pt")
    v2_p33 = str(fre / "runs" / "lg_disk_p67_v2" / "ckpt_p33.pt")
    v2_p100 = str(fre / "runs" / "lg_disk_p67_v2" / "ckpt_p100.pt")

    # Register tune-only variants of lg_disk_p67_v2 (using peak p33 and final p100)
    variants = [
        ("v2_p33 base (s0, 2048, m0.10)", "OPT_v2_p33", v2_p33, {"subpixel": True}, "m0.10", 0),
        ("v2_p33 s1 (1024 kp, Jetson fast)", "OPT_v2_p33", v2_p33, {"subpixel": True}, "m0.10", 1),
        ("v2_p33 s2 (4096 kp, high-alt recall)", "OPT_v2_p33", v2_p33, {"subpixel": True}, "m0.10", 2),
        ("v2_p33 s3 (adaptive=False, full 9 layers)", "OPT_v2_p33", v2_p33, {"subpixel": True}, "m0.10", 3),
        ("v2_p33 fp16 (Jetson speed)", "OPT_v2_p33_fp16", v2_p33, {"subpixel": True, "fp16": True}, "m0.10", 0),
        ("v2_p33 det_thr=-1e9 (no >0 cut)", "OPT_v2_p33_notr", v2_p33, {"subpixel": True, "det_thr": -1e9}, "m0.10", 0),
        ("v2_p33 margin m0.05", "OPT_v2_p33", v2_p33, {"subpixel": True}, "m0.05", 0),
        ("v2_p33 margin m0.15", "OPT_v2_p33", v2_p33, {"subpixel": True}, "m0.15", 0),
        ("v2_p33 margin m0.05_g0.50", "OPT_v2_p33", v2_p33, {"subpixel": True}, "m0.05_g0.50", 0),
        ("v2_p33 margin m0.10_g0.50", "OPT_v2_p33", v2_p33, {"subpixel": True}, "m0.10_g0.50", 0),
        ("v2_p100 base (s0, 2048, m0.10)", "OPT_v2_p100", v2_p100, {"subpixel": True}, "m0.10", 0),
        ("v2_p100 s2 (4096 kp)", "OPT_v2_p100", v2_p100, {"subpixel": True}, "m0.10", 2),
        ("v2_p100 det_thr=-1e9 (no >0 cut)", "OPT_v2_p100_notr", v2_p100, {"subpixel": True, "det_thr": -1e9}, "m0.10", 0),
        ("v2_p100 margin m0.05_g0.50", "OPT_v2_p100", v2_p100, {"subpixel": True}, "m0.05_g0.50", 0),
    ]

    res = {"split": "tune", "variants": [], "offline_selection": {}, "refine_m005": {}}
    seen_arms = set()
    for label, arm, ckpt, kw, margin, setting in variants:
        if not os.path.exists(ckpt):
            print(f"[SKIP] {label}: missing {ckpt}", flush=True)
            continue
        if arm not in seen_arms:
            _register_custom(mods, arm, ext_p67, ckpt, **kw)
            seen_arms.add(arm)
        print(f"\n=== [tune_opt] {label} (arm={arm}, margin={margin}, s{setting}) ===", flush=True)
        proto, _ = _score_arm_split(mods, arm, "tune", margin, setting, 80)
        entry = {"label": label, "arm": arm, "margin": margin, "setting": setting, "protocol": proto}
        res["variants"].append(entry)
        atomic_write_json(out_dir / "tune_opt_results.json", res)
        atomic_write_text(out_dir / "TUNE_OPT_SUMMARY.md", _render_tune_opt_md(res))
        so = proto["safe_oracle"]
        print(f"  -> {label}: safe(t={so['thr']})={so['avg_pts']:.3f} (wrong={so['wrong_pct']:.2f}%, <=1s={so['le1s_pct']:.1f}%, "
              f">=1200={so['by_band'].get('>=1200', float('nan')):.2f}, {proto['ms_per_cand']} ms/cand)", flush=True)

    # Zero-extra-GPU offline rules / spatial consensus / 5-fold CV banded threshold on cached p33 & p100
    for arm_k in ("OPT_v2_p33", "OPT_v2_p100"):
        if arm_k in seen_arms:
            res["offline_selection"][arm_k] = _eval_consensus_and_banded_thr(mods, arm_k, "m0.10", 0)

    # Tight-crop nadir_m005 refinement on OPT_v2_p33 (at safe thr) using existing refine.py!
    import refine as REF
    if "OPT_v2_p33" in seen_arms:
        p33_entry = next(v for v in res["variants"] if v["arm"] == "OPT_v2_p33" and v["margin"] == "m0.10" and v["setting"] == 0)
        r_base_thr = int(p33_entry["protocol"]["safe_oracle"]["thr"])
        print(f"\n=== [tune_opt] Running nadir_m005 tight-crop refinement on OPT_v2_p33 (base thr={r_base_thr}) ===", flush=True)
        REF.run("tune", "OPT_v2_p33", "m0.10", 0, r_base_thr, rmargin="m0.05", log=print)
        ref_scores = {}
        for rthr in (30, 60, 80):
            # Capture REF.score metrics cleanly
            A, MS, SC = mods["A"], mods["MS"], mods["SC"]
            pts_b, pts_r, wr_r, le1_r, rep = [], [], [], [], 0
            n_ans = 0
            for ctx, L in MS.frames("tune"):
                fid = str(ctx["frame_id"])
                sigma = float(SC.reference_sigma(float(ctx["alt"]), float(ctx["cam_fx"])))
                glat, glon = float(ctx["lat_gt"]), float(ctx["lon_gt"])
                cp = REF.cache_path("tune", "OPT_v2_p33", "m0.10", 0, r_base_thr, "m0.05", fid)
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
        res["refine_m005"]["OPT_v2_p33"] = ref_scores

    atomic_write_json(out_dir / "tune_opt_results.json", res)
    atomic_write_text(out_dir / "TUNE_OPT_SUMMARY.md", _render_tune_opt_md(res))
    return res


def _render_tune_opt_md(res: dict) -> str:
    SPLG_PROD = 2.953
    SPLG_TUNED = 5.050
    base_v2 = next((v["protocol"]["safe_oracle"]["avg_pts"] for v in res.get("variants", [])
                    if v["arm"] == "OPT_v2_p33" and v["margin"] == "m0.10" and v["setting"] == 0), 6.019)

    lines = ["# Tune-Only Optimization Sweep on `lg_disk_p67_v2` (`180` Tune Frames, `[-20, +10]` Scale)\n"]
    lines.append("## 1. Settings, Detector & Margin Sweep (Safe `wrong ≤ 0.5%`)\n")
    lines.append("| Variant | Margin | Setting | Safe Thr | Avg Pts `[-20,+10]` | Δ vs `v2_p33` Base | Δ vs `SP+LG` Prod (`2.953`) | Δ vs `SP+LG` Tuned (`5.050`) | Ans % | `≤1σ` | Wrong % | `<300` | `300–800` | `800–1200` | `≥1200` | ms/cand |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for v in res.get("variants", []):
        so = v["protocol"]["safe_oracle"]
        bb = so.get("by_band", {})
        ms = f"{v['protocol']['ms_per_cand']:.1f}" if v["protocol"]["ms_per_cand"] is not None else "—"
        lines.append(
            f"| {v['label']} | `{v['margin']}` | `s{v['setting']}` | `{so['thr']}` | **{so['avg_pts']:.3f}** | "
            f"`{so['avg_pts'] - base_v2:+.3f}` | `{so['avg_pts'] - SPLG_PROD:+.3f}` | `{so['avg_pts'] - SPLG_TUNED:+.3f}` | "
            f"{so['ans_pct']:.1f}% | {so['le1s_pct']:.1f}% | {so['wrong_pct']:.2f}% | "
            f"{bb.get('<300', float('nan')):.2f} | {bb.get('300-800', float('nan')):.2f} | "
            f"{bb.get('800-1200', float('nan')):.2f} | {bb.get('>=1200', float('nan')):.2f} | {ms} |"
        )

    if res.get("offline_selection"):
        lines.append("\n## 2. Zero-Extra-GPU Selection, Spatial Consensus & 5-Fold CV Altitude-Banded Thresholds\n")
        for arm_k, blk in res["offline_selection"].items():
            lines.append(f"### `{arm_k}` (`m0.10`, `s0`)")
            for rname, rv in blk.get("rules", {}).items():
                if rv:
                    lines.append(f"- `{rname}` (safe `t={rv['thr']}`): **`{rv['avg_pts']:.3f}`** pts (`ans={rv['ans_pct']:.1f}%`, `≤1σ={rv['le1s_pct']:.1f}%`, `wrong={rv['wrong_pct']:.2f}%`)")
            for cname, cv in blk.get("consensus", {}).items():
                lines.append(f"- consensus `{cname}`: **`{cv['avg_pts']:.3f}`** pts (`ans={cv['ans_pct']:.1f}%`, `≤1σ={cv['le1s_pct']:.1f}%`, `wrong={cv['wrong_pct']:.2f}%`)")
            cv5 = blk.get("cv5_banded_thr", {})
            if cv5:
                lines.append(f"- 5-fold CV altitude-banded (`<800m` vs `≥800m`): OOF **`{cv5['oof_avg_pts']:.3f}`** pts (`wrong={cv5['oof_wrong_pct']:.2f}%`, folds={cv5['fold_thresholds']})")
            lines.append("")

    if res.get("refine_m005"):
        lines.append("## 3. Tight-Crop `nadir_m005` Refinement on `lg_disk_p67_v2`\n")
        for arm_k, rdict in res["refine_m005"].items():
            for rthr, rv in rdict.items():
                lines.append(f"- `{arm_k}` (`refine_thr={rthr}`): `{rv['base_pts']:.3f}` → **`{rv['refined_pts']:.3f}`** (`{rv['delta']:+.3f}`, `≤1σ={rv['le1s_pct']:.1f}%`, `wrong={rv['wrong_pct']:.2f}%`, replaced `{rv['replaced_pct']:.1f}%`)")
        lines.append("")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=("test320", "tune_opt", "all"))
    a = ap.parse_args(argv)
    mods = _load_mods()
    out_dir = mods["here"] / "results" / "test320_and_opt"
    out_dir.mkdir(parents=True, exist_ok=True)
    if a.mode in ("test320", "all"):
        run_test320(mods, out_dir)
    if a.mode in ("tune_opt", "all"):
        run_tune_opt(mods, out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
