#!/usr/bin/env python3
"""Crop-margin sweep of the fine stage: tune on the 180 tune frames, freeze, test once on the 320 test frames.

  python fine_sweep/margin_sweep.py run    --split tune [--configs all] [--matcher minimalg2048] [--limit N]
  python fine_sweep/margin_sweep.py select [--matcher minimalg2048] [--force]       tune only -> frozen/margin_<m>.json
  python fine_sweep/margin_sweep.py test   [--matcher minimalg2048] [--force]       frozen json only, written once
  python fine_sweep/margin_sweep.py rendercheck --split tune --config <name> [--n 40]   s0 (exact) vs s4_512 (mosaic)
  python fine_sweep/margin_sweep.py score  --split tune                               -> results/margin/<split>_frames.csv
(laptop: prefix the GPU commands with `gpu-run`)

The satellite crop around each candidate is the query footprint + CROP_MARGIN_TILES tiles per side (serve default
0.5). The matching GSD follows the crop: g_m = max(q_gsd / 1.5, crop extent / 960), so a smaller margin is also matched
at finer resolution. Configs (name -> overrides, see CONFIGS):
  A  m<margin>            margin grid, native resolution (m0.50 = the serve's setting, rerun here as the baseline)
  B  m<margin>_g0.50      same crop, g_m as at margin 0.5 (resolution held at the baseline's)
  C  m0.50_g0.10          baseline crop, g_m as at margin 0.1 (finer pixels only)
B vs A and C vs m0.50 separate "less map around the candidate" from "more pixels".

Candidates per frame: the union of H_heldout@32 and I_heldout@32 (the sweep's union rows, results/<split>/lists);
both lists are scored separately at k = 16 and 32. Every config runs the same code path as run.py / live.py
(run.process_frame under live.patched overrides), inline s4_512 rendering, one matcher load. Cache per config and
frame: results/margin/<split>/<matcher>/<config>/<fid>.npz (atomic, resumable).

Selection (tune only): objective = mean points of first_accepted over H_heldout@32 and I_heldout@32 (ties: the larger
margin, i.e. closer to the serve; the > 8 sigma rate is reported next to the answered rate, not used to select). Global best config, and a per-altitude schedule (best config per altitude group); the schedule is
kept only if its 5-fold cross-validated tune score (per-group choice made on 4 folds, scored on the 5th, folds by
frame) beats the cross-validated global choice by more than SCHEDULE_MIN_GAIN points. Test runs the baseline plus the
frozen choice, once (refuses to overwrite results/margin_test.csv without --force).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CRE = os.path.dirname(HERE)
for _p in (HERE, CRE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import candidates as C  # noqa: E402
import live  # noqa: E402
import run as R  # noqa: E402
import score as SC  # noqa: E402

MARGINS = (0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5)
CONFIGS = {f"m{m:.2f}": {"crop_margin": m} for m in MARGINS}
CONFIGS.update({f"m{m:.2f}_g0.50": {"crop_margin": m, "gsd_margin": 0.5} for m in (0.05, 0.1, 0.2)})
CONFIGS["m0.50_g0.10"] = {"crop_margin": 0.5, "gsd_margin": 0.1}
BASELINE = "m0.50"
COARSES = ("H_heldout", "I_heldout")
KS = (16, 32)
KMATCH = 32                      # rows matched: union of the first KMATCH of each coarse list
OBJ_RULE, OBJ_K = "first_accepted", 32
GROUPS = {"lt150": "<300", "150-300": "<300", "300-500": "300-800", "500-800": "300-800",
          "800-1200": "800-1200", "ge1200": ">=1200"}
GROUP_ORDER = ("<300", "300-800", "800-1200", ">=1200")
SCHEDULE_MIN_GAIN = 0.10         # points per frame, cross-validated
SAFE_TOL = 0.15                  # "safe" = largest-margin config within this many tune points of the best
ARRAYS = R.ARRAYS + R.KP_ARRAYS
B_INSIDE = R.FM.B_INSIDE         # accept-check bit: UAV nadir outside the crop (confounded with the margin)
OUT = os.path.join(HERE, "results", "margin")


def results_root():
    return os.path.join(HERE, "results")


def frozen_path(matcher):
    return os.path.join(HERE, "frozen", f"margin_{matcher}.json")


def cfg_dir(split, matcher, cfg):
    return os.path.join(OUT, split, matcher, cfg)


def cache_file(split, matcher, cfg, fid):
    return os.path.join(cfg_dir(split, matcher, cfg), f"{fid}.npz")


def matched_rows(L, k=KMATCH):
    """Union rows of the first k entries of every coarse list in COARSES, first-occurrence order."""
    rows = []
    for c in COARSES:
        for r in SC._select(L, c, k):
            if int(r) not in rows:
                rows.append(int(r))
    return np.array(rows, int)


# ---- frames --------------------------------------------------------------------------------------------------------

def paths():
    from cre import config
    return dict(processed_dir=config.PROCESSED_DIR,
                drone_dir=live.default_dir(config.DRONE_DIR, "drone", "d1"),
                sat_dir=live.default_dir(config.SAT_DIR, "satellite", "cartosat3_pan"),
                fusion_root=C.DEFAULT_FUSION_ROOT)


def frames(split, limit=None, frame_ids=None):
    """-> [(ctx, L)] in frame-id order; the lists are the sweep's (results/<split>/lists, built by run.py)."""
    p = paths()
    split_dir = os.path.join(results_root(), split)
    ctxs = C.frame_contexts(split, p["processed_dir"], p["drone_dir"], p["fusion_root"])
    if frame_ids:
        ctxs = [c for c in ctxs if any(c["frame_id"].startswith(f) for f in frame_ids)]
    ctxs = ctxs[:limit] if limit else ctxs
    out = []
    for ctx in ctxs:
        if not os.path.exists(C.lists_path(split_dir, ctx["frame_id"])):
            raise SystemExit(f"missing {C.lists_path(split_dir, ctx['frame_id'])}: build the standard lists with "
                             f"`python fine_sweep/run.py --split {split} ...` (run.build_frames) first")
        out.append((ctx, C.load_lists(split_dir, ctx["frame_id"])))
    return out


# ---- running -------------------------------------------------------------------------------------------------------

def write_npz(path, results, rows, geo, t_query_ms, cfg, machine):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    arrays = {k: np.array([r[k] for r in results], dtype=dt) for k, dt in ARRAYS}
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        np.savez(f, rows=np.asarray(rows, np.int32), g_m=np.array(float(geo["g_m"])),
                 crop_wh=np.array([geo["wc"], geo["hc"]], np.int32), query_wh=np.array([geo["rw"], geo["rh"]], np.int32),
                 t_query_ms=np.array(float(t_query_ms)), config=np.array(cfg),
                 overrides=np.array(json.dumps(CONFIGS.get(cfg, {}))), machine=np.array(machine), **arrays)
    os.replace(tmp, path)


def load_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def run_configs(split, matcher, cfg_names, limit=None, frame_ids=None, render_impl="s4_512", tag=None,
                overrides_of=None, log=print):
    """Run every (frame, config) not cached yet. overrides_of(cfg) -> overrides (default CONFIGS[cfg]); tag(cfg) ->
    cache folder name (default cfg). Frames outer (query prepared once), configs inner."""
    import torch
    from cre.vendor import geo as vgeo
    from cre.vendor import query as vquery
    overrides_of = overrides_of or (lambda c: CONFIGS[c])
    tag = tag or (lambda c: c)
    fr = frames(split, limit, frame_ids)
    todo = [(ctx, L, [c for c in cfg_names if not os.path.exists(cache_file(split, matcher, tag(c), ctx["frame_id"]))])
            for ctx, L in fr]
    todo = [t for t in todo if t[2]]
    n_runs = sum(len(t[2]) for t in todo)
    log(f"{matcher} {split}: {len(fr)} frames x {len(cfg_names)} configs; {n_runs} frame-configs to do; render {render_impl}")
    if not todo:
        return
    p = paths()
    m, _ = live.get_matcher(matcher)
    render = R.Renderer(p["processed_dir"], p["sat_dir"], render_impl)
    machine = R.machine_name()
    t0, done = time.time(), 0
    warm = [True]                          # one untimed warm-up match (CUDA / cuDNN start-up) before the first frame
    for ctx, L, cfgs in todo:
        rows = matched_rows(L)
        pos = L["pos"][rows]
        lats, lons = (np.atleast_1d(x) for x in vgeo.local_to_latlon(pos[:, 0], pos[:, 1], ctx["lat_sc"], ctx["lon_sc"]))
        try:
            q = vquery.prepare(ctx["meta"], ctx["image_path"])
        except Exception as e:
            log(f"{ctx['frame_id']}: query FAILED {e!r}")
            continue
        for c in cfgs:
            ov = overrides_of(c)
            try:
                with live.patched(live.override_patches(m, ov)), torch.inference_mode():
                    res, tq, _ = R.process_frame(m, ctx, lats, lons, render, None, 2, warm, pos, "single", q)
                    geo = dict(m.geo)
            except Exception as e:   # keep going; a resume retries it
                log(f"{ctx['frame_id']} {c}: FAILED {e!r}")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                continue
            write_npz(cache_file(split, matcher, tag(c), ctx["frame_id"]), res, rows, geo, tq, c, machine)
            done += 1
            if done % 25 == 0 or done == n_runs:
                el = time.time() - t0
                log(f"{done}/{n_runs} frame-configs, {el / done:.2f} s each, eta {(n_runs - done) * el / done / 60:.0f} min, "
                    f"{R.gpu_util()}, rss {R.rss_mb():.0f} MB")


# ---- scoring -------------------------------------------------------------------------------------------------------

def score_frame(ctx, L, Z, cfg, matcher):
    """One cached (frame, config) -> rows: one per (coarse, k, rule) plus truth / keypoint diagnostics."""
    rows_m = Z["rows"]
    U = len(L["pos"])
    full = {}
    for k, dt in ARRAYS:
        a = np.full(U, -1 if np.issubdtype(np.dtype(dt), np.integer) else (False if dt is bool else np.nan), dtype=dt)
        a[rows_m] = Z[k]
        full[k] = a
    matched = np.zeros(U, bool)
    matched[rows_m] = True
    sigma = SC.reference_sigma(L["alt"], L["cam_fx"])
    err = SC.geodesic_m(full["est_lat"], full["est_lon"], L["lat_gt"], L["lon_gt"])
    est_ok = np.isfinite(err)
    out = []
    g_m = float(Z["g_m"])
    cw, ch = (int(x) for x in Z["crop_wh"])
    qw, qh = (int(x) for x in Z["query_wh"])
    for coarse in COARSES:
        for k in KS:
            sel = SC._select(L, coarse, k)
            assert matched[sel].all(), (ctx["frame_id"], coarse, k)
            hit = L["hit"][sel]
            truth = sel[hit]
            for rule in SC.RULES:
                j = SC.choose(rule, sel, full["accepted"], full["inliers"].astype(float), est_ok)
                i = None if j is None else int(sel[j])
                e = float(err[i]) if i is not None else np.nan
                out.append({
                    "config": cfg, "matcher": matcher, "frame_id": ctx["frame_id"], "band": L["band"],
                    "group": GROUPS[L["band"]], "alt": float(L["alt"]), "sigma": sigma, "coarse": coarse, "k": k,
                    "rule": rule, "answered": i is not None, "chosen_rank": -1 if j is None else j + 1,
                    "chosen_hit": bool(L["hit"][i]) if i is not None else False, "err_m": e,
                    "err_sigma": e / sigma if i is not None else np.nan,
                    "points": SC.points(e, sigma) if i is not None else 0,
                    "truth_in_list": bool(hit.any()), "truth_accepted": bool(full["accepted"][truth].any()),
                    "truth_inliers": int(full["inliers"][truth].max()) if len(truth) else -1,
                    "truth_n_raw": int(full["n_raw"][truth].max()) if len(truth) else -1,
                    "truth_n_matches": int(full["n_matches"][truth].max()) if len(truth) else -1,
                    "truth_n_kp1": int(full["n_kp1"][truth].max()) if len(truth) else -1,
                    "truth_fail_inside": bool(((full["fail"][truth] > 0) & (full["fail"][truth] & B_INSIDE > 0)).any()),
                    "truth_fail_only_inside": bool((full["fail"][truth] == B_INSIDE).any()),
                    "n_kp0": int(Z["n_kp0"][Z["n_kp0"] >= 0].max()) if (Z["n_kp0"] >= 0).any() else -1,
                    "n_accepted": int(full["accepted"][sel].sum()), "max_inliers": int(full["inliers"][sel].max()),
                    "g_m": g_m, "crop_w": cw, "crop_h": ch, "query_w": qw, "query_h": qh,
                    "tile_m": float(L["tile_m"]),
                    "t_ms_per_cand": float(np.nanmean(full["t_total_ms"][sel])),
                })
    return out


def score(split, matcher, cfgs=None, expect=None):
    """-> list of frame rows over every cached (frame, config) of the split. expect: {cfg: overrides} to check the
    caches against (default CONFIGS; rendercheck folders rc_* are not checked)."""
    base = os.path.join(OUT, split, matcher)
    if not os.path.isdir(base):
        return []
    cfgs = cfgs or sorted(d for d in os.listdir(base) if os.path.isdir(os.path.join(base, d)))
    fr = {ctx["frame_id"]: (ctx, L) for ctx, L in frames(split)}
    rows = []
    for c in cfgs:
        d = os.path.join(base, c)
        for f in sorted(os.listdir(d)) if os.path.isdir(d) else []:
            if not f.endswith(".npz") or ".tmp" in f:
                continue
            fid = f[:-4]
            if fid in fr:
                Z = load_npz(os.path.join(d, f))
                want = CONFIGS.get(c) if expect is None else expect.get(c)
                if want is not None and json.loads(str(Z["overrides"])) != want:
                    raise SystemExit(f"{d}/{f}: cached overrides {Z['overrides']} != config {want} (stale cache; delete it)")
                rows += score_frame(*fr[fid], Z, c, matcher)
    return rows


def write_rows(path, rows):
    import pandas as pd
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


# ---- truth offsets -------------------------------------------------------------------------------------------------

def coverage(dx, dy, qw, qh, cw, ch):
    """Fraction of the query footprint box (qw x qh m, centred at (dx, dy) from the crop centre) inside the crop box
    (cw x ch m, centred at 0). Axis-aligned; the north-up query box includes its invalid corners (upper bound)."""
    ox = np.clip(np.minimum(dx + qw / 2, cw / 2) - np.maximum(dx - qw / 2, -cw / 2), 0, None)
    oy = np.clip(np.minimum(dy + qh / 2, ch / 2) - np.maximum(dy - qh / 2, -ch / 2), 0, None)
    return ox * oy / (qw * qh)


def truth_offsets(split, matcher, cfgs=None):
    """One row per (frame, config, tile-hit candidate among the matched rows): offset of the true footprint centre from
    the candidate (crop) centre in m and tiles, the query / crop footprint in m, the coverage, and the match result."""
    base = os.path.join(OUT, split, matcher)
    cfgs = cfgs or [c for c in CONFIGS if os.path.isdir(os.path.join(base, c))]
    out = []
    for ctx, L in frames(split):
        for c in cfgs:
            p = cache_file(split, matcher, c, ctx["frame_id"])
            if not os.path.exists(p):
                continue
            Z = load_npz(p)
            g = float(Z["g_m"])
            qw, qh = (float(x) * g for x in Z["query_wh"])
            cw, ch = (float(x) * g for x in Z["crop_wh"])
            for j, r in enumerate(Z["rows"]):
                if not L["hit"][r]:
                    continue
                dx, dy = float(L["true_e"] - L["pos"][r, 0]), float(L["true_n"] - L["pos"][r, 1])
                out.append({"frame_id": ctx["frame_id"], "band": L["band"], "group": GROUPS[L["band"]],
                            "alt": float(L["alt"]), "config": c, "row": int(r), "dx_m": dx, "dy_m": dy,
                            "off_m": float(np.hypot(dx, dy)), "off_tiles": float(np.hypot(dx, dy) / L["tile_m"]),
                            "query_w_m": qw, "query_h_m": qh, "crop_w_m": cw, "crop_h_m": ch,
                            "coverage": float(coverage(dx, dy, qw, qh, cw, ch)), "g_m": g,
                            "inliers": int(Z["inliers"][j]), "n_raw": int(Z["n_raw"][j]), "accepted": bool(Z["accepted"][j])})
    return out


# ---- selection -----------------------------------------------------------------------------------------------------

def objective(df):
    """Mean points of OBJ_RULE over H_heldout@OBJ_K and I_heldout@OBJ_K (one value per frame-coarse), > 8 sigma rate."""
    d = df[(df.rule == OBJ_RULE) & (df.k == OBJ_K)]
    return float(d.points.mean()), float((d.err_sigma > 8).mean())


def per_frame_points(df):
    """-> DataFrame frame_id x config of the frame's objective (mean over the two coarse lists)."""
    d = df[(df.rule == OBJ_RULE) & (df.k == OBJ_K)]
    return d.groupby(["frame_id", "config"]).points.mean().unstack("config")


def pick_global(P, cfgs):
    """Best config by mean points over frames (ties: earlier in cfgs = larger-margin-first order given)."""
    means = P[cfgs].mean()
    return max(cfgs, key=lambda c: (round(float(means[c]), 9), -cfgs.index(c)))


def pick_safe(P, cfgs, best, tol=SAFE_TOL):
    """Largest crop margin (cfgs given larger-margin first) whose mean tune points are within tol of best; best if none."""
    means = P[cfgs].mean()
    ok = [c for c in cfgs if c != best and float(means[c]) >= float(means[best]) - tol]
    return ok[0] if ok else best


def pick_schedule(P, groups, cfgs):
    """Per altitude group, the best config on those frames. groups: Series frame_id -> group."""
    return {g: pick_global(P.loc[groups.index[groups == g]], cfgs) for g in GROUP_ORDER if (groups == g).any()}


def schedule_points(P, groups, sched):
    return np.array([P.at[f, sched[groups[f]]] for f in P.index])


def cv_compare(P, groups, cfgs, folds=5):
    """5-fold CV by frame (fold = position in sorted frame ids mod folds): choose global / schedule on 4 folds, score on
    the 5th. -> (cv mean points global, cv mean points schedule)."""
    ids = sorted(P.index)
    fold = {f: i % folds for i, f in enumerate(ids)}
    g_pts, s_pts = [], []
    for k in range(folds):
        tr = [f for f in ids if fold[f] != k]
        te = [f for f in ids if fold[f] == k]
        gb = pick_global(P.loc[tr], cfgs)
        sc = pick_schedule(P.loc[tr], groups[tr], cfgs)
        for g in GROUP_ORDER:          # a group absent from the training folds falls back to the global choice
            sc.setdefault(g, gb)
        g_pts += list(P.loc[te, gb].values)
        s_pts += [P.at[f, sc[groups[f]]] for f in te]
    return float(np.mean(g_pts)), float(np.mean(s_pts))


def select(matcher, force=False, log=print):
    import pandas as pd
    path = frozen_path(matcher)
    if os.path.exists(path) and not force:
        raise SystemExit(f"{path} exists; selection is done once (pass --force to redo it on purpose)")
    df = pd.DataFrame(score("tune", matcher))
    if df.empty:
        raise SystemExit("no tune caches; run `margin_sweep.py run --split tune` first")
    n_frames = len(frames("tune"))
    if df.frame_id.nunique() != n_frames:
        raise SystemExit(f"tune caches cover {df.frame_id.nunique()} of {n_frames} tune frames; finish the tune run first")
    cover = df[(df.rule == OBJ_RULE) & (df.k == OBJ_K)].groupby("config").frame_id.nunique()
    cfgs = [c for c in CONFIGS if c in cover.index and cover[c] == n_frames]
    missing = sorted(set(CONFIGS) - set(cfgs))
    if BASELINE not in cfgs:
        raise SystemExit(f"baseline {BASELINE} incomplete on tune")
    if missing:
        log(f"configs not complete on all {n_frames} tune frames (ignored): {missing}")
    P = per_frame_points(df)
    groups = df.drop_duplicates("frame_id").set_index("frame_id").group
    order = sorted(cfgs, key=lambda c: -CONFIGS[c]["crop_margin"])     # ties -> larger margin (closer to the serve)
    gbest = pick_global(P, order)
    safe = pick_safe(P, order, gbest)
    sched = pick_schedule(P, groups, order)
    cv_g, cv_s = cv_compare(P, groups, order)
    use_sched = cv_s - cv_g > SCHEDULE_MIN_GAIN and len(set(sched.values())) > 1
    tune = {c: dict(zip(("points", "gt8"), objective(df[df.config == c]))) for c in cfgs}
    by_group = {g: {c: float(P.loc[groups.index[groups == g], c].mean()) for c in cfgs} for g in GROUP_ORDER if (groups == g).any()}
    frozen = dict(matcher=matcher, objective=f"mean points, {OBJ_RULE}, H_heldout@{OBJ_K} + I_heldout@{OBJ_K}",
                  tune_frames=int(n_frames), configs={c: CONFIGS[c] for c in cfgs}, baseline=BASELINE,
                  global_best=gbest, variants=dict(baseline=BASELINE, safe=safe, best=gbest), safe_tol=SAFE_TOL,
                  schedule=sched, use_schedule=bool(use_sched),
                  cv=dict(global_points=cv_g, schedule_points=cv_s, min_gain=SCHEDULE_MIN_GAIN, folds=5),
                  tune_points=tune, tune_points_by_group=by_group,
                  group_of_band=GROUPS, created=time.strftime("%Y-%m-%d %H:%M:%S"))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(frozen, f, indent=1)
    log(f"safe {safe} ({tune[safe]['points']:.3f}); global best {gbest} ({tune[gbest]['points']:.3f} vs baseline {tune[BASELINE]['points']:.3f}); schedule {sched}; "
        f"CV global {cv_g:.3f} vs schedule {cv_s:.3f} -> use_schedule={use_sched}; wrote {path}")
    return frozen


def load_frozen(matcher):
    path = frozen_path(matcher)
    if not os.path.exists(path):
        raise SystemExit(f"no {path}; run `margin_sweep.py select` on tune first")
    with open(path, "rb") as f:
        raw = f.read()
    fz = json.loads(raw)
    for key in ("matcher", "global_best", "schedule", "use_schedule", "configs", "baseline"):
        if key not in fz:
            raise SystemExit(f"{path}: missing {key}")
    if fz["matcher"] != matcher:
        raise SystemExit(f"{path} is for {fz['matcher']}, not {matcher}")
    return fz, hashlib.sha256(raw).hexdigest()


def test(matcher, force=False, log=print):
    """Baseline + frozen choice on the test split, once. -> results/margin_test_frames.csv, results/margin_test.csv."""
    import pandas as pd
    out = os.path.join(results_root(), "margin_test.csv")
    out_f = os.path.join(results_root(), "margin_test_frames.csv")
    if (os.path.exists(out) or os.path.exists(out_f)) and not force:
        raise SystemExit(f"{out} exists; the test split is scored once (pass --force to redo it on purpose)")
    fz, sha = load_frozen(matcher)
    variants = fz.get("variants") or {"baseline": fz["baseline"], "best": fz["global_best"]}
    cfgs = sorted({*variants.values(), *(fz["schedule"].values() if fz["use_schedule"] else ())})
    over = {c: fz["configs"][c] for c in cfgs}
    run_configs("test", matcher, cfgs, overrides_of=lambda c: over[c], log=log)
    ids = [ctx["frame_id"] for ctx, _ in frames("test")]
    missing = [(c, f) for c in cfgs for f in ids if not os.path.exists(cache_file("test", matcher, c, f))]
    if missing:
        raise SystemExit(f"{len(missing)} test frame-configs missing (e.g. {missing[:3]}); rerun `test` to resume, "
                         "nothing written")
    df = pd.DataFrame(score("test", matcher, cfgs, expect=over))
    rows = [df[df.config == c].assign(variant=v) for v, c in variants.items()]   # baseline / safe / best
    if fz["use_schedule"]:
        want = df.group.map(fz["schedule"]).fillna(fz["global_best"])
        rows.append(df[df.config == want].assign(variant="schedule"))
    frames_df = pd.concat(rows, ignore_index=True).assign(frozen_sha=sha)
    frozen_variant = "schedule" if fz["use_schedule"] else "best"
    frames_df["frozen_choice"] = frames_df.variant == frozen_variant    # the only row to headline (no picking on test)
    frames_df.to_csv(out_f, index=False)
    agg = aggregate(frames_df, ["variant", "coarse", "k", "rule"])
    agg["frozen_choice"] = agg.variant == frozen_variant
    agg.assign(frozen_sha=sha).to_csv(out, index=False)
    log(f"wrote {out_f} and {out}")
    return agg


def aggregate(df, keys):
    g = df.groupby(keys)
    return g.apply(lambda d: __import__("pandas").Series({
        "frames": d.frame_id.nunique(), "mean_points": d.points.mean(), "answered": d.answered.mean(),
        "correct_tile": (d.answered & d.chosen_hit).mean(), "le_1sigma": (d.err_sigma <= 1).mean(),
        "le_4sigma": (d.err_sigma <= 4).mean(), "gt_8sigma": (d.err_sigma > 8).mean(),
        "truth_accepted": d.truth_accepted.mean(), "truth_inliers_med": d.truth_inliers[d.truth_in_list].median(),
        "ms_per_cand": d.t_ms_per_cand.mean()}), include_groups=False).reset_index()


# ---- renderer check ------------------------------------------------------------------------------------------------

def rendercheck(split, matcher, cfg, n=40, log=print):
    """Same config with the exact renderer (s0) and the mosaic one (s4_512) on the first n frames; per candidate deltas."""
    import pandas as pd
    if split != "tune":
        raise SystemExit("rendercheck runs on tune frames only")
    for impl in ("s0", "s4_512"):
        run_configs(split, matcher, [cfg], limit=n, render_impl=impl, tag=lambda c, i=impl: f"rc_{i}_{c}", log=log)
    rows = []
    for ctx, L in frames(split, n):
        a = cache_file(split, matcher, f"rc_s0_{cfg}", ctx["frame_id"])
        b = cache_file(split, matcher, f"rc_s4_512_{cfg}", ctx["frame_id"])
        if not (os.path.exists(a) and os.path.exists(b)):
            continue
        A, B = load_npz(a), load_npz(b)
        from cre.vendor import geo as vgeo
        d = vgeo.haversine_m(A["est_lat"], A["est_lon"], B["est_lat"], B["est_lon"])   # elementwise; NaN if no estimate
        for j in range(len(A["rows"])):
            rows.append({"frame_id": ctx["frame_id"], "row": int(A["rows"][j]), "hit": bool(L["hit"][A["rows"][j]]),
                         "inl_s0": int(A["inliers"][j]), "inl_s4": int(B["inliers"][j]),
                         "acc_s0": bool(A["accepted"][j]), "acc_s4": bool(B["accepted"][j]), "est_diff_m": float(d[j]),
                         "render_ms_s0": float(A["t_render_ms"][j]), "render_ms_s4": float(B["t_render_ms"][j])})
    df = pd.DataFrame(rows)
    path = os.path.join(OUT, f"rendercheck_{split}_{matcher}_{cfg}.csv")
    df.to_csv(path, index=False)
    if len(df):
        flips = int((df.acc_s0 != df.acc_s4).sum())
        di = (df.inl_s4 - df.inl_s0).abs()
        log(f"rendercheck {cfg}: {df.frame_id.nunique()} frames, {len(df)} candidates; accept flips {flips}; "
            f"|d inliers| median {di.median():.0f} p90 {di.quantile(.9):.0f} max {di.max()}; truth-row |d inliers| median "
            f"{di[df.hit].median() if df.hit.any() else float('nan'):.0f}; est diff on both-accepted median "
            f"{df.est_diff_m[df.acc_s0 & df.acc_s4].median():.2f} m; render ms s0 {df.render_ms_s0.mean():.1f} vs s4 "
            f"{df.render_ms_s4.mean():.1f}; wrote {path}")
    return df


# ---- CLI -----------------------------------------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "select", "test", "rendercheck", "score"])
    ap.add_argument("--split", default="tune", choices=["tune", "test"])
    ap.add_argument("--matcher", default="minimalg2048")
    ap.add_argument("--configs", default="all", help="comma list of CONFIGS names, or 'all' / 'A' (margin grid only)")
    ap.add_argument("--config", default=None, help="rendercheck: config name (default: the frozen global best)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--frames", default=None, help="comma list of frame-id prefixes")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd in ("run", "rendercheck") and a.split == "test":
        raise SystemExit(f"`{a.cmd}` is tune only; the test split is run by `test` with the frozen choice")
    log = R.Log(os.path.join(OUT, "logs", f"{a.cmd}_{a.split}_{a.matcher}.log"))
    if a.cmd == "run":
        cfgs = list(CONFIGS) if a.configs == "all" else (
            [f"m{m:.2f}" for m in MARGINS] if a.configs == "A" else a.configs.split(","))
        bad = [c for c in cfgs if c not in CONFIGS]
        if bad:
            raise SystemExit(f"unknown configs {bad}; one of {list(CONFIGS)}")
        cfgs.sort(key=lambda c: (c != BASELINE, c))           # baseline first
        run_configs(a.split, a.matcher, cfgs, a.limit, a.frames.split(",") if a.frames else None, log=log)
    elif a.cmd == "select":
        select(a.matcher, a.force, log)
    elif a.cmd == "test":
        test(a.matcher, a.force, log)
    elif a.cmd == "rendercheck":
        cfg = a.config or load_frozen(a.matcher)[0]["global_best"]
        rendercheck(a.split, a.matcher, cfg, a.n, log)
    elif a.cmd == "score":
        path = write_rows(os.path.join(OUT, f"{a.split}_{a.matcher}_frames.csv"), score(a.split, a.matcher))
        p2 = write_rows(os.path.join(OUT, f"{a.split}_{a.matcher}_truth_offsets.csv"), truth_offsets(a.split, a.matcher))
        log(f"wrote {path} and {p2}")


if __name__ == "__main__":
    main()
