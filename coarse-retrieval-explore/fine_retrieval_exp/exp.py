#!/usr/bin/env python3
"""Accuracy experiment for the FIXES.md candidates and the trained matchers, on the fine-retrieval-ablation harness.

This file adds arms to ../fine-retrieval-ablation/ablate.py and reuses everything else unchanged except the frame
split: H_heldout + I_heldout @32, first_accepted, the renderer, MAGSAC, acceptance gates, the per-frame
caches, the stage funnel, `select` (tune only -> frozen/*.json with sha256) and `test` (frozen choices, once).
Results and frozen choices go to THIS folder (results/, frozen/), not the ablation's.

Split: the ablation's own 180 tune / 320 test frames (same coarse lists), so every number here is comparable with
fine-retrieval-ablation's results on the same frames (e.g. DISK x1.5 at m0.05_g0.50: 5.45 test points).

  python exp.py arms                                                   list arms (A0 + the ones below) and settings
  python exp.py gate   --arms F_disk,M_disk --margin m0.20_g0.50       true-tile funnel only (fast): descriptor-NN
                                                                       precision / repeatability / GT matches, val
  python exp.py run    --split tune --arms A0,F_disk --margins m0.20_g0.50,m0.10_g0.50
  python exp.py select --arm F_disk --margin m0.20_g0.50              (A0 first: it is the production_tuned reference)
  python exp.py test   --arm F_disk --margin m0.10                    320 test frames, once
  python exp.py report [--split tune]

Arms (each: extractor + LightGlue weights; settings grid identical for every arm, see SETTINGS):
  F_<f>          official <f> + official <f>-LightGlue                        (FIXES.md 9.1 item 1 for f = disk)
  M_<f>_lg       official <f> + LightGlue retrained on our pairs               (stage 2 only = literal MINIMA recipe)
  M_<f>          stage-1 descriptor (adapter) + LightGlue retrained on it      (the two-stage fix, FIXES.md 9.2)
  M_<f>_full     stage-1 descriptor (full + detector distillation) + retrained LightGlue
  for f in disk, aliked; SIFT has no learnable descriptor: F_sift and M_sift_lg only.
Checkpoints are looked up under runs/ by the names train.py gives them (override the folder with FRE_RUNS).
"""
from __future__ import annotations

import contextlib
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from fre import paths  # noqa: E402

paths.setup()

import ablate as A  # noqa: E402   (../fine-retrieval-ablation/ablate.py)

RUNS = os.environ.get("FRE_RUNS", os.path.join(HERE, "runs"))
ABL_OUT = A.OUT                                       # the ablation's own results (T7_disk caches: parity reference)
A.OUT = os.path.join(HERE, "results")
A.FROZEN = os.path.join(HERE, "frozen")
A.THRESHOLDS = (8, 12, 15, 20, 25, 30, 40, 60, 80, 100, 120, 150, 180, 220, 260)
_orig_score = A.score


def score(split, arm, margin, settings=None, thresholds=None, frames=None):
    return _orig_score(split, arm, margin, settings=settings,
                       thresholds=A.THRESHOLDS if thresholds is None else thresholds, frames=frames)


A.score = score

import margin_sweep as MS  # noqa: E402

# FIXES.md 9.1.1 grid, query at x1.0 (g_m = drone GSD) for every arm, base and trained alike:
#   s0 2048 kp, LightGlue adaptive on (cvg default)  -> arm_default at 30 inliers, and select's reference setting
#   s1 1024 kp (Jetson latency)   s2 4096 kp   s3 adaptive off (depth / width confidence -1)
#   s4 the ablation's T7_disk geometry (x1.5, 2048 kp, adaptive on): parity with its caches, not part of the sweep
SETTINGS = [A.St(ov={"match_upsample": 1.0}, kw={"adaptive": True, "max_kp": 2048}),
            A.St(ov={"match_upsample": 1.0}, kw={"adaptive": True, "max_kp": 1024}),
            A.St(ov={"match_upsample": 1.0}, kw={"adaptive": True, "max_kp": 4096}),
            A.St(ov={"match_upsample": 1.0}, kw={"adaptive": False, "max_kp": 2048}),
            A.St(ov={"match_upsample": 1.5}, kw={"adaptive": True, "max_kp": 2048})]
SWEEP_SETTINGS = (0, 1, 2, 3)


def _ck(*parts, name="best.pt"):
    return os.path.join(RUNS, *parts, name)


def _lg_ck(*parts):
    return _ck(*parts, name=os.environ.get("FRE_LG_CKPT") or "best.pt")


def _settings_with(**extra_kw):
    return [A.St(ov=st["ov"], kw={**st["kw"], **extra_kw}, x=st["x"]) for st in SETTINGS]


DIAG_ARMS = {
    "F_disk_subpx": (
        {"subpixel": True},
        ("official disk + official LightGlue with parabolic sub-pixel refinement (no training)",
         "F_disk with 3x3 parabolic sub-pixel peak refinement on DISK's detection heatmap and bilinear descriptor "
         "sampling at the refined coordinates; query x1.0, same s0-s4 grid.",
         "DISK weights, LightGlue weights, detector threshold, crop, query, MAGSAC 3 px, acceptance gates.",
         "Does removing DISK's integer-pixel quantisation error improve true-tile GT precision and points?",
         "Compare gate funnel and tune points directly against F_disk at the same margin and setting."),
    ),
    "F_disk_notr": (
        {"det_thr": -1e9, "subpixel": True},
        ("official disk + official LightGlue without >0.0 score cut + sub-pixel refinement (no training)",
         "F_disk with detection score_threshold=-1e9 (top-N local maxima without >0.0 cut) plus parabolic sub-pixel "
         "refinement; query x1.0, same s0-s4 grid.",
         "DISK weights, LightGlue weights, crop, query, MAGSAC 3 px, acceptance gates.",
         "Does removing DISK's >0.0 score cut recover keypoints and matches on low-contrast >=1200 m frames?",
         "Compare gate n_kp0/rep6/inl_gt12 and >=1200 m tune points against F_disk and F_disk_subpx."),
    ),
    "F_disk_fp16": (
        {"fp16": True},
        ("official disk + official LightGlue in fp16 autocast (no training)",
         "F_disk with fp16 CUDA autocast for DISK dense extraction and LightGlue (mp=True); query x1.0, same s0-s4 grid.",
         "DISK weights, LightGlue weights, detector threshold, crop, query, MAGSAC 3 px, acceptance gates.",
         "Does fp16 inference speed up DISK+LightGlue without losing accuracy vs fp32 F_disk?",
         "Compare gate funnel, tune points, and latency (ms/cand) against F_disk at the same margin and setting."),
    ),
}


def arm_spec():
    """arm -> (extractor ('disk' = official, or a checkpoint path), lg ('official' or a checkpoint path), feature)."""
    s = {}
    for f in ("disk", "aliked", "sift"):
        s[f"F_{f}"] = (f, "official", f)
        s[f"M_{f}_lg"] = (f, _lg_ck(f"lg_{f}_official"), f)
    for f in ("disk", "aliked"):
        for mode, suf in (("adapter", ""), ("full", "_full")):
            s[f"M_{f}{suf}"] = (_ck(f"desc_{f}_{mode}"), _lg_ck(f"lg_{f}_desc_{f}_{mode}"), f)
            s[f"S1_{f}{suf}"] = (_ck(f"desc_{f}_{mode}"), "official", f)     # gate 1a only (descriptor metrics)
    for p in ("p67", "p33"):
        s[f"M_disk_{p}"] = (_ck("desc_disk_adapter", name=f"ckpt_{p}.pt"), _lg_ck(f"lg_disk_pilot_{p}"), "disk")
    s["M_disk_lg_v2"] = ("disk", _lg_ck("lg_disk_official_v2"), "disk")
    s["M_disk_p67_v2"] = (_ck("desc_disk_adapter", name="ckpt_p67.pt"), _lg_ck("lg_disk_p67_v2"), "disk")
    for arm in DIAG_ARMS:
        s[arm] = ("disk", "official", "disk")
    return s


SPEC = arm_spec()
DOCS = {
    "F": ("official {f} + official LightGlue (no training)",
          "SuperPoint + MINIMA-LG -> official {f} + cvg's {f}-LightGlue; query x1.0; settings s0 2048 kp, s1 1024, "
          "s2 4096, s3 LightGlue adaptive off (s4 = x1.5 parity with the ablation's T7 arm).",
          "Frames, candidates, renderer, crop margin (run argument), MAGSAC 3 px, acceptance gates.",
          "FIXES.md 9.1 item 1: which (margin, upsample, adaptive, kp) combination to freeze for {f}-LG?",
          "best - production_tuned at the same margin; arm_default = s0 at 30 inliers."),
    "M_lg": ("official {f} + LightGlue retrained on Cartosat cross-modal pairs",
             "LightGlue weights only: official {f}-LightGlue -> fine-tuned on synthetic thermal <-> optical Cartosat "
             "pairs (train.py lg --extractor official). Descriptor untouched: the MINIMA recipe.",
             "Extractor, crop, query, RANSAC, acceptance.",
             "Does retraining the matcher alone help (it did not for SuperPoint: MINIMA vs official tied at m0.05)?",
             "Compare with F_{f} at the same margin and settings."),
    "S1": ("{f} stage-1 descriptor ({mode}) + the official {f}-LightGlue (gate 1a only)",
           "Descriptor fine-tuned (stage 1); LightGlue still the official one, trained for the old descriptor space.",
           "Detector, crop, query, RANSAC, acceptance.",
           "Did stage 1 raise descriptor-NN precision on the true tile (funnel nnprec6)?",
           "Read nnprec6 / rep6 only: matches and points are meaningless here (LightGlue was not retrained)."),
    "M": ("{f} with a cross-modal descriptor ({mode}) + LightGlue retrained on it",
          "Stage 1: {f} descriptor fine-tuned with InfoNCE on synthetic thermal <-> optical pairs, detector frozen "
          "({mode}); stage 2: LightGlue retrained on those descriptors.",
          "Detector (adapter mode exactly; full mode by distillation), crop, query, RANSAC, acceptance.",
          "Does fixing the descriptor (FIXES.md 9.2) raise answers on the true tile?",
          "Gate first: funnel nnprec6 above F_{f}'s; then points vs F_{f} and M_{f}_lg."),
}


def register():
    global SPEC
    SPEC = arm_spec()
    for arm, (ext, lg, f) in SPEC.items():
        inner = f"fre|{f}|{ext}|{lg}"
        if arm in DIAG_ARMS:
            extra_kw, doc = DIAG_ARMS[arm]
            sets = _settings_with(**extra_kw)
            desc = f"extractor {ext}, LG {lg} ({', '.join(f'{k}={v}' for k, v in extra_kw.items())})"
            A.ARMS[arm] = (inner, sets, desc)
            A.ARM_DOCS[arm] = doc
            continue
        is_v2_subpx = arm in ("M_disk_lg_v2", "M_disk_p67_v2")
        sets = _settings_with(subpixel=True) if is_v2_subpx else SETTINGS
        desc = (f"extractor {os.path.relpath(ext, HERE) if os.sep in ext else ext}, "
                f"LG {os.path.relpath(lg, HERE) if os.sep in lg else lg}")
        if is_v2_subpx:
            desc += " (subpixel=True)"
        A.ARMS[arm] = (inner, sets, desc)
        kind = "F" if arm.startswith("F_") else ("S1" if arm.startswith("S1_") else
                                                 ("M_lg" if (arm.endswith("_lg") or arm.endswith("_lg_v2")) else "M"))
        if arm.endswith("_full"):
            mode = "full + distillation"
        elif arm.endswith(("_p67", "_p33")):
            mode = f"adapter ({arm.rsplit('_', 1)[1]})"
        elif arm.endswith("_p67_v2"):
            mode = "adapter (p67, v2 subpixel)"
        else:
            mode = "adapter"
        A.ARM_DOCS[arm] = tuple(t.format(f=f, mode=mode) for t in DOCS[kind])
    keep = {"A0"} | set(SPEC)
    for k in [k for k in A.ARMS if k not in keep]:       # the ablation's own arms are not part of this experiment
        A.ARMS.pop(k)
        A.ARM_DOCS.pop(k, None)
    for k in [k for k in A.ARM_DOCS if k not in keep]:
        A.ARM_DOCS.pop(k, None)


# ---- inner matcher -------------------------------------------------------------------------------------------------

class FreLG:
    """Extractor (fre.feats) + LightGlue (official or retrained), interface of fine_match_candidates SPLGMatcher /
    ablation LGPkg: prepare_query(qimg, qmask) -> ms; match_crops(sats, smasks) -> list of dicts. kpdesc(img, mask)
    gives (keypoints, descriptors) numpy for the stage funnel (repeatability, descriptor-NN precision)."""

    def __init__(self, feature, extractor, lg, max_kp=2048, adaptive=True, filter_threshold=0.1, device="auto",
                 fp16=False, subpixel=False, det_thr=None, disk_weights="depth"):
        import torch
        from matchers import pick_device
        from fre import feats, lgtrain
        for p in (extractor, lg):
            if os.sep in p and not os.path.exists(p):
                raise FileNotFoundError(f"{p} missing: train it first (train.py), or drop this arm")
        self.device = pick_device(device)
        self.fp16 = bool(fp16)
        self.ext = feats.load(extractor if os.sep in extractor else feature, max_kp, self.device,
                              subpixel=subpixel, det_thr=det_thr, fp16=self.fp16, disk_weights=disk_weights)
        conf = {"filter_threshold": filter_threshold}
        if not adaptive:
            conf.update(depth_confidence=-1, width_confidence=-1)
        if self.fp16:
            conf["mp"] = True
        self.lg = lgtrain.make_lg(feature, None if lg == "official" else lg, self.device, **conf).eval()
        self.max_kp, self._q = int(max_kp), None
        self.keep_debug = False
        self._torch = torch

    def _sync(self):
        if self.device.type == "cuda":
            self._torch.cuda.synchronize(self.device)

    def _amp(self):
        if self.fp16 and self.device.type == "cuda":
            return self._torch.amp.autocast("cuda", dtype=self._torch.float16)
        return contextlib.nullcontext()

    def prepare_query(self, qimg, qmask):
        self._sync()
        t = time.perf_counter()
        self._q = self.ext.extract(qimg, qmask)
        self._sync()
        return (time.perf_counter() - t) * 1e3

    def match_crops(self, sats, smasks):
        torch = self._torch
        out = []
        for img, mask in zip(sats, smasks):
            self._sync()
            t = time.perf_counter()
            s = self.ext.extract(img, mask)
            self._sync()
            feat_ms = (time.perf_counter() - t) * 1e3
            t = time.perf_counter()
            q = self._q
            with torch.inference_mode(), self._amp():
                r = self.lg({"image0": q, "image1": s})
            mt = r["matches"][0]
            p0 = q["keypoints"][0][mt[:, 0]].cpu().numpy().astype(np.float64)
            p1 = s["keypoints"][0][mt[:, 1]].cpu().numpy().astype(np.float64)
            scores = r["scores"][0].cpu().numpy().astype(np.float32)
            self._sync()
            stop = r.get("stop", -1)
            out.append({"p0": p0, "p1": p1, "scores": scores,
                        "n_kp0": int(q["keypoints"].shape[1]), "n_kp1": int(s["keypoints"].shape[1]),
                        "lg_layers": int(stop), "parts_ms": {"feat": feat_ms, "match": (time.perf_counter() - t) * 1e3}})
        return out

    def kpdesc(self, img, mask):
        f = self.ext.extract(img, mask)
        return (f["keypoints"][0].cpu().numpy().astype(np.float64),
                f["descriptors"][0].float().cpu().numpy().astype(np.float64))


_orig_get_matcher = A.get_matcher
_orig_sp_features = A.sp_features
_CACHE = {}


def get_matcher(inner, kw):
    if not inner.startswith("fre|"):
        return _orig_get_matcher(inner, kw)
    import json
    key = (inner, json.dumps(kw, sort_keys=True))
    if key not in _CACHE:
        from matchers import pick_device
        _, f, ext, lg = inner.split("|")
        core = FreLG(f, ext, lg, **kw)
        m = A.FM.FeatureFineMatcher("minimalg2048", core, pick_device("auto"))   # name only picks MIN_INLIERS (30)
        m.name = inner
        _CACHE.clear()                                   # one model in memory at a time (arms run one after another)
        _CACHE[key] = m
    return _CACHE[key]


def sp_features(inner, img, mask):
    if hasattr(inner, "kpdesc"):
        return inner.kpdesc(img, mask)
    return _orig_sp_features(inner, img, mask)


class _Funnel(tuple):
    def __contains__(self, x):
        return str(x).startswith("fre|") or tuple.__contains__(self, x)


A.get_matcher = get_matcher
A.sp_features = sp_features
A.FUNNEL_INNERS = _Funnel(A.FUNNEL_INNERS)
register()


# ---- gate: true-tile funnel only -----------------------------------------------------------------------------------

def gate(arm_names, margin, setting=0, limit=None, log=print, out=None):
    """Stage funnel on the true-tile crop of every val frame (no candidate list, no points): the cheap check of
    FIXES.md 9.2 step 4 before any full run. -> results/gate_<margin>.csv (per frame) and printed medians."""
    import pandas as pd
    import torch
    from cre.vendor import geo as vgeo
    from cre.vendor import query as vquery
    import live
    import margin_sweep as MS
    import run as R
    mg = A.margins([margin])
    p = MS.paths()
    render = R.Renderer(p["processed_dir"], p["sat_dir"], "s0")
    render.begin_ms = 0.0                     # standalone use: no begin_frame() sets it
    rows = []
    for arm in arm_names:
        inner, sets, _ = A.ARMS[arm]
        st = sets[setting]
        m = get_matcher(inner, st["kw"])
        for ctx, L in MS.frames("tune", limit):
            mrows = MS.matched_rows(L)
            tr = A.truth_row(L, mrows)
            if tr is None:
                continue
            try:
                q = vquery.prepare(ctx["meta"], ctx["image_path"])
                with live.patched(A.arm_patches(m, st, mg[margin])), torch.inference_mode():
                    m.prepare_query(ctx, q)
                    g = m.geo
                    qimg, qmask = A.geometry.resize_query(q["image"], q["valid"], g["rw"], g["rh"])
                    tl, tn = vgeo.local_to_latlon(L["pos"][tr, 0], L["pos"][tr, 1], ctx["lat_sc"], ctx["lon_sc"])
                    c = render(float(tl), float(tn), m.render_spec)
                    if c.img is None:
                        continue
                    f = A.funnel_pair(m, inner, qimg, qmask, c, L["lat_gt"], L["lon_gt"])
            except Exception as e:                                  # noqa: BLE001
                log(f"{ctx['frame_id']} {arm}: FAILED {e!r}")
                continue
            rows.append({"arm": arm, "setting": setting, "frame_id": ctx["frame_id"], "group": MS.GROUPS[L["band"]],
                         **f})
        log(f"gate {arm}: {sum(r['arm'] == arm for r in rows)} frames")
    df = pd.DataFrame(rows)
    os.makedirs(A.OUT, exist_ok=True)
    out = out or os.path.join(A.OUT, f"gate_{margin}_s{setting}.csv")
    df.to_csv(out, index=False)
    cols = [c for c in ("n_kp0", "n_kp1", "rep6", "rep6_chance", "nnprec6", "n_match", "match_gt12", "n_inl", "inl_gt12")
            if c in df.columns]
    if len(df):
        med = df.groupby("arm")[cols].median()
        med["accept_like"] = df.assign(ok=df.inl_gt12 >= 30).groupby("arm").ok.mean()
        log("\n" + med.round(3).to_string())
    log(f"wrote {out}")
    return df


def parity(n=10, margin="m0.05_g0.50", log=print):
    """F_disk s4 (x1.5, 2048 kp, adaptive on) vs the ablation's T7_disk s0 caches on the first n tune frames: same
    candidates accepted, inliers within +-5. Run `exp.py run --split tune --arms F_disk --settings 4 --margins
    m0.05_g0.50 --limit n` first."""
    flips, dmax, cmp_ = 0, 0, 0
    for ctx, _ in MS.frames("tune", n):
        a = A.cache_file("tune", "F_disk", margin, 4, ctx["frame_id"])
        b = os.path.join(ABL_OUT, "tune", "T7_disk", margin, "s0", f"{ctx['frame_id']}.npz")
        if not (os.path.exists(a) and os.path.exists(b)):
            log(f"{ctx['frame_id']}: missing {a if not os.path.exists(a) else b}")
            continue
        Za, Zb = MS.load_npz(a), MS.load_npz(b)
        ia = {int(r): i for i, r in enumerate(Za["rows"])}
        for j, r in enumerate(Zb["rows"]):
            i = ia.get(int(r))
            if i is None:
                continue
            cmp_ += 1
            flips += int(bool(Za["accepted"][i]) != bool(Zb["accepted"][j]))
            dmax = max(dmax, abs(int(Za["inliers"][i]) - int(Zb["inliers"][j])))
    ok = cmp_ > 0 and flips == 0 and dmax <= 5
    log(f"parity F_disk s4 vs ablation T7_disk ({margin}): {cmp_} candidates, {flips} acceptance flips, "
        f"max |d inliers| {dmax} -> {'OK' if ok else 'CHECK'}")
    return ok


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "parity-fre":
        ok = parity(int(argv[1]) if len(argv) > 1 else 10, log=A.Log("parity_fre"))
        raise SystemExit(0 if ok else 3)
    if argv and argv[0] == "gate":
        import argparse
        ap = argparse.ArgumentParser()
        ap.add_argument("cmd")
        ap.add_argument("--arms", required=True)
        ap.add_argument("--margin", default="m0.20_g0.50")
        ap.add_argument("--setting", type=int, default=0)
        ap.add_argument("--limit", type=int)
        a = ap.parse_args(argv)
        gate(a.arms.split(","), a.margin, a.setting, a.limit, A.Log(f"gate_{a.margin}"))
        return
    A.main(argv)


if __name__ == "__main__":
    main()
