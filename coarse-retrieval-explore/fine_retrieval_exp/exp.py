#!/usr/bin/env python3
"""Accuracy experiment for the FIXES.md candidates and the trained matchers, on the fine-retrieval-ablation harness.

This file adds arms to ../fine-retrieval-ablation/ablate.py and reuses everything else unchanged except the frame
split: H_heldout + I_heldout @32, first_accepted, the renderer, MAGSAC, acceptance gates, the per-frame
caches, the stage funnel, `select` (tune only -> frozen/*.json with sha256) and `test` (frozen choices, once).
Results and frozen choices go to THIS folder (results/, frozen/), not the ablation's.

Split: the 500 d1 frames are re-split 100 val / 400 test (splits/*.txt, stratified by altitude band, fre.sites). The
harness's split names are kept internally: "tune" = the 100 val frames (results/tune/, select), "test" = the 400
test frames (results/test/, scored once).

  python exp.py arms                                                   list arms (A0 + the ones below) and settings
  python exp.py gate   --arms F_disk,M_disk --margin m0.20_g0.50       true-tile funnel only (fast): descriptor-NN
                                                                       precision / repeatability / GT matches, val
  python exp.py run    --split tune --arms A0,F_disk --margins m0.20_g0.50,m0.10_g0.50
  python exp.py select --arm F_disk --margin m0.20_g0.50              (A0 first: it is the production_tuned reference)
  python exp.py test   --arm F_disk --margin m0.20_g0.50              320 test frames, once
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
A.OUT = os.path.join(HERE, "results")
A.FROZEN = os.path.join(HERE, "frozen")

import margin_sweep as MS  # noqa: E402
from fre import sites  # noqa: E402

MS._orig_frames = MS.frames


def _frames(split, limit=None, frame_ids=None):
    """ablate's "tune" -> our 100 val frames, "test" -> our 400 test frames."""
    return sites.split_frames({"tune": "val", "test": "test"}[split], limit, frame_ids)


MS.frames = _frames

# query upsample x {1.0 (FIXES pick), 1.5 (production)} x LightGlue adaptive {off (FIXES pick), on} x max kp {2048, 4096}
# setting 0 = the FIXES.md 8.2 candidate (x1.0, adaptive off, 2048) -> it is each arm's arm_default at 30 inliers
SETTINGS = [A.St(ov={"match_upsample": up}, kw={"adaptive": ad, "max_kp": kp})
            for up in (1.0, 1.5) for ad in (False, True) for kp in (2048, 4096)]


def _ck(*parts):
    return os.path.join(RUNS, *parts, "best.pt")


def arm_spec():
    """arm -> (extractor ('disk' = official, or a checkpoint path), lg ('official' or a checkpoint path), feature)."""
    s = {}
    for f in ("disk", "aliked", "sift"):
        s[f"F_{f}"] = (f, "official", f)
        s[f"M_{f}_lg"] = (f, _ck(f"lg_{f}_official"), f)
    for f in ("disk", "aliked"):
        for mode, suf in (("adapter", ""), ("full", "_full")):
            s[f"M_{f}{suf}"] = (_ck(f"desc_{f}_{mode}"), _ck(f"lg_{f}_desc_{f}_{mode}"), f)
    return s


SPEC = arm_spec()
DOCS = {
    "F": ("official {f} + official LightGlue (no training)",
          "SuperPoint + MINIMA-LG -> official {f} + cvg's {f}-LightGlue; settings grid: query x1.0/x1.5, adaptive "
          "off/on, 2048/4096 kp.",
          "Frames, candidates, renderer, crop margin (run argument), MAGSAC 3 px, acceptance gates.",
          "FIXES.md 9.1 item 1: which (margin, upsample, adaptive, kp) combination to freeze for {f}-LG?",
          "best - production_tuned at the same margin; arm_default is the FIXES.md 8.2 candidate at 30 inliers."),
    "M_lg": ("official {f} + LightGlue retrained on Cartosat cross-modal pairs",
             "LightGlue weights only: official {f}-LightGlue -> fine-tuned on synthetic thermal <-> optical Cartosat "
             "pairs (train.py lg --extractor official). Descriptor untouched: the MINIMA recipe.",
             "Extractor, crop, query, RANSAC, acceptance.",
             "Does retraining the matcher alone help (it did not for SuperPoint: MINIMA vs official tied at m0.05)?",
             "Compare with F_{f} at the same margin and settings."),
    "M": ("{f} with a cross-modal descriptor ({mode}) + LightGlue retrained on it",
          "Stage 1: {f} descriptor fine-tuned with InfoNCE on synthetic thermal <-> optical pairs, detector frozen "
          "({mode}); stage 2: LightGlue retrained on those descriptors.",
          "Detector (adapter mode exactly; full mode by distillation), crop, query, RANSAC, acceptance.",
          "Does fixing the descriptor (FIXES.md 9.2) raise answers on the true tile?",
          "Gate first: funnel nnprec6 above F_{f}'s; then points vs F_{f} and M_{f}_lg."),
}


def register():
    for arm, (ext, lg, f) in SPEC.items():
        inner = f"fre|{f}|{ext}|{lg}"
        A.ARMS[arm] = (inner, SETTINGS, f"extractor {os.path.relpath(ext, HERE) if os.sep in ext else ext}, "
                                         f"LG {os.path.relpath(lg, HERE) if os.sep in lg else lg}")
        kind = "F" if arm.startswith("F_") else ("M_lg" if arm.endswith("_lg") else "M")
        mode = "full + distillation" if arm.endswith("_full") else "adapter"
        A.ARM_DOCS[arm] = tuple(t.format(f=f, mode=mode) for t in DOCS[kind])
    keep = {"A0"} | set(SPEC)
    for k in [k for k in A.ARMS if k not in keep]:       # the ablation's own arms are not part of this experiment
        A.ARMS.pop(k)


# ---- inner matcher -------------------------------------------------------------------------------------------------

class FreLG:
    """Extractor (fre.feats) + LightGlue (official or retrained), interface of fine_match_candidates SPLGMatcher /
    ablation LGPkg: prepare_query(qimg, qmask) -> ms; match_crops(sats, smasks) -> list of dicts. kpdesc(img, mask)
    gives (keypoints, descriptors) numpy for the stage funnel (repeatability, descriptor-NN precision)."""

    def __init__(self, feature, extractor, lg, max_kp=2048, adaptive=True, filter_threshold=0.1, device="auto"):
        import torch
        from matchers import pick_device
        from fre import feats, lgtrain
        for p in (extractor, lg):
            if os.sep in p and not os.path.exists(p):
                raise FileNotFoundError(f"{p} missing: train it first (train.py), or drop this arm")
        self.device = pick_device(device)
        self.ext = feats.load(extractor if os.sep in extractor else feature, max_kp, self.device)
        conf = {"filter_threshold": filter_threshold}
        if not adaptive:
            conf.update(depth_confidence=-1, width_confidence=-1)
        self.lg = lgtrain.make_lg(feature, None if lg == "official" else lg, self.device, **conf).eval()
        self.max_kp, self._q = int(max_kp), None
        self.keep_debug = False
        self._torch = torch

    def _sync(self):
        if self.device.type == "cuda":
            self._torch.cuda.synchronize(self.device)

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
            with torch.inference_mode():
                r = self.lg({"image0": q, "image1": s})
            mt = r["matches"][0]
            p0 = q["keypoints"][0][mt[:, 0]].cpu().numpy().astype(np.float64)
            p1 = s["keypoints"][0][mt[:, 1]].cpu().numpy().astype(np.float64)
            self._sync()
            stop = r.get("stop", -1)
            out.append({"p0": p0, "p1": p1, "n_kp0": int(q["keypoints"].shape[1]), "n_kp1": int(s["keypoints"].shape[1]),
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

def gate(arm_names, margin, setting=0, limit=None, log=print):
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
    out = os.path.join(A.OUT, f"gate_{margin}_s{setting}.csv")
    df.to_csv(out, index=False)
    cols = [c for c in ("n_kp0", "n_kp1", "rep6", "rep6_chance", "nnprec6", "n_match", "match_gt12", "n_inl", "inl_gt12")
            if c in df.columns]
    if len(df):
        med = df.groupby("arm")[cols].median()
        med["accept_like"] = df.assign(ok=df.inl_gt12 >= 30).groupby("arm").ok.mean()
        log("\n" + med.round(3).to_string())
    log(f"wrote {out}")
    return df


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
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
