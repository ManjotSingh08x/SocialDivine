#!/usr/bin/env python3
"""FIXES.md 9.1 sweep driver for one DISK-LG arm (base `F_disk`, or a trained `M_disk` / `M_disk_lg`): the same steps,
the same pre-declared rules, for every arm. Every step resumes (caches / frozen files are skipped) and writes its
decision to frozen/sweep_<arm>.json, so the whole sweep can be rerun after a runtime death.

  python sweep.py all --arm F_disk          steps 1-6 below, in order
  python sweep.py <step> --arm F_disk       one step: settings | margins | choose | refs | extras | test

  1 settings  tune, margin m0.10, settings s0-s3 (query x1.0): 2048 kp / 1024 kp / 4096 kp / LightGlue adaptive off;
              select; S = the best variant's setting, but s1 (1024 kp, cheaper on the Jetson) when its best tune
              points are within SAFE_TOL of the best
  2 margins   tune, margins m0.05 m0.10 m0.15 m0.20 m0.30 x settings {0, S}; select per margin; per-band chart
  3 choose    best = highest tune points over margins; safe = largest margin within SAFE_TOL of best; guards on tune:
              "nadir outside crop" (truth_fail_only_inside) <= 2 %, wrong (> 8 sigma) <= 0.5 %; the chosen margin =
              safe if it passes the guards, else best, else the next-best margin that passes
  4 refs      at the chosen margin: A0 (production, for test's production_tuned reference) and F_aliked (fallback)
              run + select on tune
  5 extras    tune only: scale-gate sweep (offline), refinement on / off, fallback chain -> decisions
  6 test      the 320 test frames, once: the arm (+ F_aliked if the fallback was chosen) at the chosen margin; then
              refinement / fallback on test only if chosen on tune; paired bootstrap vs DISK x1.5 (ablation) and
              production

Parallelism: run / select jobs go through a pool of WORKERS subprocesses, each capped at THREADS CPU threads
(env; run_colab.sh sizes them from the hardware). Everything is scored with the harness's objective (first_accepted,
k = 32, mean over H_heldout / I_heldout).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import exp  # noqa: E402

A, MS = exp.A, exp.MS
SC = MS.SC
PY = sys.executable
STEP1_MARGIN = "m0.10"
SWEEP_MARGINS = ("m0.05", "m0.10", "m0.15", "m0.20", "m0.30")
GUARD_INSIDE, GUARD_WRONG = 0.02, 0.005
SCALE_GATES = {"prod": None, "0.6-1.6": (0.6, 1.6), "0.5-2.0": (0.5, 2.0)}
FALLBACK_ARM = "F_aliked"
ABL_DISK_X15 = os.path.join(exp.ABL_OUT, "test_T7_disk_m0.05_g0.50_frames.csv")   # DISK x1.5 test (5.45)


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} [sweep] {msg}"
    print(line, flush=True)
    os.makedirs(os.path.join(A.OUT, "logs"), exist_ok=True)
    with open(os.path.join(A.OUT, "logs", "sweep.log"), "a") as f:
        f.write(line + "\n")


def state_path(arm):
    return os.path.join(A.FROZEN, f"sweep_{arm}.json")


def state(arm):
    p = state_path(arm)
    return json.load(open(p)) if os.path.exists(p) else {"arm": arm}


def save_state(arm, **kw):
    s = {**state(arm), **kw, "updated": time.strftime("%Y-%m-%dT%H:%M:%S")}
    os.makedirs(A.FROZEN, exist_ok=True)
    json.dump(s, open(state_path(arm) + ".tmp", "w"), indent=1, default=str)
    os.replace(state_path(arm) + ".tmp", state_path(arm))
    return s


# ---- job pool ------------------------------------------------------------------------------------------------------

def pool(cmds, workers=None):
    """Run shell-free commands (lists) in parallel; each capped at THREADS CPU threads. Failures are logged."""
    workers = int(workers or os.environ.get("WORKERS", 3))
    th = os.environ.get("THREADS", "2")
    env = {**os.environ, "OMP_NUM_THREADS": th, "MKL_NUM_THREADS": th, "OPENBLAS_NUM_THREADS": th,
           "NUMEXPR_NUM_THREADS": th}

    def one(c):
        r = subprocess.run(c, cwd=HERE, env=env, capture_output=True, text=True)
        if r.returncode != 0:
            log(f"job failed ({r.returncode}): {' '.join(c)}\n{r.stderr[-1500:]}")
        return r.returncode

    if not cmds:
        return []
    log(f"pool: {len(cmds)} jobs on {workers} workers x {th} threads")
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(one, cmds))


def pool_strict(cmds, workers=None, what="jobs"):
    """pool(), but a failed job stops the step (so it is not marked done with partial results)."""
    codes = pool(cmds, workers)
    bad = [c for c, r in zip(cmds, codes) if r != 0]
    if bad:
        raise SystemExit(f"{what}: {len(bad)} job(s) failed, e.g. {' '.join(bad[0])}; step not marked done (rerun)")
    return codes


def run_cmd(arm, margin, setting, split="tune"):
    return [PY, "exp.py", "run", "--split", split, "--arms", arm, "--margins", margin, "--settings", str(setting)]


def select(arm, margin):
    if not os.path.exists(A.frozen_path(arm, margin)):
        pool([[PY, "exp.py", "select", "--arm", arm, "--margin", margin]], 1)
    return A.load_frozen(arm, margin)[0]


def best_points(fz):
    b = fz["variants"]["best"]
    return float(fz["tune_points"][b["cfg"]]), b


# ---- steps ---------------------------------------------------------------------------------------------------------

def step_settings(arm):
    pool([run_cmd(arm, STEP1_MARGIN, s) for s in exp.SWEEP_SETTINGS])
    fz = select(arm, STEP1_MARGIN)
    bp, b = best_points(fz)
    S = int(b["setting"])
    s1 = [v for c, v in fz["tune_points"].items() if c.startswith("s1_")]
    if S != 1 and s1 and max(s1) >= bp - A.SAFE_TOL:
        S = 1
    log(f"{arm} step 1: best {b['cfg']} {bp:.3f}; frozen setting S = s{S}")
    return save_state(arm, setting=S, step1={"best": b, "best_points": bp})


def step_margins(arm):
    S = state(arm)["setting"]
    sets = sorted({0, S})
    pool([run_cmd(arm, m, s) for m in SWEEP_MARGINS for s in sets])
    for m in SWEEP_MARGINS:
        select(arm, m)
    out = os.path.join(A.OUT, f"margin_bands_{arm}_tune_s{S}.png")
    try:                                     # in-process: plot_margin_bands reads ablate.OUT, which exp points here
        sys.path.insert(0, exp.paths.ABL)
        import plot_margin_bands as PMB
        S_ = PMB.summarise(PMB.from_ablation("tune", arm, S, 30))
        S_.round(4).to_csv(os.path.splitext(out)[0] + ".csv", index=False)
        PMB.plot(S_, f"{arm} (tune, s{S}, thr 30)", out)
    except Exception as e:                   # noqa: BLE001  (a chart must not stop the sweep)
        log(f"{arm}: margin chart failed: {e!r}")
    log(f"{arm} step 2: margins {SWEEP_MARGINS} x s{sets} done; chart {out}")
    return save_state(arm, margins_done=list(SWEEP_MARGINS))


def guards(arm, margin, setting, thr, scale_range=None, split="tune"):
    """Guard metrics at one (margin, setting, thr[, scale gate]): nadir-outside share and wrong share, plus points."""
    rows = []
    for ctx, L in MS.frames(split):
        p = A.cache_file(split, arm, margin, setting, ctx["frame_id"])
        if not os.path.exists(p):
            continue
        Z = A.with_gates(MS.load_npz(p), thr, scale_range)
        rows += [r for r in MS.score_frame(ctx, L, Z, f"s{setting}_t{thr}", arm)
                 if r["rule"] == MS.OBJ_RULE and r["k"] == MS.OBJ_K]
    import pandas as pd
    d = pd.DataFrame(rows)
    return {"points": float(d.points.mean()), "wrong": float((d.err_sigma > 8).mean()),
            "nadir_outside": float(d.truth_fail_only_inside.mean()), "answered": float(d.answered.mean()),
            "ms_per_cand": float(d.t_ms_per_cand.mean()) if "t_ms_per_cand" in d else float("nan"),
            "by_band": d.groupby("group").points.mean().round(3).to_dict()}


def step_choose(arm):
    rows = []
    for m in SWEEP_MARGINS:
        fz, _ = A.load_frozen(arm, m)
        bp, b = best_points(fz)
        g = guards(arm, m, b["setting"], b["thr"])
        rows.append({"margin": m, "points": bp, "setting": b["setting"], "thr": b["thr"], **g,
                     "ok": g["nadir_outside"] <= GUARD_INSIDE and g["wrong"] <= GUARD_WRONG})
    best = max(rows, key=lambda r: r["points"])
    within = [r for r in rows if r["points"] >= best["points"] - A.SAFE_TOL]
    safe = max(within, key=lambda r: float(r["margin"][1:]))
    order = [safe, best] + sorted(rows, key=lambda r: -r["points"])
    chosen = next((r for r in order if r["ok"]), None)
    if chosen is None:
        raise SystemExit(f"{arm}: no margin passes the guards {rows}")
    log(f"{arm} step 3: best {best['margin']} {best['points']:.3f}, safe {safe['margin']}; chosen {chosen['margin']} "
        f"(nadir outside {chosen['nadir_outside']:.3f}, wrong {chosen['wrong']:.4f})")
    return save_state(arm, margin_table=rows, best_margin=best["margin"], safe_margin=safe["margin"],
                      margin=chosen["margin"], margin_variant=chosen)


def step_refs(arm):
    m = state(arm)["margin"]
    S = state(arm)["setting"]
    jobs = []
    if not os.path.exists(A.frozen_path("A0", m)):
        jobs.append([PY, "exp.py", "run", "--split", "tune", "--arms", "A0", "--margins", m, "--settings", "0"])
    if FALLBACK_ARM != arm and not os.path.exists(A.frozen_path(FALLBACK_ARM, m)):
        jobs += [run_cmd(FALLBACK_ARM, m, s) for s in sorted({0, S})]
    pool(jobs)
    select("A0", m)
    if FALLBACK_ARM != arm:
        select(FALLBACK_ARM, m)
    log(f"{arm} step 4: references A0 / {FALLBACK_ARM} selected at {m}")
    return save_state(arm, refs_done=m)


def step_extras(arm):
    st = state(arm)
    m, v = st["margin"], st["margin_variant"]
    s, thr = int(v["setting"]), int(v["thr"])
    # scale gate (offline)
    sg = {k: guards(arm, m, s, thr, rng) for k, rng in SCALE_GATES.items()}
    base = sg["prod"]["points"]
    pick = "prod"
    for k, g in sg.items():
        if k != "prod" and g["wrong"] <= GUARD_WRONG and g["points"] >= sg[pick]["points"] + 0.10:
            pick = k
    # refinement
    rp = [PY, "refine.py", "run", "--split", "tune", "--arm", arm, "--margin", m, "--setting", str(s), "--thr", str(thr)]
    pool_strict([rp], 1, "refine (tune)")
    import refine
    _, rs = refine.score("tune", arm, m, s, thr, log=log)
    use_refine = bool(rs["delta"] >= 0.10 and rs["wrong_refined"] <= max(rs["wrong_base"], GUARD_WRONG))
    # fallback chain
    use_fb, fs = False, None
    if arm != FALLBACK_ARM:
        fz, _ = A.load_frozen(FALLBACK_ARM, m)
        fb = fz["variants"]["best"]
        import fallback
        _, fs = fallback.chain("tune", (arm, m, s, thr), (FALLBACK_ARM, m, int(fb["setting"]), int(fb["thr"])), log)
        use_fb = bool(fs["delta"] >= 0.10 and fs["wrong_chain"] <= GUARD_WRONG)
    fb_delta = "" if fs is None else f" ({fs['delta']:+.3f})"
    log(f"{arm} step 5: scale gate {pick} ({base:.3f} -> {sg[pick]['points']:.3f}); refinement "
        f"{'on' if use_refine else 'off'} ({rs['delta']:+.3f}); fallback {'on' if use_fb else 'off'}{fb_delta}")
    return save_state(arm, scale_gate={"pick": pick, "table": sg}, refine={"use": use_refine, "tune": rs},
                      fallback={"use": use_fb, "tune": fs})


def paired(a_csv, b_csv, va, vb, rng_seed=0, n=4000):
    """Paired bootstrap of mean points (frame = unit), objective rows only. -> dict."""
    import pandas as pd

    def per(p, v):
        d = pd.read_csv(p)
        d = d[(d.rule == MS.OBJ_RULE) & (d.k == MS.OBJ_K) & (d.variant == v)]
        return d.groupby("frame_id").points.mean()
    x, y = per(a_csv, va), per(b_csv, vb)
    j = x.index.intersection(y.index)
    dd = (x[j] - y[j]).values
    rng = np.random.default_rng(rng_seed)
    bs = [dd[rng.integers(0, len(dd), len(dd))].mean() for _ in range(n)]
    return {"n": int(len(dd)), "delta": round(float(dd.mean()), 3), "ci95": [round(float(np.percentile(bs, 2.5)), 3),
            round(float(np.percentile(bs, 97.5)), 3)], "gained": int((dd > 0).sum()), "lost": int((dd < 0).sum())}


def step_test(arm):
    st = state(arm)
    m, v = st["margin"], st["margin_variant"]
    s, thr = int(v["setting"]), int(v["thr"])
    use_refine = (st.get("refine") or {}).get("use") is True
    use_fb = (st.get("fallback") or {}).get("use") is True
    jobs = []
    for a in [arm] + ([FALLBACK_ARM] if use_fb else []):
        if not os.path.exists(os.path.join(A.OUT, f"test_{a}_{m}.csv")):
            jobs.append([PY, "exp.py", "test", "--arm", a, "--margin", m])
    pool_strict(jobs, what="test")
    out = {}
    f = os.path.join(A.OUT, f"test_{arm}_{m}_frames.csv")
    if not os.path.exists(f):
        raise SystemExit(f"{f} missing after the test run; step not marked done")
    if os.path.exists(f):
        var = "best" if (st["margin_variant"]["setting"], st["margin_variant"]["thr"]) == tuple(
            A.load_frozen(arm, m)[0]["variants"]["best"][k] for k in ("setting", "thr")) else "safe"
        out["vs_production"] = paired(f, f, var, "production")
        out["vs_production_tuned"] = paired(f, f, var, "production_tuned")
        if os.path.exists(ABL_DISK_X15):
            out["vs_disk_x15"] = paired(f, ABL_DISK_X15, var, "best")
        if arm != "F_disk":
            fst = state("F_disk")
            f_margin = fst.get("margin") or "m0.30"
            f_var = (fst.get("test") or {}).get("variant") or "best"
            base_csv = os.path.join(A.OUT, f"test_F_disk_{f_margin}_frames.csv")
            if os.path.exists(base_csv):
                out["vs_f_disk"] = paired(f, base_csv, var, f_var)
        out["variant"] = var
    pick = st.get("scale_gate", {}).get("pick", "prod")
    if pick != "prod":                       # chosen on tune; scored on the same test caches, offline
        out["scale_gate_test"] = {"gate": pick, "prod": guards(arm, m, s, thr, None, "test"),
                                  "chosen": guards(arm, m, s, thr, SCALE_GATES[pick], "test")}
    if use_refine:
        pool_strict([[PY, "refine.py", "run", "--split", "test", "--arm", arm, "--margin", m, "--setting", str(s),
                      "--thr", str(thr), "--allow-test"]], 1, "refine (test)")
        import refine
        out["refine_test"] = refine.score("test", arm, m, s, thr, log=log)[1]
    if use_fb:
        fz, _ = A.load_frozen(FALLBACK_ARM, m)
        fb = fz["variants"]["best"]
        import fallback
        out["fallback_test"] = fallback.chain("test", (arm, m, s, thr),
                                              (FALLBACK_ARM, m, int(fb["setting"]), int(fb["thr"])), log)[1]
    log(f"{arm} step 6 (test, once): {json.dumps(out)}")
    return save_state(arm, test=out)


STEPS = {"settings": step_settings, "margins": step_margins, "choose": step_choose, "refs": step_refs,
         "extras": step_extras, "test": step_test}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["all", *STEPS])
    ap.add_argument("--arm", required=True)
    a = ap.parse_args(argv)
    for name in (STEPS if a.step == "all" else [a.step]):
        done = state(a.arm).get("done", [])
        if name in done and a.step == "all":
            log(f"{a.arm} {name}: done")
            continue
        STEPS[name](a.arm)
        save_state(a.arm, done=sorted(set(done) | {name}))


if __name__ == "__main__":
    main()
