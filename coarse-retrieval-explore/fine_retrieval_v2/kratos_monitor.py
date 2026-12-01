#!/usr/bin/env python3
"""Direct Kratos persistent monitor & delta tracker for Option-A LightGlue v2 Colab runs.

Runs directly on Kratos (zero SSH hops):
- Uses ~/bin/rclone, ~/.local/bin/colab (with PlaintextKeyring), local nvidia-smi, pgrep, and tmux.
- Never SSHes to Colab VMs (HTTP 429) and never modifies training scripts or git.
- Reports ALL trained milestone metrics strictly as DELTAS against zero-shot DISK + official LightGlue (F_disk).
- Atomically writes results/live_status.md & results/monitor_state.json, and mirrors LIVE_STATUS.md to Drive.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from typing import Any

IST = timezone(timedelta(hours=5, minutes=30))
HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT_DIR = os.path.join(HERE, "results")
PACK_DIR = os.path.expanduser("~/.cache/socialdivine_colab_pack")

DRIVE_RUNS = "gdrive:socialdivine/fre/runs"
DRIVE_LIVE = "gdrive:socialdivine/fre/live"
DRIVE_MILESTONES = "gdrive:socialdivine/fre/results/milestones"
DRIVE_MILESTONES_PILOT = "gdrive:socialdivine/fre/results_pilot/milestones"
DRIVE_LIVE_STATUS = f"{DRIVE_MILESTONES}/LIVE_STATUS.md"

WRONG_RATE_LIMIT = 0.005  # <= 0.5% wrong (> 8 sigma) safety guard
JETSON_MS_PER_CAND_BUDGET = 1500.0  # >= 16 candidates within 24 s on Jetson Orin NX 15 W

RUNS: list[dict[str, Any]] = [
    {
        "run": "lg_disk_pilot_p67",
        "title": "LightGlue v1 on 67%-Trained DISK (Control)",
        "session_prefix": "fre-colab-pilot",
        "descriptor": "67%-Trained DISK (ckpt_p67.pt)",
        "recipe": "v1",
        "target_samples": 300_000,
    },
    {
        "run": "lg_disk_p67_v2",
        "title": "LightGlue v2 on 67%-Trained DISK",
        "session_prefix": "fre-colab-p33",
        "descriptor": "67%-Trained DISK (ckpt_p67.pt)",
        "recipe": "v2",
        "target_samples": 300_000,
    },
    {
        "run": "lg_disk_official_v2",
        "title": "LightGlue v2 on Base Official DISK",
        "session_prefix": "fre-colab-2b-r1",
        "descriptor": "Base Official DISK",
        "recipe": "v2",
        "target_samples": 300_000,
    },
]

RUN_TITLES: dict[str, str] = {
    **{r["run"]: r["title"] for r in RUNS},
    "lg_disk_pilot_p33": "LightGlue v1 on 33%-Trained DISK",
    "lg_disk_official": "LightGlue v1 on Base Official DISK",
}


def resolve_bin(name: str, fallback_rel: str) -> str:
    candidate = os.path.expanduser(fallback_rel)
    if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
        return candidate
    found = shutil.which(name)
    return found or name


def build_env() -> dict[str, str]:
    env = os.environ.copy()
    home = os.path.expanduser("~")
    extra = f"{home}/bin:{home}/.local/bin"
    env["PATH"] = f"{extra}:{env.get('PATH', '')}"
    env["PYTHON_KEYRING_BACKEND"] = "keyrings.alt.file.PlaintextKeyring"
    return env


def sh(cmd: list[str], timeout: int = 45, env: dict[str, str] | None = None) -> tuple[int, str, str]:
    try:
        r = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            stdin=subprocess.DEVNULL,
            env=env if env is not None else build_env(),
        )
        return r.returncode, r.stdout, r.stderr
    except subprocess.TimeoutExpired:
        return 124, "", f"timeout after {timeout}s"
    except Exception as exc:
        return 1, "", str(exc)


def parse_utc_str(s: str | None) -> datetime | None:
    if not s:
        return None
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
        try:
            return datetime.strptime(s[:19], fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            pass
    return None


def parse_rclone_lsl_time(date_s: str, time_s: str) -> datetime | None:
    try:
        t = time_s.split(".")[0]
        dt = datetime.strptime(f"{date_s} {t}", "%Y-%m-%d %H:%M:%S")
        # rclone lsl emits local system time; treat aware using local tz then convert to UTC
        local_tz = datetime.now().astimezone().tzinfo or IST
        return dt.replace(tzinfo=local_tz).astimezone(timezone.utc)
    except ValueError:
        return None


def fmt_ist(dt: datetime | None) -> str:
    if dt is None:
        return "-"
    return dt.astimezone(IST).strftime("%H:%M:%S IST")


def fmt_age_min(dt: datetime | None, now: datetime) -> str:
    if dt is None:
        return "-"
    mins = max(0.0, (now - dt).total_seconds() / 60.0)
    return f"{mins:.1f}m"


def fmt_delta(v: float | None, nd: int = 3) -> str:
    if v is None:
        return "-"
    return f"{v:+.{nd}f}"


def fmt_delta_pct(v: float | None) -> str:
    if v is None:
        return "-"
    return f"{100.0 * v:+.1f} pp"


def fmt_ms(v: float | None) -> str:
    if v is None:
        return "-"
    return f"{v:.1f} ms"


def title_for_run(run: str | None) -> str:
    if not run:
        return "Unknown Run"
    return RUN_TITLES.get(run, run)


def get_colab_sessions() -> tuple[bool, list[dict[str, str]]]:
    colab_bin = resolve_bin("colab", "~/.local/bin/colab")
    rc, out, _ = sh([colab_bin, "sessions"], timeout=30)
    if rc != 0:
        return False, []
    sessions: list[dict[str, str]] = []
    for line in out.splitlines():
        line = line.strip()
        m = re.match(r"^\[([^\]]+)\]\s+(\S+)\s+\|\s+Hardware:\s+([^|]+)", line)
        if m:
            sessions.append({
                "name": m.group(1).strip(),
                "endpoint": m.group(2).strip(),
                "hardware": m.group(3).strip(),
                "raw": line,
            })
    return True, sessions


def get_drive_lsf(path: str) -> list[str]:
    rclone_bin = resolve_bin("rclone", "~/bin/rclone")
    rc, out, _ = sh([rclone_bin, "lsf", path], timeout=45)
    if rc != 0:
        return []
    return [x.strip() for x in out.splitlines() if x.strip()]


def get_drive_lsl(path: str) -> dict[str, dict[str, Any]]:
    rclone_bin = resolve_bin("rclone", "~/bin/rclone")
    rc, out, _ = sh([rclone_bin, "lsl", path], timeout=45)
    if rc != 0:
        return {}
    files: dict[str, dict[str, Any]] = {}
    for line in out.splitlines():
        parts = line.strip().split(None, 3)
        if len(parts) == 4:
            sz, d, t, name = parts
            files[name] = {
                "size": int(sz),
                "mtime_utc": parse_rclone_lsl_time(d, t),
            }
    return files


def get_drive_cat(path: str, tail: int | None = None) -> tuple[bool, str]:
    rclone_bin = resolve_bin("rclone", "~/bin/rclone")
    cmd = [rclone_bin, "cat", path]
    if tail is not None:
        cmd += ["--tail", str(tail)]
    rc, out, _ = sh(cmd, timeout=45)
    return (rc == 0), out


def get_log_events(run: str) -> list[dict[str, Any]]:
    ok, out = get_drive_cat(f"{DRIVE_RUNS}/{run}/log.jsonl", tail=32000)
    if not ok or not out.strip():
        ok, out = get_drive_cat(f"{DRIVE_LIVE}/{run}/log.jsonl", tail=32000)
    if not ok or not out.strip():
        return []
    rows: list[dict[str, Any]] = []
    for line in out.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict):
                rows.append(obj)
        except Exception:
            pass
    return rows


def get_local_kratos_status(runs: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Read local Kratos keeper liveness, GPU telemetry, and cached endpoints directly (no SSH)."""
    runs = runs if runs is not None else RUNS
    info: dict[str, Any] = {
        "ok": True,
        "pid": "",
        "tmux": "DOWN",
        "tmux_name": "",
        "gpu": "",
        "endpoints": {},
        "relaunches": {},
        "log_tail": "",
    }

    rc, out, _ = sh(["pgrep", "-f", r"kratos_keeper_v2\.sh|pilot_keeper\.sh"], timeout=10)
    if rc == 0 and out.strip():
        info["pid"] = out.strip().splitlines()[0].strip()

    for tname in ("pilot_keeper_v2", "pilot_keeper"):
        trc, _, _ = sh(["tmux", "has-session", "-t", tname], timeout=10)
        if trc == 0:
            info["tmux"] = "UP"
            info["tmux_name"] = tname
            break

    grc, gout, _ = sh(
        ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total", "--format=csv,noheader"],
        timeout=10,
    )
    if grc == 0 and gout.strip():
        info["gpu"] = gout.strip().splitlines()[0].strip()

    for cfg in runs:
        run = cfg["run"]
        ep_file = os.path.join(PACK_DIR, f"endpoint_{run}")
        rel_file = os.path.join(PACK_DIR, f"relaunches_{run}")
        if os.path.isfile(ep_file):
            try:
                info["endpoints"][run] = open(ep_file).read().strip()
            except Exception:
                pass
        if os.path.isfile(rel_file):
            try:
                info["relaunches"][run] = int(open(rel_file).read().strip() or "0")
            except Exception:
                info["relaunches"][run] = 0
        else:
            info["relaunches"][run] = 0

    for log_name in ("pilot_keeper_v2.log", "pilot_keeper.log"):
        lp = os.path.join(PACK_DIR, log_name)
        if os.path.isfile(lp):
            try:
                lines = open(lp).read().splitlines()
                info["log_tail"] = " | ".join(lines[-2:])
                break
            except Exception:
                pass

    return info


def _num(x: Any) -> float | None:
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        if x != x:  # NaN check
            return None
        return float(x)
    return None


def _sub(a: Any, b: Any) -> float | None:
    na, nb = _num(a), _num(b)
    if na is not None and nb is not None:
        return na - nb
    return None


def extract_safe_operating_point(proto: dict[str, Any], max_wrong: float = WRONG_RATE_LIMIT) -> tuple[int | None, float | None, float | None]:
    """Return (safe_thr, points_at_safe_thr, wrong_at_safe_thr) satisfying wrong <= max_wrong."""
    if not isinstance(proto, dict) or not proto:
        return None, None, None

    # 1. Explicit safe_thr / points_safe_thr keys emitted by v2 milestone_eval.py
    for thr_key, pts_key in (
        ("safe_thr", "points_safe_thr"),
        ("safe_thr", "points_safe"),
        ("safe_thr_0p5", "points_safe_0p5"),
    ):
        st = _num(proto.get(thr_key))
        sp = _num(proto.get(pts_key))
        if st is not None and sp is not None:
            tdict = proto.get(f"t{int(st)}") or {}
            sw = _num(tdict.get("wrong")) if isinstance(tdict, dict) else None
            if sw is None or sw <= max_wrong:
                return int(st), sp, sw

    # 2. Gather candidate (thr, points, wrong) entries from tables or t<int> dicts
    candidates: list[tuple[int, float, float]] = []

    by_thr = proto.get("by_thr") or proto.get("thresholds")
    if isinstance(by_thr, dict):
        for k, v in by_thr.items():
            if not isinstance(v, dict):
                continue
            try:
                thr = int(str(k).lstrip("t"))
            except ValueError:
                continue
            pts = _num(v.get("points"))
            wr = _num(v.get("wrong"))
            if pts is not None and wr is not None:
                candidates.append((thr, pts, wr))
    elif isinstance(by_thr, list):
        for v in by_thr:
            if not isinstance(v, dict):
                continue
            thr = _num(v.get("thr"))
            pts = _num(v.get("points"))
            wr = _num(v.get("wrong"))
            if thr is not None and pts is not None and wr is not None:
                candidates.append((int(thr), pts, wr))

    best_thr = _num(proto.get("best_thr"))
    for k, v in proto.items():
        if not (isinstance(k, str) and k.startswith("t") and k[1:].isdigit() and isinstance(v, dict)):
            continue
        thr = int(k[1:])
        wr = _num(v.get("wrong"))
        pts = _num(v.get("points"))
        if pts is None:
            if thr == 30:
                pts = _num(proto.get("points_thr30"))
            elif best_thr is not None and thr == int(best_thr):
                pts = _num(proto.get("points_best_thr"))
        if pts is not None and wr is not None:
            candidates.append((thr, pts, wr))

    safe = [c for c in candidates if c[2] <= max_wrong]
    if not safe:
        return None, None, None
    # Maximize points; break ties by lowest threshold
    safe.sort(key=lambda c: (-c[1], c[0]))
    return safe[0]


def _extract_ms_per_cand(ms: dict[str, Any], proto: dict[str, Any], funnel: dict[str, Any], is_ref: bool = False) -> float | None:
    keys = ("ms_per_cand", "latency_ms_per_cand", "ms_cand")
    containers = [proto, funnel] if is_ref else [proto, funnel, ms]
    for box in containers:
        if not isinstance(box, dict):
            continue
        for k in keys:
            val = _num(box.get(k))
            if val is not None:
                return val
    return None


def compute_milestone_deltas(ms: dict[str, Any]) -> dict[str, Any]:
    """Compute strictly delta metrics (`trained - F_disk`) from a milestone JSON payload."""
    f = ms.get("funnel") or {}
    r = ms.get("funnel_ref_F_disk") or {}
    p = ms.get("protocol") or {}
    pr = ms.get("protocol_ref_F_disk") or {}

    d_nn = _sub(f.get("nnprec6"), r.get("nnprec6"))
    d_rep = _sub(f.get("rep6"), r.get("rep6"))
    d_m12 = _sub(f.get("match_gt12"), r.get("match_gt12"))
    d_i12 = _sub(f.get("inl_gt12"), r.get("inl_gt12"))
    d_acc = _sub(f.get("accept_like"), r.get("accept_like"))

    fb = f.get("by_band_inl_gt12") or {}
    rb = r.get("by_band_inl_gt12") or {}
    d_bands_inl = {k: _sub(fb.get(k), rb.get(k)) for k in sorted(set(fb) | set(rb))}

    d_pts30 = _sub(p.get("points_thr30"), pr.get("points_thr30"))
    d_ptsb = _sub(p.get("points_best_thr"), pr.get("points_best_thr"))

    t30 = p.get("t30") or {}
    t30r = pr.get("t30") or {}
    d_ans30 = _sub(t30.get("answered"), t30r.get("answered"))
    d_wrong30 = _sub(t30.get("wrong"), t30r.get("wrong"))

    bt = p.get("best_thr")
    btr = pr.get("best_thr")
    tb = (p.get(f"t{int(bt)}") if _num(bt) is not None else None) or {}
    tbr = (pr.get(f"t{int(btr)}") if _num(btr) is not None else None) or {}
    d_ansb = _sub(tb.get("answered"), tbr.get("answered"))
    d_wrongb = _sub(tb.get("wrong"), tbr.get("wrong"))

    safe_thr, safe_pts, safe_wrong = extract_safe_operating_point(p)
    ref_safe_thr, ref_safe_pts, _ = extract_safe_operating_point(pr)
    if ref_safe_pts is None:
        ref_safe_pts = _num(pr.get("points_best_thr"))
        if ref_safe_pts is None:
            ref_safe_pts = _num(pr.get("points_thr30"))
    d_pts_safe = _sub(safe_pts, ref_safe_pts)

    bb30 = t30.get("by_band") or {}
    bb30r = t30r.get("by_band") or {}
    d_bands_pts30 = {k: _sub(bb30.get(k), bb30r.get(k)) for k in sorted(set(bb30) | set(bb30r))}

    ms_cand = _extract_ms_per_cand(ms, p, f, is_ref=False)
    ref_ms_cand = _extract_ms_per_cand(ms, pr, r, is_ref=True)
    d_ms_cand = _sub(ms_cand, ref_ms_cand)

    gate_1b = None if d_i12 is None else ("PASS" if d_i12 > 0 else "FAIL")
    run = ms.get("run")

    w30 = _num(t30.get("wrong"))
    wb = _num(tb.get("wrong"))

    return {
        "arm": ms.get("arm"),
        "run": run,
        "title": title_for_run(run),
        "pct": ms.get("pct"),
        "created": ms.get("created"),
        "minutes": ms.get("minutes"),
        "delta_nnprec6": d_nn,
        "delta_rep6": d_rep,
        "delta_match_gt12": d_m12,
        "delta_inl_gt12": d_i12,
        "delta_accept_like": d_acc,
        "delta_by_band_inl_gt12": d_bands_inl,
        "delta_pts_thr30": d_pts30,
        "best_thr": int(bt) if _num(bt) is not None else None,
        "ref_best_thr": int(btr) if _num(btr) is not None else None,
        "delta_pts_best_thr": d_ptsb,
        "safe_thr": safe_thr,
        "ref_safe_thr": ref_safe_thr,
        "delta_pts_safe": d_pts_safe,
        "safe_guard_ok": (safe_thr is not None and (safe_wrong is None or safe_wrong <= WRONG_RATE_LIMIT)),
        "delta_answered_t30": d_ans30,
        "delta_wrong_t30": d_wrong30,
        "wrong_t30_guard_ok": (w30 <= WRONG_RATE_LIMIT) if w30 is not None else None,
        "delta_answered_best": d_ansb,
        "delta_wrong_best": d_wrongb,
        "wrong_best_guard_ok": (wb <= WRONG_RATE_LIMIT) if wb is not None else None,
        "delta_by_band_pts30": d_bands_pts30,
        "ms_per_cand": ms_cand,
        "delta_ms_per_cand": d_ms_cand,
        "jetson_budget_ok": (ms_cand <= JETSON_MS_PER_CAND_BUDGET) if ms_cand is not None else None,
        "gate_1b": gate_1b,
    }


def match_session(
    sessions: list[dict[str, str]],
    known_ep: str | None,
    session_prefix: str,
) -> dict[str, str] | None:
    if known_ep:
        for s in sessions:
            if s.get("endpoint") == known_ep:
                return s
    for s in sessions:
        sname = s.get("name", "")
        if sname == session_prefix or sname.startswith(session_prefix + "-r"):
            return s
    return None


def detect_anomalies(
    *,
    now: datetime,
    run_snapshots: list[dict[str, Any]],
    milestones: dict[str, dict[str, Any]],
    done_first_seen_utc: dict[str, str],
    keeper: dict[str, Any],
    sess_ok: bool,
    all_genuinely_done: bool,
) -> list[str]:
    """Pure, deterministic anomaly detector covering all 8 monitored conditions."""
    alerts: list[str] = []

    for snap in run_snapshots:
        run = snap["run"]
        title = snap["title"]
        target = snap["target"]
        seen = snap["seen"]
        has_done_marker = snap["done_marker"]
        genuinely_done = snap["genuinely_done"]
        matched_sess = snap.get("matched_sess")
        last_log_t = snap.get("last_log_t")
        last_ckpt_t = snap.get("last_ckpt_t")
        pending_eval_ages = snap.get("pending_eval_ages") or {}
        relaunches = snap.get("relaunches", 0)

        for mpct, age_m in sorted(pending_eval_ages.items()):
            if age_m > 45.0:
                alerts.append(
                    f"EVAL_HANG [{title}]: p{mpct} milestone eval started {age_m:.0f}m ago, JSON has not landed yet"
                )

        if has_done_marker and not genuinely_done:
            alerts.append(
                f"PREMATURE_DONE [{title}]: PILOT_DONE_{run} exists on Drive WITHOUT event='done' "
                f"(seen={seen:,}/{target:,}) — possible crash!"
            )

        if not has_done_marker:
            if sess_ok and matched_sess is None:
                alerts.append(
                    f"VM_MISSING [{title}]: no active Colab session while unfinished (keeper relaunches={relaunches})"
                )
            if last_log_t is not None and (now - last_log_t).total_seconds() > 25 * 60:
                alerts.append(
                    f"STALL [{title}]: log.jsonl last updated {fmt_age_min(last_log_t, now)} ago (seen={seen:,})"
                )
            if last_ckpt_t is not None and (now - last_ckpt_t).total_seconds() > 45 * 60:
                alerts.append(
                    f"SYNC_LAG [{title}]: live/last.pt last synced {fmt_age_min(last_ckpt_t, now)} ago"
                )
        else:
            if matched_sess is not None and run in done_first_seen_utc:
                try:
                    t_done = datetime.fromisoformat(done_first_seen_utc[run])
                    done_age_m = (now - t_done).total_seconds() / 60.0
                except ValueError:
                    done_age_m = 0.0
                if done_age_m >= 10.0:
                    alerts.append(
                        f"ORPHAN_VM [{title}]: PILOT_DONE_{run} seen {done_age_m:.0f}m ago but session "
                        f"[{matched_sess['name']}] is still active -> run `colab stop -s {matched_sess['name']}`"
                    )

    if not sess_ok:
        alerts.append("COLAB_CLI_ERR: `colab sessions` failed on Kratos")

    if not all_genuinely_done:
        if not keeper.get("ok") or not keeper.get("pid") or keeper.get("tmux") != "UP":
            alerts.append(
                f"KEEPER_DEAD: Kratos keeper tmux={keeper.get('tmux', 'DOWN')} pid={keeper.get('pid') or 'none'}"
            )

    tracked_runs = {s["run"] for s in run_snapshots}
    for key in sorted(milestones):
        d = milestones[key]
        if d.get("run") not in tracked_runs:
            continue
        title = d.get("title") or title_for_run(d.get("run"))
        pct = d.get("pct")
        if d.get("wrong_best_guard_ok") is False or d.get("safe_guard_ok") is False:
            alerts.append(
                f"WRONG_RATE_WARN [{title} @ {pct}%]: best_thr={d.get('best_thr')} exceeds 0.5% wrong-answer guard "
                f"(safe_thr={d.get('safe_thr') if d.get('safe_thr') is not None else 'NONE'})"
            )

    return alerts


def render_status_markdown(
    *,
    now_ist_str: str,
    sessions: list[dict[str, str]],
    keeper: dict[str, Any],
    run_rows: list[dict[str, Any]],
    milestones: dict[str, dict[str, Any]],
    frames_csv: dict[str, dict[str, Any]],
    history: list[dict[str, Any]],
    alerts: list[str],
    all_genuinely_done: bool,
) -> str:
    """Render plain-English, deltas-only live dashboard markdown."""
    keeper_str = (
        f"ALIVE (tmux `{keeper.get('tmux_name') or 'pilot_keeper_v2'}`, PID `{keeper.get('pid')}`)"
        if keeper.get("ok") and keeper.get("pid") and keeper.get("tmux") == "UP"
        else ("STOPPED (all done)" if all_genuinely_done else f"DOWN (tmux `{keeper.get('tmux')}`, PID `{keeper.get('pid') or 'none'}`)")
    )
    kgpu = keeper.get("gpu") or "n/a"

    md = [
        "# LightGlue v2 Option-A — Live Kratos Monitor",
        "",
        f"**Last updated:** {now_ist_str}  ",
        f"**Active Colab VMs:** {len(sessions)} · **Kratos Keeper:** {keeper_str} · **Kratos GPU:** {kgpu}"
        + (" · **ALL RUNS DONE**" if all_genuinely_done else " · **Cadence:** every 10 min"),
        "",
        "> [!IMPORTANT]",
        "> **Strict Deltas-Only Rule:** Every trained milestone metric below is reported strictly as a **delta (`trained − F_disk`)** against zero-shot DISK + official LightGlue (`F_disk`) on the 180 tune frames (`m0.10`, `s0`). **Gate 1b:** `Δ inl_gt12 > 0`. **Safety Guard:** `wrong ≤ 0.5%` (`safe_thr`). **Jetson Orin NX 15 W Budget:** `≥ 16` candidates within `24 s`.",
        "",
        "---",
        "",
        "## 1. Active Option-A Runs — Live Telemetry",
        "",
        "| Run | Recipe | GPU | Status | Progress | Speed / GPU | Last Log (Age) | `last.pt` Age | Pending Evals | Finish ETA |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]

    for r in run_rows:
        sps_s = f"{r['sps']:.1f} p/s" if isinstance(r.get("sps"), (int, float)) else "-"
        gpu_s = f"{r['gpu_util']:.0f}%" if isinstance(r.get("gpu_util"), (int, float)) else "-"
        md.append(
            f"| **{r['title']}** | {r['recipe']} | {r['gpu']} | **{r['status']}** | "
            f"{r['seen']:,} / {r['target']:,} ({r['pct']:.1f}%) | {sps_s} / {gpu_s} | "
            f"{r['last_log_ist']} ({r['last_log_age']}) | {r['last_ckpt_age']} | "
            f"{r['pending_evals']} | {r['eta_ist']} |"
        )

    md += [
        "",
        "---",
        "",
        "## 2. Milestone Results — Strictly Deltas vs `F_disk` (Gate 1b)",
        "",
    ]
    ms_list = sorted(milestones.values(), key=lambda x: (str(x.get("title") or x.get("run")), int(x.get("pct") or 0)))
    if not ms_list:
        md.append("_No milestone JSONs (`MS_lg_disk_*_p*.json`) have landed on Drive yet._")
    else:
        md += [
            "| Run | Pct | Δ `nnprec6` | Δ `match_gt12` | Δ `inl_gt12` | Δ `inl_gt12` (`≥1200 m`) | Δ pts (`thr=30`) | Δ pts (`best_thr`) | Δ pts (`safe_thr`, wrong ≤ 0.5%) | `safe_thr` | `ms/cand` | `frames_*.csv` | **Gate 1b** |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
        ]
        for d in ms_list:
            arm = d.get("arm") or ""
            b1200 = (d.get("delta_by_band_inl_gt12") or {}).get(">=1200")
            safe_thr_s = str(d["safe_thr"]) if d.get("safe_thr") is not None else "NONE"
            bt_note = f" (t{d['best_thr']})" if d.get("best_thr") is not None else ""
            fcsv_name = f"frames_{arm}.csv"
            fcsv_info = frames_csv.get(fcsv_name)
            fcsv_s = f"{fcsv_info['rows']} rows" if fcsv_info and fcsv_info.get("rows") is not None else ("present" if fcsv_info else "missing")
            md.append(
                f"| **{d.get('title') or title_for_run(d.get('run'))}** | {d.get('pct')}% | "
                f"{fmt_delta(d.get('delta_nnprec6'), 4)} | {fmt_delta(d.get('delta_match_gt12'), 1)} | "
                f"**{fmt_delta(d.get('delta_inl_gt12'), 1)}** | {fmt_delta(b1200, 1)} | "
                f"{fmt_delta(d.get('delta_pts_thr30'), 3)} | {fmt_delta(d.get('delta_pts_best_thr'), 3)}{bt_note} | "
                f"**{fmt_delta(d.get('delta_pts_safe'), 3)}** | {safe_thr_s} | "
                f"{fmt_ms(d.get('ms_per_cand'))} | {fcsv_s} | **{d.get('gate_1b') or '-'}** |"
            )

        md += [
            "",
            "### Per-Altitude Band Deltas (`Δ inl_gt12` & `Δ pts @ thr=30` vs `F_disk`)",
            "",
            "| Run | Pct | Δ inl `<300` | Δ inl `300-800` | Δ inl `800-1200` | Δ inl `≥1200` | Δ pts `<300` | Δ pts `300-800` | Δ pts `800-1200` | Δ pts `≥1200` |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for d in ms_list:
            bi = d.get("delta_by_band_inl_gt12") or {}
            bp = d.get("delta_by_band_pts30") or {}
            md.append(
                f"| **{d.get('title') or title_for_run(d.get('run'))}** | {d.get('pct')}% | "
                f"{fmt_delta(bi.get('<300'), 1)} | {fmt_delta(bi.get('300-800'), 1)} | "
                f"{fmt_delta(bi.get('800-1200'), 1)} | {fmt_delta(bi.get('>=1200'), 1)} | "
                f"{fmt_delta(bp.get('<300'), 2)} | {fmt_delta(bp.get('300-800'), 2)} | "
                f"{fmt_delta(bp.get('800-1200'), 2)} | {fmt_delta(bp.get('>=1200'), 2)} |"
            )

    md += [
        "",
        "---",
        "",
        "## 3. Per-Query Diagnostic CSVs on Drive (`frames_*.csv`)",
        "",
    ]
    if not frames_csv:
        md.append("_No `frames_*.csv` diagnostic files detected on Drive yet._")
    else:
        md += [
            "| File | Rows | Size (bytes) | Drive Source |",
            "|---|---:|---:|---|",
        ]
        for fname in sorted(frames_csv):
            info = frames_csv[fname]
            rows_s = str(info["rows"]) if info.get("rows") is not None else "-"
            md.append(f"| `{fname}` | {rows_s} | {info.get('size', 0):,} | `{info.get('source', 'milestones')}` |")

    if history:
        md += [
            "",
            "---",
            "",
            "## 4. Recent Telemetry History (Last 12 Polls)",
            "",
            "| Time (IST) | LightGlue v1 on 67%-Trained DISK (Control) | LightGlue v2 on 67%-Trained DISK | LightGlue v2 on Base Official DISK | Milestones | Alerts |",
            "|---|---|---|---|---:|---:|",
        ]
        for h in history[-12:]:
            def cell(rn: str) -> str:
                x = (h.get("runs") or {}).get(rn) or {}
                if not x:
                    return "-"
                sps_ = f"{x['sps']} p/s" if x.get("sps") is not None else "-"
                gpu_ = f"{x['gpu']}%" if x.get("gpu") is not None else "-"
                return f"{x.get('seen', 0):,} ({sps_}, {gpu_})"

            md.append(
                f"| {h['time_ist']} | {cell('lg_disk_pilot_p67')} | {cell('lg_disk_p67_v2')} | "
                f"{cell('lg_disk_official_v2')} | {h.get('milestones_count', 0)} | {len(h.get('alerts') or [])} |"
            )

    md += ["", "---", "", "## 5. Active Alerts & Health Checks", ""]
    if not alerts:
        md.append("- No anomalies detected. All Colab VMs, Drive checkpoints, and Kratos keeper are healthy.")
    else:
        for a in alerts:
            md.append(f"- **ALERT:** {a}")

    return "\n".join(md) + "\n"


def load_state(state_path: str) -> dict[str, Any]:
    if os.path.exists(state_path):
        try:
            with open(state_path) as f:
                data = json.load(f)
            if isinstance(data, dict):
                data.setdefault("milestones", {})
                data.setdefault("frames_csv", {})
                data.setdefault("done_first_seen_utc", {})
                data.setdefault("history", [])
                return data
        except Exception:
            pass
    return {
        "milestones": {},
        "frames_csv": {},
        "done_first_seen_utc": {},
        "history": [],
    }


def save_atomic(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        f.write(text)
    os.replace(tmp, path)


def upload_live_status(local_path: str) -> tuple[bool, str]:
    rclone_bin = resolve_bin("rclone", "~/bin/rclone")
    rc, _, err = sh([rclone_bin, "copyto", local_path, DRIVE_LIVE_STATUS], timeout=45)
    return (rc == 0), err.strip()


def poll_once(out_dir: str, upload: bool = True, emit_json: bool = False) -> int:
    now = datetime.now(timezone.utc)
    state_path = os.path.join(out_dir, "monitor_state.json")
    status_path = os.path.join(out_dir, "live_status.md")
    state = load_state(state_path)

    with ThreadPoolExecutor(max_workers=4) as ex:
        f_sess = ex.submit(get_colab_sessions)
        f_runs = ex.submit(get_drive_lsf, f"{DRIVE_RUNS}/")
        f_ms_main = ex.submit(get_drive_lsl, f"{DRIVE_MILESTONES}/")
        f_ms_pilot = ex.submit(get_drive_lsl, f"{DRIVE_MILESTONES_PILOT}/")
        f_keeper = ex.submit(get_local_kratos_status, RUNS)
        f_logs = {c["run"]: ex.submit(get_log_events, c["run"]) for c in RUNS}
        f_live = {c["run"]: ex.submit(get_drive_lsl, f"{DRIVE_LIVE}/{c['run']}/") for c in RUNS}

        sess_ok, sessions = f_sess.result()
        runs_lsf = set(f_runs.result())
        ms_main_lsl = f_ms_main.result()
        ms_pilot_lsl = f_ms_pilot.result()
        keeper = f_keeper.result()
        logs_by_run = {r: fut.result() for r, fut in f_logs.items()}
        live_by_run = {r: fut.result() for r, fut in f_live.items()}

    # Merge milestone files from primary milestones/ and results_pilot/milestones/
    ms_sources: dict[str, tuple[str, dict[str, Any]]] = {}
    for fname, meta in ms_pilot_lsl.items():
        ms_sources[fname] = (DRIVE_MILESTONES_PILOT, meta)
    for fname, meta in ms_main_lsl.items():
        ms_sources[fname] = (DRIVE_MILESTONES, meta)

    # Fetch any new or resized milestone JSONs
    new_milestones: list[dict[str, Any]] = []
    for fname in sorted(ms_sources):
        if not (fname.startswith("MS_lg_disk_") and fname.endswith(".json")):
            continue
        key = fname[:-5]
        src_base, meta = ms_sources[fname]
        prev = state["milestones"].get(key)
        if prev is None or prev.get("_size") != meta.get("size"):
            ok, out = get_drive_cat(f"{src_base}/{fname}")
            if ok and out.strip():
                try:
                    raw = json.loads(out)
                    d = compute_milestone_deltas(raw)
                    d["_size"] = meta.get("size")
                    state["milestones"][key] = d
                    new_milestones.append(d)
                except Exception:
                    pass

    # Check presence & row count for all frames_*.csv files (cached by size)
    frames_csv: dict[str, dict[str, Any]] = state.get("frames_csv") or {}
    for fname in sorted(ms_sources):
        if not (fname.startswith("frames_") and fname.endswith(".csv")):
            continue
        src_base, meta = ms_sources[fname]
        sz = meta.get("size", 0)
        cached = frames_csv.get(fname)
        if cached and cached.get("size") == sz and cached.get("rows") is not None:
            continue
        ok, out = get_drive_cat(f"{src_base}/{fname}")
        row_count: int | None = None
        if ok and out:
            non_empty = [ln for ln in out.splitlines() if ln.strip()]
            row_count = max(0, len(non_empty) - 1)  # exclude header row
        frames_csv[fname] = {
            "size": sz,
            "rows": row_count,
            "source": "results/milestones" if src_base == DRIVE_MILESTONES else "results_pilot/milestones",
        }
    state["frames_csv"] = frames_csv

    run_rows: list[dict[str, Any]] = []
    run_snapshots: list[dict[str, Any]] = []
    all_genuinely_done = True

    for cfg in RUNS:
        run = cfg["run"]
        title = cfg["title"]
        target = cfg["target_samples"]
        done_marker = f"PILOT_DONE_{run}"
        has_done_marker = done_marker in runs_lsf

        if has_done_marker and run not in state["done_first_seen_utc"]:
            state["done_first_seen_utc"][run] = now.isoformat()

        events = logs_by_run.get(run, [])
        live_files = live_by_run.get(run, {})

        last_ev = events[-1] if events else {}
        last_train = next((e for e in reversed(events) if e.get("event") in ("train", "probe")), {})
        done_ev = next((e for e in reversed(events) if e.get("event") == "done"), None)

        seen_vals = [e["seen"] for e in events if isinstance(e.get("seen"), (int, float))]
        seen = int(max(seen_vals)) if seen_vals else 0
        pct = (100.0 * seen / target) if target else 0.0
        last_t = parse_utc_str(last_ev.get("time"))

        known_ep = (keeper.get("endpoints") or {}).get(run)
        matched_sess = match_session(sessions, known_ep, cfg["session_prefix"])

        started_pcts: dict[int, datetime | None] = {}
        for e in events:
            if e.get("event") == "milestone_eval_started" and e.get("pct") is not None:
                started_pcts[int(e["pct"])] = parse_utc_str(e.get("time"))

        pending_evals: list[str] = []
        pending_eval_ages: dict[int, float] = {}
        for mpct, stime in sorted(started_pcts.items()):
            mkey = f"MS_{run}_p{mpct}"
            if mkey not in state["milestones"]:
                age_m = (now - stime).total_seconds() / 60.0 if stime else 0.0
                pending_evals.append(f"p{mpct} ({age_m:.0f}m)")
                pending_eval_ages[mpct] = age_m

        genuinely_done = bool(done_ev) and (seen >= int(0.99 * target))
        if not (has_done_marker and genuinely_done):
            all_genuinely_done = False

        sps = last_train.get("samples_per_s")
        gpu_util = last_train.get("gpu_util")
        eta_h = last_train.get("eta_h")
        eta_ist = "-"
        if genuinely_done:
            eta_ist = "DONE"
        elif isinstance(eta_h, (int, float)) and last_t:
            eta_ist = (last_t + timedelta(hours=float(eta_h))).astimezone(IST).strftime("%H:%M IST")

        last_pt_mt = (live_files.get("last.pt") or {}).get("mtime_utc")
        status_str = (
            "DONE"
            if (has_done_marker and genuinely_done)
            else ("CRASH_DONE!" if has_done_marker else ("RUNNING" if matched_sess else "VM_GONE!"))
        )

        run_rows.append({
            "run": run,
            "title": title,
            "recipe": cfg["recipe"],
            "gpu": matched_sess["hardware"] if matched_sess else ("stopped" if has_done_marker else "offline"),
            "status": status_str,
            "seen": seen,
            "target": target,
            "pct": pct,
            "sps": sps,
            "gpu_util": gpu_util,
            "last_log_ist": fmt_ist(last_t),
            "last_log_age": fmt_age_min(last_t, now),
            "last_ckpt_age": fmt_age_min(last_pt_mt, now),
            "pending_evals": ", ".join(pending_evals) if pending_evals else "-",
            "eta_ist": eta_ist,
            "done_marker": has_done_marker,
            "genuinely_done": genuinely_done,
        })

        run_snapshots.append({
            "run": run,
            "title": title,
            "target": target,
            "seen": seen,
            "done_marker": has_done_marker,
            "genuinely_done": genuinely_done,
            "matched_sess": matched_sess,
            "last_log_t": last_t,
            "last_ckpt_t": last_pt_mt,
            "pending_eval_ages": pending_eval_ages,
            "relaunches": (keeper.get("relaunches") or {}).get(run, 0),
        })

    alerts = detect_anomalies(
        now=now,
        run_snapshots=run_snapshots,
        milestones=state["milestones"],
        done_first_seen_utc=state["done_first_seen_utc"],
        keeper=keeper,
        sess_ok=sess_ok,
        all_genuinely_done=all_genuinely_done,
    )

    now_ist_str = now.astimezone(IST).strftime("%Y-%m-%d %H:%M:%S IST")
    snap = {
        "time_ist": now.astimezone(IST).strftime("%H:%M IST"),
        "runs": {
            r["run"]: {
                "seen": r["seen"],
                "pct": round(r["pct"], 1),
                "status": r["status"],
                "sps": round(r["sps"], 1) if isinstance(r.get("sps"), (int, float)) else None,
                "gpu": round(r["gpu_util"]) if isinstance(r.get("gpu_util"), (int, float)) else None,
            }
            for r in run_rows
        },
        "milestones_count": len(state["milestones"]),
        "alerts": alerts,
    }
    state["history"] = (state.get("history") or [])[-47:] + [snap]
    state["last_updated_ist"] = now_ist_str

    md = render_status_markdown(
        now_ist_str=now_ist_str,
        sessions=sessions,
        keeper=keeper,
        run_rows=run_rows,
        milestones=state["milestones"],
        frames_csv=frames_csv,
        history=state["history"],
        alerts=alerts,
        all_genuinely_done=all_genuinely_done,
    )

    save_atomic(state_path, json.dumps(state, indent=2, default=str))
    save_atomic(status_path, md)

    upload_note = "skipped"
    if upload:
        up_ok, up_err = upload_live_status(status_path)
        upload_note = "ok" if up_ok else f"FAILED ({up_err[:80]})"

    print(f"=== KRATOS MONITOR ({now_ist_str}) [Drive upload: {upload_note}] ===")
    for r in run_rows:
        sps_s = f"{r['sps']:.1f}p/s" if isinstance(r.get("sps"), (int, float)) else "-"
        gpu_s = f"{r['gpu_util']:.0f}%" if isinstance(r.get("gpu_util"), (int, float)) else "-"
        print(
            f"  {r['title']:44s} | {r['status']:10s} | "
            f"{r['seen']:7,}/{r['target']:7,} ({r['pct']:5.1f}%) | "
            f"{sps_s:8s} {gpu_s:4s} | evals={r['pending_evals']} | ETA={r['eta_ist']}"
        )
    print(
        f"  Colab VMs: {len(sessions)} | Keeper: tmux={keeper.get('tmux')} pid={keeper.get('pid') or 'none'} "
        f"| Milestones: {len(state['milestones'])} (+{len(new_milestones)} new) | frames_*.csv: {len(frames_csv)}"
    )
    if new_milestones:
        print("=== NEW MILESTONES (DELTAS vs F_disk) ===")
        for d in new_milestones:
            print(
                f"  {d['title']} @ {d['pct']}%: Δnnprec6={fmt_delta(d['delta_nnprec6'], 4)}, "
                f"Δmatch_gt12={fmt_delta(d['delta_match_gt12'], 1)}, "
                f"Δinl_gt12={fmt_delta(d['delta_inl_gt12'], 1)}, "
                f"Δpts30={fmt_delta(d['delta_pts_thr30'], 3)}, "
                f"Δpts_safe={fmt_delta(d['delta_pts_safe'], 3)} (safe_thr={d['safe_thr']}), "
                f"ms/cand={fmt_ms(d['ms_per_cand'])}, Gate1b={d['gate_1b']}"
            )
    if alerts:
        print("=== ALERTS ===")
        for a in alerts:
            print(f"  ! {a}")
    else:
        print("  Alerts: none")

    if emit_json:
        print(
            json.dumps(
                {
                    "rows": run_rows,
                    "new_milestones": new_milestones,
                    "frames_csv": frames_csv,
                    "alerts": alerts,
                    "all_done": all_genuinely_done,
                },
                indent=2,
                default=str,
            )
        )
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--once", action="store_true", help="Run a single poll and exit (default)")
    mode.add_argument("--watch", type=int, metavar="SECONDS", help="Poll repeatedly every SECONDS (e.g. 600)")
    ap.add_argument("--out-dir", default=DEFAULT_OUT_DIR, help="Output directory for live_status.md and monitor_state.json")
    ap.add_argument("--no-upload", action="store_true", help="Do not upload live_status.md to Drive")
    ap.add_argument("--json", action="store_true", help="Also emit summary JSON to stdout")
    args = ap.parse_args(argv)

    if args.watch and args.watch > 0:
        while True:
            try:
                poll_once(args.out_dir, upload=not args.no_upload, emit_json=args.json)
            except Exception as exc:
                print(f"[kratos_monitor] poll error: {exc}", file=sys.stderr)
            sys.stdout.flush()
            time.sleep(args.watch)
    return poll_once(args.out_dir, upload=not args.no_upload, emit_json=args.json)


if __name__ == "__main__":
    sys.exit(main())
