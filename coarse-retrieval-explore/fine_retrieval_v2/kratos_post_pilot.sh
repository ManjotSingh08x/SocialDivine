#!/usr/bin/env bash
# Autonomous Kratos post-pilot orchestrator for Option-A LightGlue v2 (Experiments 4, 5, 6, and 7).
# Runs completely laptop-independently inside tmux `pilot_post` on Kratos (RTX 5070 Ti).
#
# What it does:
#   1. Polls Drive every 10 minutes until all 3 Option-A Colab runs are genuinely done
#      (BOTH PILOT_DONE_<run> AND "event": "done" in log.jsonl).
#   2. While waiting (and once done), auto-recovers any missing 33%/67%/100% milestone eval
#      (e.g., if legacy Control v1 hits Colab FUSE) directly on Kratos RTX 5070 Ti, writing full
#      per-query frames_*.csv and syncing to Drive.
#   3. Stops any lingering Kratos-owned Colab VM >12 min after completion.
#   4. Runs Experiment 4: analyze_milestones.py -> Drive mirror.
#   5. Runs Experiment 5: sweep.py (settings, margins, choose, refs, extras) on Kratos for each
#      Gate-1b-passing arm using its best tune-safe milestone checkpoint (FRE_LG_CKPT).
#   6. Runs Experiment 6: offline 5-fold OOF position consensus (consensus.py) on winning tune caches.
#   7. Runs Experiment 7: sweep.py test ONCE per frozen arm that passes BOTH tune safety guards
#      (nadir_outside <= 2% and wrong <= 0.5%), then mirrors all frozen/*.json, per-frame CSVs,
#      and FINAL_SUMMARY.md to Google Drive.
set -uo pipefail

export PATH="$HOME/bin:$HOME/.local/bin:$HOME/social/SocialDivine/.venv/bin:$PATH"
export PYTHON_KEYRING_BACKEND=keyrings.alt.file.PlaintextKeyring

HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
FRE="$(cd -- "$HERE/../fine_retrieval_exp" && pwd)"
PY="${PY:-$HOME/social/SocialDivine/.venv/bin/python}"
[ -x "$PY" ] || PY="$(command -v python3)"
PACK="$HOME/.cache/socialdivine_colab_pack"
mkdir -p "$PACK" "$HERE/results"
LOG_FILE="$PACK/pilot_post.log"
DONE_STAMP="$HERE/results/POST_PILOT_DONE"

SLEEP_S="${POST_SLEEP_S:-600}"
RUN_TEST="${POST_RUN_TEST:-1}"   # 1 = full autopilot incl. guarded 1-shot test; 0 = pause before test

say() {
  printf '%s post_pilot: %s\n' "$(date '+%F %T')" "$*" | tee -a "$LOG_FILE"
}

if [ -f "$DONE_STAMP" ]; then
  say "POST_PILOT_DONE already present at $DONE_STAMP; exiting cleanly."
  exit 0
fi

# run_name | arm_name | extractor_rel_to_fre | subpixel_flag
SPECS=(
  "lg_disk_official_v2|M_disk_lg_v2|official|--subpixel"
  "lg_disk_p67_v2|M_disk_p67_v2|runs/desc_disk_adapter/ckpt_p67.pt|--subpixel"
  "lg_disk_pilot_p67|M_disk_p67|runs/desc_disk_adapter/ckpt_p67.pt|"
)

has_done_marker() {
  timeout 30 rclone lsf "gdrive:socialdivine/fre/runs/PILOT_DONE_$1" 2>/dev/null | grep -q .
}

has_done_event() {
  timeout 45 rclone cat "gdrive:socialdivine/fre/runs/$1/log.jsonl" --tail 32000 2>/dev/null | grep -q '"event":[[:space:]]*"done"' && return 0
  timeout 45 rclone cat "gdrive:socialdivine/fre/live/$1/log.jsonl" --tail 32000 2>/dev/null | grep -q '"event":[[:space:]]*"done"' && return 0
  return 1
}

is_genuinely_done() {
  has_done_marker "$1" && has_done_event "$1"
}

drive_has_milestone() {
  local run="$1" pct="$2"
  local f="MS_${run}_p${pct}.json"
  timeout 30 rclone lsf "gdrive:socialdivine/fre/results/milestones/$f" 2>/dev/null | grep -q . && return 0
  timeout 30 rclone lsf "gdrive:socialdivine/fre/results_pilot/milestones/$f" 2>/dev/null | grep -q . && return 0
  return 1
}

sync_ms_to_drive() {
  local src="$FRE/results/milestones"
  [ -d "$src" ] || return 0
  for dst in "gdrive:socialdivine/fre/results/milestones" "gdrive:socialdivine/fre/results_pilot/milestones"; do
    timeout 180 rclone copy "$src" "$dst" \
      --include 'MS_*.json' \
      --include 'gate_*.csv' \
      --include 'frames_*.csv' \
      --include 'protocol_F_disk.json' \
      --include 'REPORT.md' \
      --include 'milestones.csv' \
      --include 'curves_*.png' \
      --exclude '*.tmp*' 2>/dev/null || true
  done
}

recover_milestone_on_kratos() {
  local run="$1" ext="$2" subpx="$3" pct="$4"
  local ck="ckpt_p${pct}.pt"
  mkdir -p "$FRE/runs/$run"
  if [ ! -f "$FRE/runs/$run/$ck" ]; then
    timeout 180 rclone copyto "gdrive:socialdivine/fre/live/$run/$ck" "$FRE/runs/$run/$ck" 2>/dev/null || return 1
  fi
  if [ "$ext" != "official" ] && [ ! -f "$FRE/$ext" ]; then
    mkdir -p "$(dirname "$FRE/$ext")"
    timeout 180 rclone copyto "gdrive:socialdivine/fre/live/desc_disk_adapter/$(basename "$ext")" "$FRE/$ext" 2>/dev/null || return 1
  fi
  say "[$run @ ${pct}%] recovering missing milestone eval locally on Kratos RTX 5070 Ti"
  (
    cd "$FRE"
    WORKERS=2 THREADS=2 "$PY" milestone_eval.py \
      --kind lg \
      --run "$run" \
      --feature disk \
      --extractor "$ext" \
      --ckpt "runs/$run/$ck" \
      --pct "$pct" \
      ${subpx:+$subpx}
  ) >> "$PACK/post_eval_${run}_p${pct}.log" 2>&1
  local rc=$?
  if [ "$rc" -eq 0 ]; then
    say "[$run @ ${pct}%] Kratos milestone eval succeeded; syncing JSON + frames_*.csv to Drive"
    sync_ms_to_drive
  else
    say "[$run @ ${pct}%] WARNING: Kratos milestone eval exited $rc (see $PACK/post_eval_${run}_p${pct}.log)"
  fi
  return "$rc"
}

check_control_recovery() {
  # Control v1 runs legacy milestone_eval.py on Colab and can hit FUSE errors at 67%/100%.
  # If ckpt_p67.pt or ckpt_p100.pt is on Drive and older than 25 min with no MS_*.json, evaluate on Kratos.
  local run="lg_disk_pilot_p67"
  local ext="runs/desc_disk_adapter/ckpt_p67.pt"
  for pct in 67 100; do
    if drive_has_milestone "$run" "$pct"; then
      continue
    fi
    local line
    line=$(timeout 30 rclone lsl "gdrive:socialdivine/fre/live/$run/ckpt_p${pct}.pt" 2>/dev/null | head -n 1 || true)
    [ -n "$line" ] || continue
    local age_min
    age_min=$("$PY" - "$line" <<'PY'
import sys
from datetime import datetime
parts = sys.argv[1].split()
if len(parts) < 3:
    print(0); sys.exit(0)
ts = parts[1] + " " + parts[2].split(".")[0]
try:
    dt = datetime.strptime(ts, "%Y-%m-%d %H:%M:%S")
    print(int((datetime.now() - dt).total_seconds() / 60))
except Exception:
    print(0)
PY
)
    if [ "${age_min:-0}" -ge 25 ]; then
      recover_milestone_on_kratos "$run" "$ext" "" "$pct" || true
    fi
  done
}

say "started on Kratos (FRE=$FRE, SLEEP_S=$SLEEP_S, RUN_TEST=$RUN_TEST)"

# ---- Phase 1: Wait until all 3 Option-A runs are genuinely done ----
while true; do
  done_cnt=0
  pending_list=""
  for spec in "${SPECS[@]}"; do
    IFS='|' read -r RUN ARM EXT SUBPX <<<"$spec"
    if is_genuinely_done "$RUN"; then
      done_cnt=$((done_cnt + 1))
    else
      pending_list="${pending_list} ${RUN}"
    fi
  done

  say "wait heartbeat: genuinely_done=${done_cnt}/3 pending=[${pending_list# }]"

  if [ "$done_cnt" -eq 3 ]; then
    say "ALL 3 Option-A Colab runs are genuinely done! Beginning post-pilot pipeline on Kratos."
    break
  fi

  check_control_recovery
  sleep "$SLEEP_S"
done

# Give Colab self-stop watchers 8 minutes to unassign VMs cleanly, then stop any Kratos-owned stragglers
say "waiting 8 min for Colab in-VM self-stop watchers to unassign VMs..."
sleep 480
SESS_OUT=$(colab sessions </dev/null 2>&1 || true)
say "post-wait colab sessions: $(printf '%s' "$SESS_OUT" | tr '\n' ';')"
while IFS= read -r sname; do
  [ -n "$sname" ] || continue
  say "stopping lingering Kratos-owned Colab session: $sname"
  colab stop -s "$sname" </dev/null >> "$LOG_FILE" 2>&1 || true
done < <(printf '%s\n' "$SESS_OUT" | awk '/^\[fre-colab-/{gsub(/^\[|\].*/,"",$1); print $1}')

# ---- Phase 2: Sync all checkpoints, logs, and milestones from Drive ----
say "syncing runs, live checkpoints, and milestones from Google Drive to Kratos..."
for spec in "${SPECS[@]}"; do
  IFS='|' read -r RUN ARM EXT SUBPX <<<"$spec"
  mkdir -p "$FRE/runs/$RUN"
  timeout 180 rclone copy "gdrive:socialdivine/fre/runs/$RUN" "$FRE/runs/$RUN" \
    --include 'log.jsonl' --include 'config.json' 2>/dev/null || true
  timeout 300 rclone copy "gdrive:socialdivine/fre/live/$RUN" "$FRE/runs/$RUN" \
    --include 'best.pt' --include 'ckpt_p*.pt' 2>/dev/null || true
done
mkdir -p "$FRE/results/milestones"
timeout 180 rclone copy "gdrive:socialdivine/fre/results/milestones" "$FRE/results/milestones" \
  --include 'MS_*.json' --include 'gate_*.csv' --include 'frames_*.csv' --include 'protocol_F_disk.json' 2>/dev/null || true
timeout 180 rclone copy "gdrive:socialdivine/fre/results_pilot/milestones" "$FRE/results/milestones" \
  --include 'MS_*.json' --include 'gate_*.csv' --include 'frames_*.csv' --include 'protocol_F_disk.json' 2>/dev/null || true

# Ensure every run has all 3 milestone JSONs (33/67/100) evaluated locally if any missed on Colab
for spec in "${SPECS[@]}"; do
  IFS='|' read -r RUN ARM EXT SUBPX <<<"$spec"
  for pct in 33 67 100; do
    if [ ! -f "$FRE/results/milestones/MS_${RUN}_p${pct}.json" ]; then
      recover_milestone_on_kratos "$RUN" "$EXT" "$SUBPX" "$pct" || true
    fi
  done
done

# ---- Experiment 4: Final milestone report ----
say "Experiment 4: running analyze_milestones.py on Kratos..."
(cd "$FRE" && "$PY" analyze_milestones.py) >> "$LOG_FILE" 2>&1 || say "WARNING: analyze_milestones.py exited non-zero"
sync_ms_to_drive

# ---- Experiment 5, 6, 7: Select Gate-1b winners, run Phase 2 sweep, consensus, and guarded 1-shot test ----
WINNERS_JSON="$HERE/results/phase2_winners.json"
"$PY" - "$FRE" "$WINNERS_JSON" <<'PY'
import glob, json, os, sys

fre, out_path = sys.argv[1], sys.argv[2]
ms_dir = os.path.join(fre, "results", "milestones")
base_path = os.path.join(ms_dir, "protocol_F_disk.json")
base_inl = 215.0
base_pts30 = 5.114
if os.path.isfile(base_path):
    bp = json.load(open(base_path))
    base_pts30 = float(bp.get("t30", {}).get("pts", base_pts30))

mapping = [
    ("lg_disk_official_v2", "M_disk_lg_v2"),
    ("lg_disk_p67_v2", "M_disk_p67_v2"),
    ("lg_disk_pilot_p67", "M_disk_p67"),
]

winners = []
for run, arm in mapping:
    cands = []
    for pct in (33, 67, 100):
        p = os.path.join(ms_dir, f"MS_{run}_p{pct}.json")
        if not os.path.isfile(p):
            continue
        d = json.load(open(p))
        inl = float((d.get("funnel") or {}).get("inl_gt12", 0.0))
        d_inl = inl - base_inl
        proto = d.get("protocol") or {}
        safe_pts = None
        if isinstance(proto.get("safe"), dict) and proto["safe"].get("pts") is not None:
            safe_pts = float(proto["safe"]["pts"])
        elif isinstance(proto.get("best"), dict) and float(proto["best"].get("wrong", 1.0)) <= 0.005:
            safe_pts = float(proto["best"]["pts"])
        best_pts = float((proto.get("best") or {}).get("pts", -999.0))
        ck = f"ckpt_p{pct}.pt"
        if not os.path.isfile(os.path.join(fre, "runs", run, ck)):
            ck = "best.pt"
        cands.append({
            "run": run, "arm": arm, "pct": pct, "ckpt": ck,
            "delta_inl_gt12": round(d_inl, 2),
            "gate1b": d_inl > 0.0,
            "safe_pts": safe_pts,
            "best_pts": best_pts,
        })
    passing = [c for c in cands if c["gate1b"]]
    if not passing:
        continue
    # Strictly tune-based selection: prefer highest safe_pts (wrong <= 0.5%), then highest delta_inl_gt12
    passing.sort(key=lambda c: (
        1 if c["safe_pts"] is not None else 0,
        c["safe_pts"] if c["safe_pts"] is not None else -999.0,
        c["delta_inl_gt12"],
    ), reverse=True)
    winners.append(passing[0])

os.makedirs(os.path.dirname(out_path), exist_ok=True)
json.dump(winners, open(out_path, "w"), indent=2)
print(f"[selector] selected {len(winners)} Gate-1b winning arm(s): " + ", ".join(f"{w['arm']}@{w['pct']}%({w['ckpt']})" for w in winners))
PY

"$PY" - "$WINNERS_JSON" <<'PY' | while IFS='|' read -r ARM RUN CKPT PCT; do
import json, sys
for w in json.load(open(sys.argv[1])):
    print(f"{w['arm']}|{w['run']}|{w['ckpt']}|{w['pct']}")
PY
  [ -n "$ARM" ] || continue
  say "Experiment 5: Phase 2 tune sweep (steps 1-5) for $ARM using $RUN/$CKPT (${PCT}%)"
  sweep_ok=1
  for step in settings margins choose refs extras; do
    say "[$ARM] sweep.py $step"
    if ! (cd "$FRE" && FRE_LG_CKPT="$CKPT" WORKERS=2 THREADS=2 "$PY" sweep.py "$step" --arm "$ARM") >> "$PACK/sweep_${ARM}.log" 2>&1; then
      say "[$ARM] WARNING: sweep.py $step failed (see $PACK/sweep_${ARM}.log)"
      sweep_ok=0
      break
    fi
  done

  if [ "$sweep_ok" -ne 1 ]; then
    continue
  fi

  # Extract chosen margin, setting, threshold & guard status from frozen/sweep_<ARM>.json
  CHOSEN_INFO=$("$PY" - "$FRE" "$ARM" <<'PY'
import json, os, sys
fre, arm = sys.argv[1], sys.argv[2]
p = os.path.join(fre, "frozen", f"sweep_{arm}.json")
try:
    d = json.load(open(p))
except Exception:
    print("|0|30|0|0")
    sys.exit(0)
ch = d.get("choose") or d.get("choice") or {}
m = d.get("chosen_margin") or d.get("margin") or (ch.get("margin") if isinstance(ch, dict) else "") or ""
s = d.get("setting")
if s is None and isinstance(ch, dict):
    s = ch.get("setting")
s = 0 if s is None else int(s)
thr = 30
if m:
    ap = os.path.join(fre, "frozen", f"ablate_{arm}_{m}.json")
    if os.path.isfile(ap):
        ad = json.load(open(ap))
        safe = ad.get("safe") or ad.get("best") or {}
        if "thr" in safe:
            thr = int(safe["thr"])
        if "setting" in safe:
            s = int(safe["setting"])
guards = d.get("guards") or {}
ok_in = bool(guards.get("inside_ok", True))
ok_wr = bool(guards.get("wrong_ok", True))
if isinstance(ch, dict) and "wrong" in ch:
    ok_wr = ok_wr and (float(ch["wrong"]) <= 0.005)
if isinstance(ch, dict) and "inside_fail" in ch:
    ok_in = ok_in and (float(ch["inside_fail"]) <= 0.02)
print(f"{m}|{s}|{thr}|{1 if ok_in else 0}|{1 if ok_wr else 0}")
PY
)
  IFS='|' read -r CHOSEN_M CHOSEN_S CHOSEN_THR OK_IN OK_WR <<<"$CHOSEN_INFO"
  say "[$ARM] frozen tune choice: margin=$CHOSEN_M setting=s$CHOSEN_S thr=$CHOSEN_THR inside_ok=$OK_IN wrong_ok=$OK_WR"

  # Experiment 6: Offline 5-fold OOF position consensus on tune caches
  if [ -n "$CHOSEN_M" ] && [ -f "$FRE/consensus.py" ]; then
    say "Experiment 6: running 5-fold OOF consensus.py tune for $ARM at $CHOSEN_M s$CHOSEN_S base-thr=$CHOSEN_THR"
    (cd "$FRE" && "$PY" consensus.py tune --arm "$ARM" --margin "$CHOSEN_M" --setting "$CHOSEN_S" --base-thr "$CHOSEN_THR" --freeze) \
      >> "$PACK/consensus_${ARM}.log" 2>&1 || say "[$ARM] consensus.py exited non-zero (non-fatal)"
  fi

  # Experiment 7: Guarded 1-shot held-out 320-frame test
  if [ "$RUN_TEST" = "1" ] && [ "$OK_IN" = "1" ] && [ "$OK_WR" = "1" ]; then
    say "Experiment 7: running ONE-SHOT 320-frame test for $ARM ($RUN/$CKPT) at $CHOSEN_M"
    if (cd "$FRE" && FRE_LG_CKPT="$CKPT" WORKERS=2 THREADS=2 "$PY" sweep.py test --arm "$ARM") >> "$PACK/sweep_${ARM}.log" 2>&1; then
      say "[$ARM] ONE-SHOT test complete!"
    else
      say "[$ARM] WARNING: sweep.py test exited non-zero (see $PACK/sweep_${ARM}.log)"
    fi
  else
    say "[$ARM] skipping auto-test (RUN_TEST=$RUN_TEST, inside_ok=$OK_IN, wrong_ok=$OK_WR)"
  fi
done

# ---- Build plain-English FINAL_SUMMARY.md and mirror everything to Google Drive ----
"$PY" - "$FRE" "$HERE/results/FINAL_SUMMARY.md" "$WINNERS_JSON" <<'PY'
import glob, json, os, sys
from datetime import datetime

fre, out_md, winners_path = sys.argv[1], sys.argv[2], sys.argv[3]
lines = [
    "# Autonomous Kratos Post-Pilot Final Summary",
    "",
    f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S IST')}",
    "",
    "## Selected Gate-1b Winners (Tune-Only Selection)",
    "",
    "| Arm | Run | Winning Checkpoint | Milestone | Δ `inl_gt12` vs `F_disk` (`215.0`) | Safe Tune Points (`wrong ≤ 0.5%`) |",
    "|---|---|---|---:|---:|---:|",
]
winners = json.load(open(winners_path)) if os.path.isfile(winners_path) else []
for w in winners:
    sp = f"{w['safe_pts']:.3f}" if w.get("safe_pts") is not None else "-"
    lines.append(f"| `{w['arm']}` | `{w['run']}` | `{w['ckpt']}` | {w['pct']}% | +{w['delta_inl_gt12']:.1f} | {sp} |")

lines += ["", "## Frozen Phase 2 Sweep & Test Files (`frozen/sweep_*.json`)", ""]
for p in sorted(glob.glob(os.path.join(fre, "frozen", "sweep_*.json"))):
    d = json.load(open(p))
    lines.append(f"### `{os.path.basename(p)}`")
    lines.append("```json")
    lines.append(json.dumps(d, indent=2)[:4000])
    lines.append("```")
    lines.append("")

os.makedirs(os.path.dirname(out_md), exist_ok=True)
with open(out_md, "w") as f:
    f.write("\n".join(lines) + "\n")
print(f"[summary] wrote {out_md}")
PY

say "mirroring final frozen JSONs, per-frame test CSVs, consensus outputs, and FINAL_SUMMARY.md to Google Drive..."
timeout 300 rclone copy "$FRE/frozen" "gdrive:socialdivine/fre/results_pilot/final/frozen" --include '*.json' 2>/dev/null || true
timeout 300 rclone copy "$FRE/results" "gdrive:socialdivine/fre/results_pilot/final/test_csvs" --include 'test_*_frames.csv' 2>/dev/null || true
timeout 300 rclone copy "$HERE/results" "gdrive:socialdivine/fre/results_pilot/final" \
  --include 'FINAL_SUMMARY.md' --include 'phase2_winners.json' --include 'consensus_*.json' 2>/dev/null || true

date -u +%FT%TZ > "$DONE_STAMP"
say "ALL POST-PILOT EXPERIMENTS (4, 5, 6, 7) COMPLETE! Stopping pilot_monitor and pilot_keeper_v2 cleanly."
tmux kill-session -t pilot_monitor 2>/dev/null || true
tmux kill-session -t pilot_keeper_v2 2>/dev/null || true
say "post_pilot exiting cleanly."
