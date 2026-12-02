#!/usr/bin/env bash
# One command: test and run the whole end-term pipeline on kratos (GPU container) and the Jetson (Jetson container),
# both at once, from any machine that can ssh to them:
#
#   endterm/e2e/run.sh                      # every host in hosts.env, the first LIMIT images (default 20)
#   endterm/e2e/run.sh --full               # all images of each host's DATA
#   endterm/e2e/run.sh --limit 50 jetson    # one host
#   endterm/e2e/run.sh --preprocess kratos  # also rebuild the reference artefacts from the raw map first (GPU hosts)
#
# Set up once: cp endterm/e2e/hosts.example.env endterm/e2e/hosts.env and fill it (git-ignored; E2E_HOSTS=<file>
# points elsewhere). It tests the committed HEAD (git archive), not uncommitted edits.
# On each host, remote.sh packages the submission with the host's models, builds the platform image, runs the unit
# tests in it, runs the entry point on the images, then checks format, the 30 s deadline and the points (score.py).
# Results: endterm/e2e/runs/<time>/<host>/ (status.txt, summary.json, logs, results.csv). Exit status 0 only when
# every host passes.
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo="$(git -C "$here" rev-parse --show-toplevel)"
conf="${E2E_HOSTS:-$here/hosts.env}"
[ -f "$conf" ] || { echo "no $conf: cp $here/hosts.example.env $here/hosts.env and fill it in" >&2; exit 2; }
# shellcheck disable=SC1090
. "$conf"
limit="${LIMIT:-20}"; pre=0; hosts=()
while [ $# -gt 0 ]; do
  case "$1" in
    --full) limit=0 ;;
    --limit) limit="$2"; shift ;;
    --preprocess) pre=1 ;;
    -h|--help) sed -n '2,17p' "$0"; exit 0 ;;
    -*) echo "unknown option $1" >&2; exit 2 ;;
    *) hosts+=("$1") ;;
  esac
  shift
done
[ ${#hosts[@]} -gt 0 ] || read -r -a hosts <<< "${HOSTS:-kratos jetson}"
[[ "$limit" =~ ^[0-9]+$ ]] || { echo "--limit needs a number" >&2; exit 2; }

sha="$(git -C "$repo" rev-parse --short HEAD)"; ts="$(date +%Y%m%d_%H%M%S)"
[ -z "$(git -C "$repo" status --porcelain -- endterm submission)" ] || echo "NOTE: uncommitted changes are not tested (HEAD $sha)"
out="$here/runs/${ts}_$sha"; mkdir -p "$out"
git -C "$repo" archive --format=tar.gz HEAD endterm submission > "$out/src.tgz"

one_host() {   # <host>: ship this commit, run remote.sh there, fetch the results back
  local h="$1" v k env=() ssh work
  val() { local n="${h}_$1"; printf '%s' "${!n:-}"; }
  ssh="$(val SSH)"; [ -n "$ssh" ] || { echo "${h}_SSH is not set in $conf"; return 2; }
  work="$(val WORK)"; work="${work:-sd_e2e}/${ts}_$sha"    # relative paths are under the remote home
  for k in MODELS REF DATA XOFTR RAW DOCKER RUNNER PY; do
    v="$(val "$k")"; [ -z "$v" ] || env+=("$k=$(printf '%q' "$v")")
  done
  env+=("LIMIT=$limit" "PREPROCESS=$pre")
  ssh -o BatchMode=yes "$ssh" "mkdir -p $work/src && tar -xzf - -C $work/src" < "$out/src.tgz" || return 2
  local rc=0
  ssh -o BatchMode=yes "$ssh" "cd $work && env ${env[*]} bash src/endterm/e2e/remote.sh . $(val PLATFORM)" < /dev/null || rc=$?
  mkdir -p "$out/$h"
  ssh -o BatchMode=yes "$ssh" "cd $work && tar -czf - --ignore-failed-read status.txt summary.json package.log build.log \
    tests.log preprocess.log run.log out 2>/dev/null" < /dev/null | tar -xzf - -C "$out/$h" || true
  return $rc
}

pids=()
for h in "${hosts[@]}"; do
  ( one_host "$h" 2>&1 | tee "$out/$h.log" | sed -u "s/^/[$h] /"; exit "${PIPESTATUS[0]}" ) &
  pids+=($!)
done
rc=0; i=0
for h in "${hosts[@]}"; do wait "${pids[$i]}" || rc=1; i=$((i + 1)); done

echo; echo "== end-term e2e, HEAD $sha, $( [ "$limit" = 0 ] && echo 'all images' || echo "first $limit images" ) -> $out"
for h in "${hosts[@]}"; do
  echo "-- $h"
  sed 's/^/   /' "$out/$h/status.txt" 2>/dev/null || echo "   no status (see $out/$h.log)"
  [ -f "$out/$h/summary.json" ] && python3 -c '
import json, sys
s = json.load(open(sys.argv[1]))
keys = ("rows", "match", "points", "wrong", "lat_mean_s", "lat_p95_s", "lat_max_s", "over_deadline")
print("   " + "  ".join(f"{k} {s[k]}" for k in keys if k in s))
for e in s.get("errors", []):
    print("   ERROR " + e)' "$out/$h/summary.json"
done
exit $rc
