#!/usr/bin/env bash
# Assemble 4389_midterm_submission.zip in the layout of the mid-term guidelines (section 2).
#
#   midterm/make_zip.sh [OUT_DIR]       (run after freeze.py and reproduce.sh)
#
# Before it, on the Jetson (RUN = the reproduce.sh run folder, HO_A / HO_B = the 440 held-out runs of
# scripts/ft_e2e/run_e2e.sh, stock and fine-tuned):
#   tools/ablation.py RUN dev/metadata.csv --score-py KIT/harness/score.py --min-inliers 30 --out ev.csv
#   tools/ablation.py HO_A held/metadata.csv ... --min-inliers 30 --extra finetuned_dinov3_T40=HO_B --out a.csv
#   tools/ablation.py HO_B held/metadata.csv ... --min-inliers 30 --out b.csv
#   midterm/build_ablation_csv.py a.csv b.csv ev.csv midterm/evidence/ablation_study.csv
#   tools/failure_report.py RUN / HO_A ...  -> tables in midterm/evidence/failure_analysis.md
#   midterm/report/render_note.py midterm frozen/freeze.json   -> report/4389_midterm_design_note.pdf
#
# Layout:
#   report/4389_midterm_design_note.pdf      midterm/report/ (team writes it)
#   evidence/{results.csv,score.json,runtime_profile.csv,summary.json}   from reproduce.sh, unchanged
#   evidence/{ablation_study.csv,failure_analysis.md,reproduce.sh}
#   container/{Dockerfile,requirements.txt,gpu_check.py}
#   frozen/                                  tools/freeze.py output, unchanged
#   DECLARATIONS.md
# Refuses to build if a required file is missing, or if any text file or the image metadata
# contains a banned name (BANNED, a Perl regex: any IIT reference other than the event name "Inter IIT" /
# "Inter-IIT" (the organisers' base image label carries it), and "Indian Institute"; add your institute's
# own names, city and short forms through BANNED_EXTRA).
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
sub="$(dirname "$here")"
team=4389
out="${1:-$sub/dist}"
stage="$out/${team}_midterm_submission"
BANNED="${BANNED:-(?<!Inter[ -])\\bIIT|Indian Institute}${BANNED_EXTRA:+|$BANNED_EXTRA}"

need=("$here/report/${team}_midterm_design_note.pdf"
      "$here/evidence/results.csv" "$here/evidence/score.json" "$here/evidence/runtime_profile.csv"
      "$here/evidence/summary.json" "$here/evidence/ablation_study.csv" "$here/evidence/failure_analysis.md"
      "$here/evidence/reproduce.sh" "$here/DECLARATIONS.md"
      "$sub/frozen/solution.tar" "$sub/frozen/image.tar" "$sub/frozen/freeze.json")
missing=0
for f in "${need[@]}"; do [ -f "$f" ] || { echo "missing: $f" >&2; missing=1; }; done
[ "$missing" = 0 ] || exit 1

rm -rf "$stage" && mkdir -p "$stage"/{report,evidence,container}
cp "$here/report/${team}_midterm_design_note.pdf" "$stage/report/"
cp "$here"/evidence/{results.csv,score.json,runtime_profile.csv,summary.json,ablation_study.csv,failure_analysis.md,reproduce.sh} "$stage/evidence/"
[ -f "$here/evidence/package_versions.txt" ] && cp "$here/evidence/package_versions.txt" "$stage/evidence/"
cp "$sub/Dockerfile" "$sub/requirements.txt" "$sub/gpu_check.py" "$stage/container/"
cp "$here/DECLARATIONS.md" "$stage/"
cp -r "$sub/frozen" "$stage/frozen"

# --- name check: text files, the solution tar listing and contents, the image metadata -----------------
hits=0
if grep -rIlP -i "$BANNED" "$stage" --exclude='*.tar' >/dev/null; then
  echo "banned name in:" >&2; grep -rIlP -i "$BANNED" "$stage" --exclude='*.tar' >&2; hits=1
fi
tmp="$(mktemp -d)"; trap 'rm -rf "$tmp"' EXIT
pdf="$stage/report/${team}_midterm_design_note.pdf"   # grep -I skips binary files: check the PDF's text
if command -v pdftotext >/dev/null; then
  if pdftotext "$pdf" - | grep -iP "$BANNED" >/dev/null; then echo "banned name in the report PDF" >&2; hits=1; fi
  if pdfinfo "$pdf" | grep -iP "$BANNED|^Author" >&2; then echo "check the PDF metadata above" >&2; fi
else
  echo "note: pdftotext missing, check the report PDF by hand" >&2
fi
tar -xf "$stage/frozen/solution.tar" -C "$tmp" --exclude='*.safetensors' --exclude='*.ckpt' --exclude='*.npy'
if grep -rIlP -i "$BANNED" "$tmp" >/dev/null; then
  echo "banned name inside solution.tar:" >&2; grep -rIlP -i "$BANNED" "$tmp" >&2; hits=1
fi
img="${IMAGE:-team4389:mid2}"   # the tag that was frozen (freeze.json holds only its digest)
if [ -n "$img" ] && docker image inspect "$img" >/dev/null 2>&1; then
  if { docker image inspect "$img"; docker history --no-trunc "$img"; } | grep -iP "$BANNED" >/dev/null; then
    echo "banned name in docker inspect/history of $img" >&2; hits=1
  fi
else
  echo "note: check the team image by hand: docker history --no-trunc <image>; docker inspect <image>" >&2
fi
[ "$hits" = 0 ] || { echo "fix the names above before submitting" >&2; exit 1; }

# report/, evidence/, container/, frozen/ and DECLARATIONS.md sit at the root of the ZIP (guidelines section 2)
rm -f "$out/${team}_midterm_submission.zip"
(cd "$stage" && zip -qr -0 -X "../${team}_midterm_submission.zip" report evidence container frozen DECLARATIONS.md)
ls -la "$out/${team}_midterm_submission.zip"
