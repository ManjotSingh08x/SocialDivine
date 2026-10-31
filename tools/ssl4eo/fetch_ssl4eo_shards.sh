#!/usr/bin/env bash
# Fetch SSL4EO-S12 v1.1 WebDataset shards from Hugging Face (embed2scale/SSL4EO-S12-v1.1).
#
# Layout on the Hub: <split>/<modality>/ssl4eos12_shard_NNNNNN.tar
#   split    : train | val
#   modality : S2RGB | S2L2A | S2L1C | S1GRD | DEM | NDVI | LULC
# Each shard holds ~512 *.zarr.zip samples (one location, four seasons).
#
# Usage:
#   tools/ssl4eo/fetch_ssl4eo_shards.sh [-s split] [-m modality] [-o out_dir] [-n] FIRST [LAST]
#
# Examples:
#   tools/ssl4eo/fetch_ssl4eo_shards.sh 1                 # train/S2RGB shard 1
#   tools/ssl4eo/fetch_ssl4eo_shards.sh -m S2L2A 1 5      # train/S2L2A shards 1..5
#   tools/ssl4eo/fetch_ssl4eo_shards.sh -s val 1          # val/S2RGB shard 1
#
# Downloads resume (curl -C -) and each file is checked against the size and
# SHA-256 the Hub reports (X-Linked-Size / X-Linked-ETag); -n skips the hash.
# Data is licensed by its providers; see the dataset card before redistributing.

set -euo pipefail

REPO_URL="https://huggingface.co/datasets/embed2scale/SSL4EO-S12-v1.1/resolve/main"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

split="train"
modality="S2RGB"
out_dir="${SCRIPT_DIR}/../../data/ssl4eo-s12-v1.1"
verify_hash=1

usage() { sed -n '2,20p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }

while getopts "s:m:o:nh" opt; do
    case "$opt" in
        s) split="$OPTARG" ;;
        m) modality="$OPTARG" ;;
        o) out_dir="$OPTARG" ;;
        n) verify_hash=0 ;;
        h) usage 0 ;;
        *) usage 1 ;;
    esac
done
shift $((OPTIND - 1))

[[ $# -ge 1 && $# -le 2 ]] || usage 1
first="$1"
last="${2:-$1}"

case "$split" in train|val) ;; *) echo "unknown split: $split" >&2; exit 1 ;; esac
case "$modality" in S2RGB|S2L2A|S2L1C|S1GRD|DEM|NDVI|LULC) ;; *) echo "unknown modality: $modality" >&2; exit 1 ;; esac
[[ "$first" =~ ^[0-9]+$ && "$last" =~ ^[0-9]+$ && 10#$first -ge 1 && 10#$last -ge 10#$first ]] \
    || { echo "shard range must be integers with 1 <= FIRST <= LAST" >&2; exit 1; }

dest="${out_dir}/${split}/${modality}"
mkdir -p "$dest"

# Prints "<size> <sha256>" from the Hub's redirect headers (no body download).
remote_meta() {
    curl -sSI --fail "$1" | tr -d '\r' | awk -F': ' '
        tolower($1) == "x-linked-size" { size = $2 }
        tolower($1) == "x-linked-etag" { gsub(/"/, "", $2); etag = $2 }
        END { print size, etag }'
}

failed=0
for ((i = 10#$first; i <= 10#$last; i++)); do
    name=$(printf "ssl4eos12_shard_%06d.tar" "$i")
    url="${REPO_URL}/${split}/${modality}/${name}"
    file="${dest}/${name}"

    if ! meta=$(remote_meta "$url" 2>/dev/null) || [[ -z "${meta// /}" ]]; then
        echo "[$name] not found on the Hub" >&2; failed=1; continue
    fi
    read -r want_size want_sha <<< "$meta"

    have_size=$(stat -c %s "$file" 2>/dev/null || echo 0)
    if [[ "$have_size" != "$want_size" ]]; then
        echo "[$name] downloading ($((want_size / 1048576)) MiB) -> $file"
        curl -L --fail -C - --retry 5 --retry-delay 5 -o "$file" "$url"
        have_size=$(stat -c %s "$file")
    else
        echo "[$name] already present"
    fi

    if [[ "$have_size" != "$want_size" ]]; then
        echo "[$name] size mismatch: have $have_size, expected $want_size" >&2
        failed=1; continue
    fi
    if [[ $verify_hash -eq 1 && -n "$want_sha" ]]; then
        have_sha=$(sha256sum "$file" | cut -d' ' -f1)
        if [[ "$have_sha" != "$want_sha" ]]; then
            echo "[$name] SHA-256 mismatch; delete the file and re-run" >&2
            failed=1; continue
        fi
        echo "[$name] OK (sha256 verified)"
    else
        echo "[$name] OK (size only)"
    fi
done

exit "$failed"
