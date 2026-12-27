#!/bin/bash
# The input and outputs are local and never become CI artifacts.
set -euo pipefail
umask 077
if (( $# < 3 || $# > 5 )); then
    echo 'usage: sweep_corpus.sh CORPUS OUT REFERENCE_SWEEP [BUILD [CANDIDATE_SWEEP]]' >&2
    exit 2
fi
corpus=$(cd "$1" && pwd -P)
root=$(cd "$(dirname "$0")/.." && pwd -P)
mkdir -p "$2"
out=$(cd "$2" && pwd -P)
case "$corpus/" in "$root/"*) echo 'Private corpus must be outside the checkout' >&2; exit 2;; esac
case "$out/" in "$root/"*) echo 'Reports must be outside the checkout' >&2; exit 2;; esac
export BAREMETAL_BVH_BUILDER=1 BAREMETAL_BVH_BRANCH=1 BAREMETAL_METAL_RT_TOP_REFIT=12
export BAREMETAL_RAY_QUERIES=1 BAREMETAL_SHADER_OPT=1201689600 BAREMETAL_SHADER_OPT_B=729096
sweep() {
    local binary=$1 label=$2
    test -x "$binary"
    test ! -e "$out/$label.tsv"
    nice -n 15 "$binary" "$corpus" -j 4 --no-cache >"$out/$label.partial" 2>"$out/$label.log"
    test -s "$out/$label.partial"
    mv "$out/$label.partial" "$out/$label.tsv"
    awk -F '\t' '{time+=$4; ok+=($2=="ok"); refused+=($2=="refused")} END {print "containers="NR, "ok="ok, "refused="refused, "sum_ms="time}' "$out/$label.tsv"
}
sweep "$3" reference
if (( $# >= 4 )); then
    "$4/martini" shader-info "$corpus"
fi
if (( $# == 5 )); then
    if [[ "$3" -ef "$5" ]]; then echo 'Reference and candidate must differ' >&2; exit 2; fi
    sweep "$5" candidate
    "$4/compare-sweeps" "$out/reference.tsv" "$out/candidate.tsv"
else
    echo 'No candidate supplied. Only the reference translation was timed.' >&2
fi
