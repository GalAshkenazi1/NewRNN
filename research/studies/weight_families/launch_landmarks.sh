#!/usr/bin/env bash
# launch_landmarks.sh — the landmark stage, one run per weight family.
#
#   ./studies/weight_families/launch_landmarks.sh 1      # pilot: 1 realization per parameter
#   ./studies/weight_families/launch_landmarks.sh 8      # the full stage, RESUMES the pilot
#
# Each family gets its own --output-root, so resume paths are unambiguous and two runs can
# never land in the same q2v3_<timestamp> directory. Sequential, not concurrent: this box
# saturates at ~2.5 effective cores (notes: compute_box.md), so parallel runs would only
# contend, and sequential keeps the per-unit timing readable.
set -euo pipefail
cd "$(dirname "$0")/../.."
N_REAL="${1:-8}"
THREADS="${THREADS:-10}"
ROOT=results/landmarks/families_n3025

run_family () {
  local family="$1" params="$2"; shift 2
  local out="$ROOT/$family"
  local resume=""
  # Resume the single existing run dir if there is one; the fingerprint does not cover
  # n_realizations, so topping the pilot up to 8 is additive and keeps realization 1.
  if [ -d "$out" ]; then
    local dirs; dirs=$(find "$out" -maxdepth 1 -name 'q2v3_*' -type d | sort)
    local n; n=$(printf '%s\n' "$dirs" | grep -c . || true)
    if [ "$n" -gt 1 ]; then echo "ERROR: $out has $n run dirs; pass one explicitly" >&2; exit 1; fi
    [ "$n" -eq 1 ] && resume="--resume $(printf '%s' "$dirs")"
  fi
  echo "=== $family  params=$params  n=$N_REAL  ${resume:-(new run)} ==="
  julia --project=. -t "$THREADS" research/studies/weight_families/src/run_landmarks.jl \
      --family "$family" --params "$params" --n-realizations "$N_REAL" \
      --output-root "$out" $resume "$@"
}

run_family gauss                  0.0
run_family lognormal              0.5,1.0,1.5
run_family gauss_plus_spatial     0.01,0.032,0.05
run_family lognormal_plus_spatial 0.01,0.032,0.05 --sigma 1.0
echo "ALL LANDMARK RUNS DONE"
