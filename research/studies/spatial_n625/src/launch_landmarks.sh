#!/usr/bin/env bash
# Landmarks for the N = 625 (25x25) corpus: three new spatial families plus two controls.
# Sequential on purpose -- this box saturates at ~2.5 effective cores.
set -u
cd "$(dirname "$0")/../../.."
N_REAL="${1:-8}"
THREADS="${THREADS:-10}"
ROOT=results/landmarks/spatial_n625
LOG="${LOG:-$ROOT}"

run_family () {
  local family="$1"; shift
  local params="$1"; shift
  local out="$ROOT/$family"
  mkdir -p "$out"
  local resume=""
  local existing
  existing=$(find "$out" -maxdepth 1 -name 'q2v3_*' -type d 2>/dev/null | sort)
  if [ "$(echo "$existing" | grep -c .)" -gt 1 ]; then
    echo "!! several q2v3_* dirs under $out; refusing to guess"; return 1
  elif [ -n "$existing" ]; then
    resume="--resume $existing"
  fi
  echo "=== $family  ($params)  $(date '+%F %T') ==="
  julia --project=. -t "$THREADS" research/studies/weight_families/src/run_landmarks.jl \
      --family "$family" --params "$params" --N 625 --side 25 \
      --n-realizations "$N_REAL" --output-root "$out" $resume "$@" \
      > "$LOG/lm_$family.log" 2>&1
  echo "    exit=$?  units: $(wc -l < "$(find "$out" -name units.csv | head -1)" 2>/dev/null || echo 0)"
}

run_family gauss              0.0
run_family gauss_plus_spatial 0.032
run_family dog_spatial        0.01,0.032,0.05,0.1
run_family sparse_dale        0.5,1,2,4,8
run_family mult_spatial       0.5,1,2,4,8
echo "=== LANDMARKS DONE $(date '+%F %T') ==="
