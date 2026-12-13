#!/usr/bin/env bash
# launch_recordings.sh — Stage 2: record trajectories for one weight family at one parameter.
#
#   ./studies/weight_families/launch_recordings.sh lognormal 1.0
#   ./studies/weight_families/launch_recordings.sh gauss_plus_spatial 0.032
#
# One family per invocation, and DELIBERATELY not a loop over all of them: which parameter
# value is worth 39 GB is decided at the gate, from the landmark ratios, not in advance.
#
# Autonomous first, then driven, SEQUENTIALLY. Two concurrent sweeps would race on
# results/data/<corpus>/index.csv -- append_index!'s ReentrantLock is per-process -- and this box is
# memory-bandwidth bound anyway (notes: compute_box.md), so concurrency buys nothing.
set -euo pipefail
cd "$(dirname "$0")/../.."
FAMILY="${1:?usage: launch_recordings.sh <family> <param> [extra flags]}"
PARAM="${2:?usage: launch_recordings.sh <family> <param> [extra flags]}"
shift 2
THREADS="${THREADS:-10}"
N="${N:-3025}"
N_REAL="${N_REAL:-6}"
LM_ROOT=results/landmarks/families_n3025/$FAMILY

dirs=$(find "$LM_ROOT" -maxdepth 1 -name 'q2v3_*' -type d 2>/dev/null | sort)
[ -z "$dirs" ] && { echo "ERROR: no landmark run under $LM_ROOT — run the landmark stage first" >&2; exit 1; }
[ "$(printf '%s\n' "$dirs" | grep -c .)" -gt 1 ] && { echo "ERROR: several landmark runs under $LM_ROOT" >&2; exit 1; }
LM="$dirs"

echo "family=$FAMILY  param=$PARAM  N=$N  realizations=$N_REAL  landmarks=$LM"
df -h --output=avail . | tail -1 | xargs echo "free space before:"

for drive in autonomous driven; do
  extra=""; [ "$drive" = driven ] && extra="--sigma 0.01"
  echo "=== $FAMILY $PARAM — $drive ==="
  julia --project=. -t "$THREADS" research/pipeline/recordings/src/v2_autonomous/src/run.jl --sweep \
      --"$drive" $extra \
      --family "$FAMILY" --alphas "$PARAM" --N "$N" \
      --n-realizations "$N_REAL" --n-record 15000 --warmup-T 2000 --stride 1 \
      --no-metrics --save-trajectories \
      --q2-run-dir "$LM" --tag "wf_${FAMILY}_${drive}" "$@"
done
df -h --output=avail . | tail -1 | xargs echo "free space after:"
echo "DONE $FAMILY $PARAM"
