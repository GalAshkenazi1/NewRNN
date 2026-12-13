#!/usr/bin/env bash
# Recordings for one family+param of the N = 625 corpus, both drives, into THIS study's
# own data root.
#
#   research/studies/spatial_n625/src/launch_recordings.sh sparse_dale 2.0
#   N_REAL=6 THREADS=16 research/studies/spatial_n625/src/launch_recordings.sh dog_spatial 0.05
set -u
cd "$(dirname "$0")/../../.."
FAMILY="${1:?usage: launch_recordings.sh <family> <param> [extra flags]}"
PARAM="${2:?usage: launch_recordings.sh <family> <param> [extra flags]}"
shift 2
THREADS="${THREADS:-14}"      # N = 625 needs 30 MB/worker, not 686 MB as at N = 3025
N_REAL="${N_REAL:-6}"
DATA_ROOT=results/data/spatial_n625
LM_ROOT=results/landmarks/spatial_n625/$FAMILY

LM=$(find "$LM_ROOT" -maxdepth 1 -name 'q2v3_*' -type d 2>/dev/null | sort | head -1)
[ -n "$LM" ] || { echo "no landmark run under $LM_ROOT -- run launch_landmarks.sh first"; exit 1; }
[ "$(find "$LM_ROOT" -maxdepth 1 -name 'q2v3_*' -type d | wc -l)" -eq 1 ] || {
  echo "several q2v3_* dirs under $LM_ROOT; refusing to guess"; exit 1; }

echo "family   : $FAMILY  param=$PARAM"
echo "landmarks: $LM"
echo "data root: $DATA_ROOT"
df -h . | tail -1

for drive in autonomous driven; do
  extra=""; [ "$drive" = driven ] && extra="--sigma 0.01"
  echo "=== $drive  $(date '+%F %T') ==="
  # --family-side 25 : Q1Config defaults to 55 and nothing else overrides it
  # --q2-v3-run-dir  : load_v3_mle does NO N check and would silently attach N=2000 values
  # --m-values ..625 : the default list ends at 2000 and validate rejects M > N
  julia --project=. -t "$THREADS" research/pipeline/recordings/src/v2_autonomous/src/run.jl --sweep \
      --"$drive" $extra \
      --family "$FAMILY" --alphas "$PARAM" --N 625 --family-side 25 \
      --n-realizations "$N_REAL" --n-record 15000 --warmup-T 2000 --stride 1 \
      --m-values 8,16,32,64,128,256,512,625 \
      --data-root "$DATA_ROOT" \
      --q2-run-dir "$LM" --q2-v3-run-dir "$LM" \
      --no-metrics --save-trajectories \
      --tag "sp625_${FAMILY}_${drive}" "$@"
  echo "    exit=$?"
done
du -sh "$DATA_ROOT"
