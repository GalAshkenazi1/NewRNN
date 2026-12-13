#!/bin/bash
# Launch the full Q2 v3 sweep (1350 units, ~31 h on 18 threads). Resumable.
#
#   ./research/pipeline/landmarks/src/v3/launch_v3.sh
#   THREADS=6 ./research/pipeline/landmarks/src/v3/launch_v3.sh          # share the box
#   ./research/pipeline/landmarks/src/v3/launch_v3.sh --resume <DIR>     # continue a run
#
# Run verify.jl first -- it is free and it catches the two failures that would waste the whole run
# (a master_seed that measures the wrong networks, and a crossing rule that is not study 3's).
set -euo pipefail
cd "$(dirname "$0")/../../.."

THREADS="${THREADS:-18}"
LOG="research/pipeline/landmarks/src/v3/run_$(date +%Y%m%dT%H%M%S).log"

echo "pre-flight..."
julia --project=. -t 4 research/pipeline/landmarks/src/v3/src/verify.jl \
    || { echo "VERIFY FAILED — not launching"; exit 1; }

echo "launching on $THREADS threads; log -> $LOG"
exec julia --project=. --threads="$THREADS" \
    research/pipeline/landmarks/src/v3/src/run.jl "$@" 2>&1 | tee "$LOG"
