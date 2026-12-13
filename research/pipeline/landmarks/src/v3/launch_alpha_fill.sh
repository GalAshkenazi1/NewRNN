#!/bin/bash
# Q2 v3 — ALPHA GAP FILL.
#
# The published v3 run measured alpha in {1.0, 1.25, 1.5, 1.75, 1.8, 1.85, 1.9, 1.95, 2.0}: 0.05
# resolution at the Gaussian end and 0.25 steps across the whole heavy-tailed half. Study 4 showed
# the interesting structure is in the coarse half -- onset g~ moves 1.878 -> 1.472 and the crossing
# slope drops 140x across the SINGLE step alpha 1.0 -> 1.25, so that factor is unresolved: it could
# be a smooth steepening or a transition at some alpha in between, and the existing grid cannot say.
#
# This run adds six alphas and changes nothing else -- same N, same master_seed, same acc_T, same
# rule, same code. It writes to its own output root so the published run is never touched and the
# two can be concatenated or analysed apart:
#
#     research/pipeline/landmarks/src/v3/results_alpha_fill/q2v3_<timestamp>/
#
# New alphas: 1.05 1.10 1.15 1.20   -- the 1.0->1.25 jump, at the same 0.05 step used near Gaussian
#             1.375 1.625           -- halves the two remaining 0.25 steps
# Afterwards no gap on the alpha axis is wider than 0.125.
#
#   ./research/pipeline/landmarks/src/v3/launch_alpha_fill.sh
#   THREADS=6 ./research/pipeline/landmarks/src/v3/launch_alpha_fill.sh
#   ./research/pipeline/landmarks/src/v3/launch_alpha_fill.sh --resume <DIR>
set -euo pipefail
cd "$(dirname "$0")/../../.."

THREADS="${THREADS:-18}"
ALPHAS="${ALPHAS:-1.05,1.10,1.15,1.20,1.375,1.625}"
ROOT="$(pwd)/research/pipeline/landmarks/src/v3/results_alpha_fill"
LOG="research/pipeline/landmarks/src/v3/alpha_fill_$(date +%Y%m%dT%H%M%S).log"

echo "pre-flight..."
julia --project=. -t 4 research/pipeline/landmarks/src/v3/src/verify.jl \
    || { echo "VERIFY FAILED — not launching"; exit 1; }

echo "launching on $THREADS threads; log -> $LOG"
exec julia --project=. --threads="$THREADS" \
    research/pipeline/landmarks/src/v3/src/run.jl \
    --alphas "$ALPHAS" --output-root "$ROOT" "$@" 2>&1 | tee "$LOG"
