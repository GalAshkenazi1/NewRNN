#!/bin/bash
# Q2 v3 — ALPHA GAP FILL 2: uniform 0.05 resolution across 1.25 .. 1.75.
#
# After the first fill the alpha axis is 0.05-spaced at both ends and 0.125-spaced in the middle:
#
#   1.00 1.05 1.10 1.15 1.20 1.25 ... 1.375 ... 1.50 ... 1.625 ... 1.75 1.80 1.85 1.90 1.95 2.00
#        |<------ 0.05 ------>|      |<--------- 0.125 --------->|      |<----- 0.05 ----->|
#
# These eight values close that middle band, leaving a uniform 0.05 grid from 1.00 to 2.00:
#
#   1.30 1.35 1.40 1.45   1.55 1.60 1.65 1.70
#
# WHAT THIS RUN CAN AND CANNOT BUY. On the combined 15-alpha grid only ONE of 14 adjacent pairs
# separates the ratio g*_MLE/g*_eig by more than 2 sigma (1.95 -> 2.00); 6 of 14 are under 1 sigma.
# Halving the spacing shrinks the true difference between neighbours while leaving the per-alpha
# bootstrap noise where it is, so these eight points are NOT expected to resolve local structure in
# the ratio. What they do buy is a uniformly spaced axis -- no interpolation artifacts, no reader
# wondering whether a kink at 1.375 is physics or grid -- and, more usefully, eight more independent
# 150-network samples of the per-network plateau statistics, which is where the real signal lives
# (the fraction of networks with no resolvable plateau runs 0.00 at alpha>=1.9 to 0.66 at alpha=1.0
# with Wilson CIs that DO separate).
#
# Same N, master_seed, acc_T, probe factors, threshold and exclusion rules as both earlier runs --
# verified, not assumed: see source_fingerprint.txt in the output directory, and the config
# assertion in results_combined/.../README.md. Own output root, so nothing existing is touched:
#
#     research/pipeline/landmarks/src/v3/results_alpha_fill2/q2v3_<timestamp>/
#
#   ./research/pipeline/landmarks/src/v3/launch_alpha_fill2.sh
#   THREADS=6 ./research/pipeline/landmarks/src/v3/launch_alpha_fill2.sh
#   ./research/pipeline/landmarks/src/v3/launch_alpha_fill2.sh --resume <DIR>
#
# Cost: 8 alphas x 150 realizations = 1200 units. The first fill measured 84 thread-s/eval and
# 20.3 evals/unit, so about 31 h on 18 threads.
set -euo pipefail
cd "$(dirname "$0")/../../.."

THREADS="${THREADS:-18}"
ALPHAS="${ALPHAS:-1.30,1.35,1.40,1.45,1.55,1.60,1.65,1.70}"
ROOT="$(pwd)/research/pipeline/landmarks/src/v3/results_alpha_fill2"
TS="$(date +%Y%m%dT%H%M%S)"
LOG="research/pipeline/landmarks/src/v3/alpha_fill2_$TS.log"
FP="$(mktemp)"

# Recorded BEFORE the run, from the tree the run is about to load. Moved into the output directory
# once run.jl has created it; if the run dies first, the hash file is still beside the log.
./research/pipeline/landmarks/src/v3/fingerprint_sources.sh > "$FP"
cp "$FP" "research/pipeline/landmarks/src/v3/alpha_fill2_${TS}_sources.txt"
echo "source fingerprint recorded:"; sed -n '2,4p' "$FP"

echo "pre-flight..."
julia --project=. -t 4 research/pipeline/landmarks/src/v3/src/verify.jl \
    || { echo "VERIFY FAILED — not launching"; exit 1; }

echo "launching on $THREADS threads; log -> $LOG"
set +e
julia --project=. --threads="$THREADS" \
    research/pipeline/landmarks/src/v3/src/run.jl \
    --alphas "$ALPHAS" --output-root "$ROOT" "$@" 2>&1 | tee "$LOG"
rc=${PIPESTATUS[0]}
set -e

# Newest run directory under ROOT -- the one this invocation just created (or resumed).
d="$(ls -1dt "$ROOT"/q2v3_* 2>/dev/null | head -1 || true)"
if [[ -n ${d:-} && -d $d ]]; then
    cp "$FP" "$d/source_fingerprint.txt"
    echo "source fingerprint -> $d/source_fingerprint.txt"
fi
rm -f "$FP"
exit "$rc"
