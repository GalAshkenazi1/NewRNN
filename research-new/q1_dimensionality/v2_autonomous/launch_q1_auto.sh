#!/bin/bash
# Q1 v2 — AUTONOMOUS D(M) sweep at alpha = 2. No input: the network runs on its own.
#
#   ./research-new/q1_dimensionality/v2_autonomous/launch_q1_auto.sh pilot
#   ./research-new/q1_dimensionality/v2_autonomous/launch_q1_auto.sh sweep
#   ./research-new/q1_dimensionality/v2_autonomous/launch_q1_auto.sh sweep --resume <DIR>
#   ./research-new/q1_dimensionality/v2_autonomous/launch_q1_auto.sh all     # verify, pilot, sweep
#
# `pilot` and `all` gate on viability: with no drive the network relaxes to the origin below chaos
# onset, so part of the gain ladder yields no measurement at all. A few dead rungs are EXPECTED and
# are kept in the sweep on purpose (where the measurement stops existing is itself the result), but
# run.jl exits 2 if fewer than three rungs are alive, because then there is no D(g) curve to draw
# and the sweep would only confirm that expensively.
#
# v1 had no launcher and was run by hand, which is why its exact invocation survives only in a log
# header. This one exists so the autonomous run is reproducible from the repo alone.
set -euo pipefail
cd "$(dirname "$0")/../../.."

THREADS="${THREADS:-18}"
SRC=research-new/q1_dimensionality/v2_autonomous/src
MODE="${1:-all}"; shift || true

verify() {
    echo "== pre-flight =="
    julia --project=. -t 2 "$SRC/verify.jl" \
        || { echo "VERIFY FAILED — not launching"; exit 1; }
}

pilot() {
    echo "== pilot: which rungs still have autonomous activity? =="
    julia --project=. -t "$THREADS" "$SRC/run.jl" --pilot
}

sweep() {
    local log="research-new/q1_dimensionality/v2_autonomous/q1auto_$(date +%Y%m%dT%H%M%S).log"
    echo "== sweep on $THREADS threads; log -> $log =="
    julia --project=. -t "$THREADS" "$SRC/run.jl" --sweep "$@" 2>&1 | tee "$log"
}

case "$MODE" in
    pilot)  verify; pilot ;;
    sweep)  sweep "$@" ;;
    all)    verify; pilot; sweep "$@" ;;
    *)      echo "usage: $0 {pilot|sweep|all} [--resume DIR]"; exit 1 ;;
esac
