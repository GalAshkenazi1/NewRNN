#!/usr/bin/env bash
# Bash wrapper for the N=1587 big-N sweep.
# Launches run_big_n_1587_sweep.jl in a loop; each round is a fresh Julia
# process (= fresh CUDA allocator) for natural OOM recovery.
# Stops automatically when PENDING + FAILED == 0.

set -euo pipefail

MAX_ROUNDS=10
LOG_PREFIX="research/n_dim/temp/big_n_1587_stdout_round"

echo "========================================"
echo " big-N 1587 sweep — bash launcher"
echo " MAX_ROUNDS: $MAX_ROUNDS"
echo " Log prefix: ${LOG_PREFIX}_N.log"
echo "========================================"

ROUND=1
while [ $ROUND -le $MAX_ROUNDS ]; do
    echo ""
    echo "--- Round $ROUND of $MAX_ROUNDS  ($(date '+%Y-%m-%d %H:%M:%S')) ---"
    julia --project=. --threads 20 research/n_dim/sweeps/run_big_n_1587_sweep.jl \
        2>&1 | tee "${LOG_PREFIX}_${ROUND}.log"

    STATUS=$(grep "^SWEEP_STATUS" "${LOG_PREFIX}_${ROUND}.log" 2>/dev/null | tail -1 || true)
    PENDING=$(echo "$STATUS" | grep -oP 'pending=\K[0-9]+'  || true)
    FAILED=$(echo  "$STATUS" | grep -oP 'failed=\K[0-9]+'   || true)

    PENDING=${PENDING:-0}
    FAILED=${FAILED:-1}     # assume work remains on parse failure

    REMAINING=$(( PENDING + FAILED ))
    echo "Round $ROUND complete — pending=$PENDING  failed=$FAILED  remaining=$REMAINING"

    if [ "$REMAINING" -eq 0 ]; then
        echo ""
        echo "All conditions done. Sweep complete."
        break
    fi

    if [ $ROUND -eq $MAX_ROUNDS ]; then
        echo "Reached MAX_ROUNDS=$MAX_ROUNDS with $REMAINING conditions remaining."
        exit 1
    fi

    ROUND=$(( ROUND + 1 ))
    echo "Pausing 30s before next round ..."
    sleep 30
done
