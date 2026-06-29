#!/usr/bin/env bash
# Bash orchestrator for the N=1258 big-N sweep.
#
# Launches Julia repeatedly (up to MAX_ROUNDS times), each in a fresh process
# so the CUDA allocator is re-initialized — the natural fix for GPU OOM errors.
# Stops early once all 88 conditions are done or abandoned.
#
# Usage (from tmux 'big_n_1258', repo root):
#   bash research/n_dim/src/run_big_n_1258.sh
set -euo pipefail
cd "$(dirname "$0")/../../.."    # always run from repo root

STATE_FILE="research/n_dim/temp/big_n_1258_state.json"
LOG_PREFIX="research/n_dim/temp/big_n_1258_stdout_round"
MAX_ROUNDS=4
ROUND=1

mkdir -p research/n_dim/temp

while [ "$ROUND" -le "$MAX_ROUNDS" ]; do
    echo ""
    echo "=============================== Round $ROUND / $MAX_ROUNDS ==============================="
    echo "Start: $(date)"
    echo ""

    julia --project=. --threads 20 \
        research/n_dim/sweeps/run_big_n_1258_sweep.jl \
        2>&1 | tee "${LOG_PREFIX}_${ROUND}.log"

    # Parse the SWEEP_STATUS line written by the Julia script.
    # If Julia hard-crashes (CUDA segfault, OOM in C layer, etc.) the line may
    # be absent entirely.  Default PENDING=0, FAILED=1 forces another retry
    # round rather than silently declaring success.
    STATUS=$(grep "^SWEEP_STATUS" "${LOG_PREFIX}_${ROUND}.log" 2>/dev/null | tail -1 || true)
    PENDING=$(echo "$STATUS" | grep -oP 'pending=\K[0-9]+' || true)
    FAILED=$(echo  "$STATUS" | grep -oP 'failed=\K[0-9]+'  || true)
    PENDING=${PENDING:-0}
    FAILED=${FAILED:-1}
    REMAINING=$(( PENDING + FAILED ))

    echo ""
    echo "Round $ROUND done. Remaining: $REMAINING  (pending=$PENDING, failed=$FAILED)"
    echo "End: $(date)"

    if [ "$REMAINING" -eq 0 ]; then
        echo ""
        echo "All conditions complete (or abandoned after $MAX_ROUNDS attempts) — exiting loop."
        break
    fi

    ROUND=$(( ROUND + 1 ))
done

echo ""
echo "============================= Final status ============================="
FINAL_LOG="${LOG_PREFIX}_${ROUND}.log"
if [ -f "$FINAL_LOG" ]; then
    grep "^SWEEP_STATUS" "$FINAL_LOG" | tail -1 || echo "(no SWEEP_STATUS line found)"
fi
echo "State file: $STATE_FILE"
