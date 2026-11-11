#!/usr/bin/env bash
# Q2 acc_T paired refinement: 9 alpha x 24 realizations = 216 units at mle_acc_T = 20000.
#
# Pairs against the completed run q2v2_mle_20261102T120953 (mle_acc_T = 5000) to measure the
# alpha-dependent convergence bias in g*_MLE, which distorts the Q1 `u` axis by ~33% at alpha=2.
# See research-new/deliberates/q2_acct_refinement_plan.md (AMENDMENT 2026-11-09).
#
# --master-seed 20261102 is MANDATORY. DEFAULT_MASTER_SEED is 20261021; omitting the flag gives
# 0/216 seed matches and silently destroys the pairing. Verified 2026-11-09: 216/216 with it.
set -euo pipefail

cd "$(dirname "$0")/../../.."          # repo root
THREADS="${THREADS:-18}"

exec julia --project=. --threads="$THREADS" \
    research-new/q2_critical_gain/v2/src/run.jl \
    --mode mle \
    --n-realizations 24 \
    --mle-acc-T 20000 \
    --master-seed 20261102 \
    "$@"
