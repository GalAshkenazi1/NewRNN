#!/usr/bin/env bash
# run_sweep.sh — Run simulate.jl over the full parameter grid.
#
# Serial (default):
#   bash research/subsampling/src/run_sweep.sh
#
# Parallel (N workers via GNU parallel or xargs):
#   bash research/subsampling/src/run_sweep.sh --parallel 4
#
# Print commands only (for inspection or custom scheduling):
#   bash research/subsampling/src/run_sweep.sh --print-cmds

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
SIMULATE="$SCRIPT_DIR/simulate.jl"
OUTPUT_DIR="$SCRIPT_DIR/../data/trajectories"

# ── Parameter grid ────────────────────────────────────────────────────────────
N=2048
ALPHAS=(1.75 1.9 2.0)
G_RATIOS=(0.95 1.0 1.05)
N_SEEDS=5
# Top-k Lyapunov exponents. Default: max(M_VALUES)=2000 (much faster than full N=2048).
# Set to $N for the full spectrum.
LYAPUNOV_K=2000
# ─────────────────────────────────────────────────────────────────────────────

PARALLEL_JOBS=1
PRINT_CMDS=false

for arg in "$@"; do
    case "$arg" in
        --parallel=*) PARALLEL_JOBS="${arg#*=}" ;;
        --parallel)   shift; PARALLEL_JOBS="$1" ;;
        --print-cmds) PRINT_CMDS=true ;;
    esac
done

build_cmd() {
    local alpha="$1" g_ratio="$2" seed="$3"
    echo "julia --project=\"$REPO_ROOT\" \"$SIMULATE\" \
        --N $N --alpha $alpha --g-ratio $g_ratio --seed $seed \
        --lyapunov-k $LYAPUNOV_K \
        --output-dir \"$OUTPUT_DIR\""
}

# Collect all commands
CMDS=()
for alpha in "${ALPHAS[@]}"; do
    for g_ratio in "${G_RATIOS[@]}"; do
        for seed in $(seq 1 "$N_SEEDS"); do
            CMDS+=("$(build_cmd "$alpha" "$g_ratio" "$seed")")
        done
    done
done

if $PRINT_CMDS; then
    for cmd in "${CMDS[@]}"; do echo "$cmd"; done
    exit 0
fi

echo "Grid: N=$N, alphas=${ALPHAS[*]}, g_ratios=${G_RATIOS[*]}, seeds=1..$N_SEEDS"
echo "Total runs: ${#CMDS[@]}  |  parallel jobs: $PARALLEL_JOBS"
echo "Output dir: $OUTPUT_DIR"
echo "────────────────────────────────────────────────────────────"

if [ "$PARALLEL_JOBS" -gt 1 ]; then
    # Requires GNU parallel
    printf '%s\n' "${CMDS[@]}" | parallel -j"$PARALLEL_JOBS" bash -c '{}'
else
    for cmd in "${CMDS[@]}"; do
        echo "▶ $cmd"
        eval "$cmd"
    done
fi

echo "────────────────────────────────────────────────────────────"
echo "Done. Run subsample.jl next:"
echo "  julia --project=. research/subsampling/src/subsample.jl --input-dir $OUTPUT_DIR"
