#!/usr/bin/env bash
# sweep_july2.sh — Subsampling sweep, July 2026
#
# Grid: alpha in {1.0, 1.5, 2.0}, g_ratio in {0.9, 1.0, 1.1}, N=2000, 20 seeds
#       M values: 100, 200, ..., 1900 (step 100, 19 values)
#       n_groups: 20 random subsets per (seed, M)
#
# Total simulate runs: 3 × 3 × 20 = 180  (~3-4 min each)
# Parallelism: xargs -P (no GNU parallel required)
#
# Run all phases (default, 18 parallel jobs):
#   bash research/subsampling/sweep_july2.sh
#
# Run with custom parallelism:
#   bash research/subsampling/sweep_july2.sh --parallel 8
#
# Phase 2 only (subsample existing trajectories):
#   bash research/subsampling/sweep_july2.sh --subsample-only
#
# Print simulate commands without running:
#   bash research/subsampling/sweep_july2.sh --dry-run

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
SRC="$SCRIPT_DIR/src"
DATA_DIR="$SCRIPT_DIR/data/sweep_july2"
TRAJ_DIR="$DATA_DIR/trajectories"
SUB_DIR="$DATA_DIR/subsampling"

# ── Parameter grid ─────────────────────────────────────────────────────────────
N=2000
ALPHAS=(1.0 1.25 1.5 1.75 2.0)
G_RATIOS=(0.9 0.95 0.98 1.0 1.02 1.05 1.1)
N_SEEDS=20
N_GROUPS=20
# M values: 100, 200, ..., 1900 (all strictly < N=2000)
M_VALUES="100,200,300,400,500,600,700,800,900,1000,1100,1200,1300,1400,1500,1600,1700,1800,1900"
# ─────────────────────────────────────────────────────────────────────────────

PARALLEL_JOBS=18
SUBSAMPLE_ONLY=false
DRY_RUN=false

while [[ $# -gt 0 ]]; do
    case "$1" in
        --parallel)   PARALLEL_JOBS="$2"; shift 2 ;;
        --parallel=*) PARALLEL_JOBS="${1#*=}"; shift ;;
        --subsample-only) SUBSAMPLE_ONLY=true; shift ;;
        --dry-run)    DRY_RUN=true; shift ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

mkdir -p "$TRAJ_DIR" "$SUB_DIR"

# ── Phase 1: simulate ──────────────────────────────────────────────────────────

# Build the parameter list: one "alpha g_ratio seed" triple per line
PARAM_LIST=""
for alpha in "${ALPHAS[@]}"; do
    for g_ratio in "${G_RATIOS[@]}"; do
        for seed in $(seq 1 "$N_SEEDS"); do
            PARAM_LIST+="$alpha $g_ratio $seed"$'\n'
        done
    done
done

TOTAL_RUNS=$(echo -n "$PARAM_LIST" | grep -c '.')

if $DRY_RUN; then
    echo "=== Simulate commands ($TOTAL_RUNS total) ==="
    while IFS=' ' read -r alpha g_ratio seed; do
        echo "julia --project=\"$REPO_ROOT\" \"$SRC/simulate.jl\" --N $N --alpha $alpha --g-ratio $g_ratio --seed $seed --output-dir \"$TRAJ_DIR\""
    done <<< "$PARAM_LIST"
    exit 0
fi

if ! $SUBSAMPLE_ONLY; then
    echo "========================================================"
    echo "Phase 1: simulate"
    echo "  N=$N  alphas=${ALPHAS[*]}  g_ratios=${G_RATIOS[*]}  seeds=1..$N_SEEDS"
    echo "  Total runs: $TOTAL_RUNS  |  parallel jobs: $PARALLEL_JOBS"
    echo "  Estimated time: ~$(( TOTAL_RUNS * 4 / PARALLEL_JOBS )) min"
    echo "  Output: $TRAJ_DIR"
    echo "========================================================"

    # Write a temp runner script with paths pre-embedded — avoids export -f and quoting issues
    RUNNER=$(mktemp /tmp/sweep_runner.XXXXXX.sh)
    cat > "$RUNNER" << RUNNER_EOF
#!/usr/bin/env bash
exec julia --project="$REPO_ROOT" "$SRC/simulate.jl" \\
    --N $N --alpha "\$1" --g-ratio "\$2" --seed "\$3" \\
    --output-dir "$TRAJ_DIR"
RUNNER_EOF
    chmod +x "$RUNNER"

    # xargs -P for parallelism — reads "alpha g_ratio seed" triples, no quoting issues
    echo "$PARAM_LIST" | xargs -P "$PARALLEL_JOBS" -n3 "$RUNNER"
    rm -f "$RUNNER"

    echo ""
    echo "Phase 1 complete. $(ls "$TRAJ_DIR"/*.npz 2>/dev/null | wc -l) NPZ files written."
    echo ""
fi

# ── Phase 2: subsample ─────────────────────────────────────────────────────────

echo "========================================================"
echo "Phase 2: subsample"
echo "  M values: $M_VALUES"
echo "  n_groups=$N_GROUPS"
echo "  Output: $SUB_DIR"
echo "========================================================"

julia --project="$REPO_ROOT" "$SRC/subsample.jl" \
    --input-dir "$TRAJ_DIR" \
    --M-values  "$M_VALUES" \
    --n-groups  "$N_GROUPS" \
    --output-dir "$SUB_DIR"

echo ""
echo "Phase 2 complete. $(ls "$SUB_DIR"/*.json 2>/dev/null | wc -l) subsampling files written."
echo ""

# ── Phase 3: analyze + plot ────────────────────────────────────────────────────

echo "========================================================"
echo "Phase 3: analyze + plot"
echo "========================================================"

python3 "$SRC/analyze.py" \
    --input-dir "$SUB_DIR" \
    --meta-dir  "$TRAJ_DIR" \
    --output    "$DATA_DIR/results.csv"

python3 "$SRC/plot.py" \
    --results    "$DATA_DIR/results.csv" \
    --output-dir "$DATA_DIR/plots"

echo ""
echo "========================================================"
echo "Sweep complete."
echo "  Trajectories : $TRAJ_DIR"
echo "  Subsampling  : $SUB_DIR"
echo "  Results CSV  : $DATA_DIR/results.csv"
echo "  Plots        : $DATA_DIR/plots/"
echo "========================================================"
