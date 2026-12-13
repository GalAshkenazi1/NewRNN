#!/bin/bash
# Record the CONTENT of every source file a Q2 v3 run depends on.
#
# WHY THIS EXISTS. A run records `provenance.git_sha`, and both earlier v3 runs recorded the same
# one (95b63f4) -- but a sha says nothing about uncommitted changes, and this tree HAS them. Proving
# the two runs were produced the same way therefore meant comparing file mtimes against run start
# times by hand. This writes a content hash instead, so the next person can diff two runs' source
# state in one command rather than reconstructing it.
#
#   ./fingerprint_sources.sh                 # print to stdout
#   ./fingerprint_sources.sh <run_dir>       # write <run_dir>/source_fingerprint.txt
#
# Compare two runs:  diff <(cut -d' ' -f1,3 A/source_fingerprint.txt) <(cut -d' ' -f1,3 B/...)
set -euo pipefail
cd "$(dirname "$0")/../../.."

# The measurement path only. plots.jl is deliberately EXCLUDED: figures are regenerated from
# units.csv long after a run, so its content at run time says nothing about the data.
FILES=(
    src/HeavyRNN.jl src/types.jl src/dynamics.jl src/weights.jl src/recorders.jl
    src/simulate.jl src/sweeps.jl
    src/analysis/lyapunov.jl src/analysis/participation.jl src/analysis/diagnostics.jl
    src/analysis/svca.jl
    research/pipeline/landmarks/src/v3/src/q2.jl
    research/pipeline/landmarks/src/v3/src/run.jl
    research/pipeline/landmarks/src/v3/src/analysis.jl
    research/pipeline/landmarks/src/v3/src/verify.jl
)

out() {
    echo "# Q2 v3 source fingerprint"
    echo "# recorded_at $(date -Is)"
    echo "# git_sha     $(git rev-parse HEAD 2>/dev/null || echo unknown)"
    echo "# git_dirty   $(test -n "$(git status --porcelain 2>/dev/null)" && echo yes || echo no)"
    echo "#"
    echo "# sha256  mtime  path"
    for f in "${FILES[@]}"; do
        if [[ -f $f ]]; then
            printf '%s %s %s\n' "$(sha256sum "$f" | cut -c1-16)" \
                   "$(date -r "$f" +%Y-%m-%dT%H:%M:%S)" "$f"
        else
            printf '%-16s %-19s %s  (MISSING)\n' MISSING - "$f"
        fi
    done
    # entropy.jl is included by HeavyRNN.jl but defines no name used on the measurement path.
    # Hashed separately so a run can prove it was present without implying it was used.
    if [[ -f src/analysis/entropy.jl ]]; then
        echo "#"
        printf '%s %s %s  (loaded, not on the measurement path)\n' \
               "$(sha256sum src/analysis/entropy.jl | cut -c1-16)" \
               "$(date -r src/analysis/entropy.jl +%Y-%m-%dT%H:%M:%S)" src/analysis/entropy.jl
    fi
}

if [[ $# -ge 1 ]]; then
    mkdir -p "$1"
    out > "$1/source_fingerprint.txt"
    echo "wrote $1/source_fingerprint.txt"
else
    out
fi
