#!/usr/bin/env bash
# The full metric ladder over the N = 625 corpus, into this study's own metrics/ tree.
# Sequential: each stage streams the same 38 GB, so concurrency queues on disk not cores.
set -u
cd "$(dirname "$0")/../../.."
ROOT=results/metrics/spatial_n625
DATA=results/data/spatial_n625
LOG="${LOG:-$ROOT}"
mkdir -p "$ROOT"
run () {
  echo "=== $1  ($2, M=$3)  $(date '+%F %T') ==="
  julia --project=. -t 16 research/pipeline/metrics/run_metrics.jl \
      --metrics "$2" --m-grid "$3" --repeats 1 --data-root "$DATA" \
      --out "$ROOT/$1" > "$LOG/m_$1.log" 2>&1
  echo "    exit=$?  rows: $(wc -l < "$ROOT/$1/values.csv" 2>/dev/null || echo 0)"
}
# M = 625, never 3000: an out-of-range M is silently dropped and the set comes out empty
run basic    state_class,pr_cov,pr_pear  625
run svca     svca                        625
run entropy  entropy_all                 625
run scaleDep sdpr,corr_dim               64,256,625
echo "=== PCA $(date '+%F %T') ==="
julia --project=. -t 16 research/pipeline/metrics/pca_project.jl --data-root "$DATA" \
    --out "$ROOT/pcs" --stride 1 > "$LOG/m_pcs.log" 2>&1
echo "    exit=$?"
echo "=== METRICS DONE $(date '+%F %T') ==="
du -sh "$ROOT"
