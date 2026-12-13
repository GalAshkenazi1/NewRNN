#!/usr/bin/env bash
# The PCA figures with all four paired networks in one grid:
#
#     Gaussian  /  Gaussian + spatial  /  signed log-normal  /  log-normal + spatial
#
#   bash research/pipeline/metrics/make_quad_figures.sh
#
# Same plotting code as the other two corpora -- `--axis quad` only swaps which column
# distinguishes one row from the next (see research/pipeline/metrics/series_axis.py), so these are the
# same figures as results/plots/{sweep_1_12,weight_families}/pcs/figures, read across
# the weight law instead of within one corpus.
#
# THE GAUSSIAN ROW COMES OUT OF THE LEVY CORPUS, at alpha = 2, because a symmetric
# alpha-stable law at alpha = 2 IS a Gaussian -- the two samplers differ only by sqrt(2)
# in scale, which the per-network gain ladder divides out. There is no recorded `gauss`
# family. Consequence: that row is N = 3000 and the other three are N = 3025 (the 55 x 55
# sheet the spatial kernel needs), which is why the titles say "N = 3000-3025".
#
# Runs in ~90 s. Both corpora must already be projected (`pca_project.jl`).
set -euo pipefail
cd "$(dirname "$0")/../.."

LEVY=results/pcs/levy_n3000
FAM=results/pcs/families_n3025
OUT=results/plots/families_n3025/quad

DIRS=(--pcs-dir "$LEVY" --pcs-dir "$FAM")
CLS=(--classes results/metrics/levy_n3000/stateClass/values.csv \
     --classes results/metrics/families_n3025/fullN/values.csv)

for k in 2 3; do
  for drive in autonomous driven; do
    for gains in ladder landmarks; do
      python3 research/pipeline/plots/plot_pcs.py --axis quad --n-pc "$k" --drive "$drive" \
              --gains "$gains" "${DIRS[@]}" "${CLS[@]}" --out-dir "$OUT/${k}PC"
    done
  done
  python3 research/pipeline/plots/plot_pc_variance.py --axis quad --n-pc "$k" \
          "${DIRS[@]}" "${CLS[@]}" --out-dir "$OUT/${k}PC"
done

echo
find "$OUT" -type f | sort
