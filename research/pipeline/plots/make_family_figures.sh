#!/usr/bin/env bash
# Every sweep_1_12 figure, redrawn for the three new weight families.
#
#   bash research/pipeline/metrics/make_family_figures.sh
#
# This is the same plotting code the Levy sweep uses -- `--axis family` only swaps which
# column distinguishes one panel from the next (see research/pipeline/metrics/series_axis.py). The two
# corpora are meant to be read side by side, so the figures are deliberate replicas:
# same panels, same bands, same rungs, same captions, down to the file names (with
# `alpha` -> `family` where the axis is named in one).
#
# Runs in ~2 min. `pca_project.jl --families ...` must have been run first; it writes
# the pcs/ directory the last two blocks read.
set -euo pipefail
cd "$(dirname "$0")/../.."

WF=results/metrics/families_n3025
FIG=$WF/figures
FULL=$WF/fullN/values.csv
SCALE=$WF/scaleDep/values.csv
CLS=$WF/fullN/values.csv          # state_class lives in the same table here
AXIS="--axis family"

# -- the four scalar-metric figure sets, one per (metric, quantity) ---------------
#    name                metric       quantity    extra
pr () { python3 research/pipeline/plots/plot_pr.py "$WF/fullN" --M 3000 $AXIS \
          --metric "$2" --quantity "$3" --out-dir "$FIG/$1" "${@:4}"; }

pr covPR             pr_cov      pr
pr corrPR            pr_pear     pr       --ylabel "D  (correlation PR)"
pr entropy/mpe_mf_1  entropy_all mpe_mf_1 --ylabel "permutation entropy (scale 1)"
pr entropy/rqa_entr  entropy_all rqa_entr
pr svca/n_reliable   svca        n_reliable
pr svca/slope        svca        slope

# -- the scale-dependent curves --------------------------------------------------
python3 research/pipeline/plots/plot_scale_dep.py "$WF/scaleDep" $AXIS --out-dir "$FIG/scaleDep"

# -- the three-measure stack, one figure per family ------------------------------
python3 research/pipeline/plots/plot_metric_stack.py $AXIS --out-dir "$FIG/combined" \
        --values "$FULL" --values "$SCALE"

# -- the PCA figures -------------------------------------------------------------
for k in 2 3; do
  for drive in autonomous driven; do
    for gains in ladder landmarks; do
      python3 research/pipeline/plots/plot_pcs.py $AXIS --n-pc "$k" --drive "$drive" \
              --gains "$gains" --pcs-dir "$WF/pcs" --classes "$CLS" \
              --out-dir "$FIG/pcs/${k}PC"
    done
  done
  python3 research/pipeline/plots/plot_pc_variance.py $AXIS --n-pc "$k" \
          --pcs-dir "$WF/pcs" --classes "$CLS" --out-dir "$FIG/pcs/${k}PC"
done

echo
echo "figures under $FIG:"
find "$FIG" -type f | sort
