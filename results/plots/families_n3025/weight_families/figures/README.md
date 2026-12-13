# The sweep figures, redrawn for the three new weight families

Every figure under `metrics/results/sweep_1_12/` has a counterpart here, drawn by the
**same code** — `metrics/src/plot_*.py` with `--axis family`. Nothing was re-styled, re-
scaled or re-captioned for this corpus: the panels, bands, rungs, colours, log axes,
drop rules and footnotes are the ones the α sweep uses. The only change is which column
distinguishes one panel or curve from the next (`metrics/src/series_axis.py`).

Rebuild the whole set with

    bash metrics/src/make_family_figures.sh      # ~2 min

The PCA figures additionally need `metrics/src/pca_project.jl --families ...` to have been
run; it writes `../pcs/` (648 score files + `pcs_index.csv`, 3.5 min).

## What corresponds to what

| sweep_1_12 | here | count |
|---|---|---|
| `combined/stack_alpha_<a>.png` | `combined/stack_<family>.png` | 5 → **3** |
| `covPR/figures/` | `covPR/` | 5 |
| `corrPR/figures/` | `corrPR/` | 5 |
| `entropy/figures/{mpe_mf_1,rqa_entr}/` | `entropy/{mpe_mf_1,rqa_entr}/` | 5 each |
| `svca/figures/{n_reliable,slope}/` | `svca/{n_reliable,slope}/` | 5 each |
| `scaleDep/figures/` | `scaleDep/` | 4 |
| `pcs/figures/{2PC,3PC}/` | `pcs/{2PC,3PC}/` | 6 each |

51 files there, 49 here — the difference is `combined/`, which is one figure per series.

Inside each `plot_pr.py` set the file names carry the axis, so `d_vs_alpha_at_gmle.png`
is `d_vs_family_at_gmle.png`, `d_vs_g_per_alpha.png` is `d_vs_g_per_family.png`, and
`nan_table_alpha_x_gain.png` is `nan_table_family_x_gain.png`. `summary.csv` is the same
table with its `alpha` column renamed `family`.

## Two things to know before reading them

**The family axis is categorical, the alpha axis was not.** The three families are
ordered here as *unstructured → Gaussian+spatial → log-normal+spatial*, which is an
editorial choice, not a parameter. In `d_vs_family_at_g*.png` and `pc_var_surface.png` a
line is drawn between the three markers because these are deliberate replicas of the
alpha figures; it does **not** mean anything interpolates between them. Read the markers.

**N is 3025 here, 3000 there.** The new families live on a 55×55 sheet. The metrics are
still at M = 3000 (and M = 64/256/1024 for the scale-dependent ones), exactly as in the
sweep, so the measurements are directly comparable; only the population they are drawn
from is 25 neurons larger. Every title says which.

## Source data

- `../fullN/values.csv` — pr_cov, pr_pear, entropy_all, svca, state_class at M = 3000
- `../scaleDep/values.csv` — sdpr, corr_dim at M = 64/256/1024
- `../pcs/` — per-recording top-3 PCs
- `../../../../data/index.csv` — the landmarks and the `family` column the join uses

648 recordings: 3 families × 2 drives × 18 rungs × 6 realizations.
