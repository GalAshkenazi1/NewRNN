# covPR — covariance participation ratio over the first N=3000 corpus

`pr_cov` at **M = N = 3000**, 1 repeat (at M = N the row permutation is a relabelling, so
repeats would be identical), over **all 1080 recordings** of the 2026-12-01 sweep:
α ∈ {1, 1.25, 1.5, 1.75, 2}, 18 gain rungs, 6 realizations, autonomous and driven.

```
values.csv              3240 rows = 1080 × (pr, collapsed, n_dropped).  Gitignored.
manifest.json           selection, metric params, git_sha
figures/
  d_vs_g_per_alpha.png        D against gain, one panel per α, both landmarks marked
  d_vs_alpha_at_gmle.png      D at the g*_MLE rung against α
  d_vs_alpha_at_geig.png      D at the g*_eig rung against α
  nan_table_alpha_x_gain.png  α × rung, each cell = how many of the 6 gave NaN
  summary.csv                 median/min/max and n, n_nan per drive × α × rung
```

Regenerate:

```bash
julia --project=. -t 16 metrics/src/run_metrics.jl \
    --metrics pr_cov --m-grid 3000 --repeats 1 --out metrics/results/sweep_1_12/covPR
python3 metrics/src/plot_pr.py metrics/results/sweep_1_12/covPR
```

24.3 min for the metric (I/O bound — 389 GB of trajectories read, ~4 of 16 cores busy),
seconds for the figures.

## What is missing from the table, and why

**114 of 1080 cells are `pr = NaN, collapsed = 1`, every one of them autonomous.** 90 are the
three rungs below `g*_eig` at every α — an autonomous network there relaxes to x = 0, so PR is
undefined rather than small. The other **24 are scattered across the window rungs** (`u = 0.05`
… `g*_MLE`) at α ≤ 2, and one is at the `g*_eig` rung itself (α = 1.5). Those are the
interesting ones: crossing `g*_eig` does **not** guarantee a live attractor in every
realization, so "above the eigenvalue threshold" and "has sustained activity" are not the same
statement at N = 3000. No driven recording collapsed.

`nan_table_alpha_x_gain.png` is the map of this: rows are the 18 rungs ordered by median gain,
columns are α, each cell counts NaNs out of 6, one panel per drive. The driven panel is all
zeros. In the autonomous panel the bottom three rows are solid 6s (below `g*_eig`), and the
interesting part is the thin ragged band just above them — **α = 1.75 is the only α with a
clean window**, while α = 1, 1.25, 1.5 and even 2 lose one or two realizations at
`u = 0.05 … 0.5`.

The D(.) figures drop collapsed cells rather than plotting them as zero. `summary.csv` reports
both `n` and `n_nan` per cell, so a thinned group is visible there.

## Three things the figures say

- **The driven U-curve is present and is strongest at α = 2.** Below `g*_eig` the driven D is
  large (≈2000 at α = 2), falls to a minimum near the landmarks, then rises with gain. The
  autonomous curve has no such branch: it starts where activity starts.
- **D at `g*_MLE` separates the two drives by α.** Autonomous D is flat at ≈3–4 for every α —
  at chaos onset the autonomous state is low-dimensional regardless of tail weight. Driven D
  falls from ≈48 at α = 1 to ≈4 at α = 2, meeting the autonomous value exactly where the tails
  become Gaussian.
- **The two landmarks give opposite α trends, and that is the useful part.** At `g*_eig` the
  driven D *rises* with α (≈17 → ≈138); at `g*_MLE` it *falls* (≈48 → ≈4). Between the two
  landmarks is exactly where heavy tails and the Gaussian case swap which one carries more
  dimensionality, so "driven dimensionality against α" has no sign until the gain is said.
  Autonomous D at `g*_eig` is ≈1–2 at every α: the state there is barely more than
  one-dimensional, which is what a network sitting on the edge should look like.

## Limits

- One M only. This says nothing about D(M) under subsampling; that needs an M grid, which
  resumes into this same directory and computes only the new cells (but re-reads the corpus).
- `g*_eig` and `g*_MLE` are per-realization, so a vertical line in `d_vs_g_per_alpha.png` is
  the median and the shaded band is the min..max spread. Where the band is wide (α = 1),
  reading D "at the landmark" off the median line is wrong; use the per-realization curves.
- Covariance PR, not correlation PR. The two differ by how unequal the neurons' variances are
  (`studies/s6_dm_hyperbola`), and that difference is not measured here.
