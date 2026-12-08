# The four paired networks in one grid

    Gaussian  |  Gaussian + spatial  |  signed log-normal  |  log-normal + spatial

Rebuild: `bash metrics/src/make_quad_figures.sh` (~90 s, read-only on the recordings).

These are the SAME figures as `metrics/results/sweep_1_12/pcs/figures/` and
`metrics/results/weight_families/figures/pcs/`, drawn by the same code with
`--axis quad`. Only the grid rows differ: the weight law instead of the tail index.

## Where the Gaussian row comes from

There is no recorded `gauss` family, and it is not missing. A symmetric alpha-stable law
**at alpha = 2 IS a Gaussian** — the two samplers differ only by a factor sqrt(2) in
scale, and the gain ladder is built from each network's own landmarks, so the factor
divides out. The Gaussian landmark run (R1) existed to check exactly this, and it
reproduced the alpha = 2 ratio. So the Gaussian row is `levy, alpha = 2`.

Consequence: **that row is N = 3000 and the other three are N = 3025** (the 55 x 55 sheet
the spatial kernel needs). The titles say `N = 3000-3025` rather than one number.

## Files

| | |
|---|---|
| `{2,3}PC/pc{2,3}_<drive>_median_ladder.png` | 5 rungs across the whole ladder |
| `{2,3}PC/pc{2,3}_<drive>_median_landmarks.png` | each landmark with its neighbours |
| `{2,3}PC/pc_var_by_quad.png` | variance against gain, one panel per family |
| `{2,3}PC/pc_var_surface.png` | the same as a (family x rung) scatter |

## What the figures show

Median variance held by the first three PCs, autonomous (driven agrees to ~2 points):

| rung | Gaussian | Gauss + spatial | log-normal | log-norm + spatial |
|---|---|---|---|---|
| g*_MLE | 73.1% | 88.6% | 74.3% | 87.8% |
| 1.35 x g*_MLE | 2.5% | 58.5% | 2.8% | 54.2% |
| 2 x g*_MLE | **1.1%** | **41.3%** | **1.1%** | **39.7%** |

Two readings, both visible in the panels:

1. **The two bases are the same network.** Gaussian and signed log-normal agree to within
   0.1-1.2 points at every rung above the edge. Heavy-ish tails in the weight magnitudes
   do not change the dimensionality of the attractor.
2. **Structure does, and it does not wash out.** Deep in the chaotic regime the two
   unstructured families collapse into a cloud the 3-PC picture barely touches (1.1%),
   while both spatial families still hold ~40% in three components — a factor of ~36.
   The spatial panels at `mle x 2.0` are still recognisable ribbons; the unstructured
   ones are round dust.

The bold red percentage in each panel title is that panel's own figure. Read it before
reading the shape: a round blob at 1% variance is a shadow, not a sphere.
