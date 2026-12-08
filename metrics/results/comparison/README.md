# All eight connectivities, compared

Every figure from the weight-families report, redrawn across **all five α-stable tail
widths and the three new weight families** instead of a single α = 2 reference.

Rebuild with:

    cd studies/weight_families/report
    python3 build_comparison.py            # --out-dir to send it elsewhere

Each figure ships as `NN_name.png`, and `NN_name.csv` holds exactly the numbers it
plots. `comparison_all_families.pdf` is all of them in one file.

## The eight series

| series | n | colour role |
|---|---|---|
| α-stable α = 2, 1.75, 1.5, 1.25, 1 | 6 realizations each | one-hue sequential ramp, light → dark with increasing tail heaviness |
| signed log-normal (σ = 1) | 6 | categorical orange |
| Gaussian + spatial (c = 0.05) | 6 | categorical aqua |
| log-normal + spatial (c = 0.05) | 6 | categorical magenta |

α is an *ordered* parameter so it gets a ramp; the three families are unordered so they
get categorical hues. Both were checked with the dataviz validator, not by eye — the
ramp as an ordinal scale (lightness monotone, every adjacent ΔL ≥ 0.06, single hue) and
the families as a categorical set against a ramp blue (worst CVD ΔE 9.9, worst
normal-vision ΔE 16.9). Validating all eight as one categorical set fails by
construction, because adjacent ramp steps are *meant* to be close.

## Reading the x axes

The 18 rungs are identical in every series, but only parts of the ladder are comparable
on a shared continuous axis:

- **`g / g*_MLE`** — exactly equal across all eight on the nine rungs at or above chaos
  onset. Used by figures 02, 05, 08.
- **`u = (g − g*_eig)/(g*_MLE − g*_eig)`** — exactly equal on the seven rungs from the
  linear instability to onset. Used by figure 03.
- **rung position** — the only axis that spans all 18. Used by figures 06, 07.

The three rungs below the linear instability are not comparable on either normalised
axis, which is why no figure overlays them continuously.

## What the comparison added

Including every α changed three conclusions that the three-family report got from a
single α = 2 reference:

1. **The two axes dissociate.** Heavy tails dominate the *landmark* (ratio 1.19 → 1.96
   across the tail sweep; the spatial families' 1.44 and 1.68 fall inside that range).
   Spatial structure dominates *dimensionality* (PR 13 against 62 at α = 1). Figures 01
   and 04.
2. **The sign flip in scale-dependent PR is not about spatial structure.** It tracks the
   PR itself, continuously: local/global runs 0.81 → 2.25 as whole-network PR runs
   787 → 13, and α = 1 is already above 1 with no spatial structure at all. Same for
   SVCA/PR. Figures 10 and 13.
3. **Heavy tails make even the driven response low-dimensional.** Below the linear
   instability the noise-driven PR is ~2000 for α = 2, log-normal and both spatial
   families, but 188 at α = 1.75 and under 15 at α ≤ 1.25. Figure 07.

## Caveats carried over

- α-stable is N = 3000, the new families N = 3025; PR is measured at M = 3000 on both.
- Only one parameter value per new family was recorded (σ = 1, c = 0.05).
- Correlation dimension (figure 12) is above the Eckmann–Ruelle limit everywhere, so it
  ranks the series but does not estimate their dimension.
- sdPR (figure 10) is resolved over 0.05–0.35 decades of radius; read it as a direction
  of change, not a scaling exponent.
- Landmark ratios here use the 6 *recorded* realizations; the landmark stage measured 8
  per cell, in `studies/weight_families/results/ratio_by_family.csv`.
