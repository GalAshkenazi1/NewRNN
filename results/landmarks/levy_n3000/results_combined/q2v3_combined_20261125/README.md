# Q2 v3 — combined run (published grid + alpha fill)

**DERIVED, NOT SIMULATED.** Nothing here was re-measured. `units.csv` and `eigen_curve.csv` are the
concatenation of two finished v3 runs; `probes/` are symlinks into them. Delete this directory and
it rebuilds in seconds from the two sources, which are untouched.

| source | alphas | units | started |
|---|---|---|---|
| `../../results/q2v3_20261118T162235` | 1.0, 1.25, 1.5, 1.75, 1.8, 1.85, 1.9, 1.95, 2.0 | 1350 | 2026-11-18 |
| `../../results_alpha_fill/q2v3_20261123T201603` | 1.05, 1.1, 1.15, 1.2, 1.375, 1.625 | 900 | 2026-11-23 |

**The merge is legitimate and that is asserted, not assumed.** Building `config.json` checks that the
two configs are identical in *every* key except `alphas` and `output_root`, and that the alpha sets
are disjoint; it raises otherwise. Both runs are the same `git_sha` (95b63f4), same `master_seed`,
same `N`, `mle_acc_T`, `bisect_rel_tol`, `mle_threshold`, probe factors and exclusion rules. Probe
filenames are keyed on alpha, so the 2250 symlinks have zero collisions.

## Regenerate

```
julia --project=. -e 'include("research-new/q2_critical_gain/v3/src/plots.jl");
  generate_run_figures_v3("<this dir>");
  generate_run_figures_v3("<this dir>"; rule=:seboot)'
```

## What the combined grid shows

15 alpha values, 2250 units, 1572 kept (69.9%).

| α | kept | excl% | g*_eig | g*_MLE | ratio | 95% CI | Δ | window % of g* |
|---|---|---|---|---|---|---|---|---|
| 1.000 | 85 | 43.3% | 0.1707 | 0.3109 | 1.877 | [1.743, 2.106] | 0.157 | 0.06% |
| 1.050 | 83 | 44.7% | 0.1736 | 0.3200 | 1.863 | [1.695, 2.021] | 0.147 | 0.06% |
| 1.100 | 79 | 47.3% | 0.2115 | 0.3402 | 1.619 | [1.513, 1.867] | 0.134 | 0.10% |
| 1.150 | 72 | 52.0% | 0.2287 | 0.3550 | 1.557 | [1.402, 1.742] | 0.120 | 1.08% |
| 1.200 | 85 | 43.3% | 0.2609 | 0.3749 | 1.379 | [1.283, 1.507] | 0.104 | 0.19% |
| 1.250 | 78 | 48.0% | 0.2689 | 0.3932 | 1.472 | [1.399, 1.552] | 0.126 | 1.93% |
| 1.375 | 83 | 44.7% | 0.3239 | 0.4643 | 1.377 | [1.319, 1.469] | 0.125 | 9.93% |
| 1.500 | 95 | 36.7% | 0.3813 | 0.5217 | 1.338 | [1.264, 1.417] | 0.131 | 8.21% |
| 1.625 | 103 | 31.3% | 0.4298 | 0.5600 | 1.284 | [1.248, 1.357] | 0.129 | 16.94% |
| 1.750 | 125 | 16.7% | 0.5015 | 0.6385 | 1.252 | [1.230, 1.290] | 0.129 | 14.21% |
| 1.800 | 125 | 16.7% | 0.5323 | 0.6658 | 1.246 | [1.211, 1.282] | 0.134 | 16.07% |
| 1.850 | 131 | 12.7% | 0.5695 | 0.7010 | 1.228 | [1.211, 1.264] | 0.137 | 15.46% |
| 1.900 | 138 | 8.0% | 0.6047 | 0.7365 | 1.211 | [1.200, 1.228] | 0.133 | 16.07% |
| 1.950 | 141 | 6.0% | 0.6524 | 0.7774 | 1.200 | [1.183, 1.211] | 0.129 | 15.40% |
| 2.000 | 149 | 0.7% | 0.6944 | 0.8170 | 1.174 | [1.165, 1.191] | 0.121 | 14.84% |

CI is a 4000-resample bootstrap of the per-unit `ratio` median over kept units. Every alpha is
`identifiable` in `censor_aware.csv` (censor-aware median == kept median at all 15).

**1. Onset rises smoothly as the tail gets heavier — no jump.** 1.174 at alpha=2 to 1.877 at
alpha=1, monotone within the CIs across all 15 values. The nine-point grid left a gap between 1.0
and 1.25 wide enough to look like a step; the fill closes it and there is no step.

**2. Delta stays put.** `g*_MLE - g*_eig` sits at 0.10-0.16 in gain units at every alpha, on a grid
where `g*_eig` itself moves 4x (0.17 to 0.69). So the 1.17 to 1.88 spread in the *ratio* is almost
entirely `g*_eig` shrinking, confirming the macroscopic-offset reading on a grid 1.7x denser.

**3. The plateau closes gradually, and that is the new result.** The right statistic is not the
median window width -- below alpha=1.625 that median is wildly uncertain (at alpha=1.375 its
bootstrap CI is [3.4%, 14.2%], which excludes nothing) because each alpha holds a mixture of
networks with a wide plateau and networks with none. The **fraction of networks with no resolvable
plateau at all** is a proportion, and it is smooth and monotone:

| α | no plateau | Wilson 95% CI |
|---|---|---|
| 1.000 | 56/85 = 0.66 | [0.55, 0.75] |
| 1.050 | 45/83 = 0.54 | [0.44, 0.65] |
| 1.100 | 39/79 = 0.49 | [0.39, 0.60] |
| 1.150 | 31/72 = 0.43 | [0.32, 0.55] |
| 1.200 | 37/85 = 0.44 | [0.33, 0.54] |
| 1.250 | 24/78 = 0.31 | [0.22, 0.42] |
| 1.375 | 20/83 = 0.24 | [0.16, 0.34] |
| 1.500 | 21/95 = 0.22 | [0.15, 0.31] |
| 1.625 | 11/103 = 0.11 | [0.06, 0.18] |
| 1.750 | 6/125 = 0.05 | [0.02, 0.10] |
| 1.800 | 6/125 = 0.05 | [0.02, 0.10] |
| 1.850 | 4/131 = 0.03 | [0.01, 0.08] |
| 1.900 | 0/138 = 0.00 | [0.00, 0.03] |
| 1.950 | 0/141 = 0.00 | [0.00, 0.03] |
| 2.000 | 0/149 = 0.00 | [0.00, 0.03] |

("no resolvable plateau" = `band_width <= 1.5 x bisect_rel_tol x g*_eig`, i.e. the bisection
bottomed out at its stopping floor.)

So the plateau does **not** vanish at a critical alpha. At alpha >= 1.9 every single network has a
measurable plateau; the proportion that has lost it grows steadily as the tail gets heavier, passing
half around alpha = 1.05-1.1. Heavy tails do not abolish the marginal plateau -- they make it
progressively rarer across networks, and the per-network variability, not a threshold in alpha, is
what the figure should show.

## Read before quoting

**1. Exclusion is 30% overall and strongly alpha-dependent** — 0.7% at alpha=2 against 43-52% below
alpha=1.25 (440 `bisect_inconsistent`, 222 `start_multistable`, 16 `non_monotone`). Every number
above is kept units only. At the heavy-tail end roughly half the networks are discarded because
their onset is not a single gain, so those medians describe the resolvable half.

**2. The alpha=1.2 ratio looks low and is not.** 1.379 sits below alpha=1.25's 1.472 and reads as a
dip. It is not one: its CI is [1.283, 1.507] and 1.25's is [1.399, 1.552], overlapping, and
`g*_eig` on **all** 150 draws is perfectly smooth through this region (0.2270, 0.2514, 0.2606 at
1.15, 1.20, 1.25). Per-unit `g*_eig` spread is the cause — IQR +/-18% at alpha=1.2 against +/-0.5%
at alpha=2 — so a median over ~80 selected units carries real noise there. **Do not read structure
into non-monotonicity below alpha=1.5; the CIs do not support it.**

**3. The window widths below alpha=1.25 are at the resolution floor,** not measurements. v3 stops
bisecting at `bisect_rel_tol x g*_eig` = 0.1% of `g*`, and the 0.06-0.19% entries are that floor.
They mean "narrower than the run could resolve", and the true plateau there may be far narrower
still. Only alpha >= 1.375 has a width the run actually resolved.

**4. The alpha=1 caveats carry over unchanged** from the published run's `FINDINGS.md`: the
threshold sits below its own bootstrap noise there, so alpha=1.0 and 1.05 are the weakest rows.
