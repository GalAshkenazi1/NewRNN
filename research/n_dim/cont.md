
## Done

- **PR(N) log-log + power-law fit**: `fitting.py` (`fit_power_law`,
  `fit_power_law_by_group`, `run_powerlaw_analysis`) + `plotting.py`
  (`plot_powerlaw_by_gratio`, `plot_powerlaw_by_alpha`). Works for any
  metric, not just PR.
- **Per-realization plots**: all `plot_by_*` functions take a
  `per_realization` bool, scattering individual seed values (from
  `results_by_seed.csv` via `load_results_by_seed`) alongside the mean +/-
  SE line.
- **Fixed y-axis across same-metric figures**: `fixate_y` parameter on
  `plot_by_metric` (computes global y-limits per metric across the whole
  dataset). No-op for `plot_by_gratio` / `plot_by_alpha` (see
  `plotting.md`).
- **New alpha color scheme**: alpha now colored via viridis (rank-based).
  Old hand-picked `ALPHA_COLORS_LEGACY` kept in `plotting.py` for
  reference/comparison.
- **Per-alpha plot with different g_ratios overlaid**: `plot_by_alpha` (one
  figure per alpha, lines per g_ratio), using a diverging coolwarm colormap
  centered at g_ratio=1.0 (cold=subcritical, hot=supercritical).
- **Tighter g_ratio search near g***: new standalone 225-condition sweep
  (5 N x 5 alpha x 9 g_ratio, g_ratio in 0.9..1.1 step 0.025, including 1.0)
  defined in `demo_run.jl` via `G_RATIO_START`/`G_RATIO_END`/`G_RATIO_STEP`.
- **3D (alpha, g_ratio) surface plot**: `plot_surface_by_metric` — one
  figure per metric, one 3D surface panel per N (xy = alpha/g_ratio, z =
  metric mean).
- **Title/legend layout fix**: suptitle + shared legend no longer overlap in
  `plot_by_gratio`/`plot_by_metric`/`plot_by_alpha`.

## Not done

- **0.01-step g_ratio refinement**: ~21 g_ratio values over the same or a
  tighter range, future follow-up to the 0.025-step sweep above.
- **New N grid (250-1000)**: 7 N-values log-uniform over [250, 1000], with
  250 and 1000 as fixed endpoints and 5 other log-spaced values in between
  (not necessarily 316 or other existing grid values).
- **Neuron subsampling**: study how dimensionality metrics depend on K when
  subsampling K of N neurons (clarified: "sampling" = choosing K neurons out
  of N, not timesteps, and not the network size N itself).
- **Run with input** (driven dynamics).
- **Surface plot as per-seed scatter**: change `plot_surface_by_metric` from
  plotting the aggregated mean per (alpha, g_ratio, N) to a 3D scatter of
  all individual seed values (via `load_results_by_seed`), so the spread
  across realizations is visible directly on the surface.
- **Biological alpha (Levy) literature review**: what alphas are relevant
  for biological nets? search weight/synaptic strength distributions, maybe
  per brain area (1.3 - 2.0). Not started.
