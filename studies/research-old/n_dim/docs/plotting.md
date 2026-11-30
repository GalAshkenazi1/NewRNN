# plotting.py / fitting.py — documentation

This file documents the plotting library (`plotting.py`) and the power-law
fitting orchestrator (`fitting.py`) used to visualize results from
`run_n_dim_sweep.jl` / `demo_run.jl`.

`fitting.py` depends on `plotting.py` (computes fits, then calls plotting
functions) — not the other way around.

---

## Data layout assumed

Each run produces a folder named:

```
run_<N>_<alpha>_<g_ratio>_<YYYYMMDDTHHMMSS>/
    results_aggregated.json
    results_by_seed.csv
    run_config.json
    intermediate/seed_k/...
```

`<alpha>` and `<g_ratio>` use `-` in place of `.` (e.g. `1-5` for `1.5`).

---

## Loading helpers

### `load_run(folder_path) -> dict | None`
Loads one run folder's `results_aggregated.json` (+ `successful_seeds` from
`run_config.json` for SE), returns a flat dict with `N`, `alpha`, `g_ratio`,
and per-metric `mean` (as `<metric>`) and standard error (as `<metric>_se`).
Returns `None` if the folder name doesn't match or the JSON is missing.

### `load_results(input_dirs) -> pd.DataFrame`
Discovers all `run_*` folders under one or more directories, loads each via
`load_run`, and returns an aggregated DataFrame (one row per condition).
Duplicate `(N, alpha, g_ratio)` across directories keep the most recent run
(by folder timestamp).

```python
from plotting import load_results
df = load_results("research/n_dim/results")
df = load_results(["research/n_dim/results", "research/n_dim/OLDER_RESULTS/first demo/results"])
```

### `load_run_by_seed(folder_path) -> pd.DataFrame | None`
Loads one run folder's `results_by_seed.csv`, tagging every row with `N`,
`alpha`, `g_ratio` parsed from the folder name.

### `load_results_by_seed(input_dirs) -> pd.DataFrame`
Same discovery/dedup pattern as `load_results`, but concatenates per-seed
rows. Required for `per_realization=True`.

---

## Color / styling helpers

- `_alpha_color(alpha, all_alphas)` — viridis color sampled by the rank of
  `alpha` within `sorted(all_alphas)`. Replaces the legacy hand-picked
  `ALPHA_COLORS_LEGACY` dict, which is kept in the file for reference only.
- `_g_ratio_color(g_ratio, all_g_ratios)` — diverging `coolwarm` color
  centered at `g_ratio == 1.0` via `TwoSlopeNorm`: subcritical (`< 1`) is
  cold/blue, supercritical (`> 1`) is hot/red, `1.0` is neutral/white.
- `_apply_axis_style(ax, all_Ns)` — shared log-x axis, ticks, grid styling.
- `_compute_global_ylims(df, metrics)` — `{metric: (ymin, ymax)}` computed
  across the whole dataset (mean ± SE), with ~5% padding. Used only by
  `plot_by_metric` when `fixate_y=True`.

---

## Plot families

All three families share these common kwargs:

- `df` — aggregated DataFrame from `load_results`.
- `output_dir` — where PNGs are written (created if missing).
- `df_by_seed` — per-seed DataFrame from `load_results_by_seed`, required if
  `per_realization=True`.
- `fixate_y: bool = False` — fix y-axis limits per metric across figures.
  **Only `plot_by_metric` honors this**; `plot_by_gratio` and `plot_by_alpha`
  accept the kwarg for interface consistency but treat it as a no-op (their
  panels already span all conditions for a fixed alpha/g_ratio, so a global
  y-limit is less meaningful there).
- `per_realization: bool = False` — additionally scatter individual seed
  values (with small log-x jitter) under the mean ± SE line.
- `max_N`, `only_alphas` (or `only_g_ratios` for `plot_by_alpha`) — filters.

### `plot_by_gratio(df, output_dir, ...)`
One figure per `g_ratio`: 2x3 grid of `METRICS` panels, one line per `alpha`
vs `N` (log-x), mean ± SE band. Saved as `dim_vs_N_gratio_<g>.png`.

```bash
python research/n_dim/src/plotting.py by-gratio -i research/n_dim/results -o research/n_dim/plots
```
```python
from plotting import load_results, plot_by_gratio
df = load_results("research/n_dim/results")
plot_by_gratio(df, "research/n_dim/plots")
```

### `plot_by_metric(df, output_dir, ...)`
One figure per metric: grid of `g_ratio` panels (5 per row), one line per
`alpha` vs `N` (log-x). With `fixate_y=True`, y-limits for each metric are
computed once across the whole dataset and applied to every panel of that
metric's figure. Saved as `dim_vs_N_metric_<metric>.png`.

```bash
python research/n_dim/src/plotting.py by-metric -i research/n_dim/results -o research/n_dim/plots --fixate-y
```
```python
from plotting import load_results, plot_by_metric
df = load_results("research/n_dim/results")
plot_by_metric(df, "research/n_dim/plots", fixate_y=True)
```

### `plot_by_alpha(df, output_dir, ...)`
One figure per `alpha`: 2x3 grid of `METRICS` panels, one line per `g_ratio`
vs `N` (log-x), colored with the diverging `_g_ratio_color` scheme (cold =
subcritical, hot = supercritical, neutral = 1.0). Saved as
`dim_vs_N_alpha_<a>.png`.

```bash
python research/n_dim/src/plotting.py by-alpha -i research/n_dim/results -o research/n_dim/plots --per-realization
```
```python
from plotting import load_results, load_results_by_seed, plot_by_alpha
df = load_results("research/n_dim/results")
df_seed = load_results_by_seed("research/n_dim/results")
plot_by_alpha(df, "research/n_dim/plots", df_by_seed=df_seed, per_realization=True)
```

### Title/legend layout (by-gratio, by-metric, by-alpha)
Each figure has a `suptitle` (`y=0.99`) and a shared legend placed below it
(`y=0.93` for by-gratio/by-alpha, `y=0.95` for by-metric), with
`fig.tight_layout(rect=...)` reserving the top 8-10% of the figure for both
so they don't overlap.

---

## `plot_surface_by_metric(df, output_dir, *, only_Ns=None)`
One figure per metric: a grid of 2D heatmap panels (one per `N`, up to 3
columns), with `alpha` and `g_ratio` as the x/y axes and the metric's
aggregated mean as color. Requires >= 2 distinct `alpha` values and >= 2
distinct `g_ratio` values in `df`. Saved as `surface_<metric>.png`.

`fixate_y`, `per_realization`, and `df_by_seed` are not applicable here —
this family only consumes the aggregated `df`.

```bash
python research/n_dim/src/plotting.py surface -i research/n_dim/results -o research/n_dim/plots --only-ns 100 1000
```
```python
from plotting import load_results, plot_surface_by_metric
df = load_results("research/n_dim/results")
plot_surface_by_metric(df, "research/n_dim/plots", only_Ns=[100, 1000])
```

---

## Power-law fitting (`fitting.py`)

Fits `log10(metric) = beta * log10(N) + c` per `(alpha, g_ratio)` group via
`np.polyfit`, mirroring the least-squares pattern used for Two-NN in
`src/analysis.jl`. Non-positive metric values are dropped before fitting.

### `fit_power_law(N, y) -> dict`
Returns `{"beta", "intercept", "r2"}` for a single series. NaNs if fewer
than 2 valid points.

### `fit_power_law_by_group(df, metric, group_cols) -> pd.DataFrame`
Applies `fit_power_law` per group (e.g. `group_cols=["alpha", "g_ratio"]`),
returns a tidy DataFrame.

### `run_powerlaw_analysis(df, metric, output_dir, ...) -> pd.DataFrame`
Orchestrator: computes `fits = fit_power_law_by_group(df, metric,
["alpha", "g_ratio"])` **once**, then calls:
- `plotting.plot_powerlaw_by_gratio(df, fits, metric, output_dir, ...)`
- `plotting.plot_powerlaw_by_alpha(df, fits, metric, output_dir, ...)`

Returns `fits`.

```bash
python research/n_dim/src/fitting.py --metric pr -i research/n_dim/results -o research/n_dim/plots
```
```python
from plotting import load_results
from fitting import run_powerlaw_analysis
df = load_results("research/n_dim/results")
fits = run_powerlaw_analysis(df, "pr", "research/n_dim/plots")
```

### `plot_powerlaw_by_gratio(df, fits, metric, output_dir, ...)`
One figure per `g_ratio`: log-log scatter+line of `metric` vs `N`, one
series per `alpha` (viridis), legend annotated with the fitted exponent
(e.g. `"alpha = 1.5 (β=0.42)"`). Saved as `<metric>_loglog_gratio_<g>.png`.

### `plot_powerlaw_by_alpha(df, fits, metric, output_dir, ...)`
One figure per `alpha`: log-log scatter+line of `metric` vs `N`, one series
per `g_ratio` (diverging colormap), legend annotated with the fitted
exponent. Saved as `<metric>_loglog_alpha_<a>.png`.

`per_realization` is **not** supported for power-law plots — fits require
the aggregated means.

---

## Per-seed plots (`plotting_by_seed.py`)

A separate module, `plotting_by_seed.py`, plots the full seed-to-seed
distribution directly from `results_by_seed.csv` (via `load_results_by_seed`)
instead of the aggregated mean +/- SE. Each metric panel shows a scatter of
every individual seed value vs `N` (log-x), grouped/colored by `alpha` (for
`by-gratio`) or `g_ratio` (for `by-alpha`). Groups are offset slightly along
the x-axis (plus a small random jitter within each group) so overlapping
groups remain distinguishable. Useful for spotting conditions with high
realization variance or bimodal seed outcomes that get washed out by
averaging.

### `plot_by_gratio_seeds(df_by_seed, output_dir, *, max_N=None, only_alphas=None)`
One figure per `g_ratio`: 2x3 grid of metric panels, seed-value scatter
grouped/colored by `alpha` at each `N`. Saved as `seeds_by_gratio_<g>.png`.

### `plot_by_alpha_seeds(df_by_seed, output_dir, *, max_N=None, only_g_ratios=None)`
One figure per `alpha`: 2x3 grid of metric panels, seed-value scatter
grouped/colored by `g_ratio` at each `N`. Saved as `seeds_by_alpha_<a>.png`.

```bash
python research/n_dim/src/plotting_by_seed.py by-gratio -i research/n_dim/results -o research/n_dim/plots
python research/n_dim/src/plotting_by_seed.py by-alpha -i research/n_dim/results -o research/n_dim/plots --only-g-ratios 1.0 1.05
```

---

## Filenames produced

| Function | Pattern |
|---|---|
| `plot_by_gratio` | `dim_vs_N_gratio_<g>.png` |
| `plot_by_metric` | `dim_vs_N_metric_<metric>.png` |
| `plot_by_alpha` | `dim_vs_N_alpha_<a>.png` |
| `plot_surface_by_metric` | `surface_<metric>.png` |
| `plot_powerlaw_by_gratio` | `<metric>_loglog_gratio_<g>.png` |
| `plot_powerlaw_by_alpha` | `<metric>_loglog_alpha_<a>.png` |
| `plot_by_gratio_seeds` | `seeds_by_gratio_<g>.png` |
| `plot_by_alpha_seeds` | `seeds_by_alpha_<a>.png` |

`<g>`/`<a>` use the folder-name float convention (`.` -> `-`, e.g. `1.0` ->
`1-0`, `1.025` -> `1-025`).
