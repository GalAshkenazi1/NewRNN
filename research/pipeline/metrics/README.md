# Stage 3 — metrics

Runs every registered metric over a corpus and writes one long-format table per metric set.

**Consumes** `results/<corpus>/data/` — `index.csv` and the trajectories it points at.

**Produces**
- `results/<corpus>/metrics/<set>/values.csv` — long format, one row per
  `(rec_id, M, repeat, metric, quantity)`. Every metric emits several quantities and which
  one is "the number" is a property of the metric, not of the plotting.
- `results/<corpus>/metrics/<set>/manifest.json` — the registry entries, M grid, seed,
  Julia version, thread count and git sha of the run.
- `results/<corpus>/pcs/` — `pcs_index.csv` plus `scores/*.npz` (PC projections).

**Run**

```bash
julia --project=. -t 16 research/pipeline/metrics/run_metrics.jl \
    --metrics pr_cov,pr_pear,state_class --m-grid 625 --repeats 1 \
    --data-root results/spatial_n625/data --out results/spatial_n625/metrics/basic

julia --project=. -t 16 research/pipeline/metrics/pca_project.jl \
    --data-root results/spatial_n625/data --out results/spatial_n625/pcs
```

`--metrics --list` prints the registry.

## The failure that produces no error

`--m-grid` is filtered by `filter(<=(N), mgrid)`. An out-of-range M is **silently dropped**
— `--m-grid 3000` against an N = 625 corpus leaves an empty grid, and the set is written
with no metric rows and exit code 0. Always pass an M the corpus actually has.

## Metrics whose scalar is not the obvious column

- `corr_dim` emits the full `d_corr(r)` curve; the single number is `d_corr_slope`, the
  log-log slope at the smallest usable radii, and it is only interpretable beside
  `d_corr_slope_r2` and the window `_r_lo`/`_r_hi`.
- `sdpr` emits `d_pr(r)`; the single number is `d_pr_limit`, read off the lowest radii
  (no slope — D_PR is already a dimension at each r), with `d_pr_limit_drift` saying
  whether that limit exists.

Both are pure functions of the stored curves, so `backfill_corr_slope.jl` derives them for
an existing set in seconds rather than re-running the metric.

## Known ceiling

At T = 15000 the correlation dimension tracks truth only to about d = 10 and saturates near
50; r² stays above 0.99 the whole way, so a clean fit is **not** evidence the number is
right. Treat D ≲ 10 as measured, 10–50 as a lower bound, above that as unresolved.
