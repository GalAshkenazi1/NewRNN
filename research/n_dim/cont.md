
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
- **New N grid (250-1000), 7x5x11 sweep**: `demo_run.jl` now sweeps
  `NS = [250, 315, 397, 500, 630, 794, 1000]` (7 log-uniform values) x 5
  alphas x 11 g_ratios (0.9-1.1 step 0.025, plus 0.9875/1.0125 near g*).
  **All 385/385 conditions complete** (`sweep_progress.md`,
  `rerun_progress.md`, `rerun_30_progress.md`).
- **GPU utilization fixes for the sweep driver** (`demo_run.jl`):
  GPU threshold lowered to N>=500, bounded `GPU_CONCURRENCY` semaphore for
  concurrent GPU conditions, N-innermost interleaved condition grid so
  GPU/CPU work is spread throughout the run, and a sequential CUDA context
  warmup (`LinearAlgebra.qr!` + `synchronize()`) before the concurrent
  `@sync` loop to avoid first-use JIT races. Brought GPU utilization from
  ~7-8% to ~100%.
- **GPU OOM fixes**: `extract_lyapunov_spectrum` (`src/analysis.jl`) now
  calls `GC.gc(false)` + `CUDA.reclaim()` every 1000 steps (qr! allocates new
  GPU buffers each call and the caching allocator won't return them without a
  GC pass); `run_single_seed` (`run_n_dim_sweep.jl`) does the same at the end
  of each seed; sweep drivers (`demo_run.jl`, `rerun_failed.jl`,
  `run_big_n_sweep.jl`) do `GC.gc(true)` + `CUDA.reclaim()` + VRAM logging
  after each condition. Failed conditions' partial result folders are now
  moved automatically to `results/failed/`.
  - First sweep: 134/385 failed with `OutOfGPUMemoryError`/`cuSOLVERError`.
    Re-run (`rerun_failed.jl`) with `GPU_CONCURRENCY` 6->2 +
    `CUDA.reclaim()`: 104/134 succeeded, 30 still failed.
    Targeted re-run (`rerun_30_failed.jl`) with the `GC.gc()` fixes above:
    **30/30 succeeded** (`rerun_30_progress.md`). All 385 conditions now have
    a successful result.
- **Refactored per-seed logic into `run_single_seed`** (`run_n_dim_sweep.jl`):
  extracted from the sequential seed loop into a standalone function (RNG
  seeding incl. `CUDA.seed!` for GPU tasks, RNN build, simulation, Lyapunov
  spectrum, all 6 metrics, intermediate file writes) so it can be reused by
  both the sequential sweep and `run_big_n_sweep.jl`.

## Not done

- **0.01-step g_ratio refinement**: ~21 g_ratio values over the same or a
  tighter range, future follow-up to the 0.025-step sweep above.
- **Big-N sweep (N up to ~5000)**: `run_big_n_sweep.jl` implemented per
  `src/big_n_sweep_plan.md` — runs the N_SEEDS realizations of one condition
  CONCURRENTLY on the GPU (seed-level parallelism, VRAM-aware semaphore using
  `per_seed_mb`/`QR_WORKSPACE_FACTOR`), reusing `run_single_seed`. Currently
  has a placeholder condition grid (N=2000/3500/5000 @ alpha=1.5, g_ratio=1.0)
  and has not been run yet — grid needs to be chosen and a first run launched.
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
