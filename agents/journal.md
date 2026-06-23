# Journal

## 2026-06-22 — N=1258 Sweep Complete, near_zero_mass Metrics

### Current State

#### N=1258 big-N sweep — COMPLETE
- Ran `run_big_n_1258_sweep.jl` via `run_big_n_1258.sh` (tmux `big_n_1258`).
- **88/88 conditions done, 0 failures, 2 rounds** (Round 1: 70 conditions ~21h;
  Round 2: 18 conditions ~6h). Finished 2026-06-21 19:30.
- Critical GC fix applied to `run_n_dim_sweep.jl`: `GC.gc(true)` +
  `CUDA.reclaim()` moved to the *caller's* seed loop (after `run_single_seed`
  returns), not inside it where locals were still live. This resolved all OOM
  failures from earlier reruns.
- Results in `research/n_dim/results/` (N=1258 folders alongside prior N data).
- `GPU_CONCURRENCY=4`, JSON state file with atomic writes (`ReentrantLock` +
  `.tmp` → `mv`), bash `${VAR:-default}` guards for hard-crash safety.

#### Alpha-range plots updated with N=1258
- `plotting_alpha_range.py` extended with `--extra-results DIR` flag to accept
  additional result directories beyond the two OLDER_RESULTS sources.
- New plots saved to `research/n_dim/plots/with_n1258/` (24 PNGs). N range
  now 250–1258 (5× span), enabling more reliable power-law fits.

#### near_zero_mass — new metric family (`research/n_dim/near_zero_mass/`)
- Motivation: `slow_count` with `epsilon=0.01` was essentially blind (0 counts
  even at criticality for N=1258). Replaced with KDE-based near-zero mass.
- **Design**: `compute_kde` builds a Gaussian KDE over the *full* signed spectrum
  (not just the integration window). `integrate_kde(xs, dens, a, b)` then
  integrates over any sub-window without recomputing — separating density
  estimation from metric definition. Enables cheap th-sweep (point 3.1).
- **Four metrics** (th=0.1, bw=0.02):
  - `slow_conv_mass`  = ∫_{-th}^{0}  ρ(λ) dλ — stable near-zero modes
  - `slow_div_mass`   = ∫_{0}^{th}   ρ(λ) dλ — unstable near-zero modes
  - `slow_mode_mass`  = ∫_{-th}^{th} ρ(λ) dλ — total near-zero mass
  - `slow_mode_ratio` = slow_div_mass / slow_conv_mass — approaches 1 at
    criticality, >1 supercritical; NaN if left_mass < 1e-12
- **Files**:
  - `metric.py` — `compute_kde`, `integrate_kde`, `compute_metrics`,
    `compute_from_folder` (all 4 metrics + mean/std/se per seed)
  - `run.py` — scans OLDER_RESULTS + current results (704 conditions),
    saves `results.csv` (16 columns), generates 16 PNGs (4 metrics × 4 plot
    types: type1_by_gratio, type2_by_alpha, type3_heatmap_by_N,
    type4_heatmap_by_alpha)
- Status: completed, all 704 conditions processed.

### Pending Tasks
1. Evaluate slow_mode_ratio plots — does the ratio cleanly separate subcritical
   from critical/supercritical regimes? Check if th-dependence of ratio adds
   signal (point 3.1 from user notes).
2. Commit: `run_n_dim_sweep.jl` (GC fix), `run_big_n_1258_sweep.jl`,
   `run_big_n_1258.sh`, `plotting_alpha_range.py` (--extra-results),
   `near_zero_mass/` (new folder).
3. Consider incorporating slow_mode_mass/ratio into the main plotting pipeline
   alongside d_ky, pr, svca, d_2nn.

---

## 2026-06-16 — α Fine Sweep Running, GPU Performance Fix, Plotting Updates

### Current State

#### α fine sweep near Gaussian (`run_alpha_fine_sweep.jl`) — IN PROGRESS
- New sweep added: `ALPHAS = [1.8, 1.85, 1.9, 1.925, 1.95, 1.975]` × same 11
  g_ratios × same 7 Ns = **462 conditions**, `N_SEEDS=5`. Motivation: dense
  sampling of the α→2 (Gaussian) transition region not covered by the original
  5-alpha grid.
- Results land in `research/n_dim/results/` alongside the original 7×5×11 data
  so all plotting scripts see everything together.
- Progress file: `research/n_dim/temp/alpha_fine_sweep_progress.md`.
- **Status as of 2026-06-16 10:40**: 283/462 ✓, 0 failures, ETA ~10h remaining.

#### GPU performance bug fix (`src/analysis.jl`)
- **Root cause identified and fixed**: `extract_lyapunov_spectrum` allocated
  `Q_eye_cpu = Matrix{Float64}(I, N, k)` as a hardcoded *CPU* matrix, then
  called `copyto!(Q, Q_eye_cpu)` at every accumulated step (9000×/seed) to
  reset the Gram–Schmidt basis. On an RTX 5080 where `qr!` on a 500×500 FP64
  matrix takes ~50µs, the 2 MB host→device PCIe transfer (~200µs) at each
  step made GPU utilization ~1%.
- **Fix**: changed line to
  `Q_eye = similar(rnn.W, N, k); copyto!(Q_eye, Matrix{Float64}(I, N, k))` —
  `Q_eye` now lives on the same device as `Q`. The per-step reset is a fast
  on-device copy (~2µs) with no PCIe round-trip. GPU utilization in the α fine
  sweep confirmed working: N=1000 conditions completing in ~10–17 min total
  (5 seeds), consistent with the ~221.8 s/seed benchmark.
- **Note**: a secondary sync point remains — `Array(diag(F.R))` at each step
  transfers the R diagonal GPU→CPU; this is 4 KB so the transfer itself is
  negligible, but the stream sync adds ~5µs/step. Not fixed here; impact is
  small relative to the Q_eye fix.

#### Big-N sweep benchmarked + documented
- `bench_big_n.jl` measured single-seed wall times: N=1000: 221.8 s,
  N=2000: 832.2 s, N=3500: 3370.6 s, N=5000: **FAILED** with
  `CUDA_ERROR_LAUNCH_TIMEOUT` after 2825.6 s.
- `bench_concurrency.jl` measured seed-level concurrency speedup: 1.33× for
  3-way concurrent seeds at N=1000 (compute-bound, not VRAM-bound).
- Full findings written to `research/n_dim/src/big_n_sweep_test_report.md`.
- `run_big_n_sweep.jl` updated: `ALL_CONDITIONS` capped at N≤3500 (N=5000
  dropped due to per-kernel-launch watchdog limit on this consumer GPU).

#### Plotting updates
- **Heatmaps**: `plot_surface_by_metric` in `plotting.py` replaced 3D
  `ax.plot_surface` with 2D `imshow` heatmaps (alpha × g_ratio, one panel per
  N). Old `surface_*.png` files regenerated.
- **Per-seed scatter** (`plotting_by_seed.py`, new file): plots individual seed
  values vs N (log-x) with color per group, grouped by alpha (`by-gratio`) or
  g_ratio (`by-alpha`). Groups are offset in log-x space + random jitter so
  overlapping groups remain readable. Revised from an initial boxplot
  implementation after user feedback. 16 output files regenerated in
  `OLDER_RESULTS/demo_11_6_26/plots/`.

### Pending Tasks

1. **When α fine sweep completes (~20:40 tonight)**: run plotting scripts
   (`plotting.py by-gratio/by-alpha`, `plotting_by_seed.py`, `fitting.py`)
   against the merged results dir to visualise the near-Gaussian transition.
2. **Commit** uncommitted changes: `src/analysis.jl` (Q_eye fix),
   `research/n_dim/src/plotting.py` (heatmaps), new files
   (`plotting_by_seed.py`, `run_alpha_fine_sweep.jl`, `bench_big_n.jl`,
   `bench_concurrency.jl`, `big_n_sweep_test_report.md`, `plotting.md`).
3. **VRAM pool growth**: VRAM usage reaches ~14.5 GB during the α fine sweep
   (CUDA.jl allocator cache, not live data; live footprint is ~480 MB). The
   `GC.gc(true)` + `CUDA.reclaim()` per-condition calls keep it stable in
   practice, but worth monitoring on future longer/bigger runs.
4. Older deferred items: 0.01-step g_ratio refinement, neuron subsampling,
   driven/input runs, biological α literature review.

---

## 2026-06-15 — 7x5x11 Sweep Complete (385/385), GPU Fixes, Big-N Sweep Planned

### Current State

#### New 7x5x11 N-grid sweep (`demo_run.jl`) — COMPLETE
- Grid redefined: `NS = [250, 315, 397, 500, 630, 794, 1000]` (7 log-uniform
  values in [250,1000]) x 5 alphas x 11 g_ratios (0.9-1.1 step 0.025, plus
  0.9875/1.0125 near g*) = 385 conditions, `n_seeds=5`.
- **All 385/385 conditions now have a successful result** in
  `research/n_dim/results/`. Breakdown: 251 succeeded in the original sweep
  (`sweep_progress.md`), 104 succeeded in a first re-run of the 134 failures
  (`rerun_progress.md`), and the final 30 succeeded in a targeted re-run
  (`rerun_30_progress.md`) after the GC fixes below. `results/failed/` (164
  folders) holds partial results from the two failed attempts — not part of
  the final dataset.

#### GPU utilization fixes (`demo_run.jl`)
- GPU threshold lowered to N>=500, conditions ordered with N innermost so
  GPU/CPU work interleaves throughout the run, a bounded `GPU_CONCURRENCY`
  semaphore caps concurrent GPU tasks, and a sequential CUDA context warmup
  (`LinearAlgebra.qr!` + `CUDA.synchronize()`) runs before the concurrent
  `@sync` loop to avoid first-use JIT races. GPU utilization went from ~7-8%
  to ~100% (confirmed via btop).

#### GPU OOM fixes (134 then 30 failures)
- Root cause: `qr!` in `extract_lyapunov_spectrum` allocates new GPU buffers
  every call; `CUDA.reclaim()` alone only returns *already-freed* pool
  blocks — it doesn't run finalizers, so dead `CuArray`s (from `to_gpu`,
  trajectory recorders, `Q`/`J`/`JQ`) stay "used" until GC runs, causing slow
  VRAM creep over long multi-condition runs.
- Fixes applied:
  - `src/analysis.jl`: `GC.gc(false)` + `CUDA.reclaim()` every 1000 steps
    inside the spectrum loop.
  - `run_single_seed` (`run_n_dim_sweep.jl`, see refactor below): end-of-seed
    `GC.gc(false)` + `CUDA.reclaim()`.
  - Sweep drivers (`demo_run.jl`, `rerun_failed.jl`, `run_big_n_sweep.jl`):
    `GC.gc(true)` + `CUDA.reclaim()` + VRAM logging after each condition.
  - Failed conditions' partial result folders are now moved automatically to
    `results/failed/` (`move_to_failed`/`find_run_folder` helpers).
- Outcome: first re-run (`rerun_failed.jl`, `GPU_CONCURRENCY` 6->2 +
  `CUDA.reclaim()`) brought 134 failures down to 30; targeted re-run
  (`rerun_30_failed.jl`) with the `GC.gc()` fixes above got **30/30**. Note:
  VRAM "free" still trended down across the 30-condition run (16.6GB ->
  10.1GB) — a residual slow leak that didn't exhaust 16GB over 30 conditions,
  but worth watching on longer/bigger runs.

#### Refactor: `run_single_seed` (`run_n_dim_sweep.jl`)
- Extracted the per-seed body (RNG seeding incl. `CUDA.seed!` for GPU tasks —
  CURAND has independent state from `Base`'s RNG — RNN construction,
  simulation, Lyapunov spectrum, all 6 metrics, intermediate file writes)
  into a standalone `run_single_seed(...)::Dict` function. The sequential
  sweep loop now just calls it; verified equivalent output via a CPU smoke
  test (N=50, n_seeds=2).

#### Big-N sweep planned + implemented (not yet run)
- New plan: `research/n_dim/src/big_n_sweep_plan.md` — for N >> 1000 (target
  ~5000), per-step cost grows ~O(N^3) so few conditions are affordable, but
  each condition's `N_SEEDS=5` realizations fit together in VRAM
  (~970MB/seed at N=5000 with the `1.4x` cuSOLVER workspace factor). Strategy:
  run the 5 seeds of one condition CONCURRENTLY on the GPU
  ("parallelism inside a run") via a VRAM-aware semaphore, rather than many
  conditions in parallel.
- `research/n_dim/src/run_big_n_sweep.jl` implements this, reusing
  `run_single_seed`. Currently has a **placeholder condition grid**
  (N=2000/3500/5000 @ alpha=1.5, g_ratio=1.0) and has **not been run yet**.

### Pending Tasks

1. Choose the real big-N condition grid in `run_big_n_sweep.jl` and launch a
   first run (in tmux), watching VRAM trend given the residual slow leak.
2. Run plotting/fitting CLI against the now-complete 385-condition dataset.
3. Review/commit uncommitted changes: `src/analysis.jl`, `run_n_dim_sweep.jl`,
   `demo_run.jl`, plus new files (`rerun_failed.jl`, `rerun_30_failed.jl`,
   `move_failed.jl`, `failed_conditions.jl`, `failed_30_conditions.jl`,
   `run_big_n_sweep.jl`, `big_n_sweep_plan.md`, progress `.md` files).
4. Older deferred items from `cont.md`: 0.01-step g_ratio refinement, neuron
   subsampling, driven/input runs, biological alpha literature review.

---

## 2026-06-10 — Plotting/Fitting Rework + New 5x5x9 g*-Range Sweep Defined

### Current State

#### Plotting & fitting rework (research/n_dim/src/cont.md items 1,2,4,5,6,7,8)
- Merged `plotting.py` and `plotting_per_metric.py` into a single
  `research/n_dim/src/plotting.py` (deleted the old `plotting_per_metric.py`).
  Shared helpers: `load_results`/`load_results_by_seed` (aggregated vs
  per-seed from `results_by_seed.csv`), `_alpha_color` (now viridis,
  rank-based — old hand-picked `ALPHA_COLORS_LEGACY` kept for reference),
  `_g_ratio_color` (diverging coolwarm centered at g_ratio=1.0: cold =
  subcritical, hot = supercritical), `_apply_axis_style`,
  `_compute_global_ylims`.
- Three plot families, each CLI-callable via subcommands (`by-gratio`,
  `by-metric`, `by-alpha`):
  - `plot_by_gratio` (existing, 2x3 metric grid per g_ratio, lines per alpha).
  - `plot_by_metric` (existing, grid of g_ratio panels per metric, lines per
    alpha) — now supports `fixate_y=True` (item 5, global y-limits per
    metric; no-op for the other two families).
  - `plot_by_alpha` (new, item 7 — one figure per alpha, lines per g_ratio
    with the diverging colormap).
  - All three support `per_realization=True` (item 4) to scatter individual
    seed values from `results_by_seed.csv`.
- New `research/n_dim/src/fitting.py` (item 2): `fit_power_law`,
  `fit_power_law_by_group`, and orchestrator `run_powerlaw_analysis` which
  computes fits once and calls `plotting.plot_powerlaw_by_gratio` /
  `plot_powerlaw_by_alpha` (log-log N vs metric with fitted exponent beta in
  legend). CLI: `python research/n_dim/src/fitting.py --metric pr`.
- New `research/n_dim/src/plotting.md` documents all of the above (helpers,
  plot types, CLI + Python usage, output filename patterns).
- Verified all CLI subcommands (`by-gratio`, `by-metric --fixate-y`,
  `by-alpha`, `fitting.py --metric pr`, plus `--per-realization`) against
  `research/n_dim/OLDER_RESULTS/first demo/results` (125 conditions) —
  all run cleanly and produce expected PNGs.
- `research/n_dim/cont.md` updated: items 1 (partial), 2, 4, 5, 6, 7
  marked done with notes; item 8 clarified (subsampling K of N neurons,
  deferred); item 9 and the research item left as deferred/not started;
  item 3 left with the "7 log-uniform N values in [250,1000]" spec noted
  for later.

#### New sweep defined (item 1, partial — `demo_run.jl`)
- `research/n_dim/src/demo_run.jl` redefined as a **fresh, standalone**
  225-condition grid: 5 N values x 5 alpha values (same as before) x 9
  g_ratio values via `G_RATIO_START=0.9`, `G_RATIO_END=1.1`,
  `G_RATIO_STEP=0.025` (i.e. 0.9, 0.925, ..., 1.075, 1.1, including 1.0).
  `n_seeds=5`, output to default `research/n_dim/results/` (not moved
  automatically). GPU threshold changed from `use_gpu=(N == 1000)` to
  `use_gpu=(N >= 750)`.
- This sweep has **not been run yet** — only the grid/config was edited.

### Pending Tasks

1. Run the new 225-condition sweep (`julia --project=. --threads 20
   research/n_dim/src/demo_run.jl`), then move results out of
   `research/n_dim/results/` once done (manual, per user preference).
2. Run the new plotting/fitting CLI against the new sweep results once
   available.
3. Future work noted in `cont.md`: 0.01-step g_ratio refinement (item 1),
   N-grid 250-1000 (item 3, 7 log-uniform values), neuron subsampling
   (item 8), driven/input runs (item 9), biological alpha literature review.
4. Review/commit all uncommitted changes from this session and the prior
   5x5x5 sweep session (`src/weights.jl`, `research/n_dim/src/*`).

---

## 2026-06-10 — 5x5x5 Sweep Complete (Robust g*) + GPU Improvements

### Current State

#### Sweep Status
A new full 5×5×5 N-dim sweep is now complete: N ∈ {10, 32, 100, 316, 1000}, α ∈ {1.0, 1.25, 1.5, 1.75, 2.0}, g_ratio ∈ {0.5, 0.8, 1.0, 1.2, 2.0} — 125 conditions total. This sweep was rerun because the previous `g*` predictions (based on `n_samples=1000` in `predict_critical_gain`) were not robust enough; `g*` is now estimated with `n_samples=100,000` (see `src/weights.jl` change below), giving more reliable `g_ratio` targeting. All results have been moved to `research/n_dim/OLDER_RESULTS/first demo/results/`, with corresponding plots in `research/n_dim/OLDER_RESULTS/first demo/plots/` (now includes `dim_vs_N_gratio_0-5.png` and `dim_vs_N_gratio_2-0.png` in addition to the previously existing 0.8/1.0/1.2 plots).

#### GPU & Pipeline Improvements (uncommitted changes)
1. **`src/weights.jl`** — `predict_critical_gain` default `n_samples` raised from 1,000 to 100,000 for robust g* estimates — the motivation for rerunning the sweep above.
2. **`research/n_dim/src/run_n_dim_sweep.jl`** — GPU path cleaned up:
   - `predict_critical_gain` now called without the `n_samples=100` override (uses new robust default).
   - `randn!(rnn.state)` (device-agnostic) replaces `rnn.state .= randn(N)` for both initial trajectory and Lyapunov-spectrum runs.
   - All metric computations (`compute_lyapunov_dimension`, `compute_participation_ratio`, `compute_svca_reliable_dimensionality`, `compute_two_nn_dimension`) and trajectory-stats (mean/var/norm) now operate on `trajectory_cpu = use_gpu ? Array(trajectory) : trajectory`.
   - Weights saved via `Array(rnn.W)` to handle GPU arrays.
3. **`research/n_dim/src/demo_run.jl`** — substantially reworked (172 lines changed) to drive the 5×5×5 grid; details TBD (not yet reviewed line-by-line).
4. **`research/n_dim/src/plotting.py`** — extended (71 lines changed) to support the new grid/plots.
5. **`research/n_dim/results/.gitignore`** — removed (results now live under `OLDER_RESULTS/` instead).

#### Open Notes (from `research/n_dim/cont.md`)
Planned next-step improvements documented there:
- Search g_ratio in a tighter range near g* (0.95–1.05, eventually steps of 0.01).
- Plot PR(N) on log-log axes and fit PR(N) ~ N^β.
- Explore N in range 250–1000 as well.
- Increase `n_seeds`, plot individual realizations instead of means.
- Fix y-axis scales across same-metric plots; consider new color schemes per α; overlay different g_ratios for the same α (hot colormap).
- Note: current "N" reflects number of *sampled* units, not true network size — needs clarification.
- Add input-driven runs.
- Research note: identify biologically plausible α (Lévy) ranges from synaptic-strength-distribution literature (~1.3–2.0).

### Pending Tasks

1. Review/commit the uncommitted changes (`src/weights.jl`, `research/n_dim/src/{run_n_dim_sweep.jl,demo_run.jl,plotting.py}`) once verified.
2. GPU functionality (CUDA driver install, `to_gpu` smoke test) — still not yet confirmed working; previous driver blockers from 2026-06-07 may still apply.
3. Address the open items in `research/n_dim/cont.md` (tighter g_ratio range near g*, log-log PR(N) fits, larger n_seeds, plotting refinements).

---

## 2026-06-07 — GPU Implementation + Sweep Status

### Current State

#### Sweep Status
The N-dim sweep (`demo_run.jl`) was killed at approximately 82/98 conditions completed. The 16 remaining conditions are all at N=1000. Estimated remaining time was ~7 more days due to BLAS thread contention at large N. GPU acceleration was implemented to address this.

#### GPU Code Changes (6 files modified/added)
1. **`src/dynamics.jl`** — All 3 Jacobian factories replaced scalar `@inbounds for` loops with broadcasting (`J .= reshape(_temp, :, 1) .* W`, etc.). Now GPU-compatible.
2. **`src/analysis.jl`** — Buffer allocation changed from `zeros(Float64, N, N)` to `similar(rnn.W, N, k)` + `copyto!`. R diagonal access changed from `F.R[i,i]` scalar indexing to `Array(diag(F.R))`. Q extraction changed from `Q .= Matrix(F.Q)` to `Q .= F.Q`. Fully device-agnostic.
3. **`src/gpu.jl`** (new file) — Contains `to_gpu(rnn::RNN) -> RNN` which converts all array fields (`state`, `W`, `W_buffer`, `_mv_buf`, `_act_buf`) to `CUDA.CuArray`. Closures (weight_sampler!, dynamics!) stay on CPU.
4. **`src/HeavyRNN.jl`** — Added `using CUDA`, `include("gpu.jl")`, `export to_gpu`.
5. **`research/n_dim/src/run_n_dim_sweep.jl`** — Added `use_gpu::Bool=false` kwarg. When true: calls `to_gpu(rnn)` after construction, uses `randn!(rnn.state)` (device-agnostic), adds `trajectory_cpu = use_gpu ? Array(trajectory) : trajectory` before metrics, uses `Array(rnn.W)` when saving weights.
6. **`research/n_dim/src/demo_run.jl`** — `run_n_dim_sweep` now called with `use_gpu=(N >= 316)`.
7. **`Project.toml`** — Added `CUDA = "052768ef-5323-57191-438b-fc81443b7324"` to `[deps]`.

#### Driver Issue
- Current kernel: 6.17.0-35-generic
- Driver 590 is installed but has no module for this kernel
- `nvidia-driver-595-open` is the ubuntu-recommended driver and does have modules for 6.17.0-35
- CUDA is not yet functional — must complete the pending tasks below before GPU runs

#### Plotting (`research/n_dim/plotting.py`)
- Updated with multi-dir support, `max_N` filter, and `only_alphas` filter
- Two plot sets: 5x5x4 grid and 3alpha_full
- User will manually move completed results to `OLDER_RESULTS/` then run plotting

---

### Pending Tasks

1. **Install correct GPU driver** (user must run on machine):
   ```bash
   sudo apt install -y nvidia-driver-595-open && sudo reboot
   ```

2. **Add CUDA.jl to Julia environment** (after reboot):
   ```bash
   julia --project=. -e 'using Pkg; Pkg.add("CUDA"); Pkg.instantiate()'
   ```

3. **Verify GPU is functional**:
   ```bash
   julia --project=. -e 'using CUDA; @show CUDA.functional(); CUDA.versioninfo()'
   ```

4. **Smoke test GPU sweep**:
   ```bash
   julia --project=. -e 'include("research/n_dim/src/run_n_dim_sweep.jl"); run_n_dim_sweep(100, 1.5, 1.0; n_seeds=1, use_gpu=true, verbose=true)'
   ```

5. **Move completed results to OLDER_RESULTS, run plotting.py**

6. **Run full sweep in tmux** (GPU-accelerated for N≥316):
   ```bash
   julia --project=. --threads 20 research/n_dim/src/demo_run.jl
   ```
