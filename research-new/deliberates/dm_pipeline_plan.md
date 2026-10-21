# Plan: D(M) subsampling pipeline (`research-new/dm_pipeline/`)

## Context

Aim 1 of the proposal needs `D(M)` — effective dimensionality vs. number of observed neurons —
measured per condition `(α, g_ratio)` over many network realizations. The metric code is fixed and
validated; this builds the pipeline that produces the research data.

Requirements driving the design: one run = one condition = many realizations; tanh
post-activation hardcoded; one editable constants file; callable from Julia scripts **and** the
terminal; the three metrics by default with the option to run a subset; output = M-vector +
D(M) per metric averaged over realizations with statistics, in a condition+datetime folder
holding the config JSON, the stats table, and SVCA goodness-of-fit beside the slope.

**No new dependencies** — `ArgParse`, `CSV`, `DataFrames`, `JSON`, `Tables`, `Dates` are already in
`Project.toml` (declared but never `using`'d by the package, so the pipeline imports them itself).

---

## File layout (4 files)

```
research-new/dm_pipeline/
  constants.jl    # ALL tunable defaults as `const`  +  DMConfig struct + validation + JSON (de)serialize
  pipeline.jl     # g*, network build, simulate, subsample, metrics, aggregate, output writing
  DMPipeline.jl   # module: includes the two above, exports run_condition / DMConfig
  run.jl          # CLI entry (ArgParse) — thin wrapper over run_condition
```

---

## 1. Constants — every variable that must be chosen

`constants.jl` holds these as `const DEFAULT_*` (single source of truth, the file you edit). In the
same file, `Base.@kwdef struct DMConfig` takes its field defaults from those constants — giving the
idiomatic constants file **plus** per-run overrides and clean JSON serialization.

**Model**
- `N` — network size
- `ALPHA` — Lévy stability index α (α=2 ⇒ Gaussian, via the same stable sampler)
- `G_RATIO` — g/g*, the condition axis
- *(hardcoded, not config: tanh activation, discrete post-activation dynamics, `Quenched` weights)*

**g\*** (per realization — see §4)
- `G_STAR_METHOD` — `:eigen` (default) | `:mle`
- `G_STAR_MLE_BRACKET`, `G_STAR_MLE_TOL`, `G_STAR_MLE_T`, `G_STAR_MLE_WARMUP`, `G_STAR_MLE_MAXITER`

**Simulation**
- `T_TOTAL` — total steps (⚠ `run_simulation!` counts warmup *inside* `T`)
- `WARMUP_T` — burn-in discarded; recorded length = `T_TOTAL - WARMUP_T`
- `STATE_INIT_SCALE` — initial-state perturbation σ (must be > 0: `x=0` is a tanh fixed point)
- `INPUT_STD` — std of the zero-mean Gaussian input; **`0.0` ⇒ autonomous** (no input)
- `RECORD_STRIDE` — 1 = full trajectory; >1 uses the strided recorder

**Realizations & subsampling**
- `N_REALIZATIONS` — networks per condition (the unit of replication)
- `N_SUBSAMPLES` — random subsample repeats per M
- `M_GRID_MODE` — `:log` (default) | `:linear` | `:explicit`
- `M_MIN`, `M_N_POINTS`, `M_GRID_EXPLICIT`, `INCLUDE_FULL_N` (default `true` — the old pipeline
  excluded M=N, which complicated the fit)

**Metrics** (only what the three need)
- `METRICS_DEFAULT = (:pr_cov, :svca_slope, :svca_n90)` — any subset selectable per run
- PR: `PR_VAR_TOL`
- SVCA: `SVCA_N_SPLIT_ROUNDS`, `SVCA_BLOCK_LEN`, `SVCA_K_MIN`, **`SVCA_K_MAX`**,
  `SVCA_MIN_N_POINTS`, `SVCA_EXPLAINED_THRESHOLD` (0.90), `SVCA_SVAR_TOL`
  - ⚠ `SVCA_K_MAX` **must be fixed across all M** and `≤ floor(M_MIN/2)` (SVCA-4), else the slope
    drifts with M even when PR is flat. Enforced in `validate`.
- `DROP_COLLAPSED` — exclude collapsed runs from means (they are always *counted* and reported)

**Reproducibility**
- `MASTER_SEED` — all realization seeds pre-generated from it *before* any `Random.seed!`
- `SAVE_SUBSAMPLE_INDICES` (bool) — subsample draws use a per-`(realization, M, repeat)` `Xoshiro`,
  so they are reproducible (the old pipeline's draws were neither seeded nor saved)

**Execution / output**
- `N_THREADS_REALIZATIONS`, `OUTPUT_ROOT` (`research-new/results`)
- `SAVE_TRAJECTORIES` (**false** by default — the old run burned 30 GB), `TRAJECTORY_PRECISION`
- `SAVE_SUBSAMPLE_LEVEL` (false; realization level is the default granularity)

---

## 2. Two access paths

**From Julia:**
```julia
include("research-new/dm_pipeline/DMPipeline.jl"); using .DMPipeline
cfg = DMConfig(alpha=1.75, g_ratio=1.0, N=2000, n_realizations=20)
out = run_condition(cfg)        # -> (; outdir, summary, realizations, config)
```
`run_condition` also accepts keywords directly (`run_condition(alpha=1.75, g_ratio=1.0, N=2000)`),
building the config from constants + overrides.

**From terminal** (`run.jl`, ArgParse, guarded by `if abspath(PROGRAM_FILE) == @__FILE__`):
```bash
julia --project=. research-new/dm_pipeline/run.jl \
  --alpha 1.75 --g-ratio 1.0 --N 2000 \
  --n-realizations 20 --n-subsamples 10 \
  --metrics pr_cov,svca_slope,svca_n90 \
  --g-star-method eigen --input-std 0.0 [--output-root DIR] [--force] [--dry-run]
```
Every `DMConfig` field gets a flag; `--dry-run` prints the resolved config + planned M grid and exits.

---

## 3. Pipeline flow (one run = one condition)

```
run_condition(cfg)
 ├─ validate(cfg)                     # k_max ≤ M_min/2, M_max ≤ N, T_TOTAL > WARMUP_T
 ├─ seeds = pre-generate N_REALIZATIONS seeds from MASTER_SEED
 ├─ create run folder + write config.json  (before compute, so a crash still leaves provenance)
 ├─ for each realization r (threaded; own RNG per task, lock on append):
 │    ├─ draw W₀ at unit scale (seeded) → g_star = estimate_g_star(method, W₀, cfg)
 │    ├─ g = g_ratio * g_star;  build RNN (tanh, Quenched);  state .= STATE_INIT_SCALE .* randn
 │    ├─ run_simulation!(rnn, T_TOTAL, Quenched(); warmup_T, recorder)   # ONE sim at full N
 │    ├─ collapse check on the full trajectory
 │    └─ for each M in M_grid, for each repeat s:
 │           idx = randperm(rng(r,M,s))[1:M];  X = Matrix{Float64}(traj[idx, :])
 │           compute_metrics(X, cfg)
 │       → average over the S repeats  ⇒ ONE row per (realization, M)
 ├─ aggregate: mean ± std ACROSS realizations per M (+ n_valid, n_collapsed)
 └─ write realizations.csv, summary.csv, manifest.json
```

Rationale: simulate **once** per realization and subsample rows (the one thing the old pipeline got
right); average over subsample repeats *within* a realization first, then across realizations —
matching the proposal's "unit of replication is the network realization".

---

## 4. g\* — per realization, pluggable

Interface `estimate_g_star(method, W₀, cfg) -> (g_star, info)`; then `g = g_ratio * g_star`. The
method, the value and its diagnostics are recorded **per realization** in the output, so a later
re-definition of g* is a re-run of this one knob and two criteria are just two runs.

- **`:eigen` (default, cheap)** — first crossing of the unit circle. With `W₀` drawn at unit scale,
  `g* = 1 / ρ(W₀)` where `ρ = maximum(abs, eigvals(W₀))`. At `g = g*` the Jacobian at `x=0` has
  spectral radius exactly 1, i.e. the first eigenvalue reaches the stability boundary. One
  `eigvals`, O(N³).
- **`:mle` (expensive)** — first crossing of zero by the largest Lyapunov exponent. Bisect the gain
  over `G_STAR_MLE_BRACKET` until `compute_mle(...) = 0` within `G_STAR_MLE_TOL`. Each evaluation is
  a full Lyapunov run, so this path is far costlier — documented as such.

---

## 5. Metrics

`compute_metrics(X, cfg) -> NamedTuple`, computing only the requested subset of the three:
- `:pr_cov` → `compute_participation_ratio(X; kind=:cov, var_tol)` → `pr`, `collapsed`
- `:svca_slope` and `:svca_n90` share **one** `compute_svca_spectrum(X; n_split_rounds, block_len, rng)`
  call, then:
  - `svca_log_log_fit(R; k_min, k_max, min_n_points)` → `slope`, **`r2` (goodness of fit)**,
    `n_points`, `k_min`, `k_max`
  - `svca_explained_var(R; threshold, svar_tol)` → `n` (may be `missing`), `collapsed`

Guards: the subsample is materialized as a concrete `Matrix{Float64}` (SVCA dispatch requires it),
and `missing` values survive into the CSV.

---

## 6. Output (one folder per run)

`research-new/results/alpha1.75_gratio1.00_N2000_20261021T143000/`

- **`config.json`** — the fully resolved config (every constant in §1) **+ provenance**: git SHA,
  branch, Julia version, hostname, start/end timestamps, thread count.
- **`realizations.csv`** — long table at realization level (already averaged over subsample repeats):
  `realization, seed, g_star, g_star_method, g_actual, M, n_subsamples_ok,
   pr_cov_mean, pr_cov_std, pr_cov_n_collapsed,
   svca_slope_mean, svca_slope_std, svca_r2_mean, svca_n_points, svca_k_min, svca_k_max,
   svca_n90_mean, svca_n90_std, svca_n90_n_collapsed`
- **`summary.csv`** — the D(M) answer: one row per `M` with `mean ± std across realizations` for
  every metric, plus `n_realizations_valid` and `n_collapsed`. This is the x-axis (`M`) / y-axis
  (`D(M)`) table for plotting and model fitting.
- **`manifest.json`** — per-realization status, timings and errors plus the run status, written
  incrementally for crash resilience.
- optional: `subsamples.csv` (`SAVE_SUBSAMPLE_LEVEL`), `subsample_indices.json`, `trajectories/` (off by default).

Both tables written with `CSV.write` from a `DataFrame`, so they load directly in Julia, pandas or R.

---

## 7. Correctness guards (lessons from the archived pipeline)

- Reproducible, optionally-saved subsample draws (old draws were unseeded and discarded).
- Config + provenance stored **with** the results, not only in a shell script.
- Crash-resilient: config written up front; `manifest.json` and CSV appends flushed per realization.
- `SAVE_TRAJECTORIES = false` by default.
- `randn!(state)` before simulating; `T_TOTAL` includes warmup; recorder sized `T_TOTAL - WARMUP_T`.
- `validate` refuses configs with `SVCA_K_MAX > M_MIN/2`, `M_MAX > N`, or `WARMUP_T ≥ T_TOTAL`.

---

## Verification

1. **Smoke run** (seconds): `--N 200 --n-realizations 2 --n-subsamples 2 --T-total 2000 --dry-run`,
   then for real; confirm the folder, `config.json`, both CSVs and `manifest.json` appear with the
   expected columns and `n_realizations × |M_grid|` rows.
2. **Determinism**: the same `MASTER_SEED` twice ⇒ identical `realizations.csv`.
3. **Sanity**: `D(M)` grows with M in a chaotic condition; a deliberately dead condition (tiny
   g_ratio) yields `collapsed` counts rather than PR ≈ 1.
4. **Known-answer control**: push the independent-AR(1) control trajectory through `compute_metrics`
   and confirm PR ≈ M (reusing the control validated in `runtests.jl`).
5. Package suite still green (`Pkg.test()`); the pipeline makes no package-side changes.
6. Branch + commit only after consulting the user (`agents/CLAUDE.md` Rule 5).
