# Plan: "Big N" Sweep — Within-Condition (Seed-Level) GPU Parallelism for N up to ~5000

## Context

The existing `demo_run.jl` sweep parallelizes **across conditions** (different (N, alpha, g_ratio) combos run concurrently, each doing its own sequential 5-seed loop). That works because at N≤1000 many small conditions can share the GPU.

For future runs at **N >> 1000 (target: up to ~5000)**, per-step cost (`qr!` on an N×N matrix, `mul!`, Jacobian) grows ~O(N³), so:
- Far fewer conditions will be computationally affordable — large sweeps over many (N, alpha, g_ratio) combos are not realistic at N=5000.
- The previous "many conditions in flight" strategy stops making sense; instead, **the N_SEEDS=5 realizations of a single condition should run concurrently on the GPU** ("parallelism inside a run").

VRAM math (from exploration): at N=5000, one seed's full GPU footprint (W, W_buffer, J, Q, JQ, trajectory recorder N×9000) is **~970MB**. Five seeds concurrently ≈ **4.85GB** — comfortable within a 16GB card, especially combined with the periodic `CUDA.reclaim()` already added to `extract_lyapunov_spectrum` (`src/analysis.jl`) for the qr!-allocation churn fix.

True batched cuSOLVER QR (`geqrf_batched`) is **not exposed** by Julia's `LinearAlgebra.qr!` / CUDA.jl stdlib — only accessible via low-level CUSOLVER calls. So "batch all 5 seeds into one GPU op" isn't practical without custom CUDA bindings. The practical realization of "parallelism inside a run" is: **run the 5 seeds as 5 concurrent Julia tasks**, each with its own GPU-resident `RNN`, bounded by a VRAM-aware semaphore — same mechanism as `demo_run.jl`'s `gpu_semaphore`, just applied to seeds instead of conditions.

## Plan

### 1. Refactor: extract the per-seed body into a reusable function

**File:** `research/n_dim/src/run_n_dim_sweep.jl`

Currently the `for seed_idx in 1:n_seeds` loop body (lines ~138-239: RNG seeding, RNN construction, simulation, Lyapunov spectrum, 6 metrics, intermediate file writes, `seed_result` dict) is inline. Extract it into:

```julia
function run_single_seed(N, alpha, g_ratio, seed, seed_idx, run_folder, use_gpu, save_trajectory) -> Dict
```

- Returns the `seed_result` Dict (same keys as today: `seed_index`, `seed_value`, `g_critical`, `d_ky`, `slow_count`, `pr`, `pr_n`, `svca`, `d_2nn`)
- Writes `intermediate/seed_N/{spectrum.npz, weights.npz, seed_results.json, trajectory_stats.json}` exactly as today
- `run_n_dim_sweep`'s existing loop becomes: `for seed_idx in 1:n_seeds; push!(results_by_seed, run_single_seed(...)); end` — **no behavior change**, pure extraction.

This is the reuse seam for the big-N script.

### 2. New file: `research/n_dim/src/run_big_n_sweep.jl`

Mirrors `run_n_dim_sweep.jl`'s setup/aggregation (folder creation via `create_run_folder`, `save_csv`/`save_json`/`compute_aggregated_stats` from `utils.jl`, `predict_critical_gain` from `weights.jl`), but replaces the sequential seed loop with:

```julia
const T_SIMULATION = 10_000
const WARMUP_T     = 1_000
const T_RECORD     = T_SIMULATION - WARMUP_T  # 9000

const VRAM_BUDGET_MB  = 12_000  # leave ~4GB headroom on a 16GB card
const QR_WORKSPACE_FACTOR = 1.4 # CUSOLVER.geqrf! workspace buffer overhead, scales with N

# W, W_buffer, J + trajectory, inflated for cuSOLVER's geqrf! workspace buffer
per_seed_mb(N, T_record=T_RECORD) = (3 * N^2 + N * T_record) * 8 / 1e6 * QR_WORKSPACE_FACTOR

function run_big_n_sweep(N, alpha, g_ratio; n_seeds=5, ...)
    run_folder = create_run_folder(N, alpha, g_ratio, output_dir)
    seeds = rand(UInt32, n_seeds)

    concurrency = clamp(floor(Int, VRAM_BUDGET_MB / per_seed_mb(N)), 1, n_seeds)
    sem = Base.Semaphore(concurrency)

    # CUDA warmup (same pattern as demo_run.jl)
    LinearAlgebra.qr!(CUDA.CuArray(rand(Float64, 10, 10))); CUDA.synchronize()

    results_by_seed = Vector{Dict}(undef, n_seeds)
    @sync for seed_idx in 1:n_seeds
        Threads.@spawn begin
            Base.acquire(sem)
            try
                results_by_seed[seed_idx] = run_single_seed(N, alpha, g_ratio, seeds[seed_idx], seed_idx, run_folder, true, false)
            finally
                Base.release(sem)
            end
        end
    end

    # ... same aggregation/save as run_n_dim_sweep (results_by_seed.csv, results_aggregated.json, run_config.json)
end
```

- `use_gpu=true` always (big N is GPU-only — CPU at N=5000 is impractical).
- `save_trajectory=false` always (360MB/seed at N=5000; not worth persisting by default).
- Top-level condition grid: a small `const ALL_CONDITIONS` list (like `demo_run.jl`), processed **sequentially** (one condition at a time) since the GPU is already saturated by within-condition seed concurrency. Grid size (which Ns/alphas/g_ratios) left as a small, easily-edited constant — to be decided later once this run's results are in.
- Failed-run handling: reuse the `find_run_folder` / `move_to_failed` pattern from `demo_run.jl` (results go to `results/failed/` on error — same convention).

### 3. CUDA warmup, reclaim & per-task RNG

- Reuse the sequential CUDA warmup snippet from `demo_run.jl` (forces context init before the first concurrent GPU access).
- `extract_lyapunov_spectrum`'s existing periodic `CUDA.reclaim()` (every 1000 steps, `src/analysis.jl`) already covers the new script — no change needed there.
- `run_single_seed` calls `CUDA.seed!(seed)` (in addition to `Random.seed!(seed)`) when `use_gpu=true`, immediately at the top of the function. Since `randn!`/`rand!` on `CuArray`s draw from CURAND's per-task/global RNG (separate state from Julia's `Base` RNG), each concurrently-spawned seed task must seed CURAND independently so the 5 concurrent seeds don't draw correlated/interfering random streams.

### 4. Deferred (only if N pushes toward ~10000+)

- **True batched QR**: would need direct `CUSOLVER.Xgeqrf`/`Xormqr` batched bindings — out of scope unless seed-level concurrency (step 2) stops fitting in VRAM.
- **Streaming trajectory stats**: at N=10000, the 9000-step trajectory recorder alone is ~720MB/seed; if VRAM gets tight, replace the full N×T_record GPU buffer with incremental mean/var/norm accumulators computed on-the-fly during `run_simulation!`.

## Verification

1. **Refactor sanity** (step 1): run one existing condition via `run_n_dim_sweep` before/after the extraction and diff `results_by_seed.csv` / `results_aggregated.json` — should be byte-identical (same RNG seeding order).
2. **Smoke test** (step 2): single condition at N=2000, n_seeds=5 — confirm all 5 seeds complete, check `nvidia-smi`/btop VRAM stays bounded (~2× per_seed_mb(2000) since concurrency will be capped at 5 well within budget), and `results_aggregated.json` is produced.
3. **N=5000 smoke test**: single condition, confirm `concurrency` computes to 5 (i.e. `5 * per_seed_mb(5000) <= VRAM_BUDGET_MB`) and VRAM peaks under ~5GB during the run.
