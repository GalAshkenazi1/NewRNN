# research/subsampling — Project Plan

## Scientific Question

Does **dim(M neurons subsampled from a large-N network)** match **dim(M-neuron network)**?

Run one large simulation (N > 2000), record the N×T activity trajectory in memory, draw many
random M-neuron subsets, compute all dimensionality metrics on each M×T slice, and compare
against real dim(M) values from `research/n_dim/archive/MAIN`.

---

## Folder Structure

```
research/subsampling/
├── src/
│   ├── subsample.jl      # Julia module: 3 modular subsampling functions
│   ├── run_sweep.jl      # Julia: orchestration — grid → results JSON
│   ├── analyze.py        # Python: aggregate JSON → DataFrame + CSV
│   └── plot.py           # Python: dim(M) comparison plots
├── results/              # one JSON per (N, alpha, g_ratio, seed)
├── plots/
└── PLAN.md               # this file
```

---

## Metrics

Six metrics, two sources:

| Metric | Source | How subsampled |
|---|---|---|
| PR, PR_n | N×T trajectory | M random neuron indices, full T |
| SVCA | N×T trajectory | same M random neurons, full T |
| 2NN | N×T_strided | same M neurons, strided T (stride=9 → T_eff=1000) |
| d_ky | Lyapunov spectrum | top-M exponents from full N-exponent spectrum |
| slow_count | Lyapunov spectrum | same top-M exponents |

**Note on d_ky / slow_count**: Lyapunov exponents are global dynamical properties, not per-neuron.
Subsampling by taking the top-M exponents answers "what is the KY dim of the M most expanding
directions?" — conceptually distinct from neuron subsampling, but the best available proxy.

---

## src/subsample.jl — Core Module

Three modular functions (called independently or in sequence):

```julia
module Subsampling

# subsample_once: one random draw of M neurons → compute all 4 trajectory metrics
function subsample_once(traj_full::Matrix, traj_strided::Matrix, M::Int)::Dict{String,Float64}
    idx = randperm(size(traj_full, 1))[1:M]
    sub_f = traj_full[idx, :]
    sub_s = traj_strided[idx, :]
    pr, pr_n = compute_participation_ratio(sub_f; normalize=true)
    svca     = compute_svca_reliable_dimensionality(sub_f)
    d2nn     = compute_two_nn_dimension(sub_s)
    return Dict("pr"=>pr, "pr_n"=>pr_n, "svca"=>svca, "d_2nn"=>d2nn)
end

# subsample_one_size: n_groups random draws for a fixed M
function subsample_one_size(traj_full, traj_strided, M::Int, n_groups::Int)
    return [subsample_once(traj_full, traj_strided, M) for _ in 1:n_groups]
end

# subsample_all_sizes: loop over M_values, skip M ≥ N
function subsample_all_sizes(traj_full, traj_strided, M_values::Vector{Int}, n_groups::Int)
    N = size(traj_full, 1)
    return Dict(M => subsample_one_size(traj_full, traj_strided, M, n_groups)
                for M in M_values if M < N)
end

end
```

**2NN cost**: O(T²·M) per group. Strided trajectory (T_eff=1000) reduces this 81× vs full T=9000.
Full trajectory kept for PR/SVCA which need dense temporal coverage.

---

## src/run_sweep.jl — Orchestration

Default grid (all configurable via CLI):

```
N_SOURCE  = 3000
ALPHAS    = [1.75, 1.9, 2.0]
G_RATIOS  = [0.95, 1.0, 1.05]
N_SEEDS   = 5
N_GROUPS  = 10
M_VALUES  = [50, 100, 200, 315, 500, 630, 794, 1000, 1258, 1587, 2000]
STRIDE    = 9   # for 2NN recorder
```

Per seed:
1. Build RNN with `make_symmetric_stable_sampler` + `make_discrete_post_activation`
2. Two simultaneous recorders via `combine_recorders`:
   - `create_full_trajectory_recorder` → N×9000
   - `create_strided_trajectory_recorder(..., STRIDE)` → N×1000
3. Run simulation once (T=10000, warmup_T=1000)
4. Compute full-N Lyapunov spectrum via `extract_lyapunov_spectrum`
5. Full-N metrics: d_ky, slow_count, PR, SVCA, 2NN (the baseline)
6. Lyapunov subsampling: for each M, compute d_ky and slow_count on `spectrum[1:M]`
7. Neuron subsampling: `subsample_all_sizes(traj_full, traj_strided, M_VALUES, N_GROUPS)`
8. Save JSON

Output JSON per seed:
```json
{
  "N": 3000, "alpha": 1.9, "g_ratio": 1.0, "seed": 42,
  "full_metrics": {"d_ky": 45.2, "slow_count": 12, "pr": 312.1, "pr_n": 0.104, "svca": 78.3, "d_2nn": 12.1},
  "subsampling": {
    "50":  [{"pr": 8.1, "pr_n": 0.162, "svca": 5.2, "d_2nn": 4.1, "d_ky": 3.2, "slow_count": 2}, ...],
    "100": [...],
    ...
  }
}
```

HeavyRNN.jl functions reused:
- `combine_recorders`, `create_full_trajectory_recorder`, `create_strided_trajectory_recorder` — `src/recorders.jl`
- `extract_lyapunov_spectrum`, `compute_lyapunov_dimension`, `compute_slow_mode_count`,
  `compute_participation_ratio`, `compute_svca_reliable_dimensionality`, `compute_two_nn_dimension` — `src/analysis.jl`

---

## src/analyze.py

- Loads all `results/**/*.json`
- For each (N_source, alpha, g_ratio, M): mean ± SE across seeds × groups per metric
- Also loads `seed_results.json` from `research/n_dim/archive/MAIN` for real dim(N) reference
- Saves `results/aggregated.csv`

---

## src/plot.py

**Plot A — dim(M) curves** (one figure per metric):
- x: M (log scale), y: mean ± SE
- Lines: one per source N (or one per α/g_ratio depending on panel choice)
- Filled markers at M = real N values from archive/MAIN (direct comparison)

**Plot B — subsampled vs real scatter** (one per metric):
- x: real dim(N=M) from archive/MAIN
- y: subsampled dim(M) from large network
- Identity line — points on the line = subsampling recapitulates scaling

Reuses `_alpha_color`, `_g_ratio_color`, `_apply_axis_style` from
`research/n_dim/plotting/plotting.py` (via `sys.path.insert`).

---

## Verification

```bash
# Smoke test: small N, fast
julia --project=. research/subsampling/src/run_sweep.jl --N 300 --n-seeds 2 --n-groups 2
python3 research/subsampling/src/analyze.py
python3 research/subsampling/src/plot.py
```
