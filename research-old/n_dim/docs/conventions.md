# Research Conventions — n_dim Project

**Status**: Living document for n_dim research workflow  
**Purpose**: Define file structure, naming, JSON schema, and code organization for dimensionality scaling experiments  
**Last updated**: 2026-05-25

---

## 1. Project Structure

```
research/n_dim/
├── conventions.md           (this file)
├── plan_n_dim.md            (research plan)
├── lit_review.md            (literature review)
│
├── src/
│   ├── run_n_dim_sweep.jl       (main entry point)
│   ├── utils.jl                 (utilities: save/load, folders, data processing)
│   ├── plotting.py              (Python matplotlib scripts) [to be written]
│   └── config.jl                (parameter grid definition) [to be written]
│
├── results/                 (output root)
│   └── run_<N>_<alpha>_<g_ratio>_<datetime>/   (one folder per experimental run)
│       ├── run_config.json                      (all metadata: params, seeds, g_critical, simulation params, status, runtime)
│       ├── results_aggregated.json              (aggregated stats: means, stds, min, max across seeds)
│       ├── results_by_seed.csv                  (all per-seed metrics in one CSV table — easy for pandas)
│       └── intermediate/                        (spectrum, trajectory stats — grouped by seed)
│           ├── seed_1/
│           │   ├── spectrum.npz
│           │   ├── trajectory.npz                (only if save_trajectory=true)
│           │   ├── weights.npz
│           │   ├── seed_results.json
│           │   └── trajectory_stats.json
│           ├── seed_2/
│           │   ├── spectrum.npz
│           │   ├── trajectory.npz
│           │   ├── weights.npz
│           │   ├── seed_results.json
│           │   └── trajectory_stats.json
│           └── ...
│
└── plots/                   (matplotlib output) [to be written]
    ├── run_<N>_<alpha>_<g_ratio>_<datetime>/
    │   ├── scaling_exponent.png
    │   ├── metrics_by_seed.png
    │   └── ...
    └── ...
```

---

## 2. Naming Conventions

### Free Variables
- **N**: Network size (integer, e.g., 10, 100, 1000, 10000)
- **alpha**: Tail heaviness index (float, e.g., 1.0, 1.5, 2.0)
- **g_ratio**: Relative gain = g / g* (float, e.g., 0.5, 0.9, 1.0, 1.1, 1.5, 3.0)

### Folder Naming
```
run_<N>_<alpha>_<g_ratio>_<datetime>
```

**Example**: `run_100_1-5_1-0_20260524T143000`

- `<N>`: Integer without padding
- `<alpha>`: Float rounded to ≤2 decimal places, replace `.` with `-` (e.g., `1-5` not `1.5`, `1-15` not `1.15`)
  - Why: Avoid filesystem issues on Windows and some CLI contexts
- `<g_ratio>`: Float rounded to ≤2 decimal places, replace `.` with `-` (e.g., `0-9` not `0.90`, `1-0` not `1.0`)
- `<datetime>`: ISO 8601 compact format: `YYYYMMDDTHHmmss` (e.g., `20260524T143000` for 2026-05-24 14:30:00 UTC)

### Variable Naming in Code & Files
- Use **snake_case** for JSON keys and CSV column names
- Examples: `d_ky`, `slow_count`, `pr`, `pr_n`, `svca`, `d_2nn`
- Examples: `g_critical`, `g_ratio`, `results_by_seed`, `results_aggregated`

---

## 3. JSON Schema

### 3.1 `run_config.json`

Metadata about the run: parameters, seeds, simulation settings, success/failure.

```json
{
  "run_timestamp": "2026-05-24T14:30:00Z",
  "params": {
    "N": 100,
    "alpha": 1.5,
    "g_ratio": 1.0
  },
  "simulation_params": {
    "T": 1000,
    "warmup_T": 200,
    "dynamics_model": "discrete_post_activation",
    "activation_function": "tanh",
    "weight_distribution": "symmetric_stable"
  },
  "seed_values": [12345, 12346, 12347, ..., 12364],
  "g_critical_per_seed": [0.7071, 0.7065, 0.7072, ..., 0.7074],
  "per_seed_status": [
    {"success": true, "error": null},
    {"success": true, "error": null},
    ...
    {"success": true, "error": null}
  ],
  "overall_success": true,
  "runtime_seconds": 1234.56,
  "total_seeds": 20,
  "successful_seeds": 20
}
```

**Notes**:
- `seed_values`: Array of 20 integers (index i is seed for seed_i)
- `g_critical_per_seed`: Array of 20 floats (predicted g* varies due to quenched disorder; lit_review.md Appendix J)
- `per_seed_status`: Array of 20 dicts, one per seed (indexed 0–19)
- Timestamps in UTC, ISO 8601 format

### 3.2 `results_by_seed.csv`

All per-seed dimensionality metrics in a single CSV table (easy to load with pandas).

```csv
seed_index,seed_value,g_critical,d_ky,slow_count,pr,pr_n,svca,d_2nn
0,12345,0.7071,12.345,15,45.230,0.4523,8.120,10.456
1,12346,0.7065,12.567,16,45.890,0.4589,8.340,10.234
2,12347,0.7072,12.234,14,44.890,0.4489,7.890,10.123
...
19,12364,0.7074,12.123,14,44.567,0.4457,7.890,10.678
```

**Notes**:
- Header row: `seed_index,seed_value,g_critical,d_ky,slow_count,pr,pr_n,svca,d_2nn`
- 20 rows (one per seed, indexed 0–19)
- Columns: metadata + all 6 metrics
- All floats with 3–6 decimal places
- Easy to load: `df = pd.read_csv('results_by_seed.csv')`

### 3.3 `results_aggregated.json`

Summary statistics across all 20 seeds (optional, for quick reference).

```json
{
  "d_ky": {
    "mean": 12.400,
    "std": 0.180,
    "min": 12.100,
    "max": 12.750
  },
  "slow_count": {
    "mean": 15.2,
    "std": 1.1,
    "min": 14,
    "max": 17
  },
  "pr": {
    "mean": 45.123,
    "std": 0.654,
    "min": 44.200,
    "max": 46.100
  },
  "pr_n": {
    "mean": 0.4512,
    "std": 0.0065,
    "min": 0.4420,
    "max": 0.4610
  },
  "svca": {
    "mean": 8.120,
    "std": 0.240,
    "min": 7.700,
    "max": 8.600
  },
  "d_2nn": {
    "mean": 10.450,
    "std": 0.220,
    "min": 10.100,
    "max": 10.900
  }
}
```

**Notes**:
- Aggregated stats: mean, std, min, max across all 20 seeds
- All floats rounded to 3 decimal places
- Integer metrics (slow_count) stored as integers
- Optional file (for quick summaries without reading the full CSV)

### 3.4 `seed_results.json`

Per-seed scalar results: all 6 metrics plus metadata. Saved alongside `trajectory_stats.json`.

```json
{
  "seed_index": 1,
  "seed_value": 12345,
  "g_critical": 0.7071,
  "d_ky": 12.345,
  "slow_count": 15,
  "pr": 45.230,
  "pr_n": 0.4523,
  "svca": 8.120,
  "d_2nn": 10.456
}
```

### 3.5 `trajectory_stats.json`

Trajectory summary statistics (N-length and T-length arrays), saved for Python plotting.

```json
{
  "seed_index": 1,
  "seed_value": 12345,
  "N": 100,
  "T": 9000,
  "warmup_T": 1000,
  "trajectory_mean": [0.123, 0.456, ..., -0.234],
  "trajectory_var": [0.567, 0.890, ..., 0.345],
  "trajectory_norm_over_time": [0.123, 0.234, ..., 0.456]
}
```

**Notes**:
- Arrays saved as JSON lists (N or T elements each)
- `trajectory_mean`, `trajectory_var`: N-dimensional vectors (mean/var across time for each neuron)
- `trajectory_norm_over_time`: T-length vector of ||x(t)||₂ for each timestep

---

## 4. CSV Format

### 4.1 Spectrum Files: `intermediate/seed_<k>/spectrum.npz`

Lyapunov spectrum as a NumPy NPZ archive.

**Keys**: `lyapunov_exponent_index` (int64, shape N), `value` (float64, shape N), sorted descending.

**Notes**:
- Written from Julia via `npzwrite(path, Dict("lyapunov_exponent_index" => ..., "value" => spectrum))`
- Read in Python: `data = np.load("spectrum.npz"); spectrum = data["value"]`
- **Always saved** (not conditional on `save_trajectory`)

### 4.2 Trajectory Files: `intermediate/seed_<k>/trajectory.npz`

Full or subsampled trajectory as a NumPy NPZ archive.

**Key**: `trajectory` — float64 array of shape `(N, T_record)` where `T_record = T_simulation - warmup_T`.

**Notes**:
- Written from Julia via `npzwrite(path, Dict("trajectory" => trajectory))`
- Read in Python: `traj = np.load("trajectory.npz")["trajectory"]`
- **Subsampling rule** (if N > 1000): randomly subsample 1000 neurons (reproducible with seed); save indices in `run_config.json`
- **Only saved if `save_trajectory=true`** (skipped by default to save disk space)

### 4.3 Weight Files: `intermediate/seed_<k>/weights.npz`

Quenched weight matrix as a NumPy NPZ archive.

**Key**: `W` — float64 array of shape `(N, N)`.

**Notes**:
- Written from Julia via `npzwrite(path, Dict("W" => rnn.W))`
- Read in Python: `W = np.load("weights.npz")["W"]`
- **Always saved** (negligible disk cost relative to trajectory)

**Subsampling metadata** (add to `run_config.json` if N > 1000 and `save_trajectory=true`):
```json
"trajectory_subsampling": {
  "original_N": 10000,
  "subsampled_N": 1000,
  "subsampled_neuron_indices": [123, 456, 789, ..., 9876],
  "seed_for_subsampling": 42
}
```

---

## 5. Intermediate Results Directory

**Location**: `run_<N>_<alpha>_<g_ratio>_<datetime>/intermediate/seed_<k>/`

**Contents** (one folder per seed, 20 folders total, 1-indexed):

| File | Type | Size | Always Saved? | Content |
|------|------|------|---|---------|
| `spectrum.npz` | NPZ | ~N×16 B | ✅ **Yes** | Lyapunov spectrum (index + value arrays) |
| `weights.npz` | NPZ | ~N²×8 B | ✅ **Yes** | Quenched weight matrix (N×N float64) |
| `seed_results.json` | JSON | ~1 KB | ✅ **Yes** | Scalar metrics + seed metadata |
| `trajectory_stats.json` | JSON | ~10 KB | ✅ **Yes** | Mean, var, \|\|x(t)\|\|₂ arrays |
| `trajectory.npz` | NPZ | ~500 KB–10 MB | ⚠️ `save_trajectory` | Full (or subsampled) trajectory (N×T float64) |

**Example path**: `intermediate/seed_1/spectrum.npz`, `intermediate/seed_5/seed_results.json`

**Total intermediate size estimate**:
- Without trajectory: N=10000, 20 seeds: ~400 KB (minimal)
- With trajectory (full): N=100, T=1000, 20 seeds: ~100 MB
- With trajectory (subsampled): N=10000, T=1000, 20 seeds: ~1 GB

**When to save trajectories**:
- Default: `save_trajectory=false` (skip to save disk space)
- Set `save_trajectory=true` to debug or analyze individual trajectories
- Spectrum and stats are always saved (negligible disk cost)

---

## 6. Main Entry Point: `src/run_n_dim_sweep.jl`

### Signature
```julia
function run_n_dim_sweep(N::Int, alpha::Float64, g_ratio::Float64;
                        n_seeds::Int = 20,
                        output_dir::String = "results",
                        save_trajectory::Bool = false,
                        verbose::Bool = true)
    # ... implementation
end
```

**Arguments**:
- `N::Int`: Network size (e.g., 10, 100, 1000, 10000)
- `alpha::Float64`: Tail heaviness index (e.g., 1.0, 1.5, 2.0)
- `g_ratio::Float64`: Relative gain g/g* (e.g., 0.9, 1.0, 1.1)
- `n_seeds::Int`: Number of seeds (default: 20)
- `output_dir::String`: Path to results folder (default: `../results` relative to the script file)
- `save_trajectory::Bool`: Save full/subsampled trajectory CSV (default: false, spectrum+stats always saved)
- `verbose::Bool`: Print progress to stdout (default: true)

### Behavior

1. **Input validation**: Check N, alpha, g_ratio are in reasonable ranges
2. **Folder creation**: Create `output_dir/run_<N>_<alpha>_<g_ratio>_<datetime>/` and `intermediate/` subdirectory
3. **Run 20 seeds**:
   - Generate 20 seeds from RNG
   - For each seed:
     - Predict g* using `predict_critical_gain(N, alpha)`
     - Compute g = g_ratio * g*
     - Create RNN, reset state
     - Run simulation, record trajectory + Lyapunov spectrum
     - Compute all 6 metrics
     - Store per-seed results (in memory)
     - Save intermediate (spectrum, trajectory_stats, optionally trajectory)
4. **Aggregate & save**: 
   - Compute mean/std/min/max across all seeds
   - Save `run_config.json` (all metadata)
   - Save `results_by_seed.csv` (per-seed results as CSV table)
   - Save `results_aggregated.json` (summary stats)
5. **Return**: Status dict with success/failure, runtime, folder path

### Usage

**From Julia REPL**:
```julia
include("research/n_dim/src/run_n_dim_sweep.jl")
result = run_n_dim_sweep(100, 1.5, 1.0)
# or with options
result = run_n_dim_sweep(1000, 2.0, 0.9; n_seeds=20, save_trajectory=true, verbose=true)
```

**From terminal** (with CLI args):
```bash
cd /Users/mymac/vscode/RNN\ Workspace/NewRNN
julia research/n_dim/src/run_n_dim_sweep.jl 100 1.5 1.0
julia research/n_dim/src/run_n_dim_sweep.jl 1000 2.0 0.9 --seeds 20 --save-trajectory
```

---

## 7. Utilities Module: `utils.jl`

**Exported functions**:

| Function | Purpose |
|----------|---------|
| `ensure_dir(path)` | Create directory if not exists |
| `current_datetime_compact()` | Return ISO 8601 compact datetime string |
| `save_json(filename, data)` | Save dict to JSON (pretty-printed) |
| `load_json(filename)` | Load JSON to dict |
| `save_csv(filename, matrix_or_df)` | Save matrix to CSV with headers |
| `compute_aggregated_stats(results_by_seed)` | Compute mean/std/min/max across seeds |
| `create_run_folder(N, alpha, g_ratio, results_dir)` | Return (folder_path, datetime_str) |

---

## 8. Data Organization Summary

### Columns & Metrics

**Six dimensionality metrics** (all saved in `results_by_seed.csv` + aggregated in `results_aggregated.json`):
1. `d_ky` — Kaplan-Yorke dimension (float)
2. `slow_count` — Count of slow modes (int)
3. `pr` — Participation ratio (float)
4. `pr_n` — Normalized PR (float)
5. `svca` — SVCA reliable dimensionality (float)
6. `d_2nn` — Two-NN intrinsic dimension (float)

**Per-seed metadata** (also in `results_by_seed.csv`):
- `seed_index` (0–19)
- `seed_value` (actual RNG seed)
- `g_critical` (predicted g* for that seed)

### Required Simulation Parameters
- `T` = 1000 (total timesteps)
- `warmup_T` = 200 (transient steps, not recorded)
- `dynamics_model` = "discrete_post_activation" (Paper 2, Xie et al.)
- `activation_function` = "tanh"
- `weight_distribution` = "symmetric_stable"

---

## 9. Error Handling & Resilience

### Per-Seed Failures
- If a seed fails (NaN, Inf, divergence), log error in `per_seed_status` and skip saving intermediate
- Continue to next seed
- Report in `run_config.json`: `successful_seeds` vs `total_seeds`
- If < 20 seeds succeed, still save results but flag `overall_success=false`

### Resumability
- Each seed is independent; no global state required between seeds
- Can restart a run if interrupted (recompute only failed seeds)
- Future: implement checkpoint logic (check `per_seed_status` before restarting)

### Logging
- Print progress to stdout (seed N/20, runtime so far)
- Save detailed logs to `run_<>.log` in run folder (future)

---

## 10. Integration with HeavyRNN.jl

**Treat `src/HeavyRNN.jl` as an external package**:
- Import via `using HeavyRNN`
- Use exported functions:
  - `RNN(N, g, sampler, activation)`
  - `make_symmetric_stable_sampler(alpha)`
  - `predict_critical_gain(N, alpha)`
  - `reset_state!(rnn)`
  - `run_simulation!(rnn, T, Quenched(); ...)`
  - `create_full_trajectory_recorder()`
  - `extract_lyapunov_spectrum()` + all 5 dimensionality metrics

**No modifications to HeavyRNN.jl** for this research.

---

## 11. Example Workflow

```
1. Julia REPL:
   julia> include("research/n_dim/src/run_n_dim_sweep.jl")
   julia> result = run_n_dim_sweep(100, 1p5, 1p0; n_seeds=20)
   
2. Folder created:
   research/n_dim/results/run_100_1p5_1p0_20260524T143000/
   ├── run_config.json               (all metadata: params, seeds, g_critical, simulation_params, status, runtime)
   ├── results_by_seed.csv           (all per-seed metrics in one table — easy for pandas)
   ├── results_aggregated.json       (summary: means, stds, min, max)
   └── intermediate/
       ├── seed_1/
       │   ├── spectrum.npz
       │   ├── weights.npz
       │   ├── seed_results.json
       │   ├── trajectory_stats.json
       │   └── trajectory.npz        (only if save_trajectory=true)
       ├── seed_2/
       │   ├── spectrum.npz
       │   ├── weights.npz
       │   ├── seed_results.json
       │   └── trajectory_stats.json
       └── ... (seeds 3–20)
   
3. Python analysis (future):
   import json, pandas as pd
   
   config = json.load(open('run_config.json'))
   results = pd.read_csv('results_by_seed.csv')
   
   # Plot instantly
   results.plot(x='seed_index', y=['d_ky', 'pr', 'svca'])
```

---

## 12. Version Control

- Keep `conventions.md` up-to-date as the project evolves
- Commit all code changes to git (run_n_dim_sweep.jl, utils.jl)
- **Do not** commit `results/` folder (data-heavy); use `.gitignore`
- Add `.gitignore` entry:
  ```
  research/n_dim/results/
  research/n_dim/plots/
  ```

---

**End of conventions.md**
