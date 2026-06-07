# Journal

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
