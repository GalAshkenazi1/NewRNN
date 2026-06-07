# Plan: GPU driver verification + HeavyRNN GPU acceleration

## Context

The machine has an NVIDIA GPU (`lspci: 02:00.0 NVIDIA Corporation Device 2c02`), but the driver kernel module is not loaded (`lsmod | grep nvidia` returns nothing, `/dev/nvidia*` absent). The simulation code is 100% CPU-bound. HeavyRNN was architected for GPU (`RNN` struct is parameterized on `V<:AbstractVector, M<:AbstractMatrix`) but no GPU path is wired up and `CUDA.jl` is not in `Project.toml`.

The bottleneck for N=1000 runs is `extract_lyapunov_spectrum` (analysis.jl:42-112): at each of T=9000 steps it does one `mul!(JQ, J, Q)` (N×N × N×N) and one `qr!(JQ)` (N×N). These are textbook GPU workloads. Expected speedup: 10–30× on GPU per condition, making N=1000 go from ~2.5 h to ~5–15 min.

> ⚠️ **Do not implement until the current sweep finishes.** This plan modifies HeavyRNN core files.

---

## Phase 1 — Identify GPU and fix the driver

### 1a. Identify the card
```bash
lspci -nn | grep -i nvidia   # shows full name + subsystem ID
sudo lshw -C display 2>/dev/null | grep -A5 "NVIDIA"
```
Device `2c02` is likely an RTX 4000/5000 series. The driver version needed depends on the exact card.

### 1b. Check current driver state
```bash
dpkg -l | grep nvidia          # what's installed
dkms status                    # whether DKMS module compiled
ls /lib/modules/$(uname -r)/updates/dkms/ | grep nvidia
```

### 1c. Install / reload driver
```bash
ubuntu-drivers devices         # recommended driver
sudo ubuntu-drivers autoinstall
# OR target a specific version:
sudo apt install nvidia-driver-570   # adjust version per output above
sudo reboot
```
After reboot: `nvidia-smi` should show GPU name, driver version, CUDA version.

---

## Phase 2 — Add CUDA.jl to the Julia project

**File**: `Project.toml`

```bash
cd "/home/gal-ashkenazi/code/RNN Research/NewRNN"
julia --project=. -e 'using Pkg; Pkg.add("CUDA")'
```

Then verify:
```julia
using CUDA
CUDA.functional()   # must return true
CUDA.versioninfo()  # prints driver/runtime versions
```

No other changes to `Project.toml` needed — CUDA.jl brings cuBLAS, cuSOLVER (for QR/SVD) automatically.

---

## Phase 3 — Fix the Jacobian computation (GPU blocker)

**File**: `src/dynamics.jl`

The Jacobian loops currently use scalar indexing (`J[i,j] = ...`) which is extremely slow on `CuArray`. Replace with broadcasting in every `jacobian!` closure.

**Pattern** (applies to all four dynamics factories):

```julia
# BEFORE — scalar indexing loop (slow on GPU):
for i in 1:N
    for j in 1:N
        J[i, j] = phi_prime_i * W[i, j]
    end
end

# AFTER — broadcasting (works identically on CPU and CuArray):
# phi_prime_vals is an N-vector; reshape to N×1 to broadcast across columns of W
J .= reshape(phi_prime_vals, :, 1) .* W
```

Each factory needs one targeted change inside its `jacobian!` closure. The `phi_prime_vals` vector (`_temp` or `_pre_act_buf`) is already pre-allocated and on the same device as `W`.

Factories to update (all in `src/dynamics.jl`):
- `make_discrete_post_activation` — `J[i,j] = φ'(pre_act_i) * W[i,j]`
- `make_leaky_pre_activation` — Jacobian is `(1-dt)I + dt*W*diag(φ'(h))`, similar pattern
- `make_leaky_post_activation` — `J = (1-dt)I + dt*diag(φ'(h))*W`
- `make_discrete_linear` — `J = W` (already trivial, just `J .= W`)

---

## Phase 4 — GPU-aware RNN constructor

**File**: `src/types.jl` (add `to_gpu` function) or new `src/gpu.jl`

The weight samplers only run once at construction (Quenched mode). Strategy: generate weights on CPU, then transfer to GPU. No need to rewrite samplers.

```julia
function to_gpu(rnn::RNN)
    return RNN(
        rnn.N, rnn.g,
        CUDA.CuArray(rnn.state),
        CUDA.CuArray(rnn.W),
        CUDA.CuArray(rnn.W_buffer),
        CUDA.CuArray(rnn._mv_buf),
        CUDA.CuArray(rnn._act_buf),
        rnn.weight_sampler!,    # closure, stays on CPU
        rnn.dynamics!,          # DynamicsBundle, stays on CPU
    )
end
```

After `to_gpu`, all `mul!`, `qr!`, broadcasting in `step!` and `extract_lyapunov_spectrum` automatically dispatch to cuBLAS / cuSOLVER via CUDA.jl's overloads.

One GPU-specific fix needed in `extract_lyapunov_spectrum` (analysis.jl ~line 95):
```julia
# BEFORE — scalar indexing on R diagonal:
lambda_acc[i] += log(abs(F.R[i, i]))

# AFTER — transfer diagonal to CPU once per QR step:
r_diag = Array(diag(F.R))
for i in 1:k
    lambda_acc[i] += log(abs(r_diag[i]))
end
```

The accumulated trajectory must also be brought back to CPU before metric computation:
```julia
trajectory_cpu = Array(trajectory)   # before compute_participation_ratio etc.
```

---

## Phase 5 — Wire GPU into `run_n_dim_sweep.jl`

**File**: `research/n_dim/src/run_n_dim_sweep.jl`

Add one keyword argument:

```julia
function run_n_dim_sweep(N, alpha, g_ratio; ..., use_gpu::Bool=false)
```

After constructing the RNN:
```julia
rnn = RNN(N, g_actual, sampler, dynamics)
if use_gpu
    rnn = to_gpu(rnn)
end
```

Before metric computation:
```julia
trajectory_cpu = use_gpu ? Array(trajectory) : trajectory
pr, pr_n  = compute_participation_ratio(trajectory_cpu; normalize=true)
svca_dim  = compute_svca_reliable_dimensionality(trajectory_cpu)
d_2nn     = compute_two_nn_dimension(trajectory_cpu)
# d_ky and slow_count use spectrum only — already on CPU
```

Default `use_gpu=false` — fully backward compatible.

---

## Phase 6 — Update `demo_run.jl`

Pass `use_gpu=true` only for large N (GPU overhead dominates for small matrices):

```julia
run_n_dim_sweep(N, alpha, g_ratio;
                n_seeds=N_SEEDS,
                verbose=false,
                use_gpu = (N >= 316))
```

---

## Critical files

| File | Change |
|------|--------|
| `Project.toml` | Add `CUDA` dependency |
| `src/dynamics.jl` | Replace scalar Jacobian loops with broadcasting |
| `src/types.jl` | Add `to_gpu(rnn)` function |
| `src/analysis.jl` | Transfer R diagonal to CPU before log accumulation |
| `research/n_dim/src/run_n_dim_sweep.jl` | Add `use_gpu` kwarg + trajectory CPU transfer |
| `research/n_dim/src/demo_run.jl` | Pass `use_gpu=(N>=316)` |

---

## Verification

```bash
# 1. Driver
nvidia-smi

# 2. Julia GPU detection
julia --project=. -e 'using CUDA; @show CUDA.functional(); CUDA.versioninfo()'

# 3. Smoke test (N=100, fast)
julia --project=. -e '
  using HeavyRNN, CUDA
  rnn = RNN(100, 0.5, make_symmetric_stable_sampler(1.5), make_discrete_post_activation(tanh)) |> to_gpu
  rnn.state .= CUDA.randn(100)
  run_simulation!(rnn, 500, Quenched())
  println("GPU simulation OK")
'

# 4. Full sweep condition on GPU
julia --project=. -e '
  include("research/n_dim/src/run_n_dim_sweep.jl")
  run_n_dim_sweep(100, 1.5, 1.0; n_seeds=2, use_gpu=true, verbose=true)
'

# 5. Timing comparison N=1000
julia --project=. -e '
  include("research/n_dim/src/run_n_dim_sweep.jl")
  @time run_n_dim_sweep(1000, 1.5, 1.0; n_seeds=1, use_gpu=false)
  @time run_n_dim_sweep(1000, 1.5, 1.0; n_seeds=1, use_gpu=true)
'
```
