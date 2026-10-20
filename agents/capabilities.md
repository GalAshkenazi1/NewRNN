# HeavyRNN.jl — Package Capabilities

A Julia package for studying chaos transitions in recurrent neural networks with heavy-tailed weight distributions. Supports both discrete-time (Paper 2, Xie et al.) and continuous-time (Paper 1, Sherf et al.) dynamics models.

---

## Table of Contents

1. [Core Types](#1-core-types)
2. [Weight Distributions](#2-weight-distributions)
3. [Dynamics Models](#3-dynamics-models)
4. [Simulation Engine](#4-simulation-engine)
5. [Recorders](#5-recorders)
6. [Analysis](#6-analysis)
7. [Parallel Sweeps](#7-parallel-sweeps)
8. [Visualization](#8-visualization)
9. [Design Notes](#9-design-notes)

---

## 1. Core Types

### `Quenched`
Marker type. When passed to `step!` or analysis functions, the RNN uses its fixed weight matrix `W`. Weights are drawn once at construction and never changed unless explicitly resampled.

### `Annealed`
Marker type. When passed to `step!` or analysis functions, the RNN resamples its weight matrix from the stored distribution at every timestep into a pre-allocated buffer `W_buffer`. This enables studying annealed-disorder (mean-field) dynamics with zero per-step allocations.

### `DynamicsBundle{D, J, A, T}`
Couples a dynamics step function and its corresponding Jacobian function with the activation and the tangent-propagation model. Ensures the step rule, Jacobian and derivative are always consistent. Callable directly: `bundle(state, W, input, _mv_buf, _act_buf)`.

Fields:
- `step!` — in-place update: `f!(state, W, input, _mv_buf, _act_buf)`
- `jacobian!` — in-place Jacobian: `f!(J, state, W, dt, _temp, _pre_act_buf)` (kept for `check_jacobian` and the full-Jacobian Lyapunov path)
- `activation` — an `AbstractActivation` (`TanhActivation`, `ReLUActivation`, `SigmoidActivation`, `LinearActivation`; callable like a function)
- `tangent` — an `AbstractTangentModel` (`MatrixFreeTangent` for discrete maps — no N×N Jacobian; `FullJacobianTangent` for leaky dynamics) selecting how the Lyapunov loop propagates the tangent space

### `RNN{S, D, V, M}`
The main network object. Mutable, type-stable, and GPU-compatible.

```julia
RNN(N, g, weight_sampler!, dynamics!)   # explicit DynamicsBundle
RNN(N, g, weight_sampler!, activation)  # convenience: defaults to discrete post-activation
```

Fields:

| Field | Type | Description |
|---|---|---|
| `N` | `Int` | Number of neurons |
| `g` | `Float64` | Gain parameter |
| `state` | `V<:AbstractVector` | Current network state (size N) |
| `W` | `M<:AbstractMatrix` | Quenched weight matrix (N×N) |
| `W_buffer` | `M<:AbstractMatrix` | Pre-allocated Annealed buffer (N×N) |
| `_mv_buf` | `V` | Buffer for matrix-vector products (size N) |
| `_act_buf` | `V` | Buffer for activation outputs (size N) |
| `weight_sampler!` | `S<:Function` | In-place sampler: `f!(W, N, g)` |
| `dynamics!` | `D<:DynamicsBundle` | Step + Jacobian + activation bundle |

At construction, `weight_sampler!(W, N, g)` is called once to initialize the quenched weight matrix. All buffers are pre-allocated as `zeros(Float64, ...)`. Use `to_gpu(rnn)` to transfer all arrays to the GPU.

### `to_gpu(rnn::RNN) -> RNN`
Transfers all array fields (`state`, `W`, `W_buffer`, `_mv_buf`, `_act_buf`) to the GPU as `CuArray`. The weight sampler and dynamics closures remain on CPU. After `to_gpu`, all `step!`, Jacobian, and Lyapunov QR operations dispatch to cuBLAS/cuSOLVER automatically.

---

## 2. Weight Distributions

### `make_gaussian_sampler() -> Function`
Returns an in-place sampler drawing i.i.d. entries from `N(0, (g/√N)²)`. Standard initialization for RNNs; corresponds to the `α=2` case.

```julia
sampler = make_gaussian_sampler()
rnn = RNN(N, g, sampler, tanh)
```

### `make_symmetric_stable_sampler(alpha) -> Function`
Returns an in-place sampler for the symmetric α-stable (Lévy) distribution with scale `σ = g / N^(1/α)`. Implemented via the Chambers-Mallows-Stuck algorithm with batch-generated random numbers for SIMD efficiency. For `α=2` recovers Gaussian; smaller `α` gives heavier tails.

```julia
sampler = make_symmetric_stable_sampler(1.5)   # α ∈ (0, 2]
rnn = RNN(N, g, sampler, tanh)
```

### `make_bernoulli_gaussian_sampler(p) -> Function`
Returns a sparse Gaussian sampler. Each connection exists with probability `p`; non-zero values are Gaussian. Non-zero entries are scaled by `1/√p` to preserve overall gain variance.

```julia
sampler = make_bernoulli_gaussian_sampler(0.1)  # 10% connectivity
```

### `predict_critical_gain(N, alpha; n_samples=1000) -> Float64`
Estimates the critical gain `g*` at the quiescent-to-chaotic transition (Paper 2, Eq. 7):

```
g* = exp(-⟨Ξ_{N,α}⟩),   Ξ_{N,α} = (1/α) ln((1/N) Σ|zⱼ|^α)
```

Draws `n_samples` of the random variable `Ξ` and returns the exponential of their negative mean. For Gaussian weights (`α=2`) and large N, `g* → 1/√2 ≈ 0.707`; for `α < 2`, `g*` decreases with N as `1/(ln N)^(1/α)`.

```julia
g_crit = predict_critical_gain(1000, 1.5)
```

### `set_gain!(rnn, g_new) -> nothing`
Scales the existing weight matrix in-place by `g_new / g_old`, preserving the frozen noise topology. Updates `rnn.g`. Use this for Quenched sweeps that should not draw new random numbers.

```julia
set_gain!(rnn, 1.2)
```

### `prune!(W, frac, side) -> nothing`
Zero out a fraction of weights by magnitude, in-place.
- `side = :bottom` — remove the `frac` smallest-magnitude entries
- `side = :top` — remove the `frac` largest-magnitude entries

```julia
prune!(rnn.W, 0.95, :bottom)   # zero bottom 95%, keep top 5%
```

### `with_pruned_weights(rnn, frac; mode=:bottom) -> RNN`
Returns a new RNN (deep copy) with pruning applied to `W`. Does not modify the original.

```julia
rnn_sparse = with_pruned_weights(rnn, 0.95; mode=:bottom)
```

### `apply_sparsity!(W, p) -> nothing`
Randomly zero out entries of `W` such that each element survives with probability `p`. Remaining entries are scaled by `1/√p` to preserve variance.

```julia
apply_sparsity!(rnn.W, 0.1)   # 90% of entries zeroed
```

---

## 3. Dynamics Models

All dynamics are created via factories and packaged into a `DynamicsBundle`. Activation derivatives are computed automatically via `ForwardDiff`.

### `make_discrete_post_activation(activation) -> DynamicsBundle`
**Paper 2 style (default)**. Discrete-time post-activation update:
```
x_{t+1} = φ(W·x_t + input)
```
State represents post-activation values. Jacobian: `J[i,j] = φ'(pre_act_i) * W[i,j]`.

```julia
dynamics = make_discrete_post_activation(tanh)
rnn = RNN(N, g, sampler, dynamics)
# or equivalently (convenience constructor):
rnn = RNN(N, g, sampler, tanh)
```

### `make_leaky_pre_activation(activation, dt=0.1) -> DynamicsBundle`
**Paper 1 style**. Euler integration of continuous-time leaky dynamics:
```
h_{t+1} = h_t + dt·(-h_t + W·φ(h_t) + input)
```
State represents pre-activation membrane potentials. Jacobian: `J = (1 - dt)·I + dt·W·diag(φ'(h))`.

```julia
dynamics = make_leaky_pre_activation(tanh, 0.1)
rnn = RNN(N, g, sampler, dynamics)
```

### `make_leaky_post_activation(activation, dt=0.1) -> DynamicsBundle`
Leaky rate model with post-activation state:
```
r_{t+1} = r_t + dt·(φ(W·r_t + input) - r_t)
```
State represents post-activation firing rates. Jacobian: `J = (1 - dt)·I + dt·diag(φ'(h))·W`.

```julia
dynamics = make_leaky_post_activation(tanh, 0.1)
rnn = RNN(N, g, sampler, dynamics)
```

### `make_discrete_linear() -> DynamicsBundle`
Linear dynamics baseline (no activation):
```
x_{t+1} = W·x_t + input
```
Activation is `identity`. Jacobian is exactly `W`.

```julia
dynamics = make_discrete_linear()
rnn = RNN(N, g, sampler, dynamics)
```

### `check_jacobian(rnn; ε=1e-5) -> Float64`
Validates a dynamics bundle by comparing its analytical Jacobian to a numerical centered finite-difference approximation. Returns the relative Frobenius error `‖J_num - J_ana‖ / ‖J_ana‖`. Values below `1e-4` indicate a correct bundle.

**Note**: Modifies `rnn.state` as a side effect. Call `reset_state!` afterward.

```julia
err = check_jacobian(rnn)   # should be < 1e-4
```

---

## 4. Simulation Engine

### `reset_state!(rnn, state_init=nothing) -> nothing`
Resets the RNN state to zero (default) or to a provided initial vector of length N.

```julia
reset_state!(rnn)
reset_state!(rnn, randn(N))
```

### `step!(rnn, input, wmode) -> nothing`
Execute one RNN step in-place.
- `Quenched()`: uses `rnn.W`
- `Annealed()`: resamples into `rnn.W_buffer` then uses it

Input must be an `AbstractVector` of length N.

```julia
step!(rnn, zeros(N), Quenched())
step!(rnn, zeros(N), Annealed())
```

### `run_simulation!(rnn, T, wmode; inputs=nothing, warmup_T=0, recorder=nothing) -> nothing`
Run the RNN for `T` timesteps. Pure side-effectful function: mutates `rnn.state`, all output is routed through the recorder.

**`inputs` argument** (optional):
| Type | Behavior |
|---|---|
| `nothing` | Zero input at every step |
| `AbstractVector` (length N) | Constant input, zero-allocation |
| `AbstractMatrix` (N×T) | Column `t` used at step `t` |
| `Function` | Called as `inputs(t)` at each step |

**`warmup_T` argument**: The first `warmup_T` steps are executed but not recorded, discarding transient dynamics.

**`recorder` argument**: A function `(state, t) -> nothing` called after each recorded step (i.e., steps `warmup_T+1` through `T`). Can also be a `Tuple` or `Vector` of recorder functions, which are automatically combined.

```julia
trajectory, rec = create_full_trajectory_recorder(rnn.state, T - warmup_T)
run_simulation!(rnn, T, Quenched(); warmup_T=warmup_T, recorder=rec)
```

### `make_white_noise_input(N, sigma) -> Function`
Creates a functional input generator yielding i.i.d. `N(0, σ²)` noise at each step. Uses a pre-allocated buffer updated in-place via `randn!` for zero per-step allocation.

```julia
input_fn = make_white_noise_input(N, 0.1)
run_simulation!(rnn, T, Quenched(); inputs=input_fn)
```

### `make_ou_input(N, tau, sigma, dt) -> Function`
Creates an Ornstein-Uhlenbeck (red noise) functional input. Integrates via Euler-Maruyama:
```
x(t+dt) = x(t) - (dt/τ)·x(t) + σ·√dt·ξ,   ξ ~ N(0,1)
```
Stationary variance is `σ²·τ/2`. Autocorrelation decays as `exp(-|Δt|/τ)`. Both OU state and noise buffers are pre-allocated for zero per-step allocation.

```julia
input_fn = make_ou_input(N, 10.0, 0.5, 0.1)  # tau=10, sigma=0.5, dt=0.1
run_simulation!(rnn, T, Quenched(); inputs=input_fn)
```

---

## 5. Recorders

Recorders are closures with signature `(state::AbstractVector, t::Int) -> nothing`. All pre-allocate their output buffers and operate without allocating inside the hot loop.

### `create_full_trajectory_recorder(state_prototype, T) -> (Matrix, Function)`
Records the entire state at every step into an `N×T` matrix. Array type mirrors `state_prototype` for GPU compatibility.

```julia
trajectory, rec = create_full_trajectory_recorder(rnn.state, T)
run_simulation!(rnn, T, Quenched(); recorder=rec)
# trajectory[:, t] = full state at step t
```

### `create_strided_trajectory_recorder(state_prototype, T, stride) -> (Matrix, Function)`
Records the state only every `stride` steps. Output matrix is `N × floor(T/stride)`.

```julia
traj, rec = create_strided_trajectory_recorder(rnn.state, 1000, 10)
# traj[:, k] = state at step k*stride
```

### `create_subsampler(state_prototype, tracked_indices, T) -> (Matrix, Function)`
Records only specified neuron indices. Output matrix is `(length(tracked_indices))×T`. Row `i` contains the activity of `tracked_indices[i]`.

```julia
hist, rec = create_subsampler(rnn.state, [1, 5, 10], T)
run_simulation!(rnn, T, Quenched(); recorder=rec)
# hist[1, :] = activity of neuron 1 over time
```

### `create_macro_tracker(T) -> (Vector, Vector, Function)`
Tracks the mean and variance of the full state vector at each step.

```julia
means, vars, rec = create_macro_tracker(T)
run_simulation!(rnn, T, Quenched(); recorder=rec)
# means[t] = mean(state) at step t
# vars[t]  = var(state)  at step t
```

### `create_active_fraction_tracker(T, epsilon=1e-4) -> (Vector, Function)`
Tracks the fraction of neurons with `|state[i]| > epsilon` at each step. Zero-allocation loop using scalar reduction.

```julia
active_frac, rec = create_active_fraction_tracker(T, 0.01)
run_simulation!(rnn, T, Quenched(); recorder=rec)
# active_frac[t] ∈ [0, 1]
```

### `combine_recorders(recorders...) -> Function`
Combines multiple recorder closures into one. Uses `foreach` over a tuple so the Julia compiler can unroll calls and eliminate dynamic dispatch.

```julia
combined = combine_recorders(rec1, rec2, rec3)
run_simulation!(rnn, T, Quenched(); recorder=combined)
# or equivalently, pass a tuple directly:
run_simulation!(rnn, T, Quenched(); recorder=(rec1, rec2, rec3))
```

---

## 6. Analysis

### Lyapunov Analysis

#### `extract_lyapunov_spectrum(rnn, T, warmup_T, wmode; inputs=nothing, k=N, dt=0.1) -> Vector{Float64}`
Computes the top-`k` Lyapunov exponents using the QR method (Paper 2, Appendix C). At each step after warmup:
1. Execute `step!(rnn, input, wmode)`
2. Compute Jacobian `J` analytically via `rnn.dynamics!.jacobian!`
3. Update tangent matrix: `JQ = J * Q`
4. QR decomposition: `Q, R = qr!(JQ)`
5. Accumulate `log|diag(R)|`

Returns exponents divided by the number of accumulated steps, sorted descending. Positive exponents indicate chaotic directions.

```julia
spectrum = extract_lyapunov_spectrum(rnn, 300, 100, Quenched(); k=10)
# spectrum[1] is the MLE
```

#### `compute_mle(rnn, T, warmup_T, wmode; inputs=nothing, dt=0.1) -> Float64`
Calls `extract_lyapunov_spectrum` with `k=1` and returns the scalar maximal Lyapunov exponent. MLE > 0 → chaotic; MLE < 0 → stable; MLE ≈ 0 → edge of chaos.

```julia
mle = compute_mle(rnn, 300, 100, Quenched())
```

#### `compute_lyapunov_dimension(spectrum) -> Float64`
Computes the Kaplan-Yorke (Lyapunov) dimension:
```
D_KY = k + (Σᵢ₌₁ᵏ λᵢ) / |λₖ₊₁|
```
where `k` is the last index such that the cumulative sum is non-negative. Returns `0.0` for fully stable systems and `N` for fully chaotic ones.

```julia
d_ky = compute_lyapunov_dimension(spectrum)
```

#### `compute_ks_entropy(spectrum; threshold=0.0) -> Float64`
Kolmogorov–Sinai (metric) entropy rate via Pesin's identity — the sum of the positive Lyapunov exponents:
```
h_KS = Σᵢ max(λᵢ, 0)
```
The rate of information production of the dynamics; the companion to `D_KY`. Units are inherited from the spectrum (per iteration by default). Returns `0.0` for non-chaotic systems, so `h_KS == 0` iff the MLE `≤ 0`. `threshold` sums only exponents strictly above it (to exclude near-zero numerical modes).

```julia
h_ks = compute_ks_entropy(spectrum)   # nats / iteration
```

### Dimensionality

#### `compute_participation_ratio(trajectory; kind=:cov, var_tol=1e-8) -> (pr, collapsed, n_dropped)`
Computes the Participation Ratio (PR) of a trajectory to estimate intrinsic dimensionality:
```
PR = (Σᵢ λᵢ)² / Σᵢ λᵢ²
```
where `λᵢ` are eigenvalues of the M×M covariance (`kind=:cov`) or correlation (`kind=:corr`) matrix. PR = 1 means all activity is in one mode; PR = M means fully distributed. Pure function — takes a prerecorded trajectory matrix. Returns a NamedTuple: `pr` (`NaN` if the run collapsed to the fixed point), `collapsed`, and `n_dropped` (silent neurons removed for `:corr`). Normalize as PR/M via `res.pr / size(trajectory, 1)`. See also `compute_pr_split_block` (bias-reduced) and `estimate_T_eff`.

```julia
trajectory, rec = create_full_trajectory_recorder(rnn.state, T - warmup_T)
run_simulation!(rnn, T, Quenched(); warmup_T=warmup_T, recorder=rec)
res = compute_participation_ratio(trajectory)   # res.pr, res.collapsed, res.n_dropped
```

### Chaos Diagnostics

#### `compute_autocorrelation(trajectory, max_lag) -> Vector{Float64}`
Computes temporal autocorrelation of the network's mean activity up to `max_lag`. Returns a vector of length `max_lag + 1` (index 1 = lag 0 = 1.0). Uses a zero-allocation `@simd` scalar reduction loop. Near the edge of chaos, autocorrelation decays slowly (critical slowing down); deep in chaos it decays quickly.

```julia
autocorr = compute_autocorrelation(trajectory, 50)
# autocorr[lag+1] is the correlation at lag `lag`
```

#### `compute_trajectory_divergence(rnn, T, wmode; epsilon=1e-8, inputs=nothing) -> Vector{Float64}`
Measures trajectory divergence between the RNN and a perturbed copy. Creates a `deepcopy`, adds `epsilon/√N` to each state component, then runs both forward and records `‖x(t) - x'(t)‖₂` at each step. Exponential growth confirms chaos. Uses a zero-allocation `@simd` loop for distance accumulation.

```julia
distances = compute_trajectory_divergence(rnn, 200, Quenched(); epsilon=1e-8)
# distances[t] = Euclidean separation at step t
```

---

## 7. Parallel Sweeps

### `threaded_gain_sweep(rnn_base, gains, T, warmup_T, wmode) -> Vector{Float64}`
Computes MLE across all values in `gains` in parallel using `Threads.@threads`. Each thread independently `deepcopy`s `rnn_base`, calls `set_gain!` to the assigned gain value, resets state, and runs `compute_mle`. Returns MLEs in the same order as `gains`.

```julia
gains = collect(0.5:0.1:1.5)
mles = threaded_gain_sweep(rnn, gains, 300, 100, Quenched())
```

### `run_scaling_experiment(; Ns, alpha, g, num_realizations, k_exponents, warmup_T, T_analyze, filepath) -> nothing`
Runs a full scaling study: for each network size in `Ns` and each realization, constructs an RNN with symmetric α-stable weights, warms it up, records MLE, Lyapunov dimension, and Participation Ratio, and writes the results to a CSV file in append mode. Crash-safe (each row is flushed immediately). Seeds are pre-generated to avoid correlated seed chains.

Output CSV columns: `N, alpha, g, realization, seed, mle, lyapunov_dim, pr`

```julia
run_scaling_experiment(
    Ns               = [50, 100, 200, 500],
    alpha            = 1.5,
    g                = 1.0,
    num_realizations = 10,
    k_exponents      = 20,
    warmup_T         = 200,
    T_analyze        = 500,
    filepath         = "scaling_results.csv"
)
```

---

## 8. Visualization

All plotting functions wrap `Plots.jl` and return a `Plot` object. Call `display(p)` in interactive sessions or `savefig(p, "file.png")` to save.

### `plot_network_activity(trajectory; neurons=50) -> Plot`
Heatmap of neural activity (rows = neurons, columns = time steps). Displays the first `neurons` rows, clamped to actual N.

### `plot_network_norm(trajectory) -> Plot`
Line plot of `‖state‖₂` over time. Useful for tracking whether the network converges, diverges, or remains bounded.

### `plot_mle_transition(gains, mles, g_crit) -> Plot`
Line plot of MLE vs. gain. Draws a vertical dashed red line at `g_crit` and a horizontal dotted gray line at zero.

### `plot_lyapunov_spectrum(spectrum) -> Plot`
Scatter plot of Lyapunov exponents sorted descending by index. Horizontal dashed line at zero separates positive (chaotic) from negative (stable) directions.

### `plot_critical_slowing_down(autocorr; log_y=false) -> Plot`
Line plot of autocorrelation decay `C(τ)` vs. lag `τ`. Pass `log_y=true` for a log-scale y-axis showing `|C(τ)|`.

### `plot_trajectory_divergence(distances) -> Plot`
Log-scale line plot of `‖x(t) - x'(t)‖₂` vs. time step. Exponential growth on this scale corresponds to a positive Lyapunov exponent.

---

## 9. Design Notes

### Type Stability
All callables (samplers, dynamics) and array types are captured as type parameters of `RNN`. This gives the compiler full visibility into the call graph and enables inlining of all inner-loop operations with no runtime type checks.

### Zero-Allocation Hot Loop
For Annealed dynamics, the per-step sequence is:
```
weight_sampler!(W_buffer, N, g)          # in-place resample
dynamics!(state, W_buffer, input, ...)   # in-place step via mul!, .=, .+=
```
No heap allocations occur after JIT warmup.

### Function Barriers
`run_simulation!` dispatches to `_run_loop!` overloads based on the static type of `inputs` (`Nothing`, `AbstractVector`, `AbstractMatrix`, `Function`). This eliminates runtime branching inside the hot loop.

### GPU Compatibility
The supported path for GPU execution is `to_gpu(rnn)`, which transfers all array fields to `CuArray`. After transfer, `step!`, all Jacobian computations, and `extract_lyapunov_spectrum` dispatch automatically to cuBLAS/cuSOLVER. `extract_lyapunov_spectrum` and all trajectory recorders are device-agnostic: they use `similar()` for buffer allocation and `Array(diag(F.R))` / `Q .= F.Q` to avoid scalar GPU indexing.

### Jacobian Coupling
By coupling the step function and Jacobian inside `DynamicsBundle`, it is impossible to accidentally pair a step function with a mismatched Jacobian. The `check_jacobian` utility provides a finite-difference verification at any time.

---

## Quick Reference: All Exports

| Category | Exports |
|---|---|
| **Types** | `RNN`, `DynamicsBundle`, `Quenched`, `Annealed`, `to_gpu` |
| **Simulation** | `step!`, `run_simulation!`, `reset_state!`, `set_gain!`, `make_white_noise_input`, `make_ou_input` |
| **Dynamics factories** | `make_discrete_post_activation`, `make_leaky_pre_activation`, `make_leaky_post_activation`, `make_discrete_linear`, `check_jacobian` |
| **Weight utilities** | `make_gaussian_sampler`, `make_symmetric_stable_sampler`, `make_bernoulli_gaussian_sampler`, `predict_critical_gain`, `prune!`, `with_pruned_weights`, `apply_sparsity!` |
| **Recorders** | `create_full_trajectory_recorder`, `create_strided_trajectory_recorder`, `create_subsampler`, `create_macro_tracker`, `create_active_fraction_tracker`, `combine_recorders` |
| **Analysis** | `extract_lyapunov_spectrum`, `compute_mle`, `compute_lyapunov_dimension`, `compute_participation_ratio`, `compute_autocorrelation`, `compute_trajectory_divergence` |
| **Sweeps** | `threaded_gain_sweep`, `run_scaling_experiment` |
| **Visualization** | `plot_network_activity`, `plot_network_norm`, `plot_mle_transition`, `plot_lyapunov_spectrum`, `plot_critical_slowing_down`, `plot_trajectory_divergence` |
