# HeavyRNN — System Specification

> **Version**: 1.1
> **Status**: Living document
> **Purpose**: Single Source of Truth for intent, constraints, and correctness criteria. Implementation details in Section 5 are explicitly disposable.

---

## 1. Core Intent & Purpose

### What problem does this project solve?

Standard theoretical neuroscience models assume Gaussian-distributed synaptic weights. This project exists to study what happens when that assumption is violated — specifically when weights follow **heavy-tailed (Lévy α-stable) distributions**, where large, rare synaptic connections dominate the network's dynamics.

The central scientific question is:

> *How does the tail index α of the weight distribution affect the location and nature of the order-to-chaos transition in recurrent neural networks?*

### Why does this project exist?

This codebase provides a **research computation platform** for two related papers:

- **Paper 1 — Sherf et al. (2025)**: Continuous-time rate model (`ẋ = -x + W·φ(x)`). Studies the edge of chaos in leaky RNNs.
- **Paper 2 — Xie et al. (2025)**: Discrete-time map (`x_{t+1} = φ(W·x_t)`). Derives and validates a closed-form formula for the critical gain `g*` as a function of α and N.

The platform must produce **reproducible, quantitatively accurate results** that can be cited in these papers. It is not a general-purpose ML framework — it is a scientific instrument.

### Core capabilities required

1. Simulate RNN dynamics under both papers' models with arbitrary activation functions.
2. Sample weight matrices from Gaussian and symmetric α-stable distributions.
3. Characterize the dynamical regime (stable / edge of chaos / chaotic) via Lyapunov analysis.
4. Measure attractor dimensionality via the Participation Ratio and Kaplan-Yorke dimension.
5. Run parameter sweeps across gains and network sizes efficiently.
6. Produce publication-ready figures.
7. Export results with full reproducibility metadata (seeds, parameters).

---

## 2. Durable Constraints

These are the non-negotiable mathematical and scientific rules. Any correct reimplementation must satisfy all of them.

### 2.1 Weight Distribution Scaling

The weight matrix must be scaled so that the gain parameter `g` controls the transition to chaos independently of network size N.

**Gaussian (α = 2)**:
```
W_ij ~ N(0, σ²),   σ = g / √N
```

**Symmetric α-Stable (0 < α < 2)**:
```
W_ij ~ SαS(σ),   σ = g / N^(1/α)
```

*Rationale*: The N-dependent scaling ensures the spectral radius of W (or the relevant generalization for heavy tails) depends only on `g`, not on `N`. This is what allows `g*` to be a meaningful, size-normalized threshold.

### 2.2 Dynamics Models

Two dynamics models must be supported, corresponding to the two papers.

**Model A — Discrete Post-Activation (Paper 2)**:
```
x_{t+1} = φ(W · x_t + input_t)
```
- State variable `x` represents **post-activation** neuron outputs.
- No integration timestep parameter (inherently discrete).

**Model B — Continuous-Time Leaky Pre-Activation (Paper 1, Euler-discretized)**:
```
h_{t+1} = h_t + Δt · (−h_t + W · φ(h_t) + input_t)
```
- State variable `h` represents **pre-activation** membrane potentials.
- Euler integration with timestep `Δt`. Must satisfy `0 < Δt < 1` for stability.
- The continuous-time limit is `ḣ = −h + W · φ(h) + input(t)`. The input term is not optional: Paper 1 studies resonance and noise integration (e.g., Ornstein-Uhlenbeck noise), so the driven case is the primary model. The undriven equation is a special case with `input(t) = 0`.

**Model C — Leaky Post-Activation (supplementary)**:
```
r_{t+1} = r_t + Δt · (φ(W · r_t + input_t) − r_t)
```
- State variable `r` represents **post-activation** firing rates.
- Alternative leaky dynamics; included for comparison.

**Model D — Linear Baseline**:
```
x_{t+1} = W · x_t + input_t
```
- No nonlinearity. Used as a control.

**Paper assignments (canonical)**:

| Dynamics Model | Paper | Notes |
|----------------|-------|-------|
| Model A — Discrete Post-Activation | Paper 2 (Xie et al.) | Primary model; `g*` formula applies here |
| Model B — Leaky Pre-Activation | Paper 1 (Sherf et al.) | Primary model; driven by external input |
| Model C — Leaky Post-Activation | Supplementary / Exploratory | Not used in main paper figures |
| Model D — Linear | Baseline control | No nonlinearity; used for comparison only |

### 2.3 Jacobian Correctness

For every dynamics model, the analytical Jacobian `∂x_{t+1}/∂x_t` must be implemented and must agree with numerical finite-differences to within a **relative Frobenius error < 1e-4**. This is non-negotiable because:

- The Lyapunov spectrum algorithm (Section 2.4) depends on the Jacobian at every step.
- A silently wrong Jacobian produces wrong Lyapunov exponents without raising an error.

**Jacobians for each model**:

*Model A (Discrete Post-Activation)*:
```
J_ij = φ'(h_i) · W_ij,   where h = W · x_prev + input
```

*Model B (Leaky Pre-Activation)*:
```
J = (1 − Δt)·I + Δt · W · diag(φ'(h)),   where h = state (pre-activation)
```

*Model C (Leaky Post-Activation)*:
```
J = (1 − Δt)·I + Δt · diag(φ'(h)) · W,   where h = W · r + input
```

*Model D (Linear)*:
```
J = W
```

The step function and its Jacobian **must always be paired** — they must use the same activation function. An implementation that allows them to diverge violates this constraint.

### 2.4 Lyapunov Spectrum Algorithm

The Lyapunov spectrum must be computed via the **QR method** (Benettin et al., 1980), as described in Paper 2 Appendix C, Algorithm 1. The algorithm is:

```
Initialize Q = I_{N×k}   (k ≤ N exponents requested)

For t = 1 to T:
  1. Execute dynamics step: x_t = f(x_{t-1})
  2. Compute analytical Jacobian: J(x_t)
  3. Update tangent vectors: JQ ← J · Q
  4. QR decompose: Q, R = qr(JQ)
  5. Accumulate: λ_i += log|R_{ii}|  for i = 1..k

Return λ / (T - warmup_T),  sorted descending
```

*Key invariants*:
- The Jacobian used must correspond to the same weight matrix used for the step (critical for Annealed mode).
- Accumulation begins only after `warmup_T` steps (transient discarded).
- The output is the **time-averaged** log-expansion rate, not the cumulative sum.
- Output must be **sorted in descending order** (λ_1 ≥ λ_2 ≥ ... ≥ λ_k).

### 2.5 Critical Gain Formula

> **Scope**: This formula is strictly valid for the **discrete post-activation map (Model A / Paper 2)**. It does NOT apply to the continuous-time leaky model (Model B / Paper 1), which has a different linear stability condition and a different transition boundary.

The predicted critical gain `g*` for a network of size N with weight index α is (Paper 2, Eq. 7):

```
g* = exp(−⟨Ξ_{N,α}⟩)

Ξ_{N,α} = (1/α) · log((1/N) · Σ_j |z_j|^α),   z_j ~ SαS(1)
```

The expectation `⟨·⟩` is estimated by Monte Carlo averaging over independent draws of `Ξ_{N,α}`.

**Asymptotic behavior (non-negotiable)**:
- For α < 2 and large N: `g* ∝ 1 / (log N)^{1/α}`
- For α = 2 (Gaussian): `g* → 1/√2 ≈ 0.707` independent of N

**Paper 1 stability boundary**: For the continuous-time model `ḣ = −h + W·φ(h)`, the stability of the zero fixed point is governed by the spectral radius of the linearized operator `−I + g · W · diag(φ'(0))`. The precise transition boundary for heavy-tailed W is determined by the largest eigenvalue of W, which scales differently with N and α than the discrete case. No closed-form `g*` formula equivalent to Paper 2 Eq. 7 is currently established for Paper 1 — the transition must be measured empirically via MLE sweeps.

### 2.6 Participation Ratio (Intrinsic Dimensionality)

Given a trajectory matrix `X` of shape `N × T`:

```
C = Cov(X^T)           (N × N covariance matrix, columns are observations)
λ_i = eigenvalues(C)

PR = (Σ_i λ_i)² / Σ_i λ_i²
```

*Invariants*:
- `1 ≤ PR ≤ N` always (PR = 1 ⟹ all variance in one mode; PR = N ⟹ uniform)
- Negative eigenvalues from numerical noise must be clamped to zero before computation.
- If `Σ λ_i² < ε` (network at fixed point), PR = 1 by convention.

### 2.7 Kaplan-Yorke Dimension

Given Lyapunov spectrum `λ_1 ≥ λ_2 ≥ ... ≥ λ_N` (sorted descending):

Let `k = max{j : Σ_{i=1}^{j} λ_i ≥ 0}`. Then:

```
D_KY = k + (Σ_{i=1}^{k} λ_i) / |λ_{k+1}|
```

*Edge cases*:
- If all exponents are negative: `D_KY = 0.0` (stable system)
- If all exponents are positive: `D_KY = N` (fully space-filling chaos)

**Kolmogorov–Sinai entropy rate (companion metric).** By Pesin's identity, the KS (metric)
entropy rate is the sum of the positive Lyapunov exponents:

```
h_KS = Σ_i max(λ_i, 0)
```

It measures the rate of information production. Units are inherited from the spectrum (per
iteration by default). `h_KS = 0` iff the system is non-chaotic (MLE ≤ 0).

### 2.8 Weight Modes

Two qualitatively different experimental paradigms must be supported:

**Quenched**: The weight matrix `W` is drawn once at construction and held fixed for all time. This models *frozen disorder* — each trial uses the same connectivity.

**Annealed**: The weight matrix is redrawn fresh from the sampler at every single timestep. This models *fast-annealed disorder* — weights are independently random at each moment.

These are not interchangeable. They correspond to different physical models and must produce different observable dynamics (Annealed converges faster to the thermodynamic limit than Quenched for finite N).

### 2.9 Reproducibility Requirements

Any experiment that produces quantitative results for a paper figure must:
1. Record the random seed used at the start of every realization. For **Quenched mode**, seeding once before weight initialization is sufficient — the weight matrix is frozen and subsequent RNG calls do not affect the trajectory. For **Annealed mode**, the entire trajectory depends on the sequence of weight matrices drawn at every step. Reproducing it requires restoring the exact global RNG state (or passing a seeded RNG instance to the sampler) immediately before the simulation loop starts. Recording only an initial seed is insufficient if any other RNG calls occur between seeding and the simulation start.
2. Store results in a format that can be resumed after interruption (append mode). Deduplication of rows from interrupted-and-restarted runs is the responsibility of downstream analysis scripts, not the simulation engine.
3. Store enough metadata (N, α, g, seed, dynamics model) to reproduce any single data point.

### 2.10 Sparsity Scaling Constraint

When applying Bernoulli sparsity with connection probability `p` to a weight matrix, the non-zero entries must be scaled by `1/√p` after masking:

```
W_ij_sparse = (Bernoulli_ij · W_ij) / √p
```

*Rationale*: This preserves the variance of each entry:
```
Var(W_ij_sparse) = p · Var(W_ij) · (1/p) = Var(W_ij)
```

Without this rescaling, increasing sparsity reduces the effective gain proportional to `√p`, invalidating the meaning of the gain parameter `g` and corrupting the `g*` prediction. Any implementation of sparse weights that omits this correction is incorrect.

### 2.11 Atomic Checkpointing Constraint

Long-running parameter sweeps must write results to non-volatile storage **immediately after each atomic unit of computation completes** (one realization: one `(N, α, g, seed)` tuple). In-memory aggregation of results across multiple realizations before writing is strictly forbidden.

*Rationale*: Scaling experiments may run for hours. A crash after realization `k` with only in-memory results loses all work from realizations `1` through `k`. Atomic append-per-realization ensures at most one realization of work is lost regardless of when a crash occurs.

*Required behavior*: After computing `(mle, lyapunov_dim, pr)` for a single realization, the system must:
1. Write the row to persistent storage.
2. Flush the write buffer to disk (fsync or equivalent).
3. Only then proceed to the next realization.

### 2.12 Zero Fixed-Point Escape Constraint

For networks using odd activation functions (e.g., `tanh`, where `φ(0) = 0`), the zero vector **0** is a trivial fixed point: `φ(W · 0) = φ(0) = 0`. A simulation started at state **0** remains there indefinitely and produces no meaningful dynamics.

Any simulation aimed at analyzing the chaotic attractor **must** escape the zero fixed point before the warmup phase. The canonical method is:

```
randn!(rng, rnn.state)   # reproducible random initial condition, seeded from realization seed
```

*Invariant*: At the start of the warmup phase, `‖state‖₂ > 0` must hold. Starting from exactly zero is a correctness bug, not an edge case. This constraint applies even when the network is ostensibly in a chaotic regime (`g > g*`), because numerical precision means the network will remain at **0** indefinitely without a perturbation.

---

## 3. System Architecture

### 3.1 Data Flow

```
┌────────────────────────────────────────────────────────────────────────┐
│                           USER / EXPERIMENT SCRIPT                      │
└──────────────────────────────────┬─────────────────────────────────────┘
                                   │
          ┌────────────────────────▼─────────────────────────┐
          │                  RNN OBJECT                       │
          │  ┌──────────────┐   ┌──────────────────────────┐ │
          │  │ Weight State │   │   Dynamics Bundle         │ │
          │  │  W (Quenched)│   │  step!(state, W, ...)     │ │
          │  │  W_buf (Ann.)│   │  jacobian!(J, state, ...) │ │
          │  │  g (gain)    │   │  activation φ(·)          │ │
          │  └──────┬───────┘   └────────────┬──────────────┘ │
          │         │                        │                 │
          └─────────┼────────────────────────┼─────────────────┘
                    │                        │
     ┌──────────────▼────────────────────────▼──────────────┐
     │               SIMULATION ENGINE                        │
     │  run_simulation!(rnn, T, wmode; inputs, recorder)     │
     │    ├── Quenched mode: use rnn.W each step             │
     │    └── Annealed mode: resample rnn.W_buf each step    │
     └─────────────────────────┬────────────────────────────┘
                                │
          ┌─────────────────────┼────────────────────────────┐
          │                     │                            │
   ┌──────▼───────┐    ┌────────▼──────┐    ┌───────────────▼───┐
   │  RECORDERS   │    │   ANALYSIS    │    │  PARAMETER SWEEPS  │
   │  trajectory  │    │  Lyapunov QR  │    │  threaded_gain_    │
   │  macro stats │    │  MLE, PR, KY  │    │  sweep             │
   │  subsampler  │    │  autocorr     │    │  run_scaling_      │
   └──────┬───────┘    └────────┬──────┘    │  experiment        │
          │                     │           └──────────┬─────────┘
          └─────────────────────┴──────────────────────┘
                                │
                    ┌───────────▼────────────┐
                    │   OUTPUT / PERSISTENCE  │
                    │   • Plots (figures)     │
                    │   • CSV files (data)    │
                    │   • In-memory arrays    │
                    └────────────────────────┘
```

### 3.2 Module Responsibilities

| Module | Responsibility | What it must NOT do |
|--------|---------------|---------------------|
| **Core** (types) | Define RNN state container and dispatch markers `Quenched`/`Annealed` | Contain any math or algorithms |
| **Physics** (dynamics, weights) | Encode the mathematical models: dynamics equations, Jacobians, weight distributions | Know about recording or plotting |
| **Infrastructure** (simulate, recorders) | Run the simulation loop; collect data via recorders | Know about Lyapunov analysis |
| **Science** (analysis, sweeps) | Compute observables: Lyapunov spectrum, PR, KY-dim, autocorrelation | Drive the simulation engine directly (go through `run_simulation!` or explicit step loops) |
| **Presentation** (visualization) | Render figures | Contain any scientific logic |

### 3.3 The RNN Object as State Machine

The RNN object is the central state container. It encapsulates:
- The current neural state vector
- The current weight matrix (and a buffer for annealed resampling)
- The gain parameter
- The weight sampler function (so the RNN can resample its own weights)
- The dynamics bundle (step function + Jacobian function + activation function, all coupled together)

The RNN object is explicitly **mutable** because its state evolves during simulation. All pre-allocated buffers live inside the object to enable zero-allocation hot loops.

### 3.4 Input Signal Contract

The simulation engine must handle four input types transparently to the caller:
1. `nothing` → zero input at every step
2. `AbstractVector` (length N) → same constant input at every step (zero-copy)
3. `AbstractMatrix` (N × T) → column `t` is input at step `t`
4. `Function` → called as `f(t)` to generate input at each step

The choice of input type must not affect the dynamics or the output — only the source of the input signal.

---

## 4. Verification & Invariants

These are the testable properties that define a correct implementation. They are the "truth" of the system.

### 4.1 Jacobian Correctness

```
check_jacobian(rnn) < 1e-4     (relative Frobenius error)
```
Must hold for all four dynamics models with any smooth activation function.

### 4.2 Chaos Detection

For a network with `g >> g*` (well into the chaotic regime):
```
compute_mle(rnn, T, warmup_T, Quenched()) > 0
```

For a network with `g << g*` (well below the transition):
```
compute_mle(rnn, T, warmup_T, Quenched()) < 0
```

The MLE should change sign near `g ≈ g*`.

### 4.3 Critical Gain Prediction Accuracy

The empirical MLE zero-crossing (interpolated from a gain sweep) must agree with `predict_critical_gain(N, alpha)` to within **10% relative error** for `N ≥ 100`.

### 4.4 Participation Ratio Bounds

```
1.0 ≤ compute_participation_ratio(trajectory).pr ≤ M      (M = number of recorded neurons)
```
This must hold for any non-collapsed trajectory. A collapsed (fixed-point) run instead returns
`pr = NaN` with `collapsed = true`, and is excluded rather than counted as PR ≈ 1.

### 4.5 Lyapunov Spectrum Ordering

```
spectrum[1] ≥ spectrum[2] ≥ ... ≥ spectrum[k]
```
Output of `extract_lyapunov_spectrum` must always be sorted in descending order.

### 4.6 Gaussian Recovery

When `alpha = 2`, `make_symmetric_stable_sampler(2.0)` must return the same distribution as `make_gaussian_sampler()`.

Statistical test: For large N (e.g., N = 10000), the empirical variance of entries drawn with `alpha=2, g=1` must equal `1/N` to within 5%.

### 4.7 Annealed Mode Zero-Allocation

The Annealed step must allocate zero bytes per call after warmup:
```julia
@allocated step!(rnn, input, Annealed()) == 0
```
This is a hard performance requirement, not a style preference, because Annealed simulations require `O(T · N²)` weight samples and any per-step allocation causes GC pauses.

### 4.8 Weight Mode Semantics

A Quenched simulation rerun with the same RNN must produce **identical trajectories** (deterministic). An Annealed simulation with the same seed must also be reproducible.

### 4.9 Thread Safety in Sweeps

`threaded_gain_sweep` and `run_scaling_experiment` must produce correct results when run with multiple Julia threads. Each thread must operate on an independent copy of the RNN object — no shared mutable state.

### 4.10 Reproducibility

`run_scaling_experiment` CSV output must contain a `seed` column. Rerunning with that seed must reproduce the same MLE, `lyapunov_dim`, and `pr` values. For Annealed mode specifically, the seed must be applied immediately before the simulation loop and no other RNG calls may occur between seeding and the loop start. See Section 2.9 for rationale.

---

## 5. Implementation Context (Disposable)

> **Note**: Everything in this section describes the *current* implementation. These choices can be replaced as long as Section 2 (Durable Constraints) and Section 4 (Verification & Invariants) are satisfied.

### 5.1 Language and Runtime

- **Julia ≥ 1.8** — chosen for native performance (LLVM JIT), multiple dispatch enabling the DynamicsBundle pattern, and built-in BLAS/LAPACK wrappers.
- All hot loops use `@inbounds`, `@simd`, and in-place (`!`) operations to eliminate bounds checks and enable SIMD vectorization.

### 5.2 Dependencies

| Package | Role | Why replaceable |
|---------|------|----------------|
| `ForwardDiff` | Compute `φ'(x)` for Jacobian closures | Can be replaced with analytical derivatives or another AD library |
| `LinearAlgebra` (stdlib) | `mul!`, `qr!`, `eigvals`, `norm` | Standard BLAS/LAPACK — not replaceable in spirit but specific wrappers are |
| `Plots` | Visualization | Any plotting library; figures are not scientific outputs |
| `Random` (stdlib) | `randn!`, `rand`, `randexp` | Any RNG that supports in-place generation |
| `Statistics` (stdlib) | `mean`, `var`, `cov` | Standard statistics — implementation is trivial |
| `CUDA` | GPU acceleration via cuBLAS/cuSOLVER for `mul!`, `qr!` | Not required for CPU-only use — omit from Project.toml if no GPU |

### 5.3 Type System Design

The current implementation uses a **4-parameter generic struct** `RNN{S,D,V,M}` where `S` is the sampler type, `D` is the dynamics bundle type, `V` is the vector array type, and `M` is the matrix array type. This enables:

- Full compiler inlining (no runtime dispatch in hot loops)
- GPU compatibility via `V = CuArray, M = CuArray` (now supported via `to_gpu(rnn)`)

This design is a Julia-specific optimization. A correct Python reimplementation using `np.ndarray` would be equally valid as long as Section 4 invariants hold.

### 5.4 Symmetric α-Stable Sampling

The **Chambers-Mallows-Stuck (CMS) algorithm** is used for generating stable variates. The formula for the symmetric (β=0, μ=0) case:

```
θ ~ Uniform(−π/2, π/2)
E ~ Exponential(1)
X = sin(αθ) / cos(θ)^(1/α) · (cos(θ(1−α)) / E)^((1−α)/α)
W_ij = σ · X
```

This is one of several valid algorithms for sampling from stable distributions. The `Stable.jl` package (not currently used) or characteristic function inversion would also be valid.

The current implementation pre-generates all `θ` and `E` values upfront as dense arrays, then processes them in a SIMD-vectorized loop. This is a performance optimization, not a correctness requirement.

### 5.5 QR-Based Lyapunov Algorithm

The current implementation uses Julia's built-in `qr!` (LAPACK `dgeqrf`) for the QR factorization step. The Q extraction now uses `Q .= F.Q` (avoids an explicit CPU `Matrix` conversion, making it device-agnostic). The R diagonal is extracted via `Array(diag(F.R))` to avoid scalar indexing on GPU arrays, which would otherwise cause device-to-host round-trips. These two changes make the Lyapunov loop GPU-compatible.

An alternative implementation could use Gram-Schmidt orthogonalization (more cache-friendly for small k) or the Householder algorithm directly.

### 5.6 Parallel Sweeps

Parameter sweeps use `Threads.@threads` (Julia's native shared-memory parallelism). The pattern is: `deepcopy` the base RNN for each thread, then operate independently. This avoids any locking overhead at the cost of N² memory per thread.

An alternative would use Julia's `Distributed` module for multi-process parallelism, which would scale to compute clusters.

### 5.7 File Structure (Current)

```
src/
  HeavyRNN.jl     — Module entry, exports
  types.jl        — Struct definitions
  dynamics.jl     — Dynamics factories, step!, Jacobian verification
  weights.jl      — Weight samplers, pruning, gain control
  recorders.jl    — Recorder factories
  simulate.jl     — Simulation engine
  analysis.jl     — Lyapunov, PR, KY, autocorrelation
  sweeps.jl       — Parameter sweeps, CSV export
  visualization.jl — Plotting
  gpu.jl          — GPU transfer utilities (to_gpu)
```

---

## 6. Resolved Design Decisions

The following were previously open questions. They are now settled and integrated into the constraints above.

| Decision | Resolution | Canonical location |
|----------|------------|--------------------|
| α-stable scale normalization | Use `σ = g / N^(1/α)` exactly; no α-dependent normalization constant. Calibration is applied to `g` during analysis, not to `σ`. | Section 2.1 |
| `dt` in Lyapunov signature | `dt` belongs exclusively inside the DynamicsBundle closure. Remove `dt` from `extract_lyapunov_spectrum` signature to eliminate interface confusion. | Section 5 (Implementation note) |
| `set_gain!` semantics | Scale the existing matrix: `W_new = W_old · (g_new / g_old)`. Do NOT resample. This correctly models amplifying the same frozen disorder to trace the bifurcation diagram at fixed topology. | Section 2.8 |
| CSV deduplication | Append rows blindly from the simulation engine. Duplicate filtering (from interrupted-and-restarted runs) is delegated to downstream analysis scripts (e.g., `pandas.drop_duplicates`). | Section 2.11 |
| Paper↔dynamics assignment | Explicit canonical table added. Model C (Leaky Post-Activation) is supplementary/exploratory and not used in main paper figures. | Section 2.2 |

---

*End of spec.md — Version 1.1*
