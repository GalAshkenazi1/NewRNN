# Research Overview: Dimensionality Scaling in Heavy-Tailed RNNs

**PI / Researcher**: Gal Ashkenazi  
**Lab**: Shriki Lab, Ben-Gurion University  
**Project**: Thesis — Dynamics of RNNs with Lévy-Sampled Weights  
**Last updated**: 2026-06-18

---

## 1. The Core Question

How does the **intrinsic dimensionality** of a recurrent neural network's activity scale with its **size** N — and does this relationship depend on how close the network is to the **edge of chaos**, and on the **heaviness of the tail** of the weight distribution?

More precisely: if we fit D(N) ~ N^β, does the scaling exponent β peak when the network is poised at criticality (g/g\* = 1)?

---

## 2. Background

### 2.1 The Model

We study fully connected, discrete-time RNNs with the update rule:

```
x_{t+1} = tanh(W · x_t)
```

The weight matrix W is drawn i.i.d. from a **symmetric α-stable distribution**:

```
W_{ij} ~ S_α( g / N^{1/α}, 0, 0 )
```

where:
- **N** is the number of neurons (network size)
- **g** is the gain (controls activity amplitude)
- **α ∈ (0, 2]** is the stability index (tail heaviness)
  - α = 2: Gaussian (lightest tail, finite variance)
  - α < 2: heavy-tailed (infinite variance, extreme outliers more frequent)
  - α = 1: Cauchy (heaviest tested tail)

This generalizes the standard Gaussian RNN (used in most theoretical neuroscience work) to a family parameterized by tail weight.

### 2.2 The Critical Gain

Each (N, α) combination has a **critical gain** g\* at which the network transitions from stable fixed-point dynamics to chaos. From Xie et al. (2025):

```
g* = exp( -E[ Ξ_{N,α} ] )
where Ξ_{N,α} = (1/α) ln( (1/N) Σ|z_j|^α ),  z_j ~ L_α(1)
```

Key behavior:
- **Gaussian (α=2)**: g\* → 1/√2 ≈ 0.707, independent of N
- **Heavy-tailed (α<2)**: g\* ~ 1/(ln N)^{1/α}, slowly decreasing with N

We parameterize experiments by the **gain ratio** g/g\*, so g/g\* = 1.0 is always the edge of chaos regardless of N or α.

### 2.3 Why Dimensionality?

Dimensionality — the number of independent degrees of freedom in population activity — is a key quantity in computational neuroscience. It governs:
- The information capacity of the network
- The complexity of the attractor (fractal dimension)
- The network's ability to separate inputs and generate complex outputs

Manley et al. (2024) showed empirically that neural population dimensionality scales **unboundedly** with neuron number in biological recordings. We ask whether this is reproduced in a theoretically tractable model, and how it depends on proximity to chaos and weight statistics.

### 2.4 The Heavy-Tailed Motivation

Biological neural networks exhibit weight distributions with heavy tails (sparse, lognormal, or power-law synaptic strengths). The Lévy α-stable family provides a principled one-parameter interpolation from Gaussian (α=2) to increasingly heavy tails (α→0), allowing systematic study of how tail weight affects network dynamics and dimensionality.

Near the Gaussian limit (α → 2), the Central Limit Theorem suggests convergence to Gaussian-RNN behavior. At low α (Cauchy regime), extreme hub weights can dominate network dynamics. The transition between these regimes is the focus of the **alpha fine sweep**.

---

## 3. Central Hypothesis

> **Dimensionality scales more steeply with N (larger exponent β in D ~ N^β) near the edge of chaos (g/g\* ≈ 1) than in stable or deeply chaotic regimes. This effect is modulated by tail weight α.**

Secondary hypotheses:
- Heavier tails (lower α) broaden or shift the peak in β
- Multiple complementary dimensionality metrics should agree qualitatively (D_KY ≈ d_2nn, PR ≥ d_2nn, SVCA ≤ PR)
- Slow-mode count tracks the other metrics and peaks at criticality

---

## 4. Methods

### 4.1 Simulation

**Dynamics model**: Discrete post-activation (Xie et al. 2025, Appendix C)

```
x_{t+1} = tanh(W · x_t)
```

**Protocol** per (N, α, g/g\*, seed):
1. Sample g\* via Monte Carlo from the theoretical formula
2. Construct RNN with g = g_ratio × g\*
3. Initialize state as randn (escape the zero fixed point)
4. Run **10,000 steps** with **1,000-step warmup** (discarded)
5. Record **9,000-step trajectory** for analysis

**Fixed parameters**: no input, no plasticity, no pruning, fully connected

### 4.2 Dimensionality Metrics

Six complementary metrics are computed per run, organized by what they measure:

| Metric | Category | Formula / Method | Interpretation |
|--------|----------|-----------------|----------------|
| **D_KY** | Dynamical (fractal) | Kaplan-Yorke from Lyapunov spectrum | Attractor fractal dimension |
| **slow_count** | Dynamical (marginal) | Count of λ with \|λ\| < 0.01 | Slow manifold width near criticality |
| **PR** | Linear (covariance) | (Σλ_i)² / Σλ_i² of covariance eigenvalues | Effective number of PCA modes |
| **PR/N** | Linear (normalized) | PR / N | N-normalized PR for scaling comparisons |
| **SVCA** | Linear (cross-validated) | Shared variance components, noise-robust | Reliable dimensions (Manley et al. 2024) |
| **d_2nn** | Geometric (nonlinear) | Two-nearest-neighbor Pareto fit | Intrinsic manifold dimension |

**Expected ordering**: SVCA ≤ d_2nn ≤ D_KY ≤ PR (gap between PR and d_2nn reflects manifold curvature; gap between SVCA and PR reflects noise inflation)

#### Lyapunov Spectrum (QR Method)
The Lyapunov spectrum underlies D_KY and slow_count. Computed via the standard QR algorithm:
1. Evolve an orthonormal frame Q = I_{N×k} alongside the network
2. At each step, multiply Q by the analytical Jacobian J = diag(tanh'(Wx)) · W
3. QR-decompose the result; accumulate log|diag(R)|
4. Average over T - warmup_T steps

The **Kaplan-Yorke dimension** is:

```
D_KY = k + (Σ_{i=1}^k λ_i) / |λ_{k+1}|
```

where k is the last index at which the cumulative sum of sorted exponents is non-negative.

#### SVCA (Manley et al. 2024)
The most noise-robust metric. Splits neurons into two halves A, B; splits time into train/test; fits shared variance components on train; counts components whose cross-validated covariance exceeds a null threshold. SVCA is always ≤ PR; the gap measures noise-driven inflation in PR.

#### Two-NN Intrinsic Dimension (Facco et al. 2017)
Fits a Pareto distribution to the ratio of 2nd-to-1st nearest-neighbor distances across trajectory points. Gives the intrinsic dimension of the manifold independent of ambient dimension. Requires many trajectory points relative to 10^d.

### 4.3 Parameter Sweeps

#### Demo Run (Complete — 385 conditions)
- **Ns**: [250, 315, 397, 500, 630, 794, 1000] (log-uniform spacing)
- **Alphas**: [1.0, 1.25, 1.5, 1.75, 2.0]
- **G_ratios**: 0.9 to 1.1 in steps of 0.025, plus 0.9875 and 1.0125 (11 values)
- **Seeds**: 5 per condition
- **Status**: 385/385 successful (completed 2026-06-15)

#### Alpha Fine Sweep (In progress — 462 conditions)
- **Ns**: [250, 315, 397, 500, 630, 794, 1000]
- **Alphas**: [1.8, 1.85, 1.9, 1.925, 1.95, 1.975] — dense sampling near Gaussian limit
- **G_ratios**: same 11 values as demo
- **Seeds**: 5 per condition
- **Motivation**: Resolve the Gaussian-limit transition (CLT convergence behavior)
- **Status**: ~283/462 complete as of 2026-06-16, 0 failures

#### Big-N Sweep (Planned)
- **Ns**: [500, 1000, 2000, 3500] — extends range to probe large-N scaling
- **Alphas**: [1.0, 1.5, 2.0] — coarse span
- **G_ratios**: 7 values spanning 0.9 to 1.1
- **Seeds**: 5 per condition
- **GPU**: All N ≥ 500 use CUDA (N=3500 is the hardware ceiling on the test machine)
- **Benchmark**: N=1000 → ~222s/seed, N=2000 → ~832s/seed, N=3500 → ~3371s/seed

### 4.4 Scaling Analysis

For each (α, g/g\*) pair, dimensionality data across N values is fit with a power law:

```
D(N) = a · N^β + c
```

The exponent **β** is the primary quantity of interest. The central prediction is:

```
β(g/g* = 1) > β(g/g* ≠ 1)   for all α
```

Fitting is done in Python (fitting.py) using log-log regression with the per-seed scatter as input. Consistency checks compare β across metrics.

---

## 5. Implementation

The simulation framework is the Julia package **HeavyRNN.jl** (`src/`), built around five design principles:

1. **Type-stable, GPU-compatible**: The core `RNN` struct is parameterized on array and function types, so the same code runs on CPU and CUDA arrays without modification.

2. **Zero-allocation hot loops**: The Annealed (resampled-weights) step allocates <200 bytes/iteration. Recorders and input generators use pre-allocated closures.

3. **Function-barrier dispatch**: Input type (None / Vector / Matrix / Function) and weight mode (Quenched / Annealed) are dispatched at the outermost call so the inner loop has no type uncertainty.

4. **Crash-resilient data saving**: Each seed writes its results before the next seed starts; CSVs are opened in append mode and flushed per-row; the folder structure supports partial reruns.

5. **Paired step + Jacobian**: Each dynamics model bundles its `step!` and `jacobian!` functions together (`DynamicsBundle`) to prevent accidental mismatch between the dynamics used for simulation and Lyapunov analysis.

### Key Files

| File | Role |
|------|------|
| [src/types.jl](src/types.jl) | `RNN` struct, `DynamicsBundle`, `Quenched`/`Annealed` markers |
| [src/dynamics.jl](src/dynamics.jl) | Four dynamics models with analytical Jacobians |
| [src/weights.jl](src/weights.jl) | Gaussian and α-stable samplers; critical-gain predictor |
| [src/simulate.jl](src/simulate.jl) | Main simulation loop, input generators (white noise, OU) |
| [src/analysis.jl](src/analysis.jl) | Six dimensionality metrics + Lyapunov spectrum (QR) |
| [src/sweeps.jl](src/sweeps.jl) | Parallel threaded sweeps and scaling experiments |
| [src/gpu.jl](src/gpu.jl) | `to_gpu(rnn)` for CUDA transfer |
| [research/n_dim/src/run_n_dim_sweep.jl](research/n_dim/src/run_n_dim_sweep.jl) | Main experiment orchestrator (20 seeds, 6 metrics, JSON/CSV output) |
| [research/n_dim/src/utils.jl](research/n_dim/src/utils.jl) | File I/O, folder creation, result aggregation |
| [research/n_dim/src/fitting.py](research/n_dim/src/fitting.py) | Power-law fitting D ~ N^β |
| [research/n_dim/src/plotting_by_seed.py](research/n_dim/src/plotting_by_seed.py) | Per-seed scatter plots (log-x, grouped) |

---

## 6. Data Format

Results are stored under `research/n_dim/results/` with one folder per condition:

```
run_<N>_<alpha>_<g_ratio>_<YYYYMMDDTHHmmss>/
├── run_config.json          # All metadata (params, seeds, g_critical, runtime)
├── results_by_seed.csv      # One row per seed: seed_index, seed_value, g_critical, d_ky, slow_count, pr, pr_n, svca, d_2nn
├── results_aggregated.json  # Mean, std, min, max per metric across seeds
└── intermediate/
    └── seed_<k>/
        ├── spectrum.npz         # Full Lyapunov spectrum
        ├── weights.npz          # Quenched weight matrix W
        ├── seed_results.json    # Per-seed scalar metrics
        └── trajectory_stats.json
```

---

## 7. Current Status

| Sweep | Conditions | Status | Notes |
|-------|-----------|--------|-------|
| Demo run (7N × 5α × 11g, 5 seeds) | 385 | ✅ Complete | All metrics computed |
| Alpha fine sweep (7N × 6α × 11g, 5 seeds) | 462 | 🔄 ~61% done | Near-Gaussian α values |
| Big-N sweep (4N × 3α × 7g, 5 seeds) | 420 | ⏳ Planned | Requires GPU, N≤3500 |
| Scaling analysis (power-law fitting) | — | ⏳ Planned | Awaiting full data |

---

## 8. References

1. **Xie, Mihalas, Kuśmierz (2025)** — *Slow Transition to Low-Dimensional Chaos in Heavy-Tailed RNNs* (NeurIPS 2025). Defines g\*(N,α), shows D_KY vs g curves for α ∈ {1, 1.5, 2}, provides Lyapunov spectrum method (Appendix C).

2. **Manley et al. (2024)** — *Unbounded scaling of dimensionality with neuron number in primate cortex*. Introduces SVCA as a noise-robust dimensionality estimator; shows PR saturates while SVCA grows with N.

3. **Sherf et al. (2025)** — *From Chaos to Coherence: How Input Drives Dynamic Regimes in Recurrent Neural Networks*. Continuous-time rate model (pre-activation semantics): ẋ = -x + W·φ(x).

4. **Facco et al. (2017)** — *Estimating the intrinsic dimension of datasets by a minimal neighborhood information*. Two-NN intrinsic dimension estimator via Pareto distribution fit.

5. **Chambers, Mallows, Stuck (1976)** — Simulation of stable random variables. Basis for the CMS algorithm used to sample α-stable weights.

---

## 9. Suggested Further Literature

Organized by thematic gap relative to the current research.

### 9.1 The Canonical Chaos Transition (Foundational)

- **Sompolinsky, Crisanti & Sommers (1988)** — *Chaos in Random Neural Networks* (PRL). The original mean-field theory of the Gaussian RNN chaos transition; defines g\* = 1 in the σ=1/√N convention. Reading this alongside Xie et al. clarifies what is novel about the α-stable extension.

- **Bertschinger & Natschläger (2004)** — *Real-Time Computation at the Edge of Chaos in Recurrent Neural Networks* (Neural Computation). Shows that information capacity and separation property peak at criticality in Gaussian RNNs — the computation-theoretic motivation for studying g/g\* = 1.

- **Rainer, Asaad & Miller (1998) / Legenstein & Maass (2007)** — Empirical and theoretical work on the link between edge-of-chaos dynamics and task performance in RNNs. Contextualizes why dimensionality at criticality matters for function.

### 9.2 Heavy-Tailed Random Matrices

The spectral properties of W directly set the Lyapunov spectrum near g\*. For α < 2 the standard Marchenko–Pastur law does not apply.

- **Benaych-Georges & Péché (2014)** — *Largest eigenvalues and eigenvectors of the Marchenko–Pastur matrix*. Heavy-tailed extension of random matrix theory; shows that a finite number of outlier eigenvalues dominate the spectrum for α < 2 — these outliers likely correspond to the hub weights that drive dimensionality.

- **Bordenave & Guionnet (2013)** — *Localization and delocalization of eigenvectors for heavy-tailed random matrices* (Probability Theory and Related Fields). Characterizes how eigenvector localization changes with α; localized eigenvectors could limit the number of active degrees of freedom and thus suppress dimensionality.

- **Auffinger, Ben Arous & Péché (2009)** — *Poisson convergence for the largest eigenvalues of heavy-tailed random matrices* (Annales de l'IHP). Establishes the extreme-value statistics of the largest weights; relevant for predicting variance of g\* across seeds.

### 9.3 Lévy Processes and α-Stable Distributions

- **Samorodnitsky & Taqqu (1994)** — *Stable Non-Gaussian Random Processes* (textbook). The standard reference for α-stable distributions: characteristic functions, domains of attraction, tail behavior. Useful for deriving scaling predictions analytically.

- **Nolan (2020)** — *Univariate Stable Distributions* (Springer). More applied treatment; includes parameter estimation methods that could be used to verify that generated weights match the target distribution.

- **Viswanathan et al. (1999)** — *Optimizing the success of random searches* (Nature). Although focused on foraging, it established Lévy flights as optimal search strategies — motivates the biological plausibility of heavy-tailed synaptic weights.

### 9.4 Intrinsic Dimensionality Methods

The two-NN estimator is one of many; understanding its failure modes relative to alternatives would strengthen the multi-metric strategy.

- **Levina & Bickel (2005)** — *Maximum Likelihood Estimation of Intrinsic Dimension* (NeurIPS). MLE-based estimator; generally more statistically efficient than two-NN for moderate T. Consider adding this as a seventh metric or as a cross-check on d_2nn.

- **Bac et al. (2021)** — *Scikit-dimension: a Python package for intrinsic dimension estimation* (Entropy). Surveys ~20 estimators with benchmarks on synthetic manifolds at varying noise levels. Useful for choosing which estimators are robust at the trajectory lengths you have.

- **Pope et al. (2021)** — *The Intrinsic Dimension of Images and Its Impact on Learning* (ICLR). Applies two-NN and MLE to deep network activations; the comparison between geometric (two-NN) and linear (PR) estimates mirrors exactly the gap you are measuring.

### 9.5 Dimensionality Scaling in Biological Recordings

- **Stringer et al. (2019)** — *High-dimensional geometry of population responses in visual cortex* (Nature). Shows that neural population covariance eigenspectrum follows a power law 1/k; PR grows as log N in this case. Provides a natural null model to compare your β estimates against.

- **Gao & Ganguli (2015)** — *On Simplicity and Complexity in the Brave New World of Large-Scale Neuroscience* (Current Opinion in Neurobiology). Argues that PR underestimates true dimensionality when the covariance spectrum is heavy-tailed — directly relevant to interpreting the PR vs. SVCA gap in your data.

- **Jazayeri & Ostojic (2021)** — *Interpreting neural computations by examining intrinsic and embedding dimensionality* (Current Opinion in Neurobiology). Distinguishes intrinsic dimensionality (of the manifold) from embedding dimensionality (of the ambient space) — the conceptual distinction your d_2nn vs. PR comparison is probing.

### 9.6 Criticality and Scaling in the Brain

- **Shew & Plenz (2013)** — *The Functional Benefits of Criticality in the Cortex* (Neuroscientist). Review of why critical dynamics maximizes dynamic range, information transmission, and repertoire size — theoretical justification for why β should peak at g/g\* = 1.

- **Kinouchi & Copelli (2006)** — *Optimal dynamical range of excitable networks at criticality* (Nature Physics). Shows that criticality maximizes sensitivity and dynamic range in networks; closely related to the dimensionality-maximization question.

- **Priesemann et al. (2014)** — *Spike avalanches in vivo suggest a driven, slightly subcritical brain state* (Frontiers in Systems Neuroscience). Argues biological systems operate slightly below criticality (g/g\* ≈ 0.95–0.99). Worth comparing your β(g/g\*) curves against this range.

### 9.7 Reservoir Computing and the Echo State Property

- **Jaeger & Haas (2004)** — *Harnessing Nonlinearity: Predicting Chaotic Systems* (Science). Foundational reservoir computing paper; shows that g near g\* maximizes task performance. Ties your dimensionality results to the functional literature.

- **Verstraeten et al. (2007)** — *An Experimental Unification of Reservoir Computing Methods* (Neural Networks). Surveys how g controls the echo state property; provides a practical framing for what your dimensionality measurements mean for information processing.

### 9.8 Slow Manifolds and Low-Dimensional Chaos

- **Engelken, Wolf & Abbott (2023)** — *Lyapunov spectra of chaotic recurrent neural networks* (Physical Review Research). Systematic study of the full Lyapunov spectrum in Gaussian RNNs as a function of g; provides a direct empirical baseline for your spectrum shapes before the α-stable generalization.

- **Keup et al. (2021)** — *Transient Chaos Underlies the Functional Diversity of Transient Dynamics in RNNs* (Cell Reports). Shows that low-dimensional transient chaos (slow-mode rich dynamics) near g\* underlies task-relevant computation — motivates your slow_count metric as more than a curiosity.
