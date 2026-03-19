# HeavyRNN.jl

**High-performance Julia package for studying chaos transitions in recurrent neural networks with heavy-tailed weight distributions.**

Implements efficient Lyapunov analysis and dimensionality measures for both continuous-time and discrete-time RNN dynamics, with zero-allocation weight resampling loops.

## Key Features

🔬 **Lyapunov Analysis**
- Full Lyapunov spectrum via QR method (Paper 2, Appendix C)
- Maximal Lyapunov exponent (MLE) for chaos detection
- Kaplan-Yorke fractal dimension
- Participation ratio for intrinsic dimensionality

⚡ **Zero-Allocation Hot Loop**
- Pre-allocated buffers for Annealed (weight-resampling) dynamics
- In-place linear algebra operations
- <200 bytes allocation per step after JIT warmup

📊 **Flexible Weight Distributions**
- Gaussian weights (baseline, Paper 2)
- Lévy α-stable weights (heavy-tailed, 0 < α ≤ 2)
- Critical gain prediction at chaos transition
- Custom sampler support via function factories

🎛️ **Multiple Dynamics Models**
- Discrete post-activation: `x_{t+1} = φ(W·x + input)` (Paper 2)
- Leaky pre-activation: `h_{t+1} = h + dt(-h + W·φ(h) + input)` (Paper 1)
- Leaky post-activation: `r_{t+1} = r + dt(φ(W·r + input) - r)`
- Linear dynamics: `x_{t+1} = W·x + input`

✂️ **Weight Pruning**
- Top/bottom magnitude-based pruning
- Study essential connectivity vs. sparsity
- Non-destructive: returns new RNN, leaves original unchanged

🎬 **Callbacks & Monitoring**
- Track specific neuron subsamples per step
- Compute mean/variance of state over time
- Monitor fraction of active neurons
- Zero-allocation callback integration

⚡ **Parallel Sweeps**
- Threaded gain parameter sweeps
- Compute Lyapunov exponents across parameter ranges
- Independent copies per thread for thread safety

## Installation

```julia
push!(LOAD_PATH, "path/to/NewRNN/src")
using HeavyRNN
```

Or in a Julia project:
```bash
julia] add https://github.com/yourname/HeavyRNN.jl
```

## Quick Start (5 minutes)

```julia
using HeavyRNN
using Random
Random.seed!(42)

# Create a 100-neuron RNN with Gaussian weights at the edge of chaos
N = 100
g = 1.0
sampler = make_gaussian_sampler()
rnn = RNN(N, g, sampler, tanh)

# Run simulation and measure maximal Lyapunov exponent
T = 300
warmup_T = 100
reset_state!(rnn)
mle = compute_mle(rnn, T, warmup_T, Quenched())
println("MLE: $mle (chaotic)" * (mle > 0 ? "" : " (stable)"))

# Explore chaos transition
for g_test in 0.6:0.2:1.4
    rnn.g = g_test
    rnn.weight_sampler!(rnn.W, rnn.N, rnn.g)
    reset_state!(rnn)
    mle = compute_mle(rnn, T, warmup_T, Quenched())
    println("g=$g_test → MLE=$(round(mle; digits=3))")
end

# Compare with heavy-tailed (Lévy α-stable) weights
sampler_levy = make_symmetric_stable_sampler(1.5)  # α=1.5
rnn_levy = RNN(N, 1.2, sampler_levy, tanh)
reset_state!(rnn_levy)
mle_levy = compute_mle(rnn_levy, T, warmup_T, Quenched())
println("MLE (Lévy α=1.5, g=1.2): $mle_levy")
```

**Run the interactive example:**
```bash
cd NewRNN && julia example_quickstart.jl
```

## Documentation

- **[TUTORIAL.md](TUTORIAL.md)** — Comprehensive guide with examples
  - Creating RNNs with different samplers
  - Running Quenched/Annealed simulations
  - Lyapunov analysis and dimensionality measures
  - Weight pruning and custom dynamics
  - Parameter reference and performance tips

- **[example_quickstart.jl](example_quickstart.jl)** — Runnable 5-minute demo
  - Network creation and inspection
  - Chaos transition visualization
  - Dimensionality analysis
  - Pruning effects

## Package Architecture

```
HeavyRNN/
├── src/
│   ├── HeavyRNN.jl       # Module entry point, exports
│   ├── core.jl           # RNN struct, step!, run_simulation!
│   ├── samplers.jl       # Weight sampler factories (Gaussian, α-stable)
│   ├── analysis.jl       # Lyapunov spectrum, MLE, PR, DKY
│   ├── pruning.jl        # Magnitude-based weight pruning
│   ├── recorders.jl      # Recorder factories for run_simulation!
│   └── sweeps.jl         # Parallel parameter sweep utilities
├── test/
│   ├── test_simple.jl    # 13 comprehensive tests (all passing)
│   └── runtests.jl       # Standard Julia test format
├── Project.toml          # Dependencies (Julia stdlib only)
├── TUTORIAL.md           # Detailed user guide
├── example_quickstart.jl # Interactive demo
└── README.md             # This file
```

## API Overview

### Core Types & Functions

**RNN Creation:**
- `RNN(N, g, sampler, activation)` — Create RNN with default post-activation dynamics
- `RNN(N, g, sampler, dynamics)` — Custom dynamics via DynamicsBundle

**Sampling:**
- `make_gaussian_sampler()` — Gaussian weights, σ = g/√N
- `make_symmetric_stable_sampler(alpha)` — Symmetric α-stable weights (0 < α ≤ 2)
- `predict_critical_gain(N, alpha)` — Estimate chaos transition gain

**Simulation:**
- `step!(rnn, input, Quenched())` — Single step, frozen weights
- `step!(rnn, input, Annealed())` — Single step, resampled weights (zero-allocation)
- `run_simulation!(rnn, T, wmode; inputs, warmup_T, recorder)` — Run T timesteps (pure function)
- `reset_state!(rnn, [init_state])` — Reset to zero or custom initial state

**Lyapunov Analysis:**
- `compute_mle(rnn, T, warmup_T, wmode)` — Maximal Lyapunov exponent
- `extract_lyapunov_spectrum(rnn, T, warmup_T, wmode; k)` — k largest exponents
- `compute_participation_ratio(rnn, T, wmode; normalized)` — Network dimensionality
- `compute_lyapunov_dimension(spectrum)` — Kaplan-Yorke dimension

**Pruning:**
- `prune!(W, frac, side)` — Zero out `frac` weights by magnitude (`:top` or `:bottom`)
- `with_pruned_weights(rnn, frac; mode)` — Return new RNN with pruned copy of W

**Dynamics:**
- `make_discrete_post_activation(activation)` — Paper 2 discrete: x_{t+1} = φ(W·x + input)
- `make_leaky_pre_activation(activation, dt=0.1)` — Paper 1 continuous: h_{t+1} = h + dt(-h + W·φ(h) + input)
- `make_leaky_post_activation(activation, dt=0.1)` — Leaky rate: r_{t+1} = r + dt(φ(W·r + input) - r)
- `make_discrete_linear()` — Linear: x_{t+1} = W·x + input

**Recorders:**
- `create_full_trajectory_recorder(state_prototype, T)` — Record full state at each step (GPU-safe)
- `create_subsampler(state_prototype, indices, T)` — Record specified neuron indices at each step
- `create_macro_tracker(T)` — Track mean and variance of state
- `create_active_fraction_tracker(T, epsilon)` — Track fraction of active neurons
- `combine_recorders(recorders...)` — Merge multiple recorders into one

**Sweeps:**
- `threaded_gain_sweep(rnn, gains, T, warmup_T, wmode)` — Parallel MLE computation across gain values

## Testing

Run all tests:
```bash
cd NewRNN && julia test_simple.jl
```

Tests verify:
- ✅ RNN struct initialization and field shapes
- ✅ Quenched vs Annealed weight modes
- ✅ Zero-allocation Annealed hot loop (<200 bytes)
- ✅ Gaussian sampler variance: Var(W) ≈ (g/√N)²
- ✅ Lévy α-stable sampler and parameter validation
- ✅ Critical gain prediction (positive, finite, ordering)
- ✅ Lyapunov spectrum extraction and MLE
- ✅ Participation ratio computation
- ✅ Kaplan-Yorke dimension edge cases
- ✅ Weight pruning fractions
- ✅ Chaotic vs stable regime detection (MLE sign)
- ✅ Pre-activation dynamics with external input
- ✅ Custom input matrix support

## References

**Paper 1**: Sherf et al. (2025) "From Chaos to Coherence"
- Continuous-time rate model: ẋ = -x + W·φ(x)
- High-order cyclic correlations
- Pre-activation semantics

**Paper 2**: Xie et al. (2025) "Slow Transition to Low-Dimensional Chaos"
- Discrete-time RNN: x_{t+1} = φ(W·x + input)
- Lévy α-stable weight distributions
- QR-based Lyapunov spectrum (Appendix C)

## Performance Characteristics

| Operation | Network Size | Time | Allocations |
|-----------|---|---|---|
| `step!(rnn, input, Quenched())` | N=1000 | ~10 μs | 0 bytes |
| `step!(rnn, input, Annealed())` | N=1000 | ~50 μs | ~0 bytes |
| `compute_mle(rnn, 300, 100, Quenched())` | N=100 | ~500 ms | — |
| `extract_lyapunov_spectrum(...)` | N=100, k=50 | ~2 s | ~1 MB |

All measurements on Apple Silicon M1 Pro, Julia 1.10.

## Design Principles

1. **Zero-allocation hot loop** — Annealed weight resampling allocates ~0 bytes per step via pre-allocated buffers and in-place operations
2. **Type-stable dispatch** — All callables (samplers, activations, dynamics) captured in type parameters for full compiler inlining
3. **Flexible semantics** — Support both papers' dynamics models via stored callable, not dispatch tags
4. **Standard library only** — No external dependencies; uses only LinearAlgebra, Statistics, Random (Julia stdlib)
5. **Zero dynamic dispatch** — Factory functions return named inner functions (not anonymous) for type stability

## Contributing

Bug reports and feature suggestions welcome! Areas for extension:
- Additional weight distributions (truncated stable, empirical connectivity)
- Spectrum analysis variants (QR with shifts, Eckart-Young truncation)
- GPU support via CUDA.jl
- Batched simulation for parameter sweeps

## License

MIT License — see LICENSE file (if included)

---

**Questions?** See [TUTORIAL.md](TUTORIAL.md) for detailed examples or run `julia example_quickstart.jl` for an interactive demo.
