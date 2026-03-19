"""
    HeavyRNN

High-performance Julia package for studying chaos transitions in recurrent neural networks
with heavy-tailed weight distributions.

Supports two dynamics models:
1. **Paper 1** (Sherf et al., continuous-time): ẋ = -x + W·φ(x) with pre-activation semantics
2. **Paper 2** (Xie et al., discrete-time): x_{t+1} = φ(W·x + input) with post-activation semantics

## Key Features

- **Zero-allocation Annealed dynamics**: Pre-allocated buffers and in-place operations for fast weight resampling loops
- **Type-stable dispatch**: All callables captured in type parameters for full compiler inlining
- **Flexible architectures**: Dynamics, activation, and weight distributions are composable
- **Lyapunov analysis**: Full spectrum via QR method, maximal exponent (MLE), Kaplan-Yorke dimension
- **Dimensionality measures**: Participation ratio for intrinsic dimensionality
- **Weight pruning**: Prune bottom or top fractions by magnitude for network analysis

## Quick Start

```julia
using HeavyRNN

# Create a 1000-neuron RNN with symmetric α-stable weights (α=1.5) at critical gain
N = 1000
alpha = 1.5
g_crit = predict_critical_gain(N, alpha)

sampler = make_symmetric_stable_sampler(alpha)
rnn = RNN(N, g_crit, sampler, tanh)

# Run 1000 steps and measure maximal Lyapunov exponent
mle = compute_mle(rnn, 1000, 100, Quenched)
println("MLE: \$mle")

# Compute Lyapunov dimension
spectrum = extract_lyapunov_spectrum(rnn, 1000, 100, Quenched; k=10)
d_ky = compute_lyapunov_dimension(spectrum)
println("Kaplan-Yorke dimension: \$d_ky")

# Prune and compare (zero bottom 95% of weights)
rnn_pruned = with_pruned_weights(rnn, 0.95; mode=:bottom)
mle_pruned = compute_mle(rnn_pruned, 1000, 100, Quenched)
println("MLE (top 5%): \$mle_pruned")
```
"""
module HeavyRNN

using LinearAlgebra
using Statistics
using Random

# Core RNN struct, dynamics factories, and simulation
include("core.jl")

# Weight sampler factories and critical gain prediction
include("samplers.jl")

# Lyapunov spectrum, MLE, participation ratio, Kaplan-Yorke dimension
include("analysis.jl")

# Weight pruning utilities
include("pruning.jl")

# Recorder factories for run_simulation!
include("recorders.jl")

# Parallel parameter sweep utilities
include("sweeps.jl")

# Exported types
export Quenched, Annealed, RNN, DynamicsBundle

# Exported core functions
export step!, run_simulation!, reset_state!, set_gain!

# Exported dynamics factories
export make_discrete_post_activation, make_leaky_pre_activation
export make_leaky_post_activation, make_discrete_linear

# Exported sampler factories
export make_gaussian_sampler, make_symmetric_stable_sampler, predict_critical_gain

# Exported analysis functions
export extract_lyapunov_spectrum, compute_mle
export compute_participation_ratio, compute_lyapunov_dimension
export compute_autocorrelation, compute_trajectory_divergence
export check_jacobian

# Exported pruning functions
export prune!, with_pruned_weights

# Exported recorder factories
export create_subsampler, create_macro_tracker, create_active_fraction_tracker
export create_full_trajectory_recorder, combine_recorders

# Exported sweep utilities
export threaded_gain_sweep

end
