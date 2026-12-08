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
- **Visualization**: Ready-made plotting functions for activity, spectra, and chaos diagnostics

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
mle = compute_mle(rnn, 1000, 100, Quenched())
println("MLE: \$mle")

# Compute Lyapunov dimension
spectrum = extract_lyapunov_spectrum(rnn, 1000, 100, Quenched(); k=10)
d_ky = compute_lyapunov_dimension(spectrum)
println("Kaplan-Yorke dimension: \$d_ky")

# Prune and compare (zero bottom 95% of weights)
rnn_pruned = with_pruned_weights(rnn, 0.95; mode=:bottom)
mle_pruned = compute_mle(rnn_pruned, 1000, 100, Quenched())
println("MLE (top 5%): \$mle_pruned")
```
"""
module HeavyRNN

using LinearAlgebra
using Statistics
using Random
using ForwardDiff
using Plots
using CUDA

# Type definitions: Quenched, Annealed, DynamicsBundle, RNN struct + primary constructor
include("types.jl")

# Step functions, dynamics factories, convenience constructor, Jacobian verification
include("dynamics.jl")

# Weight samplers, pruning utilities, gain manipulation
include("weights.jl")

# Weight laws beyond alpha-stable: signed log-normal, a distance kernel on a square sheet,
# and the equal-mean-square sum of the two. Included AFTER weights.jl because the sum
# families wrap the samplers defined there.
include("weight_families.jl")

# Recorder factories for run_simulation!
include("recorders.jl")

# Simulation engine: run_simulation!, _run_loop!, reset_state!
include("simulate.jl")

# Analysis modules (src/analysis/): Lyapunov spectrum + MLE + Kaplan-Yorke + slow-mode mass;
# participation ratio + T_eff + split-block PR; temporal diagnostics; SVCA spectrum + metrics;
# permutation entropy + multiscale (plain and refined-composite) PE over an N×T activity matrix.
# Scale-dependent dimensionality: sdPR and the correlation dimension, both as metric(r).
include("analysis/lyapunov.jl")
include("analysis/participation.jl")
include("analysis/diagnostics.jl")
include("analysis/svca.jl")
include("analysis/entropy.jl")
include("analysis/sdPR.jl")
include("analysis/state_class.jl")

# Parallel parameter sweep utilities
# Recorded trajectories: the store, the index, and selection by value.
include("record.jl")

include("sweeps.jl")

# Plotting utilities
include("visualization.jl")

# GPU transfer utilities (requires CUDA.jl)
include("gpu.jl")

function __init__()
    # Enforce 1:1 Julia-thread-to-BLAS-thread mapping.
    # With --threads N, N concurrent BLAS calls would otherwise share one pool → contention.
    BLAS.set_num_threads(1)
end

# ===== Exports =====

# Types
export Quenched, Annealed, RNN, DynamicsBundle, to_gpu
export AbstractActivation, TanhActivation, ReLUActivation, SigmoidActivation, LinearActivation
export to_activation

# Simulation
export step!, run_simulation!, reset_state!, set_gain!, make_white_noise_input, make_ou_input

# Dynamics factories
export make_discrete_post_activation, make_leaky_pre_activation
export make_leaky_post_activation, make_discrete_linear
export check_jacobian

# Weight utilities (samplers + pruning)
export make_gaussian_sampler, make_symmetric_stable_sampler, predict_critical_gain
export prune!, with_pruned_weights
export apply_sparsity!, make_bernoulli_gaussian_sampler
export make_signed_lognormal_sampler, spatial_kernel, make_spatial_sum_sampler
export dog_kernel, torus_distances, make_sparse_dale_sampler, make_mult_spatial_sampler
export dog_kernel_for, distances_for, needs_sheet, is_mixing_family
export FAMILY_NAMES, is_spatial_family, seed_salt_for, kernel_for
export family_sampler, build_family_rnn

# Analysis
export extract_lyapunov_spectrum, compute_mle
export compute_participation_ratio, compute_lyapunov_dimension, compute_ks_entropy
export estimate_T_eff, compute_pr_split_block
export compute_slow_mode_count, compute_slow_mode_mass
export compute_autocorrelation, compute_trajectory_divergence
export compute_svca_spectrum, svca_explained_var, svca_log_log_fit
export permutation_entropy, pattern_probs, entropy_from_probs
export coarse_grain, mpe_s, rcmpe_s, multiscale_pe_matrix
export zscore_rows, embed_multichannel, choose_eps, recurrence_matrix, rqa_entr
export compute_sdPR, compute_correlation_dim, corr_dim_slope, sdpr_limit, scale_bounds
export classify_state

# Recorders
export create_subsampler, create_macro_tracker, create_active_fraction_tracker
export create_full_trajectory_recorder, combine_recorders
export create_strided_trajectory_recorder

# Sweeps
export threaded_gain_sweep, run_scaling_experiment

# Visualization
export plot_network_activity, plot_mle_transition, plot_lyapunov_spectrum
export plot_critical_slowing_down, plot_trajectory_divergence
export plot_network_norm, plot_scale_curve

end
