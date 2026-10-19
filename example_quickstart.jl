#!/usr/bin/env julia
"""
    example_quickstart.jl

Quick 5-minute example: create an RNN, run simulations, and measure chaos.

Run with: julia example_quickstart.jl
"""

push!(LOAD_PATH, joinpath(dirname(@__FILE__), "src"))
using HeavyRNN
using Random
using Statistics
using LinearAlgebra

Random.seed!(42)

println("\n" * "="^60)
println("HeavyRNN.jl — Quick Start Example")
println("="^60)

# ============================================================================
# 1. Create a network with Gaussian weights
# ============================================================================
println("\n[1] Creating a 100-neuron RNN with Gaussian weights...")
N = 100
g = 1.5  # gain parameter
sampler = make_gaussian_sampler()
rnn = RNN(N, g, sampler, tanh)
println("    ✓ RNN created: N=$N, g=$g")
println("    Weight matrix shape: $(size(rnn.W))")
println("    Weight stats: mean=$(round(mean(rnn.W); digits=3)), std=$(round(std(rnn.W); digits=3))")

# ============================================================================
# 2. Run a quenched simulation
# ============================================================================
println("\n[2] Running Quenched simulation (frozen weights) for 200 steps...")
T = 200
warmup_T = 50

start_vec = randn(N)
reset_state!(rnn, start_vec)

trajectory, rec = create_full_trajectory_recorder(rnn.state, T - warmup_T)
run_simulation!(rnn, T, Quenched(); warmup_T=warmup_T, recorder=rec)
println("    ✓ Trajectory shape: $(size(trajectory))")
println("    Final state norm: $(round(norm(trajectory[:, end]); digits=3))")

p = plot_network_norm(trajectory)
display(p)

# ============================================================================
# 3. Measure maximal Lyapunov exponent (MLE)
# ============================================================================
println("\n[3] Computing Maximal Lyapunov Exponent (MLE)...")
reset_state!(rnn)
T_analysis = 300
warmup_T = 100
mle = compute_mle(rnn, T_analysis, warmup_T, Quenched())
println("    ✓ MLE = $(round(mle; digits=4))")
if mle > 0.0
    println("    → Network is CHAOTIC (positive Lyapunov exponent)")
else
    println("    → Network is STABLE (negative Lyapunov exponent)")
end

# ============================================================================
# 4. Explore the chaos transition
# ============================================================================
println("\n[4] Scanning across gain values...")
gains = 0.6:0.2:1.4
println("    Gain  | MLE")
println("    ------|----------")
for g_test in gains
    rnn.g = g_test
    rnn.weight_sampler!(rnn.W, rnn.N, rnn.g)  # resample at new gain
    reset_state!(rnn)
    mle_test = compute_mle(rnn, T_analysis, warmup_T, Quenched())
    status = mle_test > 0.0 ? "chaotic" : "stable"
    println("    $(round(g_test; digits=1))   | $(round(mle_test; digits=4))      ($status)")
end

# ============================================================================
# 5. Compare with Lévy α-stable weights
# ============================================================================
println("\n[5] Creating network with Lévy α-stable weights (α=1.5)...")
alpha = 1.5
sampler_levy = make_symmetric_stable_sampler(alpha)
rnn_levy = RNN(N, 1.2, sampler_levy, tanh)
println("    ✓ Lévy sampler: α=$alpha")
println("    Weight stats: mean=$(round(mean(rnn_levy.W); digits=3)), std=$(round(std(rnn_levy.W); digits=3))")

reset_state!(rnn_levy)
mle_levy = compute_mle(rnn_levy, T_analysis, warmup_T, Quenched())
println("    MLE (Lévy, g=1.2): $(round(mle_levy; digits=4))")

# ============================================================================
# 6. Measure network dimensionality
# ============================================================================
println("\n[6] Measuring network dimensionality...")
reset_state!(rnn)
rnn.state .+= randn(rnn.N) .* 0.1   # perturb off the x=0 fixed point (tanh(W·0)=0 stays put)
traj_pr, rec_pr = create_full_trajectory_recorder(rnn.state, T_analysis - warmup_T)
run_simulation!(rnn, T_analysis, Quenched(); warmup_T=warmup_T, recorder=rec_pr)
pr = compute_participation_ratio(traj_pr).pr
println("    ✓ Participation Ratio: $(round(pr; digits=3))")

spectrum = extract_lyapunov_spectrum(rnn, T_analysis, warmup_T, Quenched(); k=10)
d_ky = compute_lyapunov_dimension(spectrum)
println("    ✓ Kaplan-Yorke dimension (top 10 exponents): $(round(d_ky; digits=2))")

# ============================================================================
# 7. Weight pruning
# ============================================================================
println("\n[7] Weight pruning: keep only top 5% by magnitude...")
rnn_pruned = with_pruned_weights(rnn, 0.95; mode=:bottom)
reset_state!(rnn_pruned)
mle_pruned = compute_mle(rnn_pruned, T_analysis, warmup_T, Quenched())
println("    ✓ Original MLE: $(round(mle; digits=4))")
println("    ✓ Pruned MLE:   $(round(mle_pruned; digits=4))")
println("    ✓ Difference:   $(round(mle - mle_pruned; digits=4))")

zero_count = count(rnn_pruned.W .== 0.0)
total_count = N * N
sparsity = zero_count / total_count
println("    Pruned network is $(round(100*sparsity; digits=1))% sparse")

# ============================================================================
# Summary
# ============================================================================
println("\n" * "="^60)
println("Summary:")
println("  • Created and analyzed N=$N RNN with different weight distributions")
println("  • Explored chaos transition by varying gain parameter")
println("  • Measured Lyapunov exponents and network dimensionality")
println("  • Demonstrated weight pruning effects on dynamics")
println("\nFor more details, see TUTORIAL.md")
println("="^60 * "\n")
