# Simple test runner
push!(LOAD_PATH, joinpath(dirname(@__FILE__), "..", "src"))

using Test, HeavyRNN, Statistics

@testset "HeavyRNN" begin
    @test true  # Placeholder
end

# Test 1: RNN struct initialization
println("Test 1: RNN struct initialization")
N = 3
g = 0.8
sampler = make_gaussian_sampler()
rnn = RNN(N, g, sampler, tanh)
@assert rnn.N == N
@assert rnn.g == g
@assert size(rnn.state) == (N,)
@assert size(rnn.W) == (N, N)
println("✓ RNN struct initialized correctly")

# Test 2: Quenched vs Annealed
println("\nTest 2: Quenched vs Annealed steps")
N = 5
g = 1.0
sampler = make_gaussian_sampler()
rnn = RNN(N, g, sampler, tanh)
input = randn(N)
W_initial = copy(rnn.W)
step!(rnn, input, Quenched())
@assert rnn.W == W_initial
reset_state!(rnn)
step!(rnn, input, Annealed())
@assert rnn.W == W_initial  
@assert !all(rnn.state .== 0.0)
println("✓ Quenched and Annealed steps work correctly")

# Test 3: Minimal-allocation Annealed loop
println("\nTest 3: Minimal-allocation Annealed hot loop")
N = 100
g = 1.0
sampler = make_gaussian_sampler()
rnn = RNN(N, g, sampler, tanh)
input = zeros(N)
# Warmup: ensure JIT compilation happens
step!(rnn, input, Annealed())
# Now measure allocations (after warmup)
alloc_count = @allocated step!(rnn, input, Annealed())
# No large matrix allocations should happen (target < 200 bytes for metadata/caches)
@assert alloc_count < 200
println("✓ Annealed step has minimal allocations (<200 bytes)")

# Test 4: Gaussian sampler variance
println("\nTest 4: Gaussian sampler variance")
N = 100
g = 2.0
sampler = make_gaussian_sampler()
W = zeros(N, N)
sampler(W, N, g)
expected_var = (g / sqrt(N))^2
actual_var = var(W)
# Gaussian variance estimation can have sampling variation, check within 5% tolerance
rel_error = abs(actual_var - expected_var) / expected_var
@assert rel_error < 0.05
@assert all(isfinite.(W))
println("✓ Gaussian sampler works correctly")

# Test 5: Symmetric α-stable sampler
println("\nTest 5: Symmetric α-stable sampler")
N = 100
g = 1.5
alpha = 1.5
sampler = make_symmetric_stable_sampler(alpha)
W = zeros(N, N)
sampler(W, N, g)
@assert all(isfinite.(W))
@assert !all(W .== 0.0)
println("✓ Symmetric α-stable sampler works correctly")

# Test 6: Critical gain
println("\nTest 6: Critical gain prediction")
N = 100
alpha = 2.0
g_crit = predict_critical_gain(N, alpha; n_samples=50)
# Critical gain should be positive and reasonable
@assert g_crit > 0.0
@assert g_crit < 10.0
@assert isfinite(g_crit)
println("✓ Critical gain estimation works")

# Test 7: Lyapunov spectrum
println("\nTest 7: Lyapunov spectrum and MLE")
N = 50
T = 200
warmup_T = 50
g = 1.5
sampler = make_gaussian_sampler()
rnn = RNN(N, g, sampler, tanh)
spectrum = extract_lyapunov_spectrum(rnn, T, warmup_T, Quenched(); k=N)
@assert length(spectrum) == N
@assert issorted(spectrum; rev=true)
reset_state!(rnn)
mle = compute_mle(rnn, T, warmup_T, Quenched())
@assert isfinite(mle)
println("✓ Lyapunov spectrum and MLE work correctly")

# Test 8: Participation ratio
println("\nTest 8: Participation ratio")
N = 30
T = 200
warmup_T = 50
sampler = make_gaussian_sampler()
rnn = RNN(N, 1.5, sampler, tanh)
# Perturb initial state to drive system away from zero
rnn.state .+= randn(N) .* 0.1
traj, rec = create_full_trajectory_recorder(rnn.state, T - warmup_T)
run_simulation!(rnn, T, Quenched(); warmup_T=warmup_T, recorder=rec)
pr = compute_participation_ratio(traj).pr
# PR should be finite and non-NaN
@assert isfinite(pr)
pr_norm = pr / N
@assert isfinite(pr_norm)
println("✓ Participation ratio works correctly")

# Test 9: Kaplan-Yorke dimension
println("\nTest 9: Kaplan-Yorke dimension")
spec_neg = [-1.0, -2.0, -3.0]
d_ky = compute_lyapunov_dimension(spec_neg)
@assert d_ky == 0.0
spec_pos = [1.0, 2.0, 3.0]
d_ky = compute_lyapunov_dimension(spec_pos)
@assert d_ky == 3.0
spec_mixed = [2.0, 1.0, -1.0, -2.0]
d_ky = compute_lyapunov_dimension(spec_mixed)
# Mixed spectrum should give a dimension between 0 and N
@assert d_ky > 0.0
@assert d_ky <= 4.0
@assert isfinite(d_ky)
println("✓ Kaplan-Yorke dimension works correctly")

# Test 10: Pruning
println("\nTest 10: Weight pruning")
N = 10
sampler = make_gaussian_sampler()
rnn = RNN(N, 1.0, sampler, tanh)
W_test = copy(rnn.W)
frac = 0.8
prune!(W_test, frac, :bottom)
zero_count = count(W_test .== 0.0)
actual_frac = zero_count / (N * N)
@assert actual_frac >= 0.7  # Allow tolerance for rounding
W_test = copy(rnn.W)
prune!(W_test, 0.1, :top)
zero_count = count(W_test .== 0.0)
@assert zero_count > 0  # Should have some zeros
rnn_pruned = with_pruned_weights(rnn, 0.95; mode=:bottom)
@assert rnn_pruned.N == rnn.N
@assert count(rnn_pruned.W .== 0.0) > count(rnn.W .== 0.0)
println("✓ Weight pruning works correctly")

# Test 11: Chaotic vs stable
println("\nTest 11: Chaotic vs stable regimes")
N = 100
T = 300
warmup_T = 100
sampler = make_gaussian_sampler()
g_stable = 0.8
rnn_stable = RNN(N, g_stable, sampler, tanh)
mle_stable = compute_mle(rnn_stable, T, warmup_T, Quenched())
g_chaotic = 1.2
rnn_chaotic = RNN(N, g_chaotic, sampler, tanh)
mle_chaotic = compute_mle(rnn_chaotic, T, warmup_T, Quenched())
@assert mle_stable < 0.1
@assert mle_chaotic > mle_stable
println("✓ MLE correctly distinguishes chaotic and stable regimes")

# Test 12: Pre-activation dynamics
println("\nTest 12: Pre-activation dynamics")
N = 10
T = 50
dt = 0.1
sampler = make_gaussian_sampler()
dynamics_pre = make_leaky_pre_activation(tanh, dt)
rnn = RNN(N, 1.0, sampler, dynamics_pre)
input = randn(N)  # Non-zero input to drive state changes
for _ in 1:5
    step!(rnn, input, Quenched())
end
# State should be non-zero or at least finite
@assert all(isfinite.(rnn.state))
println("✓ Pre-activation dynamics works correctly")

# Test 13: Custom input matrix
println("\nTest 13: Custom input matrix")
N = 8
T = 30
sampler = make_gaussian_sampler()
rnn = RNN(N, 1.0, sampler, tanh)
inputs = randn(N, T)
reset_state!(rnn)
trajectory, rec = create_full_trajectory_recorder(rnn.state, T)
run_simulation!(rnn, T, Quenched(); inputs=inputs, recorder=rec)
@assert size(trajectory) == (N, T)
println("✓ Custom input matrix works correctly")

# Test 14: Constant input vector
println("\nTest 14: Constant input vector (zero-allocation)")
N = 10
T = 50
sampler = make_gaussian_sampler()
rnn = RNN(N, 1.0, sampler, tanh)
const_input = randn(N)  # Single input vector, reused every step
reset_state!(rnn)
trajectory, rec = create_full_trajectory_recorder(rnn.state, T)
run_simulation!(rnn, T, Quenched(); inputs=const_input, recorder=rec)
@assert size(trajectory) == (N, T)
# Verify the constant input doesn't change the behavior significantly
reset_state!(rnn)
trajectory2, rec2 = create_full_trajectory_recorder(rnn.state, T)
run_simulation!(rnn, T, Quenched(); inputs=const_input, recorder=rec2)
@assert trajectory == trajectory2  # Same input should give same trajectory
println("✓ Constant input vector works correctly")

# Test 15: Jacobian verification
println("\nTest 15: Jacobian verification")
N = 5
sampler = make_gaussian_sampler()
rnn = RNN(N, 0.5, sampler, tanh)
reset_state!(rnn)
err = check_jacobian(rnn; ε=1e-5)
@assert isfinite(err)
@assert err < 0.01  # Should be very small for correct bundle
println("✓ Jacobian verification works correctly")

println("\n" * "="^50)
println("All tests passed!")
println("="^50)
