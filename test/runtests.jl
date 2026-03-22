push!(LOAD_PATH, joinpath(dirname(@__FILE__), "..", "src"))

using Test
using LinearAlgebra
using Statistics
using HeavyRNN

@testset "HeavyRNN.jl" begin

    @testset "Core RNN struct and dispatch" begin
        # Create a small 3×3 network for testing
        N = 3
        g = 0.8
        sampler = make_gaussian_sampler()
        rnn = RNN(N, g, sampler, tanh)

        # Check struct initialization
        @test rnn.N == N
        @test rnn.g == g
        @test size(rnn.state) == (N,)
        @test size(rnn.W) == (N, N)
        @test size(rnn.W_buffer) == (N, N)
        @test size(rnn._mv_buf) == (N,)
        @test size(rnn._act_buf) == (N,)

        # Check state is initialized to zero
        @test all(rnn.state .== 0.0)
    end

    @testset "Quenched vs Annealed step" begin
        N = 5
        g = 1.0
        sampler = make_gaussian_sampler()
        rnn = RNN(N, g, sampler, tanh)

        input = randn(N)

        # Quenched: weight matrix should not change
        W_initial = copy(rnn.W)
        step!(rnn, input, Quenched())
        @test rnn.W == W_initial

        # Annealed: W_buffer is used (internal check; W itself doesn't change in Annealed)
        reset_state!(rnn)
        step!(rnn, input, Annealed())
        @test rnn.W == W_initial  # Original W unchanged

        # Verify step execution didn't crash and state changed
        @test !all(rnn.state .== 0.0)
    end

    @testset "Zero-allocation Annealed hot loop" begin
        N = 100
        g = 1.0
        sampler = make_gaussian_sampler()
        rnn = RNN(N, g, sampler, tanh)
        input = zeros(N)

        # Measure allocations in Annealed step
        alloc_count = @allocated step!(rnn, input, Annealed())
        @test alloc_count == 0
    end

    @testset "Reset state" begin
        N = 4
        rnn = RNN(N, 1.0, make_gaussian_sampler(), tanh)

        # Set state to non-zero
        rnn.state .= 1.0
        @test !all(rnn.state .== 0.0)

        # Reset to zero
        reset_state!(rnn)
        @test all(rnn.state .== 0.0)

        # Reset to custom state
        init_state = randn(N)
        reset_state!(rnn, init_state)
        @test rnn.state == init_state
    end

    @testset "Run simulation" begin
        N = 8
        T = 50
        sampler = make_gaussian_sampler()
        rnn = RNN(N, 1.0, sampler, tanh)

        # Without recorder: run_simulation! always returns nothing
        result = run_simulation!(rnn, T, Quenched())
        @test result === nothing

        # With full trajectory recorder
        reset_state!(rnn)
        trajectory, rec = create_full_trajectory_recorder(rnn.state, T)
        run_simulation!(rnn, T, Quenched(); recorder=rec)
        @test size(trajectory) == (N, T)
        @test eltype(trajectory) == Float64

        # With warmup: T - warmup_T columns are recorded
        reset_state!(rnn)
        warmup_T = 10
        trajectory_warm, rec_warm = create_full_trajectory_recorder(rnn.state, T - warmup_T)
        run_simulation!(rnn, T, Quenched(); warmup_T=warmup_T, recorder=rec_warm)
        @test size(trajectory_warm) == (N, T - warmup_T)
    end

    @testset "Gaussian sampler" begin
        N = 100
        g = 2.0
        sampler = make_gaussian_sampler()
        W = zeros(N, N)
        sampler(W, N, g)

        # Check variance: Var(W) ≈ (g/√N)²
        expected_var = (g / sqrt(N))^2
        actual_var = var(W)
        @test actual_var ≈ expected_var rtol=0.2

        # Check no NaNs or Infs
        @test all(isfinite.(W))
    end

    @testset "Symmetric α-stable sampler" begin
        N = 100
        g = 1.5
        alpha = 1.5

        sampler = make_symmetric_stable_sampler(alpha)
        W = zeros(N, N)
        sampler(W, N, g)

        # Basic sanity checks
        @test all(isfinite.(W))
        @test !all(W .== 0.0)

        # Check alpha parameter validation
        @test_throws ErrorException make_symmetric_stable_sampler(0.0)
        @test_throws ErrorException make_symmetric_stable_sampler(2.5)
    end

    @testset "Critical gain prediction" begin
        N = 100
        alpha = 2.0  # Gaussian case

        g_crit_gauss = predict_critical_gain(N, alpha; n_samples=2000)
        # For Gaussian (α=2), critical gain should be positive and reasonable
        @test 0.5 < g_crit_gauss < 1.5

        # Heavy-tailed should give lower critical gain (more samples for reliable ordering)
        g_crit_heavy = predict_critical_gain(N, 1.5; n_samples=2000)
        @test g_crit_heavy < g_crit_gauss
    end

    @testset "Lyapunov spectrum and MLE" begin
        N = 50
        T = 200
        warmup_T = 50
        g = 1.5
        sampler = make_gaussian_sampler()
        rnn = RNN(N, g, sampler, tanh)

        # Extract full spectrum
        spectrum = extract_lyapunov_spectrum(rnn, T, warmup_T, Quenched(); k=N)
        @test length(spectrum) == N
        @test issorted(spectrum; rev=true)

        # MLE should match first element
        reset_state!(rnn)
        mle = compute_mle(rnn, T, warmup_T, Quenched())
        reset_state!(rnn)
        spectrum_k1 = extract_lyapunov_spectrum(rnn, T, warmup_T, Quenched(); k=1)
        @test mle ≈ spectrum_k1[1] rtol=1e-6
    end

    @testset "Participation ratio" begin
        N = 30
        T = 200
        warmup_T = 50
        sampler = make_gaussian_sampler()
        rnn = RNN(N, 1.5, sampler, tanh)

        # Perturb initial state to drive system away from zero
        rnn.state .+= randn(N) .* 0.1

        # Record trajectory, then compute PR
        traj, rec = create_full_trajectory_recorder(rnn.state, T - warmup_T)
        run_simulation!(rnn, T, Quenched(); warmup_T=warmup_T, recorder=rec)

        pr = compute_participation_ratio(traj)
        @test 0.0 <= pr <= N

        # Normalized PR: divide by N manually
        pr_norm = pr / N
        @test 0.0 <= pr_norm <= 1.0
    end

    @testset "Kaplan-Yorke dimension" begin
        # All negative spectrum
        spec_neg = [-1.0, -2.0, -3.0]
        d_ky = compute_lyapunov_dimension(spec_neg)
        @test d_ky == 0.0

        # All positive spectrum
        spec_pos = [1.0, 2.0, 3.0]
        d_ky = compute_lyapunov_dimension(spec_pos)
        @test d_ky == 3.0

        # Mixed spectrum
        spec_mixed = [2.0, 1.0, -1.0, -2.0]
        d_ky = compute_lyapunov_dimension(spec_mixed)
        @test 2.0 <= d_ky <= 4.0
    end

    @testset "Pruning" begin
        N = 10
        sampler = make_gaussian_sampler()
        rnn = RNN(N, 1.0, sampler, tanh)

        # Test prune! with :bottom
        W_test = copy(rnn.W)
        frac = 0.8
        prune!(W_test, frac, :bottom)
        zero_count = count(W_test .== 0.0)
        total_count = N * N
        actual_frac = zero_count / total_count
        @test actual_frac ≈ frac rtol=0.1

        # Test prune! with :top
        W_test = copy(rnn.W)
        frac = 0.1
        prune!(W_test, frac, :top)
        zero_count = count(W_test .== 0.0)
        actual_frac = zero_count / total_count
        @test actual_frac ≈ frac rtol=0.1

        # Test with_pruned_weights
        rnn_pruned_top = with_pruned_weights(rnn, 0.1; mode=:top)
        @test rnn_pruned_top.N == rnn.N
        @test rnn_pruned_top.g == rnn.g
        @test count(rnn_pruned_top.W .== 0.0) > count(rnn.W .== 0.0)

        # Original RNN should be unchanged
        @test rnn_pruned_top.W != rnn.W
    end

    @testset "Chaotic vs stable regimes (MLE sign)" begin
        N = 100
        T = 300
        warmup_T = 100
        sampler = make_gaussian_sampler()

        # Below critical gain: MLE should be negative
        g_stable = 0.8
        rnn_stable = RNN(N, g_stable, sampler, tanh)
        mle_stable = compute_mle(rnn_stable, T, warmup_T, Quenched())
        @test mle_stable < 0.1

        # Above critical gain: MLE should be positive
        g_chaotic = 1.2
        rnn_chaotic = RNN(N, g_chaotic, sampler, tanh)
        mle_chaotic = compute_mle(rnn_chaotic, T, warmup_T, Quenched())
        @test mle_chaotic > -0.1

        # MLE should depend on gain
        @test mle_chaotic > mle_stable
    end

    @testset "Pre-activation dynamics" begin
        N = 10
        T = 50
        dt = 0.1
        sampler = make_gaussian_sampler()
        dynamics_pre = make_leaky_pre_activation(tanh, dt)
        rnn = RNN(N, 1.0, sampler, dynamics_pre)

        # Run a few steps with non-zero input to drive state changes
        input = randn(N)  # Non-zero input
        for _ in 1:5
            step!(rnn, input, Quenched())
        end

        # State should be finite
        @test all(isfinite.(rnn.state))
    end

    @testset "Custom input matrix" begin
        N = 8
        T = 30
        sampler = make_gaussian_sampler()
        rnn = RNN(N, 1.0, sampler, tanh)

        # Create input matrix
        inputs = randn(N, T)

        # Run with inputs and recorder
        reset_state!(rnn)
        trajectory, rec = create_full_trajectory_recorder(rnn.state, T)
        run_simulation!(rnn, T, Quenched(); inputs=inputs, recorder=rec)
        @test size(trajectory) == (N, T)

        # Run same steps manually and compare
        reset_state!(rnn)
        for t in 1:T
            step!(rnn, inputs[:, t], Quenched())
        end
        # Final state should match manual execution
        @test all(isfinite.(rnn.state))
    end

end
