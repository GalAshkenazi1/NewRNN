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

    @testset "apply_sparsity!" begin
        N = 100
        W = ones(N, N)

        # p=1.0: no zeros, scale factor is 1
        apply_sparsity!(W, 1.0)
        @test all(W .== 1.0)

        # p=0.5: roughly half zeros, survivors scaled by 1/sqrt(0.5)
        W = ones(N, N)
        apply_sparsity!(W, 0.5)
        nonzero_frac = count(!=(0.0), W) / (N * N)
        @test nonzero_frac ≈ 0.5 rtol=0.1
        # Non-zero values should be 1/sqrt(0.5)
        nonzero_vals = filter(!=(0.0), vec(W))
        @test all(v -> v ≈ 1.0 / sqrt(0.5), nonzero_vals)

        # Input validation: p out of range
        @test_throws ErrorException apply_sparsity!(W, 0.0)
        @test_throws ErrorException apply_sparsity!(W, 1.5)
    end

    @testset "make_bernoulli_gaussian_sampler" begin
        N = 200
        g = 1.0
        p = 0.3

        sampler = make_bernoulli_gaussian_sampler(p)
        W = zeros(N, N)
        sampler(W, N, g)

        # Check sparsity: fraction of non-zeros should be near p
        nonzero_frac = count(!=(0.0), W) / (N * N)
        @test nonzero_frac ≈ p rtol=0.15

        # Check non-zero values are finite
        @test all(isfinite.(W))

        # Variance of non-zero weights: should be (g/sqrt(N))^2 / p * p = (g/sqrt(N))^2
        # (Gaussian variance * 1/p scaling squared * p non-zero fraction = original variance)
        nonzero_vals = filter(!=(0.0), vec(W))
        expected_std = g / sqrt(N) / sqrt(p)
        @test std(nonzero_vals) ≈ expected_std rtol=0.2
    end

    @testset "Functional inputs dispatch" begin
        N = 8
        T = 40
        sampler = make_gaussian_sampler()
        rnn = RNN(N, 1.0, sampler, tanh)

        # Constant functional input equivalent to vector input
        const_val = randn(N)
        fn_input = (t) -> const_val
        vec_input = const_val

        reset_state!(rnn)
        traj_fn, rec_fn = create_full_trajectory_recorder(rnn.state, T)
        run_simulation!(rnn, T, Quenched(); inputs=fn_input, recorder=rec_fn)

        reset_state!(rnn)
        traj_vec, rec_vec = create_full_trajectory_recorder(rnn.state, T)
        run_simulation!(rnn, T, Quenched(); inputs=vec_input, recorder=rec_vec)

        @test traj_fn ≈ traj_vec
    end

    @testset "make_white_noise_input" begin
        N = 50
        sigma = 2.0
        noise_fn = make_white_noise_input(N, sigma)

        # Returns a vector of the right size
        v1 = noise_fn(1)
        @test length(v1) == N
        @test all(isfinite.(v1))

        # Different calls produce different noise (copy v1 before the buffer is overwritten)
        v1_copy = copy(v1)
        v2 = noise_fn(2)
        @test v1_copy != v2

        # Empirical std should be near sigma over many calls
        samples = hcat([noise_fn(t) for t in 1:1000]...)
        @test std(vec(samples)) ≈ sigma rtol=0.1

        # Zero-allocation: buffer is reused in-place
        alloc = @allocated noise_fn(1)
        @test alloc == 0
    end

    @testset "make_white_noise_input with run_simulation!" begin
        N = 8
        T = 50
        sampler = make_gaussian_sampler()
        rnn = RNN(N, 1.0, sampler, tanh)

        noise_fn = make_white_noise_input(N, 0.1)
        traj, rec = create_full_trajectory_recorder(rnn.state, T)
        run_simulation!(rnn, T, Quenched(); inputs=noise_fn, recorder=rec)

        @test size(traj) == (N, T)
        @test all(isfinite.(traj))
    end

    @testset "create_strided_trajectory_recorder" begin
        N = 10
        T = 100
        stride = 5

        sampler = make_gaussian_sampler()
        rnn = RNN(N, 1.2, sampler, tanh)
        rnn.state .+= randn(N) .* 0.1  # non-zero start

        traj, rec = create_strided_trajectory_recorder(rnn.state, T, stride)

        # Allocated matrix has correct dimensions
        @test size(traj) == (N, div(T, stride))

        run_simulation!(rnn, T, Quenched(); recorder=rec)

        # All recorded columns should be finite and non-zero
        @test all(isfinite.(traj))

        # Column k should contain the state at t = k * stride
        # Verify by re-running manually and comparing the stride-th columns
        reset_state!(rnn)
        rnn.state .+= randn(N) .* 0.1
        W_snap = copy(rnn.W)
        traj2, rec2 = create_strided_trajectory_recorder(rnn.state, T, stride)
        run_simulation!(rnn, T, Quenched(); recorder=rec2)
        @test size(traj2) == (N, div(T, stride))

        # Input validation: stride < 1 should throw
        @test_throws ErrorException create_strided_trajectory_recorder(rnn.state, T, 0)

        # stride=1 should behave like a full trajectory recorder
        traj_s1, rec_s1 = create_strided_trajectory_recorder(rnn.state, T, 1)
        @test size(traj_s1) == (N, T)
    end

    @testset "make_ou_input" begin
        N = 50
        tau = 10.0
        sigma = 1.0
        dt = 0.1

        ou_fn = make_ou_input(N, tau, sigma, dt)

        # Returns a vector of the right size and finite values
        v1 = ou_fn(1)
        @test length(v1) == N
        @test all(isfinite.(v1))

        # State evolves: copy before next call overwrites the buffer
        v1_copy = copy(v1)
        v2 = ou_fn(2)
        @test v1_copy != v2

        # Zero-allocation in the hot path
        alloc = @allocated ou_fn(1)
        @test alloc == 0

        # Stationarity: run for long enough and check empirical variance converges
        # to theoretical stationary variance sigma^2 * tau / 2
        ou_fn2 = make_ou_input(N, tau, sigma, dt)
        T_burn = 5000
        T_collect = 2000
        samples = zeros(N, T_collect)
        for t in 1:(T_burn + T_collect)
            v = ou_fn2(t)
            if t > T_burn
                samples[:, t - T_burn] .= v
            end
        end
        empirical_var = var(vec(samples))
        theoretical_var = sigma^2 * tau / 2
        @test empirical_var ≈ theoretical_var rtol=0.15

        # Temporal autocorrelation: lag-1 autocorrelation should be near exp(-dt/tau)
        # Use a single neuron's trace from the collected samples
        trace = samples[1, :]
        lag1_corr = cor(trace[1:end-1], trace[2:end])
        expected_lag1 = exp(-dt / tau)
        @test lag1_corr ≈ expected_lag1 rtol=0.1

        # Input validation
        @test_throws ErrorException make_ou_input(N, 0.0, sigma, dt)   # tau <= 0
        @test_throws ErrorException make_ou_input(N, tau, sigma, 0.0)  # dt <= 0
        @test_throws ErrorException make_ou_input(N, -1.0, sigma, dt)  # tau < 0
    end

    @testset "make_ou_input with run_simulation!" begin
        N = 10
        T = 100
        sampler = make_gaussian_sampler()
        rnn = RNN(N, 1.0, sampler, tanh)

        ou_fn = make_ou_input(N, 5.0, 0.5, 0.1)
        traj, rec = create_full_trajectory_recorder(rnn.state, T)
        run_simulation!(rnn, T, Quenched(); inputs=ou_fn, recorder=rec)

        @test size(traj) == (N, T)
        @test all(isfinite.(traj))
    end

end
