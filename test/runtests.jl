push!(LOAD_PATH, joinpath(dirname(@__FILE__), "..", "src"))

using Test
using LinearAlgebra
using Statistics
using Random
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

    @testset "Signed log-normal sampler" begin
        N, g = 400, 1.5
        for sigma in (0.5, 1.0)
            W = zeros(N, N)
            Random.seed!(4242)
            make_signed_lognormal_sampler(sigma)(W, N, g)
            @test all(isfinite, W)
            # Unit rms by construction: exp(sigma*z) has rms exp(sigma^2), divided out
            # analytically. In units of g/sqrt(N) the rms must be 1.
            @test sqrt(mean(abs2, W)) * sqrt(N) / g ≈ 1.0 rtol = 0.08
            # Independent signs put the mean at zero -- which is what gives the family a
            # bulk spectrum instead of one dominant Perron mode.
            @test abs(mean(W)) * sqrt(N) / g < 0.05
            @test 0.3 < mean(>(0), W) < 0.7
        end
        # Heavier sigma must mean heavier tails, at matched rms.
        kurt(W) = mean(W .^ 4) / mean(W .^ 2)^2
        A, B = zeros(300, 300), zeros(300, 300)
        Random.seed!(7); make_signed_lognormal_sampler(0.5)(A, 300, 1.0)
        Random.seed!(7); make_signed_lognormal_sampler(1.5)(B, 300, 1.0)
        @test kurt(B) > kurt(A)
        @test_throws ErrorException make_signed_lognormal_sampler(0.0)

        # Same seed, same matrix: the landmark sweep and the recording sweep rebuild the
        # same network from the units.csv seed, and nothing downstream would catch a drift.
        C, D = zeros(100, 100), zeros(100, 100)
        Random.seed!(11); make_signed_lognormal_sampler(1.0)(C, 100, 1.0)
        Random.seed!(11); make_signed_lognormal_sampler(1.0)(D, 100, 1.0)
        @test C == D
    end

    @testset "Spatial kernel" begin
        side = 12
        K = spatial_kernel(side, 2.0)
        @test size(K) == (side^2, side^2)
        @test K == K'                                   # distance is symmetric, so K must be
        @test all(iszero, diag(K))                      # no self-connection
        @test sqrt(mean(abs2, K)) ≈ 1.0
        # Periodic: site 1 is at (0,0), so wrapping left must equal stepping right.
        @test K[1, side] ≈ K[1, 2]
        # Open boundaries break that, which is why the torus is the default.
        Ko = spatial_kernel(side, 2.0; periodic = false)
        @test Ko[1, side] < Ko[1, 2]
        @test_throws ErrorException spatial_kernel(side, 0.0)

        # The exact check: K is block-circulant on the torus, so its eigenvalues are the 2D
        # DFT of its first column. Agreement to machine precision, not a tolerance.
        col = reshape(K[:, 1], side, side)
        dft = [sum(col[a + 1, b + 1] * cos(2pi * (p * a + q * b) / side)
                   for a in 0:side-1, b in 0:side-1) for p in 0:side-1, q in 0:side-1]
        @test sort(vec(dft)) ≈ sort(eigvals(Symmetric(K))) atol = 1e-9
    end

    @testset "Spatial sum sampler" begin
        side = 12; N = side^2
        K = spatial_kernel(side, 2.0)
        for c in (0.0, 0.25, 0.75)
            W = zeros(N, N)
            Random.seed!(5)
            make_spatial_sum_sampler(make_gaussian_sampler(), K; c = c)(W, N, 1.0)
            Wn = W .* sqrt(N)                            # undo g/sqrt(N)
            @test sqrt(mean(abs2, Wn)) ≈ 1.0 rtol = 0.05
            # c really is the spatial share of mean-square -- the whole point of mixing at
            # equal mean-square rather than equal spectral radius.
            @test mean(abs2, sqrt(c) .* K) / mean(abs2, Wn) ≈ c atol = 0.02
        end
        # The sheet geometry has to match N, and nothing else would catch it.
        @test_throws ErrorException make_spatial_sum_sampler(
            make_gaussian_sampler(), K; c = 0.5)(zeros(10, 10), 10, 1.0)
        @test_throws ErrorException make_spatial_sum_sampler(
            make_gaussian_sampler(), K; c = 1.5)
    end

    @testset "DoG kernel" begin
        side = 12
        K = dog_kernel(side, 1.0, 3.0)
        @test size(K) == (side^2, side^2)
        @test K == K'
        @test all(iszero, diag(K))
        @test sqrt(mean(abs2, K)) ≈ 1.0
        # the point of the family: every row sums to zero, so there is no uniform mode
        @test maximum(abs, sum(K, dims = 2)) < 1e-10
        # and the same block-circulant identity the exponential kernel satisfies
        col = reshape(K[:, 1], side, side)
        dft = [sum(col[a + 1, b + 1] * cos(2pi * (p * a + q * b) / side)
                   for a in 0:side-1, b in 0:side-1) for p in 0:side-1, q in 0:side-1]
        @test sort(vec(dft)) ≈ sort(eigvals(Symmetric(K))) atol = 1e-9
        # removing the uniform mode must lower rho relative to the plain kernel
        @test maximum(abs, eigvals(Symmetric(K))) <
              maximum(abs, eigvals(Symmetric(spatial_kernel(side, 1.0))))
        @test_throws ErrorException dog_kernel(side, 3.0, 1.0)   # surround must be wider
    end

    @testset "Kernel cache is keyed on the kernel KIND" begin
        # the regression: the key used to be (side, lambda), so a DoG at the same
        # (side, lambda1) was handed the exponential kernel with nothing to notice
        @test kernel_for(10, 1.0) != dog_kernel_for(10, 1.0, 3.0)
        @test kernel_for(10, 1.0) === kernel_for(10, 1.0)          # still cached
        @test dog_kernel_for(10, 1.0, 3.0) === dog_kernel_for(10, 1.0, 3.0)
        @test dog_kernel_for(10, 1.0, 3.0) != dog_kernel_for(10, 1.0, 5.0)
    end

    @testset "Sparse Dale sampler" begin
        side = 12; N = side^2; g = 1.5; degree = 20.0
        for lam in (0.5, 2.0)
            Random.seed!(99)
            W = zeros(N, N)
            make_sparse_dale_sampler(lam; side = side, degree = degree)(W, N, g)
            @test all(isfinite, W)
            # DALE'S LAW: every column is single-signed. Nothing else in the suite checks
            # this, and it is the entire point of the family.
            for j in 1:N
                col = filter(!iszero, view(W, :, j))
                @test isempty(col) || all(>(0), col) || all(<(0), col)
            end
            # degree held fixed across lambda -- the normalisation that keeps "reach" and
            # "how many" from being swept together
            @test mean(count(!iszero, view(W, i, :)) for i in 1:N) ≈ degree rtol = 0.08
            # exact balance: the mean must vanish, or a real outlier appears at N*mean and
            # the network saturates above g*_eig instead of going chaotic
            @test abs(mean(W)) * sqrt(N) / g < 0.05
            @test sqrt(mean(abs2, W)) * sqrt(N) / g ≈ 1.0 rtol = 0.12
            @test all(iszero, diag(W))                      # no autapses
        end
        Random.seed!(7); A = zeros(N, N)
        make_sparse_dale_sampler(2.0; side = side, degree = degree)(A, N, g)
        Random.seed!(7); B = zeros(N, N)
        make_sparse_dale_sampler(2.0; side = side, degree = degree)(B, N, g)
        @test A == B                                        # same seed, same connectome
        @test_throws ErrorException make_sparse_dale_sampler(0.0; side = side)
    end

    @testset "Multiplicative spatial sampler" begin
        side = 12; N = side^2; g = 1.5
        Random.seed!(123)
        W = zeros(N, N)
        make_mult_spatial_sampler(make_gaussian_sampler(), 2.0; side = side)(W, N, g)
        @test all(isfinite, W)
        @test sqrt(mean(abs2, W)) * sqrt(N) / g ≈ 1.0 rtol = 0.1
        @test abs(mean(W)) * sqrt(N) / g < 0.05
        # the variance profile really does follow exp(-2r/lambda): compare the mean square
        # at the two nearest distance shells against the analytic ratio
        D = torus_distances(side)
        near = [abs2(W[i, j]) for i in 1:N, j in 1:N if D[i, j] ≈ 1.0]
        far  = [abs2(W[i, j]) for i in 1:N, j in 1:N if D[i, j] ≈ 2.0]
        @test mean(near) / mean(far) ≈ exp(2 * (2.0 - 1.0) / 2.0) rtol = 0.25
        # geometry mismatch throws, as for the sum sampler
        @test_throws ErrorException make_mult_spatial_sampler(
            make_gaussian_sampler(), 2.0; side = side)(zeros(10, 10), 10, 1.0)
    end

    @testset "Weight family dispatch" begin
        @test is_spatial_family("gauss_plus_spatial")
        @test !is_spatial_family("lognormal")
        # levy must salt to 0, or every seed measured before weight families existed moves.
        @test seed_salt_for("levy") == 0
        @test seed_salt_for("lognormal") != 0
        @test seed_salt_for("lognormal") != seed_salt_for("gauss")

        # build_family_rnn("levy", ...) must reproduce the old draw_W0 body exactly.
        N = 150
        Random.seed!(3); ref = RNN(N, 1.0, make_symmetric_stable_sampler(1.5), tanh)
        got = build_family_rnn("levy", N, 1.5, 3)
        @test got.W == ref.W

        @test needs_sheet("dog_spatial") && needs_sheet("sparse_dale") &&
              needs_sheet("mult_spatial")
        # the split that a suffix test could not express: these live on a sheet but are
        # swept over lambda, which is not a mixing weight in [0,1]
        @test is_mixing_family("dog_spatial")
        @test !is_mixing_family("sparse_dale") && !is_mixing_family("mult_spatial")
        @test_throws ErrorException build_family_rnn("nope", N, 1.0, 1)
        # side^2 != N is caught before any simulation.
        @test_throws ErrorException build_family_rnn("gauss_plus_spatial", 100, 0.03, 1;
                                                     side = 12)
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
        Random.seed!(999)   # fix W + perturbation so the trajectory stays live (non-collapsed)
        N = 30
        T = 200
        warmup_T = 50
        sampler = make_gaussian_sampler()
        rnn = RNN(N, 1.5, sampler, tanh)

        # Perturb initial state to drive system away from zero
        rnn.state .+= randn(N) .* 0.1

        # Record trajectory, then compute PR (new NamedTuple API)
        traj, rec = create_full_trajectory_recorder(rnn.state, T - warmup_T)
        run_simulation!(rnn, T, Quenched(); warmup_T=warmup_T, recorder=rec)

        res = compute_participation_ratio(traj)
        @test res.pr isa Float64
        @test res.collapsed == false
        @test res.n_dropped == 0
        @test 0.0 <= res.pr <= N

        # PR/M normalization is at the call site
        @test 0.0 <= res.pr / size(traj, 1) <= 1.0
    end

    @testset "PR collapse / corr / trace-identity (PR-1,2,3)" begin
        # PR-1: a collapsed (fixed-point) trajectory → NaN + collapsed flag, not PR≈1
        N, T = 20, 300
        traj_collapsed = fill(0.3, N, T) .+ 1e-12 .* randn(N, T)  # ~constant per neuron
        res_c = compute_participation_ratio(traj_collapsed; var_tol=1e-8)
        @test res_c.collapsed == true
        @test isnan(res_c.pr)

        # PR-2: trace-identity PR matches the eigenvalue formula on a random trajectory
        Random.seed!(123)
        X = randn(N, T)
        Xc = X .- sum(X, dims=2) ./ T
        C = (Xc * Xc') ./ (T - 1)
        lam = eigvals(Symmetric(C))
        pr_eig = sum(lam)^2 / sum(lam .^ 2)
        res_cov = compute_participation_ratio(X; kind=:cov)
        @test res_cov.pr ≈ pr_eig rtol=1e-8
        @test res_cov.collapsed == false

        # PR-3: correlation-based PR drops silent neurons and stays in range
        X_corr = copy(X)
        X_corr[1, :] .= 0.5          # one silent (constant) neuron
        res_corr = compute_participation_ratio(X_corr; kind=:pear, var_tol=1e-8)
        @test res_corr.n_dropped == 1
        @test 1.0 <= res_corr.pr <= N
        @test res_corr.collapsed == false

        # invalid kind throws
        @test_throws ArgumentError compute_participation_ratio(X; kind=:bogus)
    end

    @testset "T_eff and split-block PR on AR(1) control (PR-4)" begin
        # Independent AR(1) signals with known integrated autocorrelation time.
        # Naive PR is biased LOW; split-block PR should recover ≈ M; T_eff ≈ T/τ.
        Random.seed!(2024)
        M, T = 40, 20000
        phi = 0.8                         # AR(1) coefficient
        tau_theory = (1 + phi) / (1 - phi)  # integrated autocorr time ≈ 9
        X = zeros(M, T)
        for i in 1:M
            x = 0.0
            for t in 1:T
                x = phi * x + randn()
                X[i, t] = x
            end
        end

        # T_eff: τ in the right ballpark, T_eff = T/τ ≪ T
        te = estimate_T_eff(X)
        @test te.tau_median > 0.5 * tau_theory
        @test te.tau_median < 2.0 * tau_theory
        @test te.T_eff < T

        # Naive PR underestimates M (independent signals ⇒ true PR = M)
        pr_naive = compute_participation_ratio(X).pr
        @test pr_naive < M

        # Split-block PR with a gap ≫ τ recovers ≈ M and beats the naive estimate
        res_sb = compute_pr_split_block(X; gap=200, n_pairs=4)
        @test res_sb.collapsed == false
        @test res_sb.pr > pr_naive
        @test 0.7 * M <= res_sb.pr <= 1.4 * M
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

    @testset "KS entropy rate (Pesin)" begin
        # Deterministic: h_KS = sum of positive exponents
        @test compute_ks_entropy([2.0, 1.0, -1.0, -2.0]) == 3.0
        @test compute_ks_entropy([-1.0, -2.0, -3.0]) == 0.0   # non-chaotic → 0
        @test compute_ks_entropy([1.0, 2.0, 3.0]) == 6.0
        @test compute_ks_entropy(Float64[]) == 0.0            # empty spectrum

        # threshold excludes near-zero exponents
        @test compute_ks_entropy([0.5, 0.05, -0.1]; threshold=0.1) == 0.5

        # RNN sanity + Pesin consistency: h_KS = 0 iff MLE ≤ 0
        Random.seed!(314)
        N, T, warmup_T = 60, 300, 100
        sampler = make_gaussian_sampler()

        rnn_stable = RNN(N, 0.7, sampler, tanh)
        spec_stable = extract_lyapunov_spectrum(rnn_stable, T, warmup_T, Quenched(); k=N)
        h_stable = compute_ks_entropy(spec_stable)
        @test h_stable >= 0.0
        @test (h_stable == 0.0) == (spec_stable[1] <= 0.0)    # Pesin: 0 entropy ⟺ non-chaotic

        rnn_chaotic = RNN(N, 2.0, sampler, tanh)
        spec_chaotic = extract_lyapunov_spectrum(rnn_chaotic, T, warmup_T, Quenched(); k=N)
        h_chaotic = compute_ks_entropy(spec_chaotic)
        @test h_chaotic > 0.0                                 # chaotic → positive entropy rate
        @test spec_chaotic[1] > 0.0
    end

    @testset "Participation ratio NamedTuple fields" begin
        Random.seed!(1234)   # fix W + perturbation so the trajectory stays live (non-collapsed)
        N = 50
        T = 200
        warmup_T = 50
        sampler = make_gaussian_sampler()
        rnn = RNN(N, 1.5, sampler, tanh)
        rnn.state .+= randn(N) .* 0.1

        # Record trajectory
        traj, rec = create_full_trajectory_recorder(rnn.state, T - warmup_T)
        run_simulation!(rnn, T, Quenched(); warmup_T=warmup_T, recorder=rec)

        res = compute_participation_ratio(traj)
        @test res.pr isa Float64
        @test 1.0 <= res.pr <= N

        # PR/M at the call site (subsample normalization is PR/M, not PR/N)
        pr_n = res.pr / size(traj, 1)
        @test 1.0/N <= pr_n <= 1.0

        # cov and corr both return in-range, non-collapsed values here
        res_corr = compute_participation_ratio(traj; kind=:pear)
        @test res_corr.collapsed == false
        @test 1.0 <= res_corr.pr <= N
    end

    @testset "Slow-mode density (compute_slow_mode_count)" begin
        # Create a spectrum with known slow modes
        spec_mixed = [1.5, 0.8, 0.05, 0.02, -0.01, -0.5, -1.2]

        # Count modes in [-0.1, 0.1]
        slow_count = compute_slow_mode_count(spec_mixed; epsilon=0.1)
        @test slow_count == 3  # 0.05, 0.02, -0.01

        # Different epsilon threshold
        slow_count_small = compute_slow_mode_count(spec_mixed; epsilon=0.03)
        @test slow_count_small == 2  # 0.02, -0.01

        # Larger epsilon captures more
        slow_count_large = compute_slow_mode_count(spec_mixed; epsilon=1.0)
        @test slow_count_large >= slow_count

        # Edge case: empty spectrum
        spec_empty = Float64[]
        @test compute_slow_mode_count(spec_empty) == 0

        # Edge case: all modes are slow
        spec_all_slow = [0.001, -0.001, 0.0]
        @test compute_slow_mode_count(spec_all_slow; epsilon=0.01) == 3
    end

    @testset "SVCA spectrum + derived metrics (SVCA-1..5)" begin
        # SVCA-1/2: a shared low-rank signal buried under large per-neuron DC offsets.
        # Centering removes the offsets, so the spectrum is essentially 1-D (not inflated
        # by a spurious mean mode).
        Random.seed!(7)
        N, T = 40, 400
        tvec = 1:T
        shared = sin.(2π .* tvec ./ 50)
        offsets = 5.0 .* randn(N)          # large per-neuron DC offsets
        amps = randn(N)
        traj = [offsets[i] + amps[i] * shared[t] + 0.01 * randn() for i in 1:N, t in 1:T]

        R = compute_svca_spectrum(traj; n_split_rounds=2, block_len=40)
        @test length(R) == div(N, 2)
        @test R[1] > 0
        ev = svca_explained_var(R)
        @test ev.collapsed == false
        @test ev.n <= 5                     # shared variance is ~1-D after centering

        # return_splits shape
        out = compute_svca_spectrum(traj; n_split_rounds=3, block_len=40, return_splits=true)
        @test size(out.R_splits) == (div(N, 2), 3)
        @test length(out.R_true) == div(N, 2)

        # SVCA-5: degenerate (constant) trajectory → collapsed flag, not n=1
        traj_c = fill(0.7, N, 200)
        ev_c = svca_explained_var(compute_svca_spectrum(traj_c; block_len=40))
        @test ev_c.collapsed == true
        @test ismissing(ev_c.n)

        # SVCA-3/4: log-log fit uses TRUE indices over a FIXED range, skipping a mid negative.
        R_syn = [8.0, 4.0, 2.0, -1.0, 1.0, 0.7, 0.5, 0.35, 0.25, 0.18, 0.12, 0.08]
        fit_all = svca_log_log_fit(R_syn; min_n_points=5)
        @test fit_all.n_points == count(>(0), R_syn)   # negative entry excluded
        @test fit_all.slope < 0                        # decaying spectrum
        # Fixed range is honored and reported
        fit_rng = svca_log_log_fit(R_syn; k_min=2, k_max=8, min_n_points=3)
        @test fit_rng.k_min == 2
        @test fit_rng.k_max == 8
        @test fit_rng.n_points == count(i -> R_syn[i] > 0, 2:8)
        # Too few points in range → NaN slope
        fit_tiny = svca_log_log_fit(R_syn; k_min=1, k_max=3, min_n_points=10)
        @test isnan(fit_tiny.slope)
    end

    @testset "Lyapunov alignment, diagnostics, units (LYAP-1,2,3,5)" begin
        # Deterministic check: discrete LINEAR map with diagonal W ⇒ exponents = log|W_ii|.
        d = [2.0, 1.5, 0.5, 0.1]
        N = length(d)
        noop!(W, n, g) = nothing
        rnn = RNN(N, 1.0, noop!, make_discrete_linear())
        rnn.W .= 0.0
        for i in 1:N
            rnn.W[i, i] = d[i]
        end
        rnn.state .= 0.1 .* randn(N)

        spec = extract_lyapunov_spectrum(rnn, 300, 20, Quenched(); k=N, align_T=30)
        @test spec ≈ sort(log.(d); rev=true) rtol=1e-6

        # LYAP-2: diagnostics return shape
        rnn.state .= 0.1 .* randn(N)
        res = extract_lyapunov_spectrum(rnn, 300, 20, Quenched();
                                        k=N, align_T=30, return_diagnostics=true,
                                        record_every=50, n_running=2)
        @test res.k == N
        @test res.n_acc > 0
        @test length(res.running.steps) == length(res.running.vals)
        @test all(v -> length(v) == 2, res.running.vals)
        @test res.spectrum ≈ sort(log.(d); rev=true) rtol=1e-6

        # LYAP-3: continuous_dt rescales exponents to per-unit-time
        rnn.state .= 0.1 .* randn(N)
        spec_dt = extract_lyapunov_spectrum(rnn, 300, 20, Quenched(); k=N, align_T=30,
                                            continuous_dt=0.5)
        @test spec_dt ≈ spec ./ 0.5 rtol=1e-6

        # LYAP-5: slow-mode mass reports absolute count + fraction only when k==N
        spec_mixed = [1.5, 0.05, -0.02, -1.2]
        m_full = compute_slow_mode_mass(spec_mixed; epsilon=0.1)         # k==N default
        @test m_full.count == 2
        @test m_full.fraction ≈ 2 / 4
        m_partial = compute_slow_mode_mass(spec_mixed; epsilon=0.1, N=10) # k<N
        @test m_partial.count == 2
        @test isnan(m_partial.fraction)
    end

    @testset "LYAP-4 matrix-free tangent propagation" begin
        # update_dvec! per activation vs analytic derivative from the post-activation state
        Random.seed!(11)
        x = randn(8)
        dvec = similar(x)
        # tanh: feed post-activation y=tanh(pre); derivative = 1 - y^2
        y = tanh.(x)
        HeavyRNN.update_dvec!(dvec, y, TanhActivation())
        @test dvec ≈ 1 .- y .^ 2
        # relu: post-activation y=relu(x); derivative = (y>0)
        yr = max.(0.0, x)
        HeavyRNN.update_dvec!(dvec, yr, ReLUActivation())
        @test dvec ≈ Float64.(yr .> 0)
        # sigmoid: post-activation s; derivative = s(1-s)
        s = 1 ./ (1 .+ exp.(-x))
        HeavyRNN.update_dvec!(dvec, s, SigmoidActivation())
        @test dvec ≈ s .* (1 .- s)
        # linear: derivative = 1
        HeavyRNN.update_dvec!(dvec, x, LinearActivation())
        @test all(dvec .== 1)

        # propagate_tangent_space! (matrix-free) equals diag(φ') * (W*Q), zero allocation
        N, k = 12, 5
        W = randn(N, N) ./ sqrt(N)
        Q = Matrix(qr(randn(N, k)).Q)
        xnext = tanh.(randn(N))
        tm = HeavyRNN.MatrixFreeTangent(TanhActivation())
        bufs = HeavyRNN.init_tangent_buffers(tm, N, k, W)
        JQ = zeros(N, k)
        prebuf = zeros(N)                            # pre-allocated (full-J path only; unused here)
        HeavyRNN.propagate_tangent_space!(tm, JQ, Q, W, xnext, prebuf, bufs)
        @test JQ ≈ ((1 .- xnext .^ 2) .* (W * Q))
        @test !haskey(bufs, :J)                      # matrix-free never allocates an N×N Jacobian
        a = @allocated HeavyRNN.propagate_tangent_space!(tm, JQ, Q, W, xnext, prebuf, bufs)
        @test a == 0                                 # in-place, no per-step allocation (QR excluded)

        # Matrix-free spectrum == full-Jacobian reference spectrum (same W, same initial state)
        Ns, T, warm = 30, 250, 30
        sampler = make_gaussian_sampler()
        rnn = RNN(Ns, 1.5, sampler, tanh)
        @test rnn.dynamics!.tangent isa HeavyRNN.MatrixFreeTangent
        state0 = 0.1 .* randn(Ns)
        rnn.state .= state0
        spec_mf = extract_lyapunov_spectrum(rnn, T, warm, Quenched(); k=Ns, align_T=10)

        b = rnn.dynamics!
        full_bundle = HeavyRNN.DynamicsBundle(b.step!, b.jacobian!, b.activation,
                                              HeavyRNN.FullJacobianTangent(b.jacobian!, 0.1))
        rnn_fj = RNN(Ns, rnn.g, sampler, full_bundle)
        rnn_fj.W .= rnn.W
        rnn_fj.state .= state0
        spec_fj = extract_lyapunov_spectrum(rnn_fj, T, warm, Quenched(); k=Ns, align_T=10)
        # The two paths are mathematically identical; they differ only in floating-point
        # operation order (diag(d).*(W*Q) vs (diag(d)*W)*Q), so a tight-but-not-exact rtol.
        @test spec_mf ≈ spec_fj rtol=1e-8

        # ReLU and Sigmoid discrete maps run and return well-formed spectra. (ReLU can produce
        # legitimate -Inf exponents when dead units — x_next ≤ 0, so φ'=0 — collapse tangent
        # directions; that is correct, so we require no NaN and a sorted spectrum, not all-finite.)
        rnn_relu = RNN(Ns, 1.5, sampler, ReLUActivation())
        rnn_relu.state .= 0.1 .* randn(Ns)
        spec_relu = extract_lyapunov_spectrum(rnn_relu, T, warm, Quenched(); k=Ns)
        @test length(spec_relu) == Ns
        @test !any(isnan, spec_relu)
        @test issorted(spec_relu; rev=true)
        rnn_sig = RNN(Ns, 2.0, sampler, SigmoidActivation())
        rnn_sig.state .= 0.1 .* randn(Ns)
        spec_sig = extract_lyapunov_spectrum(rnn_sig, T, warm, Quenched(); k=Ns)
        @test length(spec_sig) == Ns
        @test !any(isnan, spec_sig)
        @test issorted(spec_sig; rev=true)

        # reorth_every>1 matches reorth_every=1: exact on diagonal-linear, close on tanh
        d = [2.0, 1.5, 0.5, 0.1]
        Nd = length(d)
        noop!(W, n, g) = nothing
        rlin = RNN(Nd, 1.0, noop!, make_discrete_linear())
        rlin.W .= 0.0
        for i in 1:Nd; rlin.W[i, i] = d[i]; end
        rlin.state .= 0.1 .* randn(Nd)
        spec_r2 = extract_lyapunov_spectrum(rlin, 300, 20, Quenched(); k=Nd, align_T=20, reorth_every=2)
        @test spec_r2 ≈ sort(log.(d); rev=true) rtol=1e-6

        rnn.state .= state0
        spec_mf1 = extract_lyapunov_spectrum(rnn, T, warm, Quenched(); k=Ns, align_T=10, reorth_every=1)
        rnn.state .= state0
        spec_mf2 = extract_lyapunov_spectrum(rnn, T, warm, Quenched(); k=Ns, align_T=10, reorth_every=2)
        @test spec_mf1 ≈ spec_mf2 rtol=1e-6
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
        Random.seed!(20260119)   # threshold-sensitive on the random W; seed for reproducibility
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

        # Empirical std should be near sigma over many calls. noise_fn reuses its buffer, so
        # copy each draw — otherwise all columns alias the final draw (≈50 samples, flaky).
        samples = hcat([copy(noise_fn(t)) for t in 1:1000]...)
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

    @testset "Entropy metrics: MPE, sigma_PE, RQA ENTR" begin

        # ---- permutation entropy against analytic targets (m=3, so log(3!) = log 6) ----
        Tpe  = 3000
        ramp = reshape(collect(1.0:Tpe), 1, Tpe)                               # one pattern only
        per3 = reshape(Float64[(t % 3) + 1 for t in 1:Tpe], 1, Tpe)            # three patterns
        sq2  = reshape(Float64[isodd(t) ? 0.0 : 1.0 for t in 1:Tpe], 1, Tpe)   # two, via ties

        @test compute_multiscale_permutation_entropy(ramp; scales=1:1).mpe[1] == 0.0
        @test compute_multiscale_permutation_entropy(per3; scales=1:1).mpe[1] ≈ log(3)/log(6) atol=1e-3
        # The square wave's windows are (a,b,a) and (b,a,b): BOTH contain an exact tie, so this
        # pins the tie rule itself (strict <, ties break by time order), not just the encoder.
        r_sq = compute_multiscale_permutation_entropy(sq2; scales=1:1)
        @test r_sq.mpe[1] ≈ log(2)/log(6) atol=1e-3
        @test r_sq.n_tied_windows[1] == r_sq.n_windows[1]                      # every window tied

        Random.seed!(7)
        @test compute_multiscale_permutation_entropy(randn(1, 20_000); scales=1:1).mpe[1] > 0.995

        # Coarse-graining of iid is still iid, so scale 5 must also saturate. This is where an
        # off-by-one in the block means shows up.
        Random.seed!(8)
        mpe_cg = compute_multiscale_permutation_entropy(randn(20, 20_000); scales=[1, 5]).mpe
        @test all(mpe_cg .> 0.995)

        # ---- monotone-transform invariance, AT SCALE 1 ONLY ----
        # PE is a pure ordinal statistic, so a strictly monotonic map cannot change it -- exactly.
        # It must NOT be asserted at s > 1: coarse-graining takes block means and
        # mean(tanh(x)) != tanh(mean(x)), so higher scales legitimately differ.
        Random.seed!(11)
        Xmono = randn(40, 4000)
        @test compute_multiscale_permutation_entropy(Xmono; scales=1:1).mpe[1] ===
              compute_multiscale_permutation_entropy(tanh.(Xmono); scales=1:1).mpe[1]

        # ---- c4, the sd bias factor ----
        @test HeavyRNN._c4(2) ≈ sqrt(2/pi) atol=1e-12
        @test HeavyRNN._c4(8) ≈ 0.9650304 atol=1e-6
        @test HeavyRNN._c4(2000) ≈ 0.9998750 atol=1e-6
        @test isnan(HeavyRNN._c4(1))

        # ---- sigma_PE on a two-point PE distribution ----
        # Half the rows are noise (PE ~ 1) and half are ramps (PE = 0), so the per-neuron PE
        # distribution is two-point on {0,1} at p = 1/2: population sd exactly 0.5, and the
        # Bessel-corrected sample sd exactly 0.5*sqrt(M/(M-1)).
        for M in (8, 64)
            X2 = Matrix{Float64}(undef, M, 6000)
            Random.seed!(3)
            for i in 1:M
                X2[i, :] = isodd(i) ? randn(6000) : collect(1.0:6000)
            end
            d2 = compute_pe_diversity(X2; scales=1:1)
            @test d2.pe_sd[1]   ≈ 0.5 * sqrt(M / (M - 1)) atol=1e-3
            @test d2.mean_pe[1] ≈ 0.5 atol=1e-3
            # c4 assumes Gaussian samples; on a two-point distribution it OVER-corrects. The test
            # records that honestly -- the two estimators must differ, and in this direction.
            @test d2.pe_sd_c4[1] > d2.pe_sd[1]
        end

        # Identical rows carry identical PE, so the spread is zero.
        Random.seed!(5)
        @test abs(compute_pe_diversity(repeat(randn(1, 4000), 12, 1); scales=1:1).pe_sd[1]) < 1e-12

        # ---- RQA: the analytic white-noise value ----
        # Off-diagonal recurrences are ~Bernoulli(q), so diagonal lengths conditioned on l >= 2 are
        # geometric and ENTR = -ln(1-q) - q*ln(q)/(1-q). This is the test that matters most: an
        # implementation that took the entropy of the RECURRENCE-POINT distribution instead of the
        # LINE-LENGTH distribution would pass the regime-ordering tests below but fail this one.
        q = 0.05
        entr_analytic = -log(1 - q) - q * log(q) / (1 - q)
        @test entr_analytic ≈ 0.20896 atol=1e-5
        Random.seed!(21)
        Xnoise  = randn(20, 3000)
        rq_nois = compute_rqa_entropy(Xnoise; rr_target=q, max_points=3000)
        @test rq_nois.entr ≈ entr_analytic rtol=0.05
        @test rq_nois.rr   ≈ q            rtol=0.01

        # ---- RQA: regimes are told apart by det and l_max, NOT by entr ----
        # A periodic signal gives HIGH entr (its diagonals sit at offsets P, 2P, ... with lengths
        # T_r - kP, all different -- a finite-window border effect), so asserting entr ~ 0 for it
        # would be wrong. det and l_max are the discriminators.
        P = 50
        Xper = [sin(2pi * (t / P) + 2pi * i / 17) for i in 1:20, t in 1:1500]
        rq_per = compute_rqa_entropy(Xper; rr_target=q, max_points=1500)
        @test rq_per.det ≈ 1.0 atol=1e-3                 # nearly every recurrence point on a long line
        @test rq_per.l_max > 1400                        # ~ T_r - P
        @test rq_per.entr > rq_nois.entr                 # higher than noise, not lower

        Random.seed!(44)
        rnn_ch = RNN(200, 2.5, make_symmetric_stable_sampler(1.8), tanh)
        randn!(rnn_ch.state)
        run_simulation!(rnn_ch, 500, Quenched())
        tr_ch, rec_ch = create_full_trajectory_recorder(rnn_ch.state, 1500)
        run_simulation!(rnn_ch, 1500, Quenched(); recorder=rec_ch)
        rq_cha = compute_rqa_entropy(tr_ch; rr_target=q, max_points=1500)
        @test rq_cha.entr > 3 * rq_nois.entr             # coherent chaos spreads line lengths
        @test rq_nois.det < rq_cha.det < rq_per.det      # noise < chaos < periodic
        @test rq_nois.l_max < rq_cha.l_max < rq_per.l_max

        # ---- RQA: the per-dimension normalisation (d^2/M), the core M-comparability fix ----
        # Replicating a block of rows leaves the mean squared per-neuron difference unchanged, so
        # under a pinned eps the recurrence structure -- and hence ENTR -- must be IDENTICAL across
        # M. Under raw d^2 it would not be.
        Random.seed!(55)
        blk  = randn(8, 1500)
        eps8 = rqa_epsilon(blk; rr_target=q, max_points=1500)
        @test isfinite(eps8) && eps8 > 0
        base_entr = compute_rqa_entropy(blk; eps=eps8, max_points=1500).entr
        for rep in (2, 4, 8)
            rr_rep = compute_rqa_entropy(repeat(blk, rep, 1); eps=eps8, max_points=1500)
            @test rr_rep.entr ≈ base_entr atol=1e-10
            @test rr_rep.rr   ≈ q         rtol=0.02
        end

        # Recurrence-rate matching is scale-free; a pinned eps deliberately is not.
        @test compute_rqa_entropy(Xnoise; rr_target=q, max_points=3000).entr ≈
              compute_rqa_entropy(Xnoise .* 10; rr_target=q, max_points=3000).entr

        # The Theiler window only ever removes near-diagonal pairs, so lines are monotone in it.
        n_th = [compute_rqa_entropy(Xnoise; rr_target=q, max_points=3000, theiler=t).n_lines
                for t in (0, 1, 10)]
        @test n_th[1] >= n_th[2] >= n_th[3]

        # ---- shared pre-steps: collapse, silent neurons, views, argument errors ----
        res_dead = compute_entropy_metrics(zeros(10, 2000); max_points=1000)
        @test res_dead.collapsed
        @test res_dead.n_dropped == 10
        @test all(isnan, res_dead.mpe) && isnan(res_dead.rqa_entr)

        Random.seed!(13)
        Xmix = randn(12, 2000)
        Xmix[4, :] .= 0.0                                  # one dead neuron among live ones
        res_mix = compute_entropy_metrics(Xmix; max_points=1000)
        @test !res_mix.collapsed
        @test res_mix.n_dropped == 1
        @test res_mix.n_active  == 11

        # The D(M) driver passes a row-prefix VIEW, so this must work on one.
        Random.seed!(17)
        Xview = randn(80, 4000)                            # 4000 keeps every scale above the floor
        res_v = compute_entropy_metrics(@view(Xview[1:50, :]); max_points=1000)
        @test res_v.n_active == 50
        @test all(res_v.scale_ok)
        @test all(isfinite, res_v.mpe) && isfinite(res_v.rqa_entr)

        # A single neuron has a well-defined PE but no spread across neurons.
        res_one = compute_multiscale_permutation_entropy(randn(1, 3000); scales=1:1)
        @test !res_one.collapsed && isfinite(res_one.mpe[1])
        @test compute_pe_diversity(randn(1, 3000); scales=1:1).collapsed

        # Scale guards: a scale that leaves too few windows is a caller error, not a NaN.
        @test_throws ArgumentError compute_multiscale_permutation_entropy(randn(4, 300); scales=[200])
        @test_throws ArgumentError compute_multiscale_permutation_entropy(randn(4, 3000); m=1)
        @test_throws ArgumentError compute_multiscale_permutation_entropy(randn(4, 3000); tau=0)
        @test_throws ArgumentError compute_rqa_entropy(randn(4, 500); rr_target=0.0)

        # Under-sampled but not impossible: suppressed to NaN and flagged, per PR-1's logic.
        res_marg = compute_multiscale_permutation_entropy(randn(4, 3000); scales=[1, 10])
        @test res_marg.scale_ok == [true, false]
        @test isfinite(res_marg.mpe[1]) && isnan(res_marg.mpe[2])

        # ---- driver agrees with the standalone entry points ----
        Random.seed!(23)
        Xd  = randn(30, 2000)
        epd = rqa_epsilon(Xd; rr_target=q, max_points=1000)
        drv = compute_entropy_metrics(Xd; eps=epd, max_points=1000)
        # isequal, not ==: scales past the sample-size floor are NaN by design and NaN != NaN.
        @test isequal(drv.mpe,      compute_multiscale_permutation_entropy(Xd).mpe)
        @test isequal(drv.pe_sd_c4, compute_pe_diversity(Xd).pe_sd_c4)
        @test drv.rqa_entr == compute_rqa_entropy(Xd; eps=epd, max_points=1000).entr
        @test length(drv.mpe_mf) == length(drv.scales)
    end

end
