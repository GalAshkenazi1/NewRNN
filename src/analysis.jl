# analysis.jl — Lyapunov exponent analysis and dimensionality measures

using LinearAlgebra, Statistics, Random

# ===== Lyapunov spectrum extraction =====
#
# Note: Jacobian computation is now inlined into the factory functions (make_post_activation,
# make_pre_activation) where both step! and jacobian! close over the correct activation function
# and its derivative. This ensures they cannot be mismatched.

"""
    extract_lyapunov_spectrum(rnn::RNN, T::Int, warmup_T::Int, wmode::Union{Quenched,Annealed};
                               inputs=nothing, k::Int=rnn.N, dt::Float64=0.1) -> Vector{Float64}

Compute the Lyapunov spectrum using the QR method (Paper 2, Appendix C, Algorithm 1).

For each timestep after warmup, the algorithm:
1. Execute step!(rnn, input, wmode)
2. Compute Jacobian J analytically (depends on dynamics type)
3. Update tangent space: J*Q via mul!
4. QR decomposition: Q, R = qr!(J*Q)
5. Accumulate: λ += log|diag(R)|

The spectrum is returned sorted in descending order.

# Arguments
- `rnn::RNN`: The RNN to analyze.
- `T::Int`: Total number of timesteps.
- `warmup_T::Int`: Number of warmup steps (before accumulating).
- `wmode::Union{Quenched,Annealed}`: Weight mode dispatch.
- `inputs::Union{Matrix,Nothing}`: Optional N×T input matrix.
- `k::Int`: Number of Lyapunov exponents to compute (default: N).
- `dt::Float64`: Euler timestep (only used for PreActivation dynamics).

# Returns
Vector of k Lyapunov exponents, sorted descending (positive = chaotic, negative = stable).

# Performance
One unavoidable Matrix allocation per step for QR householder decomposition extraction.
All other operations use in-place buffers.
"""
function extract_lyapunov_spectrum(rnn::RNN, T::Int, warmup_T::Int, wmode::Union{Quenched,Annealed};
                                    inputs::Union{AbstractMatrix, AbstractVector, Nothing} = nothing,
                                    k::Int = rnn.N,
                                    dt::Float64 = 0.1)
    N = rnn.N
    k = min(k, N)
    is_gpu = rnn.W isa CUDA.CuArray

    # Pre-allocate buffers on the same device as rnn (works for CPU and CuArray)
    Q  = similar(rnn.W, N, k);  copyto!(Q, Matrix{Float64}(I, N, k))
    Q_eye_cpu = Matrix{Float64}(I, N, k)  # CPU identity slice — used to re-initialize Q each QR step (copyto! handles CPU→GPU)
    J  = similar(rnn.W, N, N);  fill!(J,  0.0)
    JQ = similar(rnn.W, N, k);  fill!(JQ, 0.0)
    lambda_acc  = zeros(Float64, k)    # always CPU — accumulated with log()
    _temp_j     = similar(rnn.state, N); fill!(_temp_j,     0.0)
    _zero_input = similar(rnn.state, N); fill!(_zero_input, 0.0)

    # Determine active weight matrix (depends on weight mode)
    # This will be passed to the jacobian function
    get_active_W(rnn_local, wmode_local) = wmode_local isa Quenched ? rnn_local.W : rnn_local.W_buffer

    # Run simulation and accumulate Lyapunov exponents
    n_acc = 0  # count of accumulated steps
    for t in 1:T
        # Get input
        curr_input = if inputs === nothing
            _zero_input
        elseif inputs isa AbstractVector
            inputs
        else
            @view inputs[:, t]
        end

        # Execute step
        step!(rnn, curr_input, wmode)

        # Accumulate only after warmup
        if t > warmup_T
            # Compute Jacobian using the bundle's jacobian! function
            # This ensures the jacobian matches the actual dynamics being used
            # rnn._mv_buf contains the pre-activation values from the step (W*x + input for post-activation,
            # or state for pre-activation - the jacobian closure handles both cases)
            active_W = get_active_W(rnn, wmode)
            rnn.dynamics!.jacobian!(J, rnn.state, active_W, dt, _temp_j, rnn._mv_buf)

            # J*Q
            mul!(JQ, J, Q)

            # QR decomposition (in-place on JQ)
            F = qr!(JQ)

            # Extract thin Q: reset to identity columns, then apply Householder reflectors.
            # lmul!(F.Q, Q) calls LAPACK ormqr (CPU) or cuSOLVER ormqr (GPU) — no scalar indexing.
            copyto!(Q, Q_eye_cpu)
            lmul!(F.Q, Q)

            # Accumulate log|diag(R)| — transfer diagonal to CPU for scalar log()
            r_diag = Array(diag(F.R))
            @inbounds for i in 1:k
                lambda_acc[i] += log(abs(r_diag[i]))
            end

            n_acc += 1
        end

        # qr! allocates new GPU buffers each call; CUDA's caching allocator
        # doesn't return them to the device until GC runs. CUDA.reclaim() alone
        # only returns already-freed pool blocks — it does not run finalizers,
        # so dead CuArrays from this (and prior) seeds stay "used" until GC
        # runs. GC.gc(false) is cheap relative to a 10000-step loop and lets
        # reclaim actually return that memory, preventing slow VRAM creep over
        # long multi-condition runs.
        if is_gpu && t % 1000 == 0
            GC.gc(false)
            CUDA.reclaim()
        end
    end

    # Average and sort descending
    if n_acc > 0
        lambda_acc ./= n_acc
    end

    # Sort in descending order
    sort!(lambda_acc, rev=true)

    return lambda_acc
end

# ===== MLE (maximal Lyapunov exponent) =====

"""
    compute_mle(rnn::RNN, T::Int, warmup_T::Int, wmode::Union{Quenched,Annealed};
                 inputs=nothing, dt::Float64=0.1) -> Float64

Compute the maximal Lyapunov exponent (first element of the spectrum).

Positive MLE indicates chaotic dynamics; negative indicates stable/periodic.
MLE ≈ 0 indicates the edge of chaos.

# Returns
Scalar MLE value.
"""
function compute_mle(rnn::RNN, T::Int, warmup_T::Int, wmode::Union{Quenched,Annealed};
                      inputs::Union{AbstractMatrix, AbstractVector, Nothing} = nothing,
                      dt::Float64 = 0.1)
    spectrum = extract_lyapunov_spectrum(rnn, T, warmup_T, wmode; inputs=inputs, k=1, dt=dt)
    return spectrum[1]
end

# ===== Participation ratio =====

"""
    compute_participation_ratio(trajectory::AbstractMatrix; normalize::Bool=false)
        -> Union{Float64, Tuple{Float64, Float64}}

Compute the Participation Ratio (PR) of a given trajectory to estimate intrinsic dimensionality.

PR = (Σᵢ λᵢ)² / Σᵢ λᵢ²  where λᵢ are eigenvalues of the N×N covariance matrix.

PR ranges from 1 (all variance in one mode) to N (uniform variance).

**Important caveat** (from Xie et al. 2025, §3.4): PR is a linear method that fits an ellipsoid
to the trajectory. It systematically overestimates the dimensionality of highly nonlinear manifolds.
Always cross-check with nonlinear metrics like SVCA or Two-NN dimensionality.

# Arguments
- `trajectory::AbstractMatrix`: N×T matrix of recorded states (rows = neurons, cols = time).
- `normalize::Bool`: If true, return both (PR, PR/N) for N-sweep comparisons (default: false).

# Returns
- If `normalize=false` (default): scalar PR value (Float64).
- If `normalize=true`: tuple (PR, PR_normalized) where PR_normalized = PR / N.

# Example
```julia
trajectory, rec = create_full_trajectory_recorder(rnn.state, 500)
run_simulation!(rnn, 500, Quenched(); recorder=rec)

pr = compute_participation_ratio(trajectory)              # => Float64
pr, pr_n = compute_participation_ratio(trajectory; normalize=true)  # => (Float64, Float64)
```
"""
function compute_participation_ratio(trajectory::AbstractMatrix; normalize::Bool=false)
    N = size(trajectory, 1)

    # Compute N×N covariance matrix (transpose to get T×N, then cov computes covariance of columns)
    C = cov(trajectory', corrected=true)
    lambdas = eigvals(Symmetric(C))

    # Filter out tiny negative numerical noise (can occur from finite-precision eigendecomposition)
    lambdas = max.(lambdas, 0.0)

    sum_sq = sum(lambdas .^ 2)

    # Protect against division by zero (network collapsed to a fixed point)
    if sum_sq < 1e-12
        pr = 1.0
    else
        pr = sum(lambdas)^2 / sum_sq
    end

    if normalize
        return (pr, pr / N)
    else
        return pr
    end
end

# ===== Temporal autocorrelation =====

"""
    compute_autocorrelation(trajectory::AbstractMatrix, max_lag::Int) -> Vector{Float64}

Compute the temporal autocorrelation of the network's mean activity up to `max_lag`.

Returns a vector of length `max_lag + 1` (index 1 = lag 0, always 1.0).
Useful for detecting critical slowing down near the edge of chaos.

# Arguments
- `trajectory::AbstractMatrix`: N×T matrix of recorded states.
- `max_lag::Int`: Maximum lag to compute.

# Returns
Vector of autocorrelation values at lags 0, 1, …, max_lag.
"""
function compute_autocorrelation(trajectory::AbstractMatrix, max_lag::Int)
    mean_activity = vec(mean(trajectory, dims=1))
    T_len = length(mean_activity)
    mu = mean(mean_activity)
    var_act = var(mean_activity)

    # Protect against division by zero (network collapsed to a fixed point)
    if var_act < 1e-12
        return ones(Float64, max_lag + 1)
    end

    autocorr = zeros(Float64, max_lag + 1)
    for lag in 0:max_lag
        if lag >= T_len
            break
        end
        # Zero-allocation scalar reduction loop
        sum_cov = 0.0
        @simd for i in 1:(T_len - lag)
            @inbounds sum_cov += (mean_activity[i] - mu) * (mean_activity[i + lag] - mu)
        end
        autocorr[lag + 1] = (sum_cov / (T_len - lag)) / var_act
    end

    return autocorr
end

# ===== Trajectory divergence =====

"""
    compute_trajectory_divergence(rnn::RNN, T::Int, wmode::Union{Quenched,Annealed};
                                  epsilon::Float64=1e-8,
                                  inputs::Union{AbstractMatrix, AbstractVector, Nothing}=nothing) -> Vector{Float64}

Measure direct trajectory divergence between the RNN and a perturbed copy.

Creates an independent deepcopy of `rnn`, perturbs its state by `epsilon / sqrt(N)` per
component, then runs both forward for T steps and records ||x(t) - x'(t)||₂ at each step.

# Arguments
- `rnn::RNN`: The reference RNN (its state is advanced in-place).
- `T::Int`: Number of steps.
- `wmode::Union{Quenched,Annealed}`: Weight mode.
- `epsilon::Float64`: Total perturbation magnitude (divided by sqrt(N) for per-component scaling).
- `inputs`: Optional N×T matrix or constant N-vector input.

# Returns
Vector of length T with Euclidean distances at each timestep.
"""
function compute_trajectory_divergence(rnn::RNN, T::Int, wmode::Union{Quenched,Annealed};
                                       epsilon::Float64 = 1e-8,
                                       inputs::Union{AbstractMatrix, AbstractVector, Nothing} = nothing)
    rnn_perturbed = deepcopy(rnn)
    rnn_perturbed.state .+= epsilon / sqrt(rnn.N)

    distances = zeros(Float64, T)
    _zero_in = similar(rnn.state)
    fill!(_zero_in, 0)

    for t in 1:T
        curr_input = if inputs === nothing
            _zero_in
        elseif inputs isa AbstractVector
            inputs
        else
            @view inputs[:, t]
        end

        step!(rnn, curr_input, wmode)
        step!(rnn_perturbed, curr_input, wmode)

        # Zero-allocation Euclidean distance computation
        dist_sq = 0.0
        @simd for i in 1:rnn.N
            @inbounds dist_sq += (rnn.state[i] - rnn_perturbed.state[i])^2
        end
        distances[t] = sqrt(dist_sq)
    end

    return distances
end

# ===== Lyapunov dimension =====

"""
    compute_lyapunov_dimension(spectrum::Vector{Float64}) -> Float64

Compute the Lyapunov (Kaplan-Yorke) dimension.

Given a Lyapunov spectrum λ₁ ≥ λ₂ ≥ ... ≥ λₙ (sorted descending), the Kaplan-Yorke dimension is:
    D_KY = k + (Σᵢ₌₁ᵏ λᵢ) / |λₖ₊₁|
where k = last index such that Σᵢ₌₁ᵏ λᵢ ≥ 0.

This dimension estimates the fractal dimension of the chaotic attractor.

# Arguments
- `spectrum::Vector{Float64}`: Lyapunov spectrum, sorted descending.

# Returns
Scalar Kaplan-Yorke dimension.

# Edge cases
- All negative spectrum: returns 0.0 (stable fixed point or periodic orbit)
- All positive spectrum: returns N (fully chaotic, N-dimensional attractor)
"""
function compute_lyapunov_dimension(spectrum::Vector{Float64})
    N = length(spectrum)

    # Sort descending (should already be sorted)
    spec_desc = sort(spectrum, rev=true)

    # Find k = last index such that cumsum(spectrum[1:k]) ≥ 0
    cs = cumsum(spec_desc)
    k_indices = findall(cs .>= 0)

    if isempty(k_indices)
        # All cumsum values negative (system stable)
        return 0.0
    end

    k = k_indices[end]

    if k >= N
        # All positive exponents (fully chaotic)
        return Float64(N)
    end

    # Standard formula: D_KY = k + (Σᵢ₌₁ᵏ λᵢ) / |λₖ₊₁|
    sum_k = cs[k]
    d_ky = k + sum_k / abs(spec_desc[k + 1])

    return d_ky
end

# ===== Slow-mode density =====

"""
    compute_slow_mode_count(spectrum::Vector{Float64}; epsilon::Float64=1e-2) -> Int

Count the number of Lyapunov exponents near zero (slow modes) in the spectrum.

The slow manifold is the set of nearly-neutral directions in the tangent space — those with
|λᵢ| ≈ 0. Near the edge of chaos (g ≈ g*), this set grows, indicating many marginally stable
directions. This is a key diagnostic for criticality (Xie et al. 2025, Fig 3A).

# Arguments
- `spectrum::Vector{Float64}`: Lyapunov spectrum (typically from `extract_lyapunov_spectrum`).
- `epsilon::Float64`: Threshold for "near zero". Counts exponents in [-epsilon, epsilon] (default: 1e-2).

# Returns
Count (Int) of slow modes.

# Notes
- epsilon should be chosen relative to the magnitude of the full spectrum.
- For a network with |λ_max| ~ 1, epsilon=0.01 is reasonable.
- For comparative studies across (N, α, g), use consistent epsilon.

# Example
```julia
spectrum = extract_lyapunov_spectrum(rnn, 1000, 200, Quenched(); k=100)
slow_count = compute_slow_mode_count(spectrum; epsilon=0.05)
```
"""
function compute_slow_mode_count(spectrum::Vector{Float64}; epsilon::Float64=1e-2)::Int
    return count(x -> (abs(x) <= epsilon), spectrum)
end

# ===== SVCA (Shared Variance Component Analysis) =====

"""
    compute_svca_reliable_dimensionality(trajectory::AbstractMatrix;
                                         train_frac::Float64=0.5,
                                         n_shuffles::Int=100,
                                         threshold_sigma::Float64=4.0) -> Float64

Compute the number of "reliable" signal dimensions using cross-validated analysis (SVCA).

SVCA distinguishes dimensions that carry true signal (consistent across independent subsets
of neurons) from dimensions inflated by noise. This method is robust against noise and
recommended for N-sweep comparisons (Manley et al. 2024, Stringer et al. 2019).

**Algorithm** (Manley et al. 2024, replicated):
1. Split neurons randomly into equal groups A and B.
2. Split timesteps: first ceil(T/2) used for training, rest for testing.
3. **Training phase**: compute cross-covariance C_AB = X_A^train @ (X_B^train)^T / (T_train - 1), then SVD.
4. **Test phase**: project held-out data onto each SVC, measure covariance R_k = Cov(proj_A, proj_B).
5. **Baseline**: shuffle timesteps and repeat step 4 to get null distribution of R_k.
6. **Count**: modes where R_k > mean(R_null) + threshold_sigma * std(R_null) are reliable.
7. Normalize by the mean total variance across both groups.

# Arguments
- `trajectory::AbstractMatrix`: N×T matrix of recorded states (rows = neurons, cols = time).
- `train_frac::Float64`: Fraction of time used for training cross-covariance (default: 0.5).
- `n_shuffles::Int`: Number of shuffled iterations to build null distribution (default: 100).
- `threshold_sigma::Float64`: Threshold in units of σ above shuffled baseline (default: 4.0, ≈ p<1e-4).

# Returns
Scalar: estimated number of reliable signal dimensions.

# Computational Cost
O(N² T) dominated by SVD of the N×N cross-covariance matrix.
At N=10000 this is expensive; consider downsampling neurons for very large networks.

# Important Notes
- **Signal vs noise distinction**: This metric filters out high-variance noise, unlike PR.
  SVCA ≤ PR always; the gap indicates noise inflation.
- **Seed dependency**: The neuron and time splits are random. Report ± std across runs.
- **Min(N_A, N_B) limit**: Reliable dims cannot exceed min(|A|, |B|) = N/2 (the rank limit).

# References
Manley et al. 2024, Stringer et al. 2019.

# Example
```julia
trajectory, rec = create_full_trajectory_recorder(rnn.state, 1000)
run_simulation!(rnn, 1000, Quenched(); recorder=rec)
svca_dim = compute_svca_reliable_dimensionality(trajectory; threshold_sigma=4.0)
```
"""
function compute_svca_reliable_dimensionality(trajectory::AbstractMatrix;
                                              train_frac::Float64=0.5,
                                              n_shuffles::Int=100,
                                              threshold_sigma::Float64=4.0)::Float64
    N, T = size(trajectory)

    # Split neurons randomly into A and B (equal-sized)
    neuron_idx = randperm(N)
    n_a = div(N, 2)
    idx_a = neuron_idx[1:n_a]
    idx_b = neuron_idx[(n_a+1):end]

    # Split time: first ceil(T * train_frac) for training, rest for testing
    t_train = ceil(Int, T * train_frac)
    X_A = @view trajectory[idx_a, 1:t_train]
    X_B = @view trajectory[idx_b, 1:t_train]
    X_A_test = @view trajectory[idx_a, (t_train+1):end]
    X_B_test = @view trajectory[idx_b, (t_train+1):end]

    # Training: cross-covariance and SVD
    C_AB = (X_A * X_B') / (t_train - 1)
    U, S, V = svd(C_AB)

    # Test phase: project and measure reliability
    t_test = T - t_train
    R_true = zeros(Float64, length(S))

    for k in 1:length(S)
        # Project onto k-th SVC (vec to get 1D vectors for scalar cov)
        proj_A = vec(U[:, k]' * X_A_test)
        proj_B = vec(V[:, k]' * X_B_test)
        # Covariance on test set
        R_true[k] = cov(proj_A, proj_B; corrected=false)
    end

    # Null distribution: shuffle timesteps and recompute
    R_null_dist = zeros(Float64, n_shuffles)

    for shuffle_iter in 1:n_shuffles
        # Shuffle time indices independently for A and B
        idx_time_a = randperm(t_test)
        idx_time_b = randperm(t_test)
        X_A_shuf = X_A_test[:, idx_time_a]
        X_B_shuf = X_B_test[:, idx_time_b]

        # Recompute first SVC covariance on shuffled data (fast approximation: just first mode)
        proj_A_shuf = vec(U[:, 1]' * X_A_shuf)
        proj_B_shuf = vec(V[:, 1]' * X_B_shuf)
        R_null_dist[shuffle_iter] = cov(proj_A_shuf, proj_B_shuf; corrected=false)
    end

    # Compute null statistics
    mean_null = mean(R_null_dist)
    std_null = std(R_null_dist)
    threshold = mean_null + threshold_sigma * std_null

    # Count reliable modes
    n_reliable = count(r -> (r > threshold), R_true)

    # Return as scalar: number of reliable dimensions
    return Float64(n_reliable)
end

# ===== Two-NN intrinsic dimensionality =====

"""
    compute_two_nn_dimension(trajectory::AbstractMatrix) -> Float64

Estimate the intrinsic dimensionality of a trajectory using the Two-NN method.

For each trajectory point, compute μᵢ = r₂(i) / r₁(i), the ratio of distances to the second
and first nearest neighbors. The distribution of μ follows a Pareto with shape parameter d,
the intrinsic dimension (Facco et al. 2017).

This method is:
- **Nonlinear**: works directly on the manifold without assuming Euclidean structure.
- **Ambient-dim insensitive**: returns a robust estimate even if the trajectory is embedded in very high-D.
- **Geometric**: complements dynamical metrics (D_KY) and linear metrics (PR, SVCA).

**Important caveat**: Nearest-neighbor estimation becomes unreliable if T is too small relative
to intrinsic dimension (curse of dimensionality). For d_est ≈ k, need T >> 10^k samples.

# Arguments
- `trajectory::AbstractMatrix`: N×T matrix of recorded states (rows = neurons, cols = time).

# Returns
Scalar: estimated intrinsic dimension.

# Computational Cost
O(T² · N) for naive all-pairs neighbor search. Acceptable for T ≤ 10k, N ≤ 10k.
Future optimization: use kd-tree (O(T log T) with NearestNeighbors.jl) for large T.

# Algorithm
1. Compute all-pairs Euclidean distances (naive: O(T² · N)).
2. For each point i, find the two nearest neighbors and compute μᵢ = r₂(i) / r₁(i).
3. Fit the Pareto distribution: log(1 - CDF(μ)) = -d·log(μ) + const by linear regression.
4. Return the negative slope d.

# References
Facco et al. 2017 (Sci. Rep. 7:12140).

# Example
```julia
trajectory, rec = create_full_trajectory_recorder(rnn.state, 500)
run_simulation!(rnn, 500, Quenched(); recorder=rec)
d_2nn = compute_two_nn_dimension(trajectory)
```
"""
function compute_two_nn_dimension(trajectory::AbstractMatrix)::Float64
    N, T = size(trajectory)

    # All-pairs distances: O(T² · N)
    distances = zeros(Float64, T, T)
    for i in 1:T
        for j in (i+1):T
            # Euclidean distance
            d_sq = 0.0
            @simd for n in 1:N
                @inbounds d_sq += (trajectory[n, i] - trajectory[n, j])^2
            end
            d = sqrt(d_sq)
            distances[i, j] = d
            distances[j, i] = d
        end
    end

    # For each point, find r₁ and r₂ (distances to 1st and 2nd nearest neighbors)
    mu = zeros(Float64, T)
    for i in 1:T
        # Get distances to all other points
        dists_i = [distances[i, j] for j in 1:T if j != i]
        sort!(dists_i)
        r1 = dists_i[1]
        r2 = dists_i[2]

        # Avoid division by zero or Inf
        if r1 > 1e-12
            mu[i] = r2 / r1
        else
            mu[i] = 1.0  # Default if first neighbor is at distance ~0
        end
    end

    # Fit Pareto: log(1 - CDF(μ)) ~ -d·log(μ)
    # Sort μ in ascending order
    mu_sorted = sort(mu)

    # Empirical CDF: CDF[i] ≈ i / T
    # Avoid log(0) by using i / (T+1) or clamping
    log_survival = [log(max(1 - (i-1)/T, 1e-10)) for i in 1:T]
    log_mu = log.(mu_sorted)

    # Linear regression: log_survival = -d * log_mu + const
    # Fit via [log_mu ones(T)] \ log_survival
    A = [log_mu ones(T)]
    coef = A \ log_survival

    # The intrinsic dimension is -coef[1] (negative slope)
    d_est = -coef[1]

    # Clamp to reasonable bounds
    d_est = max(d_est, 0.1)
    d_est = min(d_est, N)

    return d_est
end

