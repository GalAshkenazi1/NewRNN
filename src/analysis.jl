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

    # Pre-allocate buffers
    Q = Matrix{Float64}(I, N, k)    # orthogonal matrix
    J = zeros(Float64, N, N)        # Jacobian
    JQ = zeros(Float64, N, k)       # J * Q
    lambda_acc = zeros(Float64, k)  # accumulated log R diagonals
    _temp_j = zeros(Float64, N)     # temporary for Jacobian computation
    _zero_input = zeros(Float64, N)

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

            # Extract Q from QR factorization (one unavoidable allocation)
            Q .= Matrix(F.Q)

            # Accumulate log|diag(R)|
            @inbounds for i in 1:k
                lambda_acc[i] += log(abs(F.R[i, i]))
            end

            n_acc += 1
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
    compute_participation_ratio(trajectory::AbstractMatrix) -> Float64

Compute the Participation Ratio (PR) of a given trajectory to estimate intrinsic dimensionality.

PR = (Σᵢ λᵢ)² / Σᵢ λᵢ²  where λᵢ are eigenvalues of the N×N covariance matrix.

PR ranges from 1 (all variance in one mode) to N (uniform variance).

# Arguments
- `trajectory::AbstractMatrix`: N×T matrix of recorded states (rows = neurons, cols = time).

# Returns
Scalar PR value (Float64).
"""
function compute_participation_ratio(trajectory::AbstractMatrix)
    # Compute N×N covariance matrix (transpose to get T×N, then cov computes covariance of columns)
    C = cov(trajectory', corrected=true)
    lambdas = eigvals(Symmetric(C))
    lambdas = lambdas[lambdas .> 0]  # filter out numerical zeros
    return sum(lambdas)^2 / sum(lambdas .^ 2)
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

# ===== Jacobian verification =====

"""
    check_jacobian(rnn::RNN; ε::Float64=1e-5) -> Float64

Verify the correspondence between the dynamics step and the jacobian computation using
finite-difference approximation.

For each column j of the jacobian, computes the numerical approximation:
    J_num[:, j] = (f(x + ε·eⱼ) - f(x - ε·eⱼ)) / (2ε)

and compares it to the analytical jacobian returned by rnn.dynamics!.jacobian!.

Returns the relative Frobenius error: `norm(J_num - J_ana) / norm(J_ana)`.

# Arguments
- `rnn::RNN`: The RNN to verify.
- `ε::Float64`: Perturbation size for finite differences (default 1e-5).

# Returns
Relative Frobenius error (ideally < 1e-4 for a correct bundle).

# Note
This function modifies `rnn.state` during verification (for efficiency), so the state
will change. Call `reset_state!` afterward if needed.
"""
function check_jacobian(rnn::RNN; ε::Float64 = 1e-5) :: Float64
    N = rnn.N
    x0 = copy(rnn.state)
    J_num = zeros(Float64, N, N)

    # Buffers for finite-difference evaluation
    _buf_mv = zeros(Float64, N)
    _buf_act = zeros(Float64, N)
    _zero_in = zeros(Float64, N)

    # Compute numerical jacobian via centered finite differences
    for j in 1:N
        # f(x + ε·eⱼ)
        s_p = copy(x0)
        s_p[j] += ε
        rnn.state .= s_p
        rnn.dynamics!(rnn.state, rnn.W, _zero_in, _buf_mv, _buf_act)
        f_p = copy(rnn.state)

        # f(x - ε·eⱼ)
        s_m = copy(x0)
        s_m[j] -= ε
        rnn.state .= s_m
        rnn.dynamics!(rnn.state, rnn.W, _zero_in, _buf_mv, _buf_act)
        f_m = copy(rnn.state)

        # J_num[:, j] = (f_p - f_m) / (2ε)
        J_num[:, j] .= (f_p .- f_m) ./ (2ε)
    end

    # Compute analytical jacobian
    # After the step, _buf_mv contains the pre-activation values needed by the jacobian
    rnn.state .= x0
    J_ana = zeros(Float64, N, N)
    _temp = zeros(Float64, N)
    rnn.dynamics!.jacobian!(J_ana, x0, rnn.W, 0.1, _temp, _buf_mv)

    # Compute relative Frobenius error
    J_diff = norm(J_num .- J_ana)
    J_norm = norm(J_ana)

    if J_norm ≈ 0.0
        return J_diff  # If analytical jacobian is zero, return absolute error
    end

    return J_diff / J_norm
end
