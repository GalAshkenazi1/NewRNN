# analysis.jl — Lyapunov exponent analysis and dimensionality measures

using LinearAlgebra, Statistics, Random

# ===== Jacobian computation helpers =====

"""
    jacobian_post_activation!(J::Matrix, state::Vector, W::Matrix) -> nothing

Compute the Jacobian for PostActivation dynamics (Paper 2 style).

For x = φ(W·x_prev), the Jacobian is J = diag(φ'(W·x_prev)) * W.
Since φ(z) = tanh(z), we have φ'(z) = 1 - φ(z)² = 1 - x².

This function fills J in-place: J[i,j] = (1 - state[i]²) * W[i,j].
"""
function jacobian_post_activation!(J::AbstractMatrix, state::AbstractVector, W::AbstractMatrix)
    # J = diag(1 - state²) * W
    # More efficient: J[i,j] = (1 - state[i]²) * W[i,j]
    @inbounds for j in axes(W, 2)
        for i in axes(W, 1)
            J[i, j] = (1.0 - state[i]^2) * W[i, j]
        end
    end
end

"""
    jacobian_pre_activation!(J::Matrix, state::Vector, W::Matrix, dt::Float64, _temp::Vector) -> nothing

Compute the Jacobian for PreActivation dynamics (Paper 1, Euler step).

For h_{t+1} = h_t + dt(-h_t + W·φ(h_t)), the Jacobian is:
    J = I + dt(-I + W * diag(φ'(h)))
    = I + dt * (W * diag(1 - φ(h)²) - I)

This function fills J in-place.
"""
function jacobian_pre_activation!(J::AbstractMatrix, state::AbstractVector, W::AbstractMatrix,
                                   dt::Float64, _temp::AbstractVector)
    N = size(W, 1)

    # Initialize J = I
    J .= 0.0
    for i in 1:N
        J[i, i] = 1.0
    end

    # Compute φ'(h) = 1 - tanh(h)² in _temp
    _temp .= 1.0 .- tanh.(state) .^ 2

    # Compute D = diag(φ'(h)), then W*D
    # J += dt * (W * diag(1 - tanh²(h)) - I)
    @inbounds for j in 1:N
        for i in 1:N
            J[i, i] -= dt
            J[i, j] += dt * W[i, j] * _temp[j]
        end
    end
end

# ===== Lyapunov spectrum extraction =====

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
                                    inputs::Union{Matrix{Float64}, Nothing} = nothing,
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
        input_t = if inputs !== nothing
            @view inputs[:, t]
        else
            _zero_input
        end

        # Execute step
        step!(rnn, input_t, wmode)

        # Accumulate only after warmup
        if t > warmup_T
            # Compute Jacobian using the bundle's jacobian! function
            # This ensures the jacobian matches the actual dynamics being used
            active_W = get_active_W(rnn, wmode)
            rnn.dynamics!.jacobian!(J, rnn.state, active_W, dt, _temp_j)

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
                      inputs::Union{Matrix{Float64}, Nothing} = nothing,
                      dt::Float64 = 0.1)
    spectrum = extract_lyapunov_spectrum(rnn, T, warmup_T, wmode; inputs=inputs, k=1, dt=dt)
    return spectrum[1]
end

# ===== Participation ratio =====

"""
    compute_participation_ratio(rnn::RNN, T::Int, wmode::Union{Quenched,Annealed};
                                inputs=nothing, warmup_T=0, normalized=false) -> Float64

Compute the participation ratio (PR) of neural activity.

PR measures how many orthogonal dimensions carry significant variance:
    PR = (Σᵢ λ̃ᵢ)² / Σᵢ λ̃ᵢ²
where λ̃ᵢ are the eigenvalues of the empirical covariance matrix.

PR ranges from 1 (all variance in one mode) to N (uniform variance).

# Arguments
- `rnn::RNN`: The RNN to analyze.
- `T::Int`: Number of timesteps to run.
- `wmode::Union{Quenched,Annealed}`: Weight mode dispatch.
- `inputs::Union{Matrix,Nothing}`: Optional N×T input matrix.
- `warmup_T::Int`: Number of warmup steps (default 0).
- `normalized::Bool`: If true, divide by N to get a [0,1] scale (Paper 1 convention).

# Note
Requires K = T - warmup_T > N (more timesteps than neurons) for a full-rank covariance matrix.

# Returns
Scalar PR value.
"""
function compute_participation_ratio(rnn::RNN, T::Int, wmode::Union{Quenched,Annealed};
                                      inputs::Union{Matrix{Float64}, Nothing} = nothing,
                                      warmup_T::Int = 0,
                                      normalized::Bool = false)
    K = T - warmup_T
    N = rnn.N

    if K <= N
        error("Participation ratio requires K > N timesteps, got K=$K, N=$N")
    end

    # Run simulation and collect states
    trajectory = run_simulation!(rnn, T, wmode; inputs=inputs, warmup_T=warmup_T, record=true)
    # trajectory is N × K after warmup

    # Compute empirical covariance
    S = cov(trajectory', corrected=true)  # transpose to get K × N for cov()

    # Get eigenvalues
    eigvals_S = eigvals(S)  # Hermitian, returns real values
    eigvals_S = eigvals_S[eigvals_S .> 0]  # filter out numerical zeros

    # Compute PR
    sum_eigs = sum(eigvals_S)
    sum_eigs_sq = sum(eigvals_S .^ 2)

    if sum_eigs_sq ≈ 0
        pr = 0.0
    else
        pr = sum_eigs^2 / sum_eigs_sq
    end

    # Normalize if requested
    if normalized
        pr /= N
    end

    return pr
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
        rnn.dynamics!(rnn.state, rnn.W, _zero_in, _buf_mv, _buf_act, rnn.activation)
        f_p = copy(rnn.state)

        # f(x - ε·eⱼ)
        s_m = copy(x0)
        s_m[j] -= ε
        rnn.state .= s_m
        rnn.dynamics!(rnn.state, rnn.W, _zero_in, _buf_mv, _buf_act, rnn.activation)
        f_m = copy(rnn.state)

        # J_num[:, j] = (f_p - f_m) / (2ε)
        J_num[:, j] .= (f_p .- f_m) ./ (2ε)
    end

    # Compute analytical jacobian
    rnn.state .= x0
    J_ana = zeros(Float64, N, N)
    _temp = zeros(Float64, N)
    rnn.dynamics!.jacobian!(J_ana, x0, rnn.W, 0.1, _temp)

    # Compute relative Frobenius error
    J_diff = norm(J_num .- J_ana)
    J_norm = norm(J_ana)

    if J_norm ≈ 0.0
        return J_diff  # If analytical jacobian is zero, return absolute error
    end

    return J_diff / J_norm
end
