# samplers.jl — Weight sampler factories

using Random

"""
    make_gaussian_sampler() -> Function

Factory that returns a Gaussian weight sampler.

The sampler has signature `f!(W::Matrix, N::Int, g::Float64)` and fills W with i.i.d. samples from
N(0, (g/√N)²).

This is the standard initialization for RNNs (Paper 2, α=2 case).
"""
function make_gaussian_sampler()
    function gaussian_sampler!(W::AbstractMatrix, N::Int, g::Float64)
        σ = g / sqrt(N)
        randn!(W)
        W .*= σ
    end
    return gaussian_sampler!
end

"""
    make_symmetric_stable_sampler(alpha::Float64) -> Function

Factory that returns a symmetric α-stable (SαS) weight sampler.

The sampler has signature `f!(W::Matrix, N::Int, g::Float64)` and fills W with i.i.d. samples from
the symmetric stable distribution with stability index α and scale parameter σ = g / N^(1/α).

The implementation uses the **symmetric, zero-centered** special case (μ=0, β=0), appropriate
for neural network weight initialization.

For α=2, recovers Gaussian. For α<2, produces heavy-tailed distributions.

# Arguments
- `alpha::Float64`: Stability index (0 < α ≤ 2). Lower values give heavier tails.

# Method
Uses the Chambers-Mallows-Stuck algorithm for generating symmetric stable variates.
This is a standard method that does not require external dependencies.
"""
function make_symmetric_stable_sampler(alpha::Float64)
    if !(0 < alpha <= 2)
        error("alpha must be in (0, 2], got $alpha")
    end

    # Special case: α=2 is Gaussian
    if alpha ≈ 2.0
        return make_gaussian_sampler()  # Use Gaussian for numerical stability
    end

    function symmetric_stable_sampler!(W::AbstractMatrix, N::Int, g::Float64)
        σ = g / (N ^ (1/alpha))
        # Batch-generate all random numbers upfront for SIMD vectorization
        thetas = (rand(length(W)) .- 0.5) .* π  # U(-π/2, π/2)
        exps = randexp(length(W))                # Exp(1) via fast Ziggurat sampler
        # Chambers-Mallows-Stuck algorithm: pure math loop (no rand calls inside)
        @inbounds @simd for i in eachindex(W)
            theta = thetas[i]
            E = exps[i]
            # Compute stable variate using CMS formula
            s = sin(alpha * theta) / (cos(theta)^(1/alpha)) * (cos(theta * (1 - alpha)) / E)^((1 - alpha) / alpha)
            W[i] = σ * s
        end
    end
    return symmetric_stable_sampler!
end

"""
    predict_critical_gain(N::Int, alpha::Float64; n_samples::Int=1000) -> Float64

Estimate the critical gain g* at which the quiescent-to-chaotic transition occurs for finite networks.

Based on Paper 2, Eq. (7):
    g* = exp(-⟨Ξ_{N,α}⟩)
    Ξ_{N,α} = (1/α) ln((1/N) Σ|z_j|^α)  where z_j ~ L_α(1)

This function draws n_samples of the random variable Ξ_{N,α} and returns the exponential of their
negative mean.

For small N, finite-size effects are pronounced. As N→∞, heavy-tailed networks exhibit
    g* ∝ 1/(ln N)^{1/α}  for α < 2
while Gaussian networks have g* → 1/√2 ≈ 0.707 independently of N.

# Arguments
- `N::Int`: Network size.
- `alpha::Float64`: Stability index (0 < α ≤ 2).
- `n_samples::Int`: Number of samples of Ξ_{N,α} to draw (default 1000).

# Returns
- Estimated critical gain g*.
"""
function predict_critical_gain(N::Int, alpha::Float64; n_samples::Int = 1000)
    if !(0 < alpha <= 2)
        error("alpha must be in (0, 2], got $alpha")
    end

    # Create a sampler for generating stable variates
    sampler = make_symmetric_stable_sampler(alpha)

    Xi_samples = zeros(Float64, n_samples)
    zj_buffer = zeros(Float64, N, 1)  # Use a matrix (N×1) instead of vector

    for i in 1:n_samples
        # Draw N samples from L_α(1) by sampling with g=√N (cancels √N in sampler scaling)
        # The sampler fills with N(0, (g/√N)²), so with g=√N we get N(0,1)
        sampler(zj_buffer, N, sqrt(Float64(N)))
        zj_vec = vec(zj_buffer)  # Convert to vector for easier computation
        zj_abs_alpha = abs.(zj_vec) .^ alpha

        # Compute Ξ_{N,α} = (1/α) ln((1/N) Σ|z_j|^α)
        mean_zj_alpha = sum(zj_abs_alpha) / N
        Xi_samples[i] = (1 / alpha) * log(mean_zj_alpha)
    end

    # g* = exp(-⟨Ξ_{N,α}⟩)
    mean_Xi = sum(Xi_samples) / n_samples
    g_crit = exp(-mean_Xi)

    return g_crit
end
