# weights.jl — Weight samplers, pruning utilities, and gain manipulation
# Combines: samplers.jl + pruning.jl + set_gain! from core.jl

# ===== Weight sampler factories =====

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

# ===== Gain manipulation =====

"""
    set_gain!(rnn::RNN, g_new::Float64) -> nothing

Set the gain parameter and scale the weight matrix W accordingly.
For Quenched dynamics, this strictly scales the existing frozen noise
without redrawing new random numbers.

# Arguments
- `rnn::RNN`: The RNN to modify.
- `g_new::Float64`: New gain parameter.

# Side Effects
Scales `rnn.W` in-place by the ratio g_new/g_old, preserving topology.
Updates `rnn.g` to the new gain value.
"""
function set_gain!(rnn::RNN, g_new::Float64)
    factor = g_new / rnn.g
    rnn.W .*= factor
    rnn.g = g_new
    return nothing
end

# ===== Weight pruning =====

"""
    prune!(W::Matrix, frac::Float64, side::Symbol) -> nothing

Zero out a fraction of the entries of W by magnitude, from a specified end.

# Arguments
- `W::Matrix`: Weight matrix to prune (modified in-place).
- `frac::Float64`: Fraction of weights to zero (by magnitude). Should be in (0, 1).
- `side::Symbol`: Which end to prune from.
  - `:bottom`: Zero the smallest-magnitude `frac` fraction (keep top weights).
  - `:top`:    Zero the largest-magnitude `frac` fraction (keep bottom weights).

# Example
```julia
prune!(W, 0.95, :bottom)  # Zero out bottom 95% of weights (smallest magnitudes)
prune!(W, 0.05, :top)     # Zero out top 5% of weights (largest magnitudes)
```
"""
function prune!(W::AbstractMatrix, frac::Float64, side::Symbol)
    if side ∉ (:top, :bottom)
        error("side must be :top or :bottom, got :$side")
    end
    if !(0 < frac < 1)
        error("frac must be in (0, 1), got $frac")
    end

    abs_W = abs.(vec(W))
    n = length(abs_W)

    if side == :bottom
        # Find the frac-th percentile; zero everything at or below it
        threshold = partialsort(abs_W, Int(ceil(n * frac)))
        W[abs.(W) .<= threshold] .= 0.0
    else  # :top
        # Find the (1-frac)-th percentile; zero everything at or above it
        threshold = partialsort(abs_W, Int(floor(n * (1 - frac))) + 1)
        W[abs.(W) .>= threshold] .= 0.0
    end
end

"""
    with_pruned_weights(rnn::RNN, frac::Float64; mode::Symbol=:bottom) -> RNN

Return a new RNN with a pruned copy of the weight matrix W.

Does not modify the original RNN. Creates a new RNN with identical parameters but a pruned
copy of W.

# Arguments
- `rnn::RNN`: The source RNN.
- `frac::Float64`: Pruning fraction (fraction to zero out).
- `mode::Symbol`: Pruning mode (default :bottom).
  - `:bottom`: Zero the bottom `frac` fraction (smallest magnitudes).
  - `:top`:    Zero the top `frac` fraction (largest magnitudes).

# Returns
A new RNN with pruned W, all other fields copied.

# Example
```julia
rnn_pruned = with_pruned_weights(rnn, 0.95; mode=:bottom)  # Zero bottom 95%
```
"""
function with_pruned_weights(rnn::RNN, frac::Float64; mode::Symbol = :bottom)
    if mode ∉ (:top, :bottom)
        error("mode must be :top or :bottom, got :$mode")
    end

    # Copy the RNN
    rnn_new = deepcopy(rnn)

    # Apply pruning to the copied weight matrix
    prune!(rnn_new.W, frac, mode)

    return rnn_new
end

# ===== Sparsity utilities =====

"""
    apply_sparsity!(W::AbstractMatrix, p::Float64) -> nothing

Randomly zero out elements of W such that each element has probability `p` of remaining non-zero.
Scales the remaining elements by `1/sqrt(p)` to preserve the overall variance and network gain.
"""
function apply_sparsity!(W::AbstractMatrix, p::Float64)
    if !(0.0 < p <= 1.0)
        error("Sparsity probability p must be in (0, 1]")
    end
    mask = rand(size(W)...) .< p
    W .*= mask
    W ./= sqrt(p)
    return nothing
end

"""
    make_bernoulli_gaussian_sampler(p::Float64) -> Function

Returns a sampler that generates a sparse Bernoulli-Gaussian weight matrix.
Each connection exists with probability `p` and its non-zero values follow a Gaussian
distribution scaled to maintain the overall gain `g`.
"""
function make_bernoulli_gaussian_sampler(p::Float64)
    gaussian_sampler! = make_gaussian_sampler()
    function bg_sampler!(W::AbstractMatrix, N::Int, g::Float64)
        gaussian_sampler!(W, N, g)
        apply_sparsity!(W, p)
    end
    return bg_sampler!
end
