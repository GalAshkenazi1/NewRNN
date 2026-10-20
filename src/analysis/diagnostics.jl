# analysis/diagnostics.jl — temporal diagnostics: mean-activity autocorrelation and direct
# trajectory divergence between a network and a perturbed copy.

using Statistics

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
