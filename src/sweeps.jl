# sweeps.jl — Parallel parameter sweep utilities

using Base.Threads

"""
    threaded_gain_sweep(rnn_base::RNN, gains::AbstractVector{Float64}, T::Int, warmup_T::Int,
                        wmode::Union{Quenched, Annealed}) -> Vector{Float64}

Compute the maximal Lyapunov exponent (MLE) across a range of gain parameters in parallel.

Uses `Threads.@threads` to distribute gain values across available CPU threads. Each thread
independently deepcopies the base RNN, applies a new gain value, and computes the MLE.
Thread safety is ensured by the `deepcopy` operation, which gives each thread its own
buffers and state.

# Arguments
- `rnn_base::RNN`: Base RNN to use as template for the sweep.
- `gains::AbstractVector{Float64}`: Vector of gain values to sweep over.
- `T::Int`: Number of simulation steps per gain value.
- `warmup_T::Int`: Number of warmup steps (not recorded).
- `wmode::Union{Quenched, Annealed}`: Weight mode (Quenched for fixed W, Annealed for resampling).

# Returns
- `mles::Vector{Float64}`: Vector of maximal Lyapunov exponents, one per gain value,
  in the same order as `gains`.

# Example
```julia
gains = [0.5, 0.7, 1.0, 1.2, 1.5]
mles = threaded_gain_sweep(rnn, gains, 500, 100, Quenched())
# mles[i] contains the MLE for gains[i]
```

# Thread Safety
Each thread calls `deepcopy(rnn_base)` to create an independent RNN with its own state
and buffers. This ensures no shared mutable state and prevents buffer collisions.
"""
function threaded_gain_sweep(rnn_base::RNN, gains::AbstractVector{Float64},
                              T::Int, warmup_T::Int, wmode::Union{Quenched, Annealed})
    mles = zeros(Float64, length(gains))
    Threads.@threads for i in eachindex(gains)
        local_rnn = deepcopy(rnn_base)      # Thread-safe: each thread owns its buffers
        set_gain!(local_rnn, gains[i])      # Resample W at new gain
        reset_state!(local_rnn)             # Reset to zero state
        mles[i] = compute_mle(local_rnn, T, warmup_T, wmode)
    end
    return mles
end
