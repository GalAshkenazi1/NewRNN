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
        set_gain!(local_rnn, gains[i])      # Scale frozen W to new gain (no redraw)
        reset_state!(local_rnn)             # Reset to zero state
        mles[i] = compute_mle(local_rnn, T, warmup_T, wmode)
    end
    return mles
end

"""
    run_scaling_experiment(; Ns, alpha, g, num_realizations, k_exponents,
                             warmup_T, T_analyze, filepath) -> nothing

Run a scaling experiment measuring chaotic attractor dimensionality (Lyapunov Dimension D_L
and Participation Ratio PR) across a range of network sizes N.

Results are written to a CSV file in append mode immediately after each realization completes,
making the experiment crash-safe. If the file does not exist, it is created and the header row
is written first. Resuming after a crash appends new rows without duplicating the header.

# Arguments (keyword-only)
- `Ns::AbstractVector{Int}`: Network sizes to sweep over.
- `alpha::Float64`: Tail index of the symmetric α-stable weight distribution (0 < α ≤ 2).
- `g::Float64`: Gain parameter passed to the weight sampler.
- `num_realizations::Int`: Number of independent weight realizations per network size.
- `k_exponents::Int`: Number of Lyapunov exponents to compute (limits spectrum to top k).
- `warmup_T::Int`: Steps to run before analysis to settle the state onto the chaotic attractor.
- `T_analyze::Int`: Steps used for both the PR trajectory recording and the Lyapunov QR sweep.
- `filepath::String`: Path to the output CSV file.

# Output CSV columns
`N, alpha, g, realization, seed, mle, lyapunov_dim, pr`

# Reproducibility
All seeds are pre-generated from the ambient RNG before any `Random.seed!` call to avoid
a deterministically correlated seed chain. Each realization's seed is stored in the CSV;
to reproduce realization r: call `Random.seed!(seed)`, then construct `RNN(N, g, sampler, dynamics)`.

# Notes
- Uses discrete post-activation dynamics `x_{t+1} = tanh(W·x)`.
- The zero state is a fixed point of tanh dynamics, so the state is initialized with `randn!`
  immediately after construction (reproducible because the RNG is already seeded at that point).
- The Lyapunov spectrum is computed with `warmup_T=0` because the state is already on the
  attractor after the explicit warmup and PR trajectory runs.
"""
function run_scaling_experiment(;
    Ns                :: AbstractVector{Int},
    alpha             :: Float64,
    g                 :: Float64,
    num_realizations  :: Int,
    k_exponents       :: Int,
    warmup_T          :: Int,
    T_analyze         :: Int,
    filepath          :: String
)
    # Pre-generate all seeds from the ambient RNG before any Random.seed! call.
    # Drawing seeds inside the loop after seeding would create a deterministically
    # correlated chain (seed_{r+1} derived from seed_r's RNG state).
    total_runs = length(Ns) * num_realizations
    seeds = rand(UInt32, total_runs)

    # Closures are stateless w.r.t. the RNG; create once and reuse across all N and r.
    sampler  = make_symmetric_stable_sampler(alpha)
    dynamics = make_discrete_post_activation(tanh)

    # Open in append mode; write header only if the file does not yet exist.
    write_header = !isfile(filepath)
    open(filepath, "a") do io
        write_header && println(io, "N,alpha,g,realization,seed,mle,lyapunov_dim,pr")

        run_idx = 1
        for N in Ns
            for r in 1:num_realizations
                seed = seeds[run_idx]
                run_idx += 1

                # Seed the global RNG so that both W and the initial state are reproducible.
                Random.seed!(seed)
                rnn = RNN(N, g, sampler, dynamics)
                randn!(rnn.state)   # escape the tanh(W·0)=0 fixed point

                # --- Step 1: warmup — drive state onto the chaotic attractor ---
                run_simulation!(rnn, warmup_T, Quenched())

                # --- Step 2: PR analysis — record full trajectory, compute PR ---
                trajectory, rec = create_full_trajectory_recorder(rnn.state, T_analyze)
                run_simulation!(rnn, T_analyze, Quenched(); recorder=rec)
                pr = compute_participation_ratio(trajectory).pr

                # --- Step 3: Lyapunov analysis — state still on attractor, no extra warmup ---
                spectrum = extract_lyapunov_spectrum(rnn, T_analyze, 0, Quenched();
                                                     k=k_exponents)
                mle = spectrum[1]
                dl  = compute_lyapunov_dimension(spectrum)

                # Write row and flush immediately so the result survives a crash.
                println(io, "$N,$alpha,$g,$r,$seed,$mle,$dl,$pr")
                flush(io)
            end
        end
    end

    return nothing
end
