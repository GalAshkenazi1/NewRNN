# simulate.jl — Simulation engine: run_simulation!, _run_loop!, reset_state!

"""
    reset_state!(rnn::RNN, state_init::Union{AbstractVector,Nothing}=nothing) -> nothing

Reset the RNN state to zero (or to a provided initial state).

# Arguments
- `rnn::RNN`: The RNN to reset.
- `state_init::Union{AbstractVector,Nothing}`: Optional initial state. If nothing, uses zeros.
"""
function reset_state!(rnn::RNN, state_init::Union{AbstractVector, Nothing} = nothing)
    if state_init === nothing
        rnn.state .= 0.0
    else
        if length(state_init) != rnn.N
            error("state_init must have length N=$(rnn.N), got $(length(state_init))")
        end
        rnn.state .= state_init
    end
end

"""
    run_simulation!(rnn::RNN, T::Int, wmode::Union{Quenched,Annealed};
                    inputs=nothing, warmup_T=0, recorder=nothing) -> nothing

Run the RNN for T timesteps. This is a pure function that only mutates the RNN state.
All data collection is handled via the recorder closure.

# Arguments
- `rnn::RNN`: The RNN to simulate.
- `T::Int`: Number of timesteps to run.
- `wmode::Union{Quenched,Annealed}`: Weight mode dispatch (Quenched or Annealed).
- `inputs::Union{Matrix,Vector,Function,Nothing}`: Optional input.
  - Matrix: N×T input matrix, one column per timestep.
  - Vector: N-element constant input, reused at every timestep (zero allocation).
  - Function: Called as `inputs(t)` at each timestep; should return an N-element vector.
  - Nothing: zero input is used.
- `warmup_T::Int`: Number of warmup steps (not recorded). Default: 0.
- `recorder::Union{Function, Tuple, AbstractVector, Nothing}`: Optional recorder to save state at each step.
  - Function: Called as `recorder(state, t)` after warmup at each step.
  - Tuple or AbstractVector of Functions: Automatically combined into a single recorder.
  - Nothing: No recording (default).

# Returns
Always `nothing`. All output routing is via the provided recorder function.

# Performance
Uses function barriers to eliminate type-checking inside the hot loop.
The specific loop method is selected via multiple dispatch before iteration begins.
Tuple/Vector of recorders are auto-combined using `foreach` for compiler unrolling.
"""
function run_simulation!(rnn::RNN, T::Int, wmode::Union{Quenched,Annealed};
                         inputs::Union{AbstractMatrix, AbstractVector, Function, Nothing} = nothing,
                         warmup_T::Int = 0,
                         recorder::Union{Function, Tuple, AbstractVector, Nothing} = nothing)
    N = rnn.N

    # Input validation
    if inputs isa AbstractMatrix
        if size(inputs, 1) != N || size(inputs, 2) != T
            error("inputs matrix must be N×T = $(N)×$(T), got $(size(inputs))")
        end
    elseif inputs isa AbstractVector
        if length(inputs) != N
            error("inputs vector must have length N=$(N), got $(length(inputs))")
        end
    end

    # Auto-combine multiple recorders if a collection is passed
    actual_recorder = if recorder isa Tuple || recorder isa AbstractVector
        combine_recorders(recorder...)
    else
        recorder
    end

    # Dispatch to the correct branch-free loop via multiple dispatch
    _run_loop!(rnn, T, wmode, inputs, warmup_T, actual_recorder)

    return nothing
end

# Function barrier: Nothing inputs case
# Allocates _zero_input once outside the loop, on the same device and type as rnn.state
function _run_loop!(rnn::RNN, T::Int, wmode::Union{Quenched,Annealed},
                    ::Nothing, warmup_T::Int, recorder)
    _zero_input = similar(rnn.state)
    fill!(_zero_input, 0)
    for t in 1:T
        step!(rnn, _zero_input, wmode)
        if recorder !== nothing && t > warmup_T
            recorder(rnn.state, t - warmup_T)
        end
    end
end

# Function barrier: AbstractVector inputs case
# Passes the same vector to step! at each iteration (zero allocation)
function _run_loop!(rnn::RNN, T::Int, wmode::Union{Quenched,Annealed},
                    inputs::AbstractVector, warmup_T::Int, recorder)
    for t in 1:T
        step!(rnn, inputs, wmode)
        if recorder !== nothing && t > warmup_T
            recorder(rnn.state, t - warmup_T)
        end
    end
end

# Function barrier: AbstractMatrix inputs case
# Uses @view to pass one column per iteration
function _run_loop!(rnn::RNN, T::Int, wmode::Union{Quenched,Annealed},
                    inputs::AbstractMatrix, warmup_T::Int, recorder)
    for t in 1:T
        step!(rnn, @view(inputs[:, t]), wmode)
        if recorder !== nothing && t > warmup_T
            recorder(rnn.state, t - warmup_T)
        end
    end
end

# ===== Function inputs case =====

# Function barrier: Function inputs case
# Calls inputs(t) at each step to obtain the current input vector
function _run_loop!(rnn::RNN, T::Int, wmode::Union{Quenched,Annealed},
                    inputs::Function, warmup_T::Int, recorder)
    for t in 1:T
        curr_input = inputs(t)
        step!(rnn, curr_input, wmode)
        if recorder !== nothing && t > warmup_T
            recorder(rnn.state, t - warmup_T)
        end
    end
end

"""
    make_white_noise_input(N::Int, sigma::Float64) -> Function

Creates a functional input that generates independent white noise at each timestep.
Returns a function `(t) -> Vector` where each element is drawn from N(0, sigma^2).

Uses a pre-allocated buffer updated in-place via `randn!` for zero per-step allocation.
"""
function make_white_noise_input(N::Int, sigma::Float64)
    buf = zeros(Float64, N)
    return (_) -> begin
        randn!(buf)
        buf .*= sigma
        return buf
    end
end

"""
    make_ou_input(N::Int, tau::Float64, sigma::Float64, dt::Float64) -> Function

Creates a functional input that generates an Ornstein-Uhlenbeck (Red Noise) process.
The process has a correlation time `tau` and noise magnitude `sigma`.

The state is integrated via the Euler-Maruyama scheme:
    x(t+dt) = x(t) - (dt/τ) * x(t) + σ * sqrt(dt) * ξ,  ξ ~ N(0, 1)

The stationary variance is `sigma^2 * tau / 2` (in continuous time), approached
as the process runs. The autocorrelation decays as `exp(-|Δt| / tau)`.

Returns a closure `(_) -> state` that updates and returns the N-dimensional OU state
vector in-place at each call. Both the OU state and white noise buffers are
pre-allocated outside the closure to ensure zero per-step allocations.

# Arguments
- `N::Int`: Dimensionality of the noise vector.
- `tau::Float64`: Correlation time (mean-reversion timescale, must be > 0).
- `sigma::Float64`: Noise magnitude (diffusion coefficient).
- `dt::Float64`: Integration timestep (must be > 0 and < tau for stability).
"""
function make_ou_input(N::Int, tau::Float64, sigma::Float64, dt::Float64)
    if tau <= 0.0
        error("tau must be > 0, got $tau")
    end
    if dt <= 0.0
        error("dt must be > 0, got $dt")
    end

    # Internal state of the OU process (initialized at zero = process mean)
    ou_state = zeros(Float64, N)
    # Pre-allocated buffer for the white noise component ξ
    noise_buf = zeros(Float64, N)

    # Pre-compute loop constants to avoid redundant arithmetic inside the hot path
    decay_factor = dt / tau
    diffusion_factor = sigma * sqrt(dt)

    return (_) -> begin
        # Generate standard normal noise in-place
        randn!(noise_buf)

        # Euler-Maruyama update: x += -decay*x + diffusion*ξ
        @simd for i in 1:N
            @inbounds ou_state[i] += -decay_factor * ou_state[i] + diffusion_factor * noise_buf[i]
        end

        return ou_state
    end
end
