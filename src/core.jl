# core.jl — RNN struct, dispatch types, and core dynamics functions

"""
    struct Quenched end

Marker type for step! dispatch: use fixed weight matrix W.
"""
struct Quenched end

"""
    struct Annealed end

Marker type for step! dispatch: resample weight matrix W_buffer at each step.
"""
struct Annealed end

"""
    struct DynamicsBundle{D<:Function, J<:Function}

Couples a dynamics step function with its corresponding jacobian function.

This ensures that the step rule and jacobian computation are always paired and cannot be mismatched.
The bundle is callable (via overload), so it can be used in place of a raw dynamics function.

# Fields
- `step!::D`: Callable with signature `f!(state, W, input, _mv_buf, _act_buf, activation) -> nothing`.
- `jacobian!::J`: Callable with signature `f!(J, state, W, dt, _temp) -> nothing`.
"""
struct DynamicsBundle{D<:Function, J<:Function}
    step!     :: D
    jacobian! :: J
end

# Make DynamicsBundle callable, so `bundle(state, W, ...)` delegates to `bundle.step!()`
function (b::DynamicsBundle)(state::AbstractVector, W::AbstractMatrix, input::AbstractVector,
                             _mv_buf::AbstractVector, _act_buf::AbstractVector, activation::Function)
    b.step!(state, W, input, _mv_buf, _act_buf, activation)
end

"""
    mutable struct RNN{S<:Function, A<:Function, D<:DynamicsBundle}

A recurrent neural network with type-stable, zero-allocation design.

# Fields
- `N::Int`: Number of neurons.
- `g::Float64`: Gain parameter controlling weight magnitude.
- `state::Vector{Float64}`: Current neural state (size N).
- `W::Matrix{Float64}`: Quenched (fixed) weight matrix (size N×N).
- `W_buffer::Matrix{Float64}`: Pre-allocated buffer for Annealed weight resampling (size N×N).
- `_mv_buf::Vector{Float64}`: Pre-allocated buffer for matrix-vector products (size N).
- `_act_buf::Vector{Float64}`: Pre-allocated buffer for activation outputs (size N).
- `weight_sampler!::S`: In-place weight sampler closure: `f!(W, N, g) -> nothing`.
- `activation::A`: Element-wise activation function: `f(x) -> y`.
- `dynamics!::D`: DynamicsBundle encapsulating the step rule and jacobian computation.
  - Access step via callable: `rnn.dynamics!(state, W, input, ...)`
  - Access jacobian via field: `rnn.dynamics!.jacobian!(J, state, W, dt, _temp)`

The three type parameters ensure full type stability and compiler inlining of all dynamics.
"""
mutable struct RNN{S<:Function, A<:Function, D<:DynamicsBundle}
    N               :: Int
    g               :: Float64
    state           :: Vector{Float64}
    W               :: Matrix{Float64}
    W_buffer        :: Matrix{Float64}
    _mv_buf         :: Vector{Float64}
    _act_buf        :: Vector{Float64}
    weight_sampler! :: S
    activation      :: A
    dynamics!       :: D
end

"""
    RNN(N, g, weight_sampler!, activation, dynamics!) -> RNN{S,A,D}

Construct an RNN with given parameters. All buffers are pre-allocated.
The quenched weight matrix W is initialized by calling weight_sampler!(W, N, g).

# Arguments
- `N::Int`: Number of neurons.
- `g::Float64`: Gain parameter.
- `weight_sampler!::Function`: In-place closure with signature `f!(W::Matrix, N::Int, g::Float64)`.
- `activation::Function`: Activation function.
- `dynamics!::DynamicsBundle`: Bundle coupling the step rule with its jacobian.
"""
function RNN(N::Int, g::Float64, weight_sampler!::Function, activation::Function, dynamics!::DynamicsBundle)
    state    = zeros(Float64, N)
    W        = zeros(Float64, N, N)
    W_buffer = zeros(Float64, N, N)
    _mv_buf  = zeros(Float64, N)
    _act_buf = zeros(Float64, N)

    # Initialize quenched weights once
    weight_sampler!(W, N, g)

    RNN(N, g, state, W, W_buffer, _mv_buf, _act_buf, weight_sampler!, activation, dynamics!)
end

"""
    RNN(N, g, weight_sampler!, activation) -> RNN

Convenience constructor: defaults to PostActivation dynamics (Paper 2 style: x = φ(W·x + I)).
"""
function RNN(N::Int, g::Float64, weight_sampler!::Function, activation::Function)
    RNN(N, g, weight_sampler!, activation, make_post_activation())
end

# ===== Dynamics factories =====

"""
    make_post_activation() -> DynamicsBundle

Factory that returns a DynamicsBundle for Paper 2 style: x_{t+1} = φ(W·x_t + input).

The state represents post-activation values. The bundle couples the step rule with
the corresponding jacobian computation.
"""
function make_post_activation()
    function post_activation_step!(state::AbstractVector, W::AbstractMatrix, input::AbstractVector,
                                    _mv_buf::AbstractVector, _act_buf::AbstractVector, activation::Function)
        mul!(_mv_buf, W, state)          # _mv_buf = W * state
        _mv_buf .+= input                # _mv_buf += input
        state .= activation.(_mv_buf)    # state = φ(_mv_buf)
    end
    function post_jacobian!(J::AbstractMatrix, state::AbstractVector, W::AbstractMatrix,
                            _dt::Float64, __temp::AbstractVector)
        # For post-activation, dt and _temp are ignored (included for interface uniformity)
        jacobian_post_activation!(J, state, W)
    end
    return DynamicsBundle(post_activation_step!, post_jacobian!)
end

"""
    make_pre_activation(dt=0.1) -> DynamicsBundle

Factory that returns a DynamicsBundle for Paper 1 style (Euler integration):
h_{t+1} = h_t + dt·(-h_t + W·φ(h_t) + input).

The state represents pre-activation values (membrane potentials). The bundle couples the step rule
with the corresponding jacobian computation. The `dt` parameter is captured in the closure,
ensuring that jacobian and step use the same timestep.

# Arguments
- `dt::Float64`: Euler integration timestep (default 0.1).
"""
function make_pre_activation(dt::Float64 = 0.1)
    function pre_activation_step!(state::AbstractVector, W::AbstractMatrix, input::AbstractVector,
                                   _mv_buf::AbstractVector, _act_buf::AbstractVector, activation::Function)
        _act_buf .= activation.(state)   # _act_buf = φ(state)
        mul!(_mv_buf, W, _act_buf)       # _mv_buf = W * φ(state)
        _mv_buf .-= state                # _mv_buf = W·φ(state) - state
        _mv_buf .+= input                # _mv_buf += input
        state   .+= dt .* _mv_buf        # state += dt * _mv_buf (Euler step)
    end
    function pre_jacobian!(J::AbstractMatrix, state::AbstractVector, W::AbstractMatrix,
                           _dt_arg::Float64, _temp::AbstractVector)
        # dt is captured from the factory closure; _dt_arg is ignored (for interface uniformity)
        jacobian_pre_activation!(J, state, W, dt, _temp)
    end
    return DynamicsBundle(pre_activation_step!, pre_jacobian!)
end

# ===== Step functions =====

"""
    step!(rnn::RNN, input::AbstractVector, ::Quenched) -> nothing

Execute one RNN step using the quenched (fixed) weight matrix W.

Calls rnn.dynamics! with W, delegating the update rule choice to the stored dynamics callable.
"""
function step!(rnn::RNN, input::AbstractVector, ::Quenched)
    rnn.dynamics!(rnn.state, rnn.W, input, rnn._mv_buf, rnn._act_buf, rnn.activation)
end

"""
    step!(rnn::RNN, input::AbstractVector, ::Annealed) -> nothing

Execute one RNN step, resampling the weight matrix W_buffer in-place first.

Calls rnn.weight_sampler!(W_buffer, N, g) to draw new weights, then delegates to rnn.dynamics!.

This is the zero-allocation Annealed hot loop: weight_sampler! is in-place, dynamics! uses
pre-allocated buffers.
"""
function step!(rnn::RNN, input::AbstractVector, ::Annealed)
    rnn.weight_sampler!(rnn.W_buffer, rnn.N, rnn.g)  # resample into buffer (in-place)
    rnn.dynamics!(rnn.state, rnn.W_buffer, input, rnn._mv_buf, rnn._act_buf, rnn.activation)
end

# ===== Simulation =====

"""
    run_simulation!(rnn::RNN, T::Int, wmode::Union{Quenched,Annealed};
                    inputs=nothing, warmup_T=0, record=true) -> Union{Matrix,Nothing}

Run the RNN for T timesteps.

# Arguments
- `rnn::RNN`: The RNN to simulate.
- `T::Int`: Number of timesteps to run.
- `wmode::Union{Quenched,Annealed}`: Weight mode dispatch (Quenched or Annealed).
- `inputs::Union{Matrix,Vector,Nothing}`: Optional input.
  - Matrix: N×T input matrix, one column per timestep.
  - Vector: N-element constant input, reused at every timestep (zero allocation).
  - Nothing: zero input is used.
- `warmup_T::Int`: Number of warmup steps (not recorded). Default: 0.
- `record::Bool`: Whether to record and return the trajectory. Default: true.

# Returns
- If `record=true`: N×(T-warmup_T) matrix of post-warmup hidden states.
- If `record=false`: nothing (runs simulation but discards states).

# Zero-allocation guarantee
Uses a single pre-allocated `_zero_input = zeros(N)` vector for zero-input case.
For constant vector input, reuses the same vector without allocation.
"""
function run_simulation!(rnn::RNN, T::Int, wmode::Union{Quenched,Annealed};
                         inputs::Union{Matrix{Float64}, Vector{Float64}, Nothing} = nothing,
                         warmup_T::Int = 0,
                         record::Bool = true)
    N = rnn.N

    # Validate inputs
    if inputs isa AbstractMatrix
        if size(inputs, 1) != N || size(inputs, 2) != T
            error("inputs matrix must be N×T = $(N)×$(T), got $(size(inputs))")
        end
    elseif inputs isa AbstractVector
        if length(inputs) != N
            error("inputs vector must have length N=$(N), got $(length(inputs))")
        end
    end

    # Pre-allocate output trajectory if recording
    trajectory = record ? zeros(Float64, N, T - warmup_T) : nothing

    # Pre-allocate zero-input vector (reused across steps)
    _zero_input = zeros(Float64, N)

    # Run simulation
    for t in 1:T
        # Get input for this step
        input_t = if inputs isa AbstractMatrix
            @view inputs[:, t]
        elseif inputs isa AbstractVector
            inputs
        else
            _zero_input
        end

        # Execute step
        step!(rnn, input_t, wmode)

        # Record state if past warmup
        if record && t > warmup_T
            trajectory[:, t - warmup_T] .= rnn.state
        end
    end

    return trajectory
end

"""
    reset_state!(rnn::RNN, state_init::Union{Vector,Nothing}=nothing) -> nothing

Reset the RNN state to zero (or to a provided initial state).

# Arguments
- `rnn::RNN`: The RNN to reset.
- `state_init::Union{Vector,Nothing}`: Optional initial state. If nothing, uses zeros.
"""
function reset_state!(rnn::RNN, state_init::Union{Vector{Float64}, Nothing} = nothing)
    if state_init === nothing
        rnn.state .= 0.0
    else
        if length(state_init) != rnn.N
            error("state_init must have length N=$(rnn.N), got $(length(state_init))")
        end
        rnn.state .= state_init
    end
end
