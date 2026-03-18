# core.jl — RNN struct, dispatch types, and core dynamics functions

using ForwardDiff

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
    struct DynamicsBundle{D<:Function, J<:Function, A<:Function}

Couples a dynamics step function with its corresponding jacobian function, along with the activation function.

This ensures that the step rule and jacobian computation are always paired with the same activation function,
preventing silent errors when activation and jacobian don't match.

The bundle is callable (via overload), so it can be used in place of a raw dynamics function.

# Fields
- `step!::D`: Callable with signature `f!(state, W, input, _mv_buf, _act_buf) -> nothing`.
  The activation is closed over in this closure.
- `jacobian!::J`: Callable with signature `f!(J, state, W, dt, _temp, _pre_act_buf) -> nothing`.
  The activation and its derivative are closed over in this closure.
- `activation::A`: The activation function used by both step and jacobian.
"""
struct DynamicsBundle{D<:Function, J<:Function, A<:Function}
    step!      :: D
    jacobian!  :: J
    activation :: A
end

# Make DynamicsBundle callable, so `bundle(state, W, ...)` delegates to `bundle.step!()`
function (b::DynamicsBundle)(state::AbstractVector, W::AbstractMatrix, input::AbstractVector,
                             _mv_buf::AbstractVector, _act_buf::AbstractVector)
    b.step!(state, W, input, _mv_buf, _act_buf)
end

"""
    mutable struct RNN{S<:Function, D<:DynamicsBundle}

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
- `dynamics!::D`: DynamicsBundle encapsulating the step rule, jacobian computation, and activation function.
  - Access activation via: `rnn.dynamics!.activation`
  - Call step via callable: `rnn.dynamics!(state, W, input, ...)`
  - Access jacobian via field: `rnn.dynamics!.jacobian!(J, state, W, dt, _temp, _pre_act_buf)`

The two type parameters ensure full type stability and compiler inlining of all dynamics.
"""
mutable struct RNN{S<:Function, D<:DynamicsBundle}
    N               :: Int
    g               :: Float64
    state           :: Vector{Float64}
    W               :: Matrix{Float64}
    W_buffer        :: Matrix{Float64}
    _mv_buf         :: Vector{Float64}
    _act_buf        :: Vector{Float64}
    weight_sampler! :: S
    dynamics!       :: D
end

"""
    RNN(N, g, weight_sampler!, dynamics!) -> RNN{S,D}

Construct an RNN with given parameters. All buffers are pre-allocated.
The quenched weight matrix W is initialized by calling weight_sampler!(W, N, g).

# Arguments
- `N::Int`: Number of neurons.
- `g::Float64`: Gain parameter.
- `weight_sampler!::Function`: In-place closure with signature `f!(W::Matrix, N::Int, g::Float64)`.
- `dynamics!::DynamicsBundle`: Bundle coupling the step rule with its jacobian. The activation
  function is obtained from `dynamics!.activation`.
"""
function RNN(N::Int, g::Float64, weight_sampler!::Function, dynamics!::DynamicsBundle)
    state    = zeros(Float64, N)
    W        = zeros(Float64, N, N)
    W_buffer = zeros(Float64, N, N)
    _mv_buf  = zeros(Float64, N)
    _act_buf = zeros(Float64, N)

    # Initialize quenched weights once
    weight_sampler!(W, N, g)

    RNN(N, g, state, W, W_buffer, _mv_buf, _act_buf, weight_sampler!, dynamics!)
end

"""
    RNN(N, g, weight_sampler!, activation) -> RNN

Convenience constructor: defaults to PostActivation dynamics (Paper 2 style: x = φ(W·x + I)).
Internally calls `make_discrete_post_activation(activation)` to create the DynamicsBundle.
"""
function RNN(N::Int, g::Float64, weight_sampler!::Function, activation::Function)
    RNN(N, g, weight_sampler!, make_discrete_post_activation(activation))
end

# ===== Dynamics factories =====

"""
    make_discrete_post_activation(activation) -> DynamicsBundle

Factory that returns a DynamicsBundle for Paper 2 style: x_{t+1} = φ(W·x_t + input).

The state represents post-activation values. The bundle couples the step rule with
the corresponding jacobian computation. Both the step and jacobian close over the
provided activation function and its derivative.

# Arguments
- `activation::Function`: Activation function φ(x).
"""
function make_discrete_post_activation(activation::Function)
    activation_prime = x -> ForwardDiff.derivative(activation, x)

    function discrete_post_activation_step!(state::AbstractVector, W::AbstractMatrix, input::AbstractVector,
                                    _mv_buf::AbstractVector, _act_buf::AbstractVector)
        mul!(_mv_buf, W, state)          # _mv_buf = W * state
        _mv_buf .+= input                # _mv_buf += input
        state .= activation.(_mv_buf)    # state = φ(_mv_buf)
    end

    function discrete_post_jacobian!(J::AbstractMatrix, state::AbstractVector, W::AbstractMatrix,
                            _dt::Float64, _temp::AbstractVector, _pre_act_buf::AbstractVector)
        # For post-activation, dt is ignored (included for interface uniformity)
        # _pre_act_buf contains W*x_prev + input (computed during the step), which is φ^{-1}(state)
        # J[i,j] = φ'(pre_act_i) * W[i,j]
        @inbounds for j in axes(W, 2)
            for i in axes(W, 1)
                J[i, j] = activation_prime(_pre_act_buf[i]) * W[i, j]
            end
        end
    end

    return DynamicsBundle(discrete_post_activation_step!, discrete_post_jacobian!, activation)
end

"""
    make_leaky_pre_activation(activation, dt=0.1) -> DynamicsBundle

Factory that returns a DynamicsBundle for leaky pre-activation style (Euler integration):
h_{t+1} = h_t + dt·(-h_t + W·φ(h_t) + input).

The state represents pre-activation values (membrane potentials). The bundle couples the step rule
with the corresponding jacobian computation. Both `dt` and the activation and its derivative
are captured in the closure.

# Arguments
- `activation::Function`: Activation function φ(x).
- `dt::Float64`: Euler integration timestep (default 0.1).
"""
function make_leaky_pre_activation(activation::Function, dt::Float64 = 0.1)
    activation_prime = x -> ForwardDiff.derivative(activation, x)

    function leaky_pre_activation_step!(state::AbstractVector, W::AbstractMatrix, input::AbstractVector,
                                   _mv_buf::AbstractVector, _act_buf::AbstractVector)
        _act_buf .= activation.(state)   # _act_buf = φ(state)
        mul!(_mv_buf, W, _act_buf)       # _mv_buf = W * φ(state)
        _mv_buf .-= state                # _mv_buf = W·φ(state) - state
        _mv_buf .+= input                # _mv_buf += input
        state   .+= dt .* _mv_buf        # state += dt * _mv_buf (Euler step)
    end

    function leaky_pre_jacobian!(J::AbstractMatrix, state::AbstractVector, W::AbstractMatrix,
                           _dt_arg::Float64, _temp::AbstractVector, _pre_act_buf::AbstractVector)
        # For pre-activation dynamics, state IS the pre-activation value
        # dt is captured from the factory closure; _dt_arg and _pre_act_buf are ignored (for interface uniformity)
        N = size(W, 1)

        # Initialize J = I - dt*I = (1 - dt)*I
        J .= 0.0
        for i in 1:N
            J[i, i] = 1.0 - dt
        end

        # Compute φ'(h) in _temp
        _temp .= activation_prime.(state)

        # J += dt * W * diag(φ'(h))
        @inbounds for j in 1:N
            for i in 1:N
                J[i, j] += dt * W[i, j] * _temp[j]
            end
        end
    end

    return DynamicsBundle(leaky_pre_activation_step!, leaky_pre_jacobian!, activation)
end

"""
    make_leaky_post_activation(activation, dt=0.1) -> DynamicsBundle

Factory that returns a DynamicsBundle for leaky post-activation rate model (Euler integration):
r_{t+1} = r_t + dt·(-r_t + W·φ(W·r_t + input)).

The state represents post-activation rates r. The pre-activation values h = W·r + input are
computed during the step and stored in `_mv_buf`, which is passed to the jacobian as `_pre_act_buf`.
Both `dt` and the activation and its derivative are captured in the closure.

# Arguments
- `activation::Function`: Activation function φ(x).
- `dt::Float64`: Euler integration timestep (default 0.1).
"""
function make_leaky_post_activation(activation::Function, dt::Float64 = 0.1)
    activation_prime = x -> ForwardDiff.derivative(activation, x)

    function leaky_post_activation_step!(state::AbstractVector, W::AbstractMatrix, input::AbstractVector,
                                    _mv_buf::AbstractVector, _act_buf::AbstractVector)
        mul!(_mv_buf, W, state)              # _mv_buf = W * r (pre-activation h)
        _mv_buf .+= input                    # _mv_buf = W*r + input
        _act_buf .= activation.(_mv_buf)     # _act_buf = φ(h)
        state .+= dt .* (_act_buf .- state)  # r += dt * (φ(h) - r)
    end

    function leaky_post_jacobian!(J::AbstractMatrix, state::AbstractVector, W::AbstractMatrix,
                            _dt_arg::Float64, _temp::AbstractVector, _pre_act_buf::AbstractVector)
        # For leaky post-activation dynamics, state represents post-activation rates r
        # _pre_act_buf contains h = W*r + input (computed during the step)
        # Jacobian of r_{t+1} = r_t + dt*(φ(h) - r_t) w.r.t. r_t is:
        # J = (1 - dt)*I + dt * diag(φ'(h)) * W
        N = size(W, 1)

        # Initialize J = (1 - dt)*I
        J .= 0.0
        for i in 1:N
            J[i, i] = 1.0 - dt
        end

        # Compute φ'(h_i) in _temp, where h = _pre_act_buf
        _temp .= activation_prime.(_pre_act_buf)

        # J[i,j] += dt * φ'(h_i) * W[i,j]
        @inbounds for j in 1:N
            for i in 1:N
                J[i, j] += dt * _temp[i] * W[i, j]
            end
        end
    end

    return DynamicsBundle(leaky_post_activation_step!, leaky_post_jacobian!, activation)
end

"""
    make_discrete_linear() -> DynamicsBundle

Factory that returns a DynamicsBundle for pure linear dynamics (no activation):
x_{t+1} = W·x_t + input.

This is a baseline model with the identity function as activation (φ(z) = z, φ'(z) = 1).
The state represents post-activation values. The jacobian is exactly the weight matrix W.

# Returns
A DynamicsBundle with `identity` as the activation function.
"""
function make_discrete_linear()
    function discrete_linear_step!(state::AbstractVector, W::AbstractMatrix, input::AbstractVector,
                                    _mv_buf::AbstractVector, _act_buf::AbstractVector)
        mul!(_mv_buf, W, state)  # _mv_buf = W * x
        _mv_buf .+= input        # _mv_buf += input
        state .= _mv_buf         # x = W*x + input
    end

    function discrete_linear_jacobian!(J::AbstractMatrix, state::AbstractVector, W::AbstractMatrix,
                            _dt::Float64, _temp::AbstractVector, _pre_act_buf::AbstractVector)
        # For linear dynamics, the jacobian is exactly W
        # All other arguments (state, dt, _temp, _pre_act_buf) are ignored
        J .= W
    end

    return DynamicsBundle(discrete_linear_step!, discrete_linear_jacobian!, identity)
end

# ===== Step functions =====

"""
    step!(rnn::RNN, input::AbstractVector, ::Quenched) -> nothing

Execute one RNN step using the quenched (fixed) weight matrix W.

Calls rnn.dynamics! with W, delegating the update rule choice to the stored dynamics callable.
The activation function is obtained from rnn.dynamics!.activation (closed over in the step closure).
"""
function step!(rnn::RNN, input::AbstractVector, ::Quenched)
    rnn.dynamics!(rnn.state, rnn.W, input, rnn._mv_buf, rnn._act_buf)
end

"""
    step!(rnn::RNN, input::AbstractVector, ::Annealed) -> nothing

Execute one RNN step, resampling the weight matrix W_buffer in-place first.

Calls rnn.weight_sampler!(W_buffer, N, g) to draw new weights, then delegates to rnn.dynamics!.

This is the zero-allocation Annealed hot loop: weight_sampler! is in-place, dynamics! uses
pre-allocated buffers. The activation function is obtained from rnn.dynamics!.activation.
"""
function step!(rnn::RNN, input::AbstractVector, ::Annealed)
    rnn.weight_sampler!(rnn.W_buffer, rnn.N, rnn.g)  # resample into buffer (in-place)
    rnn.dynamics!(rnn.state, rnn.W_buffer, input, rnn._mv_buf, rnn._act_buf)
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

# Performance
Uses function barriers to eliminate type-checking inside the hot loop.
The specific loop method is selected via multiple dispatch before iteration begins.
"""
function run_simulation!(rnn::RNN, T::Int, wmode::Union{Quenched,Annealed};
                         inputs::Union{Matrix{Float64}, Vector{Float64}, Nothing} = nothing,
                         warmup_T::Int = 0,
                         record::Bool = true)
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

    # Pre-allocate output trajectory if recording
    trajectory = record ? zeros(Float64, N, T - warmup_T) : nothing

    # Dispatch to the correct branch-free loop via multiple dispatch
    _run_loop!(rnn, T, wmode, inputs, warmup_T, trajectory)

    return trajectory
end

# Function barrier: Nothing inputs case
# Allocates _zero_input once outside the loop
function _run_loop!(rnn::RNN, T::Int, wmode::Union{Quenched,Annealed},
                    ::Nothing, warmup_T::Int, trajectory)
    _zero_input = zeros(Float64, rnn.N)
    for t in 1:T
        step!(rnn, _zero_input, wmode)
        if trajectory !== nothing && t > warmup_T
            trajectory[:, t - warmup_T] .= rnn.state
        end
    end
end

# Function barrier: AbstractVector inputs case
# Passes the same vector to step! at each iteration (zero allocation)
function _run_loop!(rnn::RNN, T::Int, wmode::Union{Quenched,Annealed},
                    inputs::AbstractVector{Float64}, warmup_T::Int, trajectory)
    for t in 1:T
        step!(rnn, inputs, wmode)
        if trajectory !== nothing && t > warmup_T
            trajectory[:, t - warmup_T] .= rnn.state
        end
    end
end

# Function barrier: AbstractMatrix inputs case
# Uses @view to pass one column per iteration
function _run_loop!(rnn::RNN, T::Int, wmode::Union{Quenched,Annealed},
                    inputs::AbstractMatrix{Float64}, warmup_T::Int, trajectory)
    for t in 1:T
        step!(rnn, @view(inputs[:, t]), wmode)
        if trajectory !== nothing && t > warmup_T
            trajectory[:, t - warmup_T] .= rnn.state
        end
    end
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
