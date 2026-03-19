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
    mutable struct RNN{S<:Function, D<:DynamicsBundle, V<:AbstractVector, M<:AbstractMatrix}

A recurrent neural network with type-stable, zero-allocation design.
Parameterized on array types to support GPU arrays (CuArray) and other implementations.

# Type Parameters
- `S<:Function`: Weight sampler closure type
- `D<:DynamicsBundle`: Dynamics bundle type
- `V<:AbstractVector`: Vector type for state and buffers (default: Vector{Float64})
- `M<:AbstractMatrix`: Matrix type for weights (default: Matrix{Float64})

# Fields
- `N::Int`: Number of neurons.
- `g::Float64`: Gain parameter controlling weight magnitude.
- `state::V`: Current neural state (size N).
- `W::M`: Quenched (fixed) weight matrix (size N×N).
- `W_buffer::M`: Pre-allocated buffer for Annealed weight resampling (size N×N).
- `_mv_buf::V`: Pre-allocated buffer for matrix-vector products (size N).
- `_act_buf::V`: Pre-allocated buffer for activation outputs (size N).
- `weight_sampler!::S`: In-place weight sampler closure: `f!(W, N, g) -> nothing`.
- `dynamics!::D`: DynamicsBundle encapsulating the step rule, jacobian computation, and activation function.
  - Access activation via: `rnn.dynamics!.activation`
  - Call step via callable: `rnn.dynamics!(state, W, input, ...)`
  - Access jacobian via field: `rnn.dynamics!.jacobian!(J, state, W, dt, _temp, _pre_act_buf)`

The four type parameters ensure full type stability and compiler inlining of all dynamics,
and allow seamless use with GPU arrays.
"""
mutable struct RNN{S<:Function, D<:DynamicsBundle, V<:AbstractVector, M<:AbstractMatrix}
    N               :: Int
    g               :: Float64
    state           :: V
    W               :: M
    W_buffer        :: M
    _mv_buf         :: V
    _act_buf        :: V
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
r_{t+1} = r_t + dt·(-r_t + φ(W·r_t + input)).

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
                    inputs=nothing, warmup_T=0, recorder=nothing) -> nothing

Run the RNN for T timesteps. This is a pure function that only mutates the RNN state.
All data collection is handled via the recorder closure.

# Arguments
- `rnn::RNN`: The RNN to simulate.
- `T::Int`: Number of timesteps to run.
- `wmode::Union{Quenched,Annealed}`: Weight mode dispatch (Quenched or Annealed).
- `inputs::Union{Matrix,Vector,Nothing}`: Optional input.
  - Matrix: N×T input matrix, one column per timestep.
  - Vector: N-element constant input, reused at every timestep (zero allocation).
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
                         inputs::Union{AbstractMatrix, AbstractVector, Nothing} = nothing,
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
