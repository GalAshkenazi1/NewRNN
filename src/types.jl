# types.jl — Core type definitions: dispatch markers, DynamicsBundle, and RNN struct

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
