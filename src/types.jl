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

# ===== Activation functions (multiple-dispatch hierarchy) =====

"""
    abstract type AbstractActivation end

Type hierarchy for activation functions. Concrete subtypes are **callable** (so
`activation.(buffer)` and `ForwardDiff.derivative(activation, x)` keep working) and each has an
analytic derivative method `update_dvec!(dvec, x_next, act)` (in analysis.jl) that computes
φ'(pre) from the **post-activation** state x_{t+1}. Using the type (not a symbol) lets the hot
Lyapunov loop pick the right derivative by dispatch, with no branching.
"""
abstract type AbstractActivation end

struct TanhActivation    <: AbstractActivation end
struct ReLUActivation    <: AbstractActivation end
struct SigmoidActivation <: AbstractActivation end
struct LinearActivation  <: AbstractActivation end

# Callable: apply the activation (works on scalars, broadcasts, and ForwardDiff Duals)
(::TanhActivation)(x)    = tanh(x)
(::ReLUActivation)(x)    = max(zero(x), x)
(::SigmoidActivation)(x) = inv(one(x) + exp(-x))
(::LinearActivation)(x)  = x

"""
    to_activation(a) -> AbstractActivation

Normalize an activation specifier to an `AbstractActivation`. Accepts an `AbstractActivation`
(returned as-is) or a raw `Function` for backward compatibility (`tanh`, `identity`). Unknown
functions raise, directing the caller to wrap them in a concrete `AbstractActivation`.
"""
to_activation(a::AbstractActivation) = a
function to_activation(f::Function)
    f === tanh     && return TanhActivation()
    f === identity && return LinearActivation()
    throw(ArgumentError("unsupported activation Function $f; pass an AbstractActivation " *
                        "(TanhActivation/ReLUActivation/SigmoidActivation/LinearActivation)"))
end

# ===== Tangent-space propagation models =====

"""
    abstract type AbstractTangentModel end

Selects, by type, how the Lyapunov QR method propagates the tangent space each step
(see `propagate_tangent_space!` in analysis.jl). This replaces any symbol/string tag: dispatch
resolves the method at compile time, so the hot loop has no `if/else`.

- [`MatrixFreeTangent`](@ref): for the discrete post-activation map `x_{t+1}=φ(Wx+I)`, where
  `J = diag(φ'(pre))·W`, so `J·Q = diag(φ') .* (W·Q)` — no N×N Jacobian is ever formed.
- [`FullJacobianTangent`](@ref): for leaky/Euler dynamics, whose Jacobian is not `diag(d)·W`;
  it builds the full N×N Jacobian via the bundle's `jacobian!` and does `J·Q`.
"""
abstract type AbstractTangentModel end

"""
    MatrixFreeTangent(act::AbstractActivation)

Matrix-free tangent propagation for discrete post-activation maps (and the discrete linear map
via `LinearActivation`). Carries the activation so the derivative is chosen by dispatch.
"""
struct MatrixFreeTangent{A<:AbstractActivation} <: AbstractTangentModel
    act :: A
end

"""
    FullJacobianTangent(jacobian!, dt)

Full-Jacobian tangent propagation for dynamics whose Jacobian is not `diag(d)·W` (leaky Euler
models). Reuses the bundle's `jacobian!` closure and its `dt`.
"""
struct FullJacobianTangent{J<:Function} <: AbstractTangentModel
    jacobian! :: J
    dt        :: Float64
end

"""
    struct DynamicsBundle{D<:Function, J<:Function, A<:AbstractActivation, T<:AbstractTangentModel}

Couples a dynamics step function with its corresponding jacobian function, along with the activation function.

This ensures that the step rule and jacobian computation are always paired with the same activation function,
preventing silent errors when activation and jacobian don't match.

The bundle is callable (via overload), so it can be used in place of a raw dynamics function.

# Fields
- `step!::D`: Callable with signature `f!(state, W, input, _mv_buf, _act_buf) -> nothing`.
  The activation is closed over in this closure.
- `jacobian!::J`: Callable with signature `f!(J, state, W, dt, _temp, _pre_act_buf) -> nothing`.
  The activation and its derivative are closed over in this closure. Kept for `check_jacobian`
  and the `FullJacobianTangent` path.
- `activation::A`: The activation, as an `AbstractActivation` (used by the step closure and by
  the matrix-free tangent propagation).
- `tangent::T`: The `AbstractTangentModel` selecting how the Lyapunov loop propagates the tangent
  space (matrix-free for discrete maps, full-Jacobian for leaky dynamics).
"""
struct DynamicsBundle{D<:Function, J<:Function, A<:AbstractActivation, T<:AbstractTangentModel}
    step!      :: D
    jacobian!  :: J
    activation :: A
    tangent    :: T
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
    RNN(N, g, weight_sampler!, dynamics!) -> RNN{S,D,V,M}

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
