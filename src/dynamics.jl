# dynamics.jl — Step functions, dynamics factories, and Jacobian verification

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

# ===== Convenience constructor (depends on make_discrete_post_activation defined above) =====

"""
    RNN(N, g, weight_sampler!, activation) -> RNN

Convenience constructor: defaults to PostActivation dynamics (Paper 2 style: x = φ(W·x + I)).
Internally calls `make_discrete_post_activation(activation)` to create the DynamicsBundle.
"""
function RNN(N::Int, g::Float64, weight_sampler!::Function, activation::Function)
    RNN(N, g, weight_sampler!, make_discrete_post_activation(activation))
end

# ===== Jacobian verification =====

"""
    check_jacobian(rnn::RNN; ε::Float64=1e-5) -> Float64

Verify the correspondence between the dynamics step and the jacobian computation using
finite-difference approximation.

For each column j of the jacobian, computes the numerical approximation:
    J_num[:, j] = (f(x + ε·eⱼ) - f(x - ε·eⱼ)) / (2ε)

and compares it to the analytical jacobian returned by rnn.dynamics!.jacobian!.

Returns the relative Frobenius error: `norm(J_num - J_ana) / norm(J_ana)`.

# Arguments
- `rnn::RNN`: The RNN to verify.
- `ε::Float64`: Perturbation size for finite differences (default 1e-5).

# Returns
Relative Frobenius error (ideally < 1e-4 for a correct bundle).

# Note
This function modifies `rnn.state` during verification (for efficiency), so the state
will change. Call `reset_state!` afterward if needed.
"""
function check_jacobian(rnn::RNN; ε::Float64 = 1e-5) :: Float64
    N = rnn.N
    x0 = copy(rnn.state)
    J_num = zeros(Float64, N, N)

    # Buffers for finite-difference evaluation
    _buf_mv = zeros(Float64, N)
    _buf_act = zeros(Float64, N)
    _zero_in = zeros(Float64, N)

    # Compute numerical jacobian via centered finite differences
    for j in 1:N
        # f(x + ε·eⱼ)
        s_p = copy(x0)
        s_p[j] += ε
        rnn.state .= s_p
        rnn.dynamics!(rnn.state, rnn.W, _zero_in, _buf_mv, _buf_act)
        f_p = copy(rnn.state)

        # f(x - ε·eⱼ)
        s_m = copy(x0)
        s_m[j] -= ε
        rnn.state .= s_m
        rnn.dynamics!(rnn.state, rnn.W, _zero_in, _buf_mv, _buf_act)
        f_m = copy(rnn.state)

        # J_num[:, j] = (f_p - f_m) / (2ε)
        J_num[:, j] .= (f_p .- f_m) ./ (2ε)
    end

    # Compute analytical jacobian
    # After the step, _buf_mv contains the pre-activation values needed by the jacobian
    rnn.state .= x0
    J_ana = zeros(Float64, N, N)
    _temp = zeros(Float64, N)
    rnn.dynamics!.jacobian!(J_ana, x0, rnn.W, 0.1, _temp, _buf_mv)

    # Compute relative Frobenius error
    J_diff = norm(J_num .- J_ana)
    J_norm = norm(J_ana)

    if J_norm ≈ 0.0
        return J_diff  # If analytical jacobian is zero, return absolute error
    end

    return J_diff / J_norm
end
