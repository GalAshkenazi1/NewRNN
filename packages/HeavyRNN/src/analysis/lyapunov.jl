# analysis/lyapunov.jl — Lyapunov spectrum (QR method), MLE, Kaplan-Yorke dimension, slow-mode mass,
# and the matrix-free tangent-space propagation (LYAP-4).

using LinearAlgebra, Statistics, Random

# How often (in steps) to run GPU garbage collection inside the Lyapunov loop (see the note at
# the GC call below). CPU runs ignore it.
const GC_EVERY = 1000

# ===== Tangent-space propagation (matrix-free, multiple dispatch) — LYAP-4 =====
#
# The Lyapunov QR method needs JQ = J·Q each step. For the discrete post-activation map the
# Jacobian is J = diag(φ'(pre))·W, so JQ = diag(φ') .* (W·Q) with no N×N matrix ever formed.
# The derivative φ'(pre) is computed from the POST-activation state x_{t+1}, exact for each
# activation. Multiple dispatch (on the activation type and the tangent model) resolves the
# right method at compile time, so the hot loop has no activation branching.

# φ'(pre) written in place from the post-activation state x_next (= x_{t+1}).
update_dvec!(dvec::AbstractVector, x_next::AbstractVector, ::TanhActivation)    = (dvec .= 1 .- x_next .^ 2)
update_dvec!(dvec::AbstractVector, x_next::AbstractVector, ::ReLUActivation)    = (dvec .= (x_next .> 0))
update_dvec!(dvec::AbstractVector, x_next::AbstractVector, ::SigmoidActivation) = (dvec .= x_next .* (1 .- x_next))
update_dvec!(dvec::AbstractVector, x_next::AbstractVector, ::LinearActivation)  = (fill!(dvec, 1); dvec)

# Pre-allocate exactly the buffers each tangent model needs. The matrix-free path never forms
# an N×N Jacobian (only a length-N dvec); the full-Jacobian path keeps the N×N buffer.
init_tangent_buffers(::MatrixFreeTangent, N::Int, k::Int, proto::AbstractArray) =
    (dvec = similar(proto, N),)
function init_tangent_buffers(::FullJacobianTangent, N::Int, k::Int, proto::AbstractArray)
    J = similar(proto, N, N); fill!(J, 0.0)
    temp = similar(proto, N); fill!(temp, 0.0)
    return (J = J, temp = temp)
end

# Fill JQ (= J·Q) in place; zero-allocation. x_next is the post-activation state after step!,
# _pre_act is the pre-activation buffer (rnn._mv_buf) needed only by the full-Jacobian path.
function propagate_tangent_space!(tm::MatrixFreeTangent, JQ, Q, W, x_next, _pre_act, bufs)
    mul!(JQ, W, Q)                           # JQ ← W·Q
    update_dvec!(bufs.dvec, x_next, tm.act)  # dvec ← φ'(pre), from the post-activation state
    JQ .= bufs.dvec .* JQ                    # JQ ← diag(φ')·(W·Q) = J·Q
    return JQ
end
function propagate_tangent_space!(tm::FullJacobianTangent, JQ, Q, W, x_next, _pre_act, bufs)
    tm.jacobian!(bufs.J, x_next, W, tm.dt, bufs.temp, _pre_act)
    mul!(JQ, bufs.J, Q)
    return JQ
end

"""
    extract_lyapunov_spectrum(rnn::RNN, T::Int, warmup_T::Int, wmode::Union{Quenched,Annealed};
                               inputs=nothing, k::Int=rnn.N, dt::Float64=0.1,
                               align_T::Int=0, return_diagnostics::Bool=false,
                               record_every::Int=500, n_running::Int=min(5,k),
                               continuous_dt::Union{Nothing,Float64}=nothing, reorth_every::Int=1)
        -> Vector{Float64}  (or a NamedTuple if return_diagnostics=true)

Compute the Lyapunov spectrum using the QR method (Benettin-type; Xie et al. 2025, Appendix C).

Timeline of the `T` steps:
1. `1 .. warmup_T`              — advance the state only (no tangent space).
2. `warmup_T+1 .. warmup_T+align_T` — propagate and re-orthonormalize `Q` **without** accumulating,
   so the tangent basis aligns with the covariant directions before accumulation starts (LYAP-1).
3. `warmup_T+align_T+1 .. T`    — propagate `Q` and accumulate `log|diag(R)|`.

Per step in phases 2–3: compute Jacobian `J`, `JQ = J·Q`, `Q,R = qr!(JQ)`, (phase 3) `λ += log|diag(R)|`.
The spectrum is the time-average over the accumulation steps, sorted descending.

# Units (LYAP-3)
Exponents are returned **per iteration** (the natural unit of the discrete map `x_{t+1}=φ(Wx+I)`);
`dt` plays no role for the discrete map. For Euler-integrated (leaky/continuous) dynamics, pass
`continuous_dt` to divide the averaged exponents by `dt` and obtain exponents **per unit time**.
Weight mode matters: `Quenched` (fixed W) and `Annealed` (W resampled each step) are different
dynamical systems — record which one produced a given result.

# Arguments
- `rnn::RNN`, `T`, `warmup_T`, `wmode`: as before.
- `inputs`: optional N×T input matrix or constant N-vector.
- `k::Int`: number of exponents to compute (default N).
- `dt::Float64`: retained for API compatibility; the leaky Jacobian now uses the `dt` stored on
  the bundle's `FullJacobianTangent`, so this argument no longer affects the result.
- `align_T::Int`: Q-alignment steps after warmup, not accumulated (default 0; LYAP-1).
- `return_diagnostics::Bool`: if true, also return running estimates (LYAP-2).
- `record_every::Int`: record the running estimate every this many accumulated steps.
- `n_running::Int`: number of leading exponents to track in the running estimate.
- `continuous_dt`: if set, divide the averaged exponents by this `dt` (per-unit-time; LYAP-3).
- `reorth_every::Int`: reorthonormalize every this many steps instead of every step (LYAP-4). The
  default 1 reproduces the standard Benettin method; `>1` amortizes the QR but risks overflow for
  large positive exponents over long blocks. Verify against `reorth_every=1`.

# Returns
- Default: `Vector` of k exponents, sorted descending (positive = chaotic, negative = stable).
- `return_diagnostics=true`: NamedTuple `(spectrum, running, n_acc, k)`, where
  `running = (steps, vals)` with `vals[j]` the top-`n_running` running estimate at `steps[j]`.
"""
function extract_lyapunov_spectrum(rnn::RNN, T::Int, warmup_T::Int, wmode::Union{Quenched,Annealed};
                                    inputs::Union{AbstractMatrix, AbstractVector, Function, Nothing} = nothing,
                                    k::Int = rnn.N,
                                    dt::Float64 = 0.1,
                                    align_T::Int = 0,
                                    return_diagnostics::Bool = false,
                                    record_every::Int = 500,
                                    n_running::Int = min(5, k),
                                    continuous_dt::Union{Nothing,Float64} = nothing,
                                    reorth_every::Int = 1)
    N = rnn.N
    k = min(k, N)
    n_running = min(n_running, k)
    reorth_every = max(reorth_every, 1)
    is_gpu = rnn.W isa CUDA.CuArray

    # Tangent-model + its buffers (LYAP-4). MatrixFreeTangent allocates only a length-N dvec —
    # no N×N Jacobian; FullJacobianTangent (leaky dynamics) keeps the N×N buffer.
    tm   = rnn.dynamics!.tangent
    bufs = init_tangent_buffers(tm, N, k, rnn.W)

    # Pre-allocate buffers on the same device as rnn (works for CPU and CuArray)
    Q  = similar(rnn.W, N, k);  copyto!(Q, Matrix{Float64}(I, N, k))
    Q_eye = similar(rnn.W, N, k);  copyto!(Q_eye, Matrix{Float64}(I, N, k))  # same device as Q — avoids PCIe transfer every step
    JQ = similar(rnn.W, N, k);  fill!(JQ, 0.0)
    lambda_acc  = zeros(Float64, k)    # always CPU — accumulated with log()
    _zero_input = similar(rnn.state, N); fill!(_zero_input, 0.0)

    # Diagnostics (LYAP-2)
    running_steps = Int[]
    running_vals  = Vector{Float64}[]

    # Determine active weight matrix (depends on weight mode)
    # This will be passed to the jacobian function
    get_active_W(rnn_local, wmode_local) = wmode_local isa Quenched ? rnn_local.W : rnn_local.W_buffer

    # Phase boundary: accumulation starts only after warmup AND the alignment phase (LYAP-1)
    acc_start = warmup_T + align_T

    # Run simulation and accumulate Lyapunov exponents
    n_acc = 0            # count of accumulated steps
    steps_since_qr = 0   # tangent steps folded since the last reorthonormalization (reorth_every)
    for t in 1:T
        # Get input
        curr_input = if inputs === nothing
            _zero_input
        elseif inputs isa Function
            # Same contract `run_simulation!` has always had (simulate.jl:128): a closure called
            # with the step index, returning an N-vector. Lets a driven Lyapunov run use
            # `make_white_noise_input` directly instead of materializing an N x T matrix.
            inputs(t)
        elseif inputs isa AbstractVector
            inputs
        else
            @view inputs[:, t]
        end

        # Execute step
        step!(rnn, curr_input, wmode)

        # Propagate the tangent space during both the alignment phase and the accumulation phase
        if t > warmup_T
            active_W = get_active_W(rnn, wmode)

            # JQ ← J·Q, by dispatch on the tangent model (LYAP-4): matrix-free diag(φ')·(W·Q) for
            # discrete maps (no N×N Jacobian), full-Jacobian for leaky dynamics. rnn.state is the
            # post-activation state x_{t+1}; rnn._mv_buf holds the pre-activation (full-J path only).
            propagate_tangent_space!(tm, JQ, Q, active_W, rnn.state, rnn._mv_buf, bufs)
            steps_since_qr += 1

            # Reorthonormalize every `reorth_every` steps, and always at the phase boundary (so
            # accumulation blocks align with phases) and at the final step.
            if (steps_since_qr >= reorth_every) || (t == acc_start) || (t == T)
                # QR decomposition in-place on JQ. The Householder reflectors live in JQ, so Q
                # (a separate buffer) can be safely reset before applying them — overwriting the
                # factorized buffer here would corrupt F.Q.
                F = qr!(JQ)
                r_diag = Array(diag(F.R))

                # Orthonormal basis for the next block: reset to identity columns, then apply
                # Householder reflectors. lmul!(F.Q, Q) calls LAPACK/cuSOLVER ormqr (no scalar indexing).
                copyto!(Q, Q_eye)
                lmul!(F.Q, Q)

                # Accumulate log|diag(R)| only after the alignment phase (LYAP-1). R covers the
                # `steps_since_qr` folded steps, so n_acc advances by that many.
                if t > acc_start
                    @inbounds for i in 1:k
                        lambda_acc[i] += log(abs(r_diag[i]))
                    end
                    n_acc += steps_since_qr

                    # Running-estimate diagnostics (LYAP-2); fires when a block crosses a boundary
                    if return_diagnostics && record_every > 0 && (n_acc % record_every < steps_since_qr)
                        cur = sort(lambda_acc ./ n_acc; rev=true)
                        push!(running_steps, n_acc)
                        push!(running_vals, cur[1:n_running])
                    end
                end
                steps_since_qr = 0
            else
                # reorth_every>1: no QR this step — carry the propagated (non-orthonormal) tangent
                # forward so the next propagation multiplies the accumulated product.
                copyto!(Q, JQ)
            end
        end

        # qr! allocates new GPU buffers each call; CUDA's caching allocator
        # doesn't return them to the device until GC runs. CUDA.reclaim() alone
        # only returns already-freed pool blocks — it does not run finalizers,
        # so dead CuArrays from this (and prior) seeds stay "used" until GC
        # runs. GC.gc(false) is cheap relative to a 10000-step loop and lets
        # reclaim actually return that memory, preventing slow VRAM creep over
        # long multi-condition runs.
        if is_gpu && t % GC_EVERY == 0
            GC.gc(false)
            CUDA.reclaim()
        end
    end

    # Average over accumulation steps
    if n_acc > 0
        lambda_acc ./= n_acc
    end

    # Convert to per-unit-time for continuous (Euler) dynamics; discrete map stays per-iteration (LYAP-3)
    if continuous_dt !== nothing
        lambda_acc ./= continuous_dt
    end

    # Sort in descending order
    sort!(lambda_acc, rev=true)

    if return_diagnostics
        return (spectrum = lambda_acc,
                running   = (steps = running_steps, vals = running_vals),
                n_acc     = n_acc,
                k         = k)
    end
    return lambda_acc
end

# ===== MLE (maximal Lyapunov exponent) =====

"""
    compute_mle(rnn::RNN, T::Int, warmup_T::Int, wmode::Union{Quenched,Annealed};
                 inputs=nothing, dt::Float64=0.1) -> Float64

Compute the maximal Lyapunov exponent (first element of the spectrum).

Positive MLE indicates chaotic dynamics; negative indicates stable/periodic.
MLE ≈ 0 indicates the edge of chaos.

# Returns
Scalar MLE value.
"""
function compute_mle(rnn::RNN, T::Int, warmup_T::Int, wmode::Union{Quenched,Annealed};
                      inputs::Union{AbstractMatrix, AbstractVector, Nothing} = nothing,
                      dt::Float64 = 0.1)
    spectrum = extract_lyapunov_spectrum(rnn, T, warmup_T, wmode; inputs=inputs, k=1, dt=dt)
    return spectrum[1]
end

# ===== Lyapunov (Kaplan-Yorke) dimension =====

"""
    compute_lyapunov_dimension(spectrum::Vector{Float64}) -> Float64

Compute the Lyapunov (Kaplan-Yorke) dimension.

Given a Lyapunov spectrum λ₁ ≥ λ₂ ≥ ... ≥ λₙ (sorted descending), the Kaplan-Yorke dimension is:
    D_KY = k + (Σᵢ₌₁ᵏ λᵢ) / |λₖ₊₁|
where k = last index such that Σᵢ₌₁ᵏ λᵢ ≥ 0.

This dimension estimates the fractal dimension of the chaotic attractor.

# Arguments
- `spectrum::Vector{Float64}`: Lyapunov spectrum, sorted descending.

# Returns
Scalar Kaplan-Yorke dimension.

# Edge cases
- All negative spectrum: returns 0.0 (stable fixed point or periodic orbit)
- All positive spectrum: returns N (fully chaotic, N-dimensional attractor)
"""
function compute_lyapunov_dimension(spectrum::Vector{Float64})
    N = length(spectrum)

    # Sort descending (should already be sorted)
    spec_desc = sort(spectrum, rev=true)

    # Find k = last index such that cumsum(spectrum[1:k]) ≥ 0
    cs = cumsum(spec_desc)
    k_indices = findall(cs .>= 0)

    if isempty(k_indices)
        # All cumsum values negative (system stable)
        return 0.0
    end

    k = k_indices[end]

    if k >= N
        # All positive exponents (fully chaotic)
        return Float64(N)
    end

    # Standard formula: D_KY = k + (Σᵢ₌₁ᵏ λᵢ) / |λₖ₊₁|
    sum_k = cs[k]
    d_ky = k + sum_k / abs(spec_desc[k + 1])

    return d_ky
end

# ===== Kolmogorov–Sinai (metric) entropy rate =====

"""
    compute_ks_entropy(spectrum::AbstractVector; threshold::Float64=0.0) -> Float64

Kolmogorov–Sinai (metric) entropy rate of the dynamics, from the Lyapunov spectrum.

By **Pesin's identity** (for the physical/SRB measure) the KS entropy rate equals the sum of the
positive Lyapunov exponents — the rate at which the chaotic dynamics produces information:
    h_KS = Σᵢ max(λᵢ, 0).

The companion invariant to the Kaplan–Yorke dimension ([`compute_lyapunov_dimension`](@ref));
both are derived from the spectrum returned by [`extract_lyapunov_spectrum`](@ref).

# Units
Inherited from `spectrum`: **per iteration** by default (nats per iteration, since the exponents
use the natural log). If the spectrum was converted to per-unit-time (`continuous_dt` in
`extract_lyapunov_spectrum`), `h_KS` is per unit time. There is no separate `dt` handling here.

# Arguments
- `spectrum::AbstractVector`: Lyapunov exponents (any order; not required to be sorted).
- `threshold::Float64`: sum only exponents strictly greater than this (default 0.0). A small
  positive value can exclude near-zero numerical exponents from the slow manifold.

# Returns
Scalar `h_KS ≥ 0`. An all-non-positive spectrum (`max(λ) ≤ threshold`) returns `0.0`
(stable/periodic — no entropy production), so `h_KS == 0` iff the system is non-chaotic.

# Example
```julia
spectrum = extract_lyapunov_spectrum(rnn, 1000, 200, Quenched())
h_ks = compute_ks_entropy(spectrum)     # nats / iteration
```
"""
function compute_ks_entropy(spectrum::AbstractVector; threshold::Float64=0.0)
    h = 0.0
    @inbounds for λ in spectrum
        if λ > threshold
            h += λ
        end
    end
    return h
end

# ===== Slow-mode density =====

"""
    compute_slow_mode_count(spectrum::Vector{Float64}; epsilon::Float64=1e-2) -> Int

Count the number of Lyapunov exponents near zero (slow modes) in the spectrum.

The slow manifold is the set of nearly-neutral directions in the tangent space — those with
|λᵢ| ≈ 0. Near the edge of chaos (g ≈ g*), this set grows, indicating many marginally stable
directions. This is a key diagnostic for criticality (Xie et al. 2025, Fig 3A).

# Arguments
- `spectrum::Vector{Float64}`: Lyapunov spectrum (typically from `extract_lyapunov_spectrum`).
- `epsilon::Float64`: Threshold for "near zero". Counts exponents in [-epsilon, epsilon] (default: 1e-2).

# Returns
Count (Int) of slow modes.

# Notes
- epsilon should be chosen relative to the magnitude of the full spectrum.
- For a network with |λ_max| ~ 1, epsilon=0.01 is reasonable.
- For comparative studies across (N, α, g), use consistent epsilon.

# Example
```julia
spectrum = extract_lyapunov_spectrum(rnn, 1000, 200, Quenched(); k=100)
slow_count = compute_slow_mode_count(spectrum; epsilon=0.05)
```
"""
function compute_slow_mode_count(spectrum::Vector{Float64}; epsilon::Float64=1e-2)::Int
    return count(x -> (abs(x) <= epsilon), spectrum)
end

"""
    compute_slow_mode_mass(spectrum::AbstractVector; epsilon::Float64=1e-2, N::Int=length(spectrum))
        -> NamedTuple{(:count, :fraction, :k, :N)}

Slow-mode mass: Lyapunov exponents within `[-epsilon, +epsilon]` (LYAP-5).

`spectrum` holds the `k = length(spectrum)` computed exponents (per iteration — same unit as
[`extract_lyapunov_spectrum`](@ref)). Because only the top `k` may have been computed to save
cost, the **absolute `count`** is always well defined, but the **`fraction` = count / N** is a
true slow-mode fraction only when the full spectrum was computed (`k == N`). Both `k` and `N`
are returned so the normalization is always explicit; `fraction` is `NaN` when `k < N` unless
`N` is passed deliberately.

Document `epsilon` (the threshold `TH`), its units (per iteration) and the estimation interval
alongside any reported mass.
"""
function compute_slow_mode_mass(spectrum::AbstractVector; epsilon::Float64=1e-2,
                                N::Int=length(spectrum))
    k = length(spectrum)
    cnt = count(x -> (abs(x) <= epsilon), spectrum)
    frac = (k == N) ? cnt / N : NaN
    return (count=cnt, fraction=frac, k=k, N=N)
end
