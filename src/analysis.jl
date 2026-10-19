# analysis.jl — Lyapunov exponent analysis and dimensionality measures

using LinearAlgebra, Statistics, Random

# ===== Lyapunov spectrum extraction =====
#
# Note: Jacobian computation is now inlined into the factory functions (make_post_activation,
# make_pre_activation) where both step! and jacobian! close over the correct activation function
# and its derivative. This ensures they cannot be mismatched.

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
                               continuous_dt::Union{Nothing,Float64}=nothing)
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
                                    inputs::Union{AbstractMatrix, AbstractVector, Nothing} = nothing,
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
        if is_gpu && t % 1000 == 0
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

# ===== Participation ratio =====

"""
    compute_participation_ratio(X::AbstractMatrix; kind::Symbol=:cov, var_tol::Float64=1e-8)
        -> NamedTuple{(:pr, :collapsed, :n_dropped)}

Compute the Participation Ratio (PR) of a trajectory to estimate intrinsic dimensionality.

PR = (Σᵢ λᵢ)² / Σᵢ λᵢ²  where λᵢ are eigenvalues of the M×M covariance (or correlation) matrix.
PR ranges from 1 (all variance in one mode) to M (uniform variance).

Computed from the trace identities (exact, no eigendecomposition; fixes PR-2):
    Σλᵢ = tr(C),   Σλᵢ² = tr(C²) = Σᵢⱼ Cᵢⱼ²   (C symmetric),   PR = tr(C)² / Σᵢⱼ Cᵢⱼ².
Each neuron is mean-centered first.

# Arguments
- `X::AbstractMatrix`: M×T matrix of post-activation rates (rows = neurons, cols = time),
  transient already removed.
- `kind::Symbol`: `:cov` (covariance-based, default) or `:corr` (correlation-based — every
  neuron weighted equally; silent neurons dropped first). See PR-3.
- `var_tol::Float64`: threshold on **mean per-neuron variance** (activity units; tanh output is
  bounded in [−1,1], so this is interpretable). Replaces the old raw `1e-12` on `sum_sq` (PR-1).

# Returns
NamedTuple `(pr, collapsed, n_dropped)`:
- `pr`: the participation ratio, or `NaN` if the run collapsed to the fixed point.
- `collapsed`: `true` when `mean(per-neuron variance) < var_tol` (or `<2` active neurons for
  `:corr`). Collapsed runs must be counted per condition downstream, not averaged in as PR≈1.
- `n_dropped`: number of silent neurons removed before a `:corr` computation (0 for `:cov`).

Note: for a subsample of M neurons the natural normalization is PR/M = `pr / size(X,1)`, not PR/N.

# Example
```julia
trajectory, rec = create_full_trajectory_recorder(rnn.state, 500)
run_simulation!(rnn, 500, Quenched(); recorder=rec)

res = compute_participation_ratio(trajectory)            # res.pr, res.collapsed, res.n_dropped
pr_over_m = res.pr / size(trajectory, 1)
res_corr = compute_participation_ratio(trajectory; kind=:corr)
```
"""
function compute_participation_ratio(X::AbstractMatrix; kind::Symbol=:cov,
                                     var_tol::Float64=1e-8)
    M, T = size(X)
    Xc = X .- mean(X, dims=2)
    v  = vec(sum(abs2, Xc, dims=2)) ./ (T - 1)      # per-neuron variance

    if mean(v) < var_tol
        return (pr=NaN, collapsed=true, n_dropped=0)
    end

    n_dropped = 0
    if kind === :corr
        active    = v .>= var_tol
        n_dropped = M - count(active)
        count(active) < 2 && return (pr=NaN, collapsed=true, n_dropped=n_dropped)
        Xc = Xc[active, :] ./ sqrt.(v[active])
    elseif kind !== :cov
        throw(ArgumentError("kind must be :cov or :corr, got :$kind"))
    end

    C      = (Xc * Xc') ./ (T - 1)
    trC    = tr(C)
    sum_sq = sum(abs2, C)                            # Σᵢⱼ Cᵢⱼ² = tr(C²) for symmetric C
    sum_sq == 0 && return (pr=NaN, collapsed=true, n_dropped=n_dropped)
    return (pr=trC^2 / sum_sq, collapsed=false, n_dropped=n_dropped)
end

# ===== Effective sample size (T_eff) =====

"""
    estimate_T_eff(X::AbstractMatrix; max_lag::Int=min(size(X,2) ÷ 4, 1000))
        -> NamedTuple{(:T_eff, :tau_median)}

Estimate the effective sample size `T_eff = T / τ`, where `τ` is the integrated
autocorrelation time (PR-4).

For each neuron, `τ = 1 + 2 Σ_k ρ(k)`, truncated at the first non-positive autocorrelation
or at `max_lag` (the standard initial-positive-sequence truncation). The per-neuron `τ`'s are
summarized by their **median**; `τ` is noisy near criticality, so report its spread separately
when it matters. Silent neurons (variance ≈ 0) are skipped.

Near a transition, consecutive steps are strongly correlated, so `T_eff` can be far below `T`
and the sample covariance cannot express more than ≈ `T_eff` independent directions. Report
`T_eff / M` per condition: when the naive PR approaches `T_eff`, it is at its ceiling and must
be treated as a lower bound.

# Returns
NamedTuple `(T_eff, tau_median)`; both `NaN` if every neuron is silent.
"""
function estimate_T_eff(X::AbstractMatrix; max_lag::Int = min(size(X, 2) ÷ 4, 1000))
    M, T = size(X)
    Xc = X .- mean(X, dims=2)
    v  = vec(sum(abs2, Xc, dims=2)) ./ (T - 1)
    max_lag = min(max_lag, T - 1)

    taus = Float64[]
    for i in 1:M
        v[i] < 1e-12 && continue                     # skip silent neurons
        xi    = @view Xc[i, :]
        denom = v[i] * (T - 1)                        # = Σ_t xi_t² (biased ACF normalization)
        tau   = 1.0
        for lag in 1:max_lag
            s = 0.0
            @inbounds @simd for t in 1:(T - lag)
                s += xi[t] * xi[t + lag]
            end
            rho = s / denom
            rho <= 0 && break                         # initial-positive-sequence truncation
            tau += 2 * rho
        end
        push!(taus, tau)
    end

    isempty(taus) && return (T_eff=NaN, tau_median=NaN)
    tau_med = median(taus)
    return (T_eff=T / tau_med, tau_median=tau_med)
end

# ===== Bias-reduced (split-block) participation ratio =====

"""
    compute_pr_split_block(X::AbstractMatrix; gap::Int, kind::Symbol=:cov,
                           var_tol::Float64=1e-8, n_pairs::Int=1)
        -> NamedTuple{(:pr, :collapsed, :n_bad)}

Bias-reduced participation ratio via the split-block estimator (PR-4).

The naive PR is biased low because the sample Σλ² (denominator) is inflated by finite-sample
eigenvalue spread. Splitting the trajectory into two blocks separated by `gap` (which should
exceed several integrated autocorrelation times, see [`estimate_T_eff`](@ref)) makes the blocks
approximately independent, so their sampling noise does not multiply:
`E[tr(C₁C₂)] = tr(Σ²)` even though samples *within* each block are correlated. Then
`PR = tr(C₁)·tr(C₂) / tr(C₁C₂)`, with `tr(C₁C₂) = Σᵢⱼ C₁ᵢⱼ C₂ᵢⱼ` for symmetric blocks.

# Arguments
- `gap::Int`: separation between the two blocks (> several τ_int).
- `kind::Symbol`: `:cov` (default) or `:corr`. For `:corr`, rows are normalized by the
  **whole-trajectory** per-neuron std so the scaling is consistent across blocks.
- `var_tol::Float64`: collapse threshold on mean per-neuron variance (same criterion as PR-1).
- `n_pairs::Int`: partition time into `n_pairs` non-overlapping (block₁, gap, block₂) segments
  and average their PRs to reduce variance.

# Returns
NamedTuple `(pr, collapsed, n_bad)`:
- `pr`: the bias-reduced PR, or `NaN` if the run collapsed or every pair had a bad denominator.
- `collapsed`: `true` if `mean(per-neuron variance) < var_tol`.
- `n_bad`: number of block pairs whose denominator `tr(C₁C₂)` was ≤ 0 (weak/absent shared
  structure); such pairs are skipped.

Assumes stationarity across blocks — run only after the settled-trajectory check.
"""
function compute_pr_split_block(X::AbstractMatrix; gap::Int, kind::Symbol=:cov,
                                var_tol::Float64=1e-8, n_pairs::Int=1)
    M, T = size(X)
    kind in (:cov, :corr) || throw(ArgumentError("kind must be :cov or :corr, got :$kind"))

    # Collapse check on the full trajectory (same criterion as PR-1)
    Xc_full = X .- mean(X, dims=2)
    v_full  = vec(sum(abs2, Xc_full, dims=2)) ./ (T - 1)
    if mean(v_full) < var_tol
        return (pr=NaN, collapsed=true, n_bad=0)
    end

    # For :corr, normalize by whole-trajectory std (consistent across blocks)
    scale = kind === :corr ? sqrt.(max.(v_full, var_tol)) : nothing

    seg = div(T, n_pairs)
    h   = div(seg - gap, 2)
    h < 2 && throw(ArgumentError("T too short for this gap / n_pairs (h=$h)"))

    prs   = Float64[]
    n_bad = 0
    for p in 1:n_pairs
        off = (p - 1) * seg
        r1  = (off + 1):(off + h)
        r2  = (off + h + gap + 1):(off + 2h + gap)
        X1  = X[:, r1]; X1 = X1 .- mean(X1, dims=2)
        X2  = X[:, r2]; X2 = X2 .- mean(X2, dims=2)
        if kind === :corr
            X1 = X1 ./ scale
            X2 = X2 ./ scale
        end
        C1    = (X1 * X1') ./ (h - 1)
        C2    = (X2 * X2') ./ (h - 1)
        denom = sum(C1 .* C2)                          # tr(C₁C₂) for symmetric blocks
        if denom <= 0
            n_bad += 1
            continue
        end
        push!(prs, tr(C1) * tr(C2) / denom)
    end

    isempty(prs) && return (pr=NaN, collapsed=false, n_bad=n_bad)
    return (pr=mean(prs), collapsed=false, n_bad=n_bad)
end

# ===== Temporal autocorrelation =====

"""
    compute_autocorrelation(trajectory::AbstractMatrix, max_lag::Int) -> Vector{Float64}

Compute the temporal autocorrelation of the network's mean activity up to `max_lag`.

Returns a vector of length `max_lag + 1` (index 1 = lag 0, always 1.0).
Useful for detecting critical slowing down near the edge of chaos.

# Arguments
- `trajectory::AbstractMatrix`: N×T matrix of recorded states.
- `max_lag::Int`: Maximum lag to compute.

# Returns
Vector of autocorrelation values at lags 0, 1, …, max_lag.
"""
function compute_autocorrelation(trajectory::AbstractMatrix, max_lag::Int)
    mean_activity = vec(mean(trajectory, dims=1))
    T_len = length(mean_activity)
    mu = mean(mean_activity)
    var_act = var(mean_activity)

    # Protect against division by zero (network collapsed to a fixed point)
    if var_act < 1e-12
        return ones(Float64, max_lag + 1)
    end

    autocorr = zeros(Float64, max_lag + 1)
    for lag in 0:max_lag
        if lag >= T_len
            break
        end
        # Zero-allocation scalar reduction loop
        sum_cov = 0.0
        @simd for i in 1:(T_len - lag)
            @inbounds sum_cov += (mean_activity[i] - mu) * (mean_activity[i + lag] - mu)
        end
        autocorr[lag + 1] = (sum_cov / (T_len - lag)) / var_act
    end

    return autocorr
end

# ===== Trajectory divergence =====

"""
    compute_trajectory_divergence(rnn::RNN, T::Int, wmode::Union{Quenched,Annealed};
                                  epsilon::Float64=1e-8,
                                  inputs::Union{AbstractMatrix, AbstractVector, Nothing}=nothing) -> Vector{Float64}

Measure direct trajectory divergence between the RNN and a perturbed copy.

Creates an independent deepcopy of `rnn`, perturbs its state by `epsilon / sqrt(N)` per
component, then runs both forward for T steps and records ||x(t) - x'(t)||₂ at each step.

# Arguments
- `rnn::RNN`: The reference RNN (its state is advanced in-place).
- `T::Int`: Number of steps.
- `wmode::Union{Quenched,Annealed}`: Weight mode.
- `epsilon::Float64`: Total perturbation magnitude (divided by sqrt(N) for per-component scaling).
- `inputs`: Optional N×T matrix or constant N-vector input.

# Returns
Vector of length T with Euclidean distances at each timestep.
"""
function compute_trajectory_divergence(rnn::RNN, T::Int, wmode::Union{Quenched,Annealed};
                                       epsilon::Float64 = 1e-8,
                                       inputs::Union{AbstractMatrix, AbstractVector, Nothing} = nothing)
    rnn_perturbed = deepcopy(rnn)
    rnn_perturbed.state .+= epsilon / sqrt(rnn.N)

    distances = zeros(Float64, T)
    _zero_in = similar(rnn.state)
    fill!(_zero_in, 0)

    for t in 1:T
        curr_input = if inputs === nothing
            _zero_in
        elseif inputs isa AbstractVector
            inputs
        else
            @view inputs[:, t]
        end

        step!(rnn, curr_input, wmode)
        step!(rnn_perturbed, curr_input, wmode)

        # Zero-allocation Euclidean distance computation
        dist_sq = 0.0
        @simd for i in 1:rnn.N
            @inbounds dist_sq += (rnn.state[i] - rnn_perturbed.state[i])^2
        end
        distances[t] = sqrt(dist_sq)
    end

    return distances
end

# ===== Lyapunov dimension =====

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

# ===== SVCA (Shared Variance Component Analysis) =====

"""
    compute_svca_reliable_dimensionality(trajectory::AbstractMatrix;
                                         train_frac::Float64=0.5,
                                         n_shuffles::Int=100,
                                         threshold_sigma::Float64=4.0) -> Float64

Compute the number of "reliable" signal dimensions using cross-validated analysis (SVCA).

SVCA distinguishes dimensions that carry true signal (consistent across independent subsets
of neurons) from dimensions inflated by noise. This method is robust against noise and
recommended for N-sweep comparisons (Manley et al. 2024, Stringer et al. 2019).

**Algorithm** (Manley et al. 2024, replicated):
1. Split neurons randomly into equal groups A and B.
2. Split timesteps: first ceil(T/2) used for training, rest for testing.
3. **Training phase**: compute cross-covariance C_AB = X_A^train @ (X_B^train)^T / (T_train - 1), then SVD.
4. **Test phase**: project held-out data onto each SVC, measure covariance R_k = Cov(proj_A, proj_B).
5. **Baseline**: shuffle timesteps and repeat step 4 to get null distribution of R_k.
6. **Count**: modes where R_k > mean(R_null) + threshold_sigma * std(R_null) are reliable.
7. Normalize by the mean total variance across both groups.

# Arguments
- `trajectory::AbstractMatrix`: N×T matrix of recorded states (rows = neurons, cols = time).
- `train_frac::Float64`: Fraction of time used for training cross-covariance (default: 0.5).
- `n_shuffles::Int`: Number of shuffled iterations to build null distribution (default: 100).
- `threshold_sigma::Float64`: Threshold in units of σ above shuffled baseline (default: 4.0, ≈ p<1e-4).

# Returns
Scalar: estimated number of reliable signal dimensions.

# Computational Cost
O(N² T) dominated by SVD of the N×N cross-covariance matrix.
At N=10000 this is expensive; consider downsampling neurons for very large networks.

# Important Notes
- **Signal vs noise distinction**: This metric filters out high-variance noise, unlike PR.
  SVCA ≤ PR always; the gap indicates noise inflation.
- **Seed dependency**: The neuron and time splits are random. Report ± std across runs.
- **Min(N_A, N_B) limit**: Reliable dims cannot exceed min(|A|, |B|) = N/2 (the rank limit).

# References
Manley et al. 2024, Stringer et al. 2019.

# Example
```julia
trajectory, rec = create_full_trajectory_recorder(rnn.state, 1000)
run_simulation!(rnn, 1000, Quenched(); recorder=rec)
svca_dim = compute_svca_reliable_dimensionality(trajectory; threshold_sigma=4.0)
```
"""
function compute_svca_reliable_dimensionality(trajectory::AbstractMatrix;
                                              train_frac::Float64=0.5,
                                              n_shuffles::Int=100,
                                              threshold_sigma::Float64=4.0)::Float64
    N, T = size(trajectory)

    # Split neurons randomly into A and B (equal-sized)
    neuron_idx = randperm(N)
    n_a = div(N, 2)
    idx_a = neuron_idx[1:n_a]
    idx_b = neuron_idx[(n_a+1):end]

    # Split time: first ceil(T * train_frac) for training, rest for testing
    t_train = ceil(Int, T * train_frac)
    X_A = @view trajectory[idx_a, 1:t_train]
    X_B = @view trajectory[idx_b, 1:t_train]
    X_A_test = @view trajectory[idx_a, (t_train+1):end]
    X_B_test = @view trajectory[idx_b, (t_train+1):end]

    # Training: mean-center each neuron so C_AB is a cross-covariance, not a raw cross-product
    # (SVCA-1). Otherwise nonzero mean activity enters the SVD as a spurious shared mode.
    # The test step below uses cov(...), which centers by the test mean — consistent.
    X_A_c = X_A .- mean(X_A, dims=2)
    X_B_c = X_B .- mean(X_B, dims=2)
    C_AB = (X_A_c * X_B_c') / (t_train - 1)
    U, S, V = svd(C_AB)

    # Test phase: project and measure reliability
    t_test = T - t_train
    R_true = zeros(Float64, length(S))

    for k in 1:length(S)
        # Project onto k-th SVC (vec to get 1D vectors for scalar cov)
        proj_A = vec(U[:, k]' * X_A_test)
        proj_B = vec(V[:, k]' * X_B_test)
        # Covariance on test set
        R_true[k] = cov(proj_A, proj_B; corrected=false)
    end

    # Null distribution: shuffle timesteps and recompute
    R_null_dist = zeros(Float64, n_shuffles)

    for shuffle_iter in 1:n_shuffles
        # Shuffle time indices independently for A and B
        idx_time_a = randperm(t_test)
        idx_time_b = randperm(t_test)
        X_A_shuf = X_A_test[:, idx_time_a]
        X_B_shuf = X_B_test[:, idx_time_b]

        # Recompute first SVC covariance on shuffled data (fast approximation: just first mode)
        proj_A_shuf = vec(U[:, 1]' * X_A_shuf)
        proj_B_shuf = vec(V[:, 1]' * X_B_shuf)
        R_null_dist[shuffle_iter] = cov(proj_A_shuf, proj_B_shuf; corrected=false)
    end

    # Compute null statistics
    mean_null = mean(R_null_dist)
    std_null = std(R_null_dist)
    threshold = mean_null + threshold_sigma * std_null

    # Count reliable modes
    n_reliable = count(r -> (r > threshold), R_true)

    # Return as scalar: number of reliable dimensions
    return Float64(n_reliable)
end

# ===== Two-NN intrinsic dimensionality =====

"""
    compute_two_nn_dimension(trajectory::AbstractMatrix) -> Float64

Estimate the intrinsic dimensionality of a trajectory using the Two-NN method.

For each trajectory point, compute μᵢ = r₂(i) / r₁(i), the ratio of distances to the second
and first nearest neighbors. The distribution of μ follows a Pareto with shape parameter d,
the intrinsic dimension (Facco et al. 2017).

This method is:
- **Nonlinear**: works directly on the manifold without assuming Euclidean structure.
- **Ambient-dim insensitive**: returns a robust estimate even if the trajectory is embedded in very high-D.
- **Geometric**: complements dynamical metrics (D_KY) and linear metrics (PR, SVCA).

**Important caveat**: Nearest-neighbor estimation becomes unreliable if T is too small relative
to intrinsic dimension (curse of dimensionality). For d_est ≈ k, need T >> 10^k samples.

# Arguments
- `trajectory::AbstractMatrix`: N×T matrix of recorded states (rows = neurons, cols = time).

# Returns
Scalar: estimated intrinsic dimension.

# Computational Cost
O(T² · N) for naive all-pairs neighbor search. Acceptable for T ≤ 10k, N ≤ 10k.
Future optimization: use kd-tree (O(T log T) with NearestNeighbors.jl) for large T.

# Algorithm
1. Compute all-pairs Euclidean distances (naive: O(T² · N)).
2. For each point i, find the two nearest neighbors and compute μᵢ = r₂(i) / r₁(i).
3. Fit the Pareto distribution: log(1 - CDF(μ)) = -d·log(μ) + const by linear regression.
4. Return the negative slope d.

# References
Facco et al. 2017 (Sci. Rep. 7:12140).

# Example
```julia
trajectory, rec = create_full_trajectory_recorder(rnn.state, 500)
run_simulation!(rnn, 500, Quenched(); recorder=rec)
d_2nn = compute_two_nn_dimension(trajectory)
```
"""
function compute_two_nn_dimension(trajectory::AbstractMatrix)::Float64
    N, T = size(trajectory)

    # All-pairs distances: O(T² · N)
    distances = zeros(Float64, T, T)
    for i in 1:T
        for j in (i+1):T
            # Euclidean distance
            d_sq = 0.0
            @simd for n in 1:N
                @inbounds d_sq += (trajectory[n, i] - trajectory[n, j])^2
            end
            d = sqrt(d_sq)
            distances[i, j] = d
            distances[j, i] = d
        end
    end

    # For each point, find r₁ and r₂ (distances to 1st and 2nd nearest neighbors)
    mu = zeros(Float64, T)
    for i in 1:T
        # Get distances to all other points
        dists_i = [distances[i, j] for j in 1:T if j != i]
        sort!(dists_i)
        r1 = dists_i[1]
        r2 = dists_i[2]

        # Avoid division by zero or Inf
        if r1 > 1e-12
            mu[i] = r2 / r1
        else
            mu[i] = 1.0  # Default if first neighbor is at distance ~0
        end
    end

    # Fit Pareto: log(1 - CDF(μ)) ~ -d·log(μ)
    # Sort μ in ascending order
    mu_sorted = sort(mu)

    # Empirical CDF: CDF[i] ≈ i / T
    # Avoid log(0) by using i / (T+1) or clamping
    log_survival = [log(max(1 - (i-1)/T, 1e-10)) for i in 1:T]
    log_mu = log.(mu_sorted)

    # Linear regression: log_survival = -d * log_mu + const
    # Fit via [log_mu ones(T)] \ log_survival
    A = [log_mu ones(T)]
    coef = A \ log_survival

    # The intrinsic dimension is -coef[1] (negative slope)
    d_est = -coef[1]

    # Clamp to reasonable bounds
    d_est = max(d_est, 0.1)
    d_est = min(d_est, N)

    return d_est
end

