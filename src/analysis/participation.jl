# analysis/participation.jl — Participation ratio (PR-1/2/3), effective sample size T_eff,
# and the bias-reduced split-block participation ratio (PR-4).

using LinearAlgebra, Statistics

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
