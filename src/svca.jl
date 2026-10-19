# svca.jl — SVCA spectrum extraction and derived metrics
#
# compute_svca_spectrum  : returns the full R_true vector (one cross-validated covariance per SVC)
# svca_explained_var     : #SVCs needed to account for x% of total positive R_true
# svca_log_log_fit       : slope + R² of log(R_true) vs log(SVC index) OLS fit
#
# The original compute_svca_reliable_dimensionality (analysis.jl) is kept untouched.

using LinearAlgebra, Statistics, Random

"""
    _interleaved_time_split(T, block_len) -> (train_idx, test_idx)

Split `1:T` into contiguous blocks of length `block_len` and alternate them between the
training and test sets (block 0 → train, block 1 → test, …). Choosing `block_len` longer
than the autocorrelation time keeps adjacent train/test blocks from being strongly
correlated, which a single first-half/second-half split does not guarantee (SVCA-2).
"""
function _interleaved_time_split(T::Int, block_len::Int)
    block_len >= 1 || throw(ArgumentError("block_len must be ≥ 1"))
    train = Int[]
    test  = Int[]
    b = 0
    t = 1
    while t <= T
        stop = min(t + block_len - 1, T)
        if iseven(b)
            append!(train, t:stop)
        else
            append!(test, t:stop)
        end
        b += 1
        t = stop + 1
    end
    return train, test
end

"""
    compute_svca_spectrum(trajectory; n_split_rounds=1, block_len=50,
                          return_splits=false, rng=Random.default_rng())
        -> Vector{Float64}  (or a NamedTuple if return_splits=true)

Run the SVCA cross-validation procedure and return the raw R_true spectrum.

R_true[k] = Cov(U[:,k]ᵀ X_A_test, V[:,k]ᵀ X_B_test) — the cross-validated covariance of the
k-th Shared Variance Component on held-out time. Positive values indicate that both neuron
groups agree on this dimension; values are ordered by decreasing singular value of the
training cross-covariance.

Fixes applied:
- **SVCA-1:** each neuron is mean-centered before the training cross-covariance `C_AB`, so it is
  a true cross-covariance, not a raw cross-product. (The test step uses `cov(...)`, which
  centers by the test mean — consistent.)
- **SVCA-2:** `n_split_rounds` random neuron splits are averaged (keep the per-split matrix with
  `return_splits=true` to report spread), and the time split is **interleaved blocks** of length
  `block_len` rather than a single contiguous first/second half.

# Arguments
- `trajectory`: N×T matrix (rows = neurons, cols = time), transient already removed.
- `n_split_rounds::Int`: number of random neuron splits to average over (default 1).
- `block_len::Int`: interleaved train/test block length; set > autocorrelation time (default 50).
- `return_splits::Bool`: if true, also return the k×n_split_rounds matrix of per-split R_true.
- `rng::AbstractRNG`: RNG for the neuron splits (pass a seeded RNG for reproducibility).

# Returns
- Default: averaged `R_true` of length `min(⌊N/2⌋, N - ⌊N/2⌋)` (one value per SVC).
- `return_splits=true`: NamedTuple `(R_true, R_splits)`.
"""
function compute_svca_spectrum(trajectory::AbstractMatrix{Float64};
                                n_split_rounds::Int=1,
                                block_len::Int=50,
                                return_splits::Bool=false,
                                rng::AbstractRNG=Random.default_rng())
    N, T = size(trajectory)
    n_a  = div(N, 2)
    n_b  = N - n_a
    k    = min(n_a, n_b)

    train_idx, test_idx = _interleaved_time_split(T, block_len)
    (isempty(train_idx) || isempty(test_idx)) &&
        throw(ArgumentError("block_len=$block_len leaves an empty train or test set for T=$T"))
    t_train = length(train_idx)

    R_each = Matrix{Float64}(undef, k, n_split_rounds)
    for s in 1:n_split_rounds
        neuron_idx = randperm(rng, N)
        idx_a = neuron_idx[1:n_a]
        idx_b = neuron_idx[(n_a + 1):end]

        X_A      = trajectory[idx_a, train_idx]
        X_B      = trajectory[idx_b, train_idx]
        X_A_test = @view trajectory[idx_a, test_idx]
        X_B_test = @view trajectory[idx_b, test_idx]

        # SVCA-1: mean-center the training data per neuron before the cross-covariance
        X_A .-= mean(X_A, dims=2)
        X_B .-= mean(X_B, dims=2)
        C_AB    = (X_A * X_B') / (t_train - 1)
        U, _, V = svd(C_AB)

        for i in 1:k
            proj_A      = vec(U[:, i]' * X_A_test)
            proj_B      = vec(V[:, i]' * X_B_test)
            R_each[i, s] = cov(proj_A, proj_B; corrected=false)
        end
    end

    R_true = vec(mean(R_each, dims=2))
    return return_splits ? (R_true=R_true, R_splits=R_each) : R_true
end

"""
    svca_explained_var(R_true; threshold=0.90, svar_tol=1e-12)
        -> NamedTuple{(:n, :collapsed)}

Number of SVCs needed to account for `threshold` fraction of the total positive R_true.

Positive R_true values represent reliable shared variance; negative values are noise and do
not contribute to the cumulative sum.

**SVCA-5:** when the total positive reliable variance is ≈ 0 (degenerate / fixed-point run),
returns `(n=missing, collapsed=true)` instead of a spurious `1`, so these runs are counted and
excluded with the same criterion the participation ratio uses.

# Returns
NamedTuple `(n, collapsed)`: `n` is the SVC count (or `missing` if collapsed); `collapsed`
flags degenerate runs.
"""
function svca_explained_var(R_true::AbstractVector{Float64};
                             threshold::Float64=0.90, svar_tol::Float64=1e-12)
    pos_R   = max.(R_true, 0.0)
    total_R = sum(pos_R)
    total_R < svar_tol && return (n=missing, collapsed=true)
    idx = findfirst(x -> x >= threshold * total_R, cumsum(pos_R))
    n = idx === nothing ? length(R_true) : idx
    return (n=n, collapsed=false)
end

"""
    svca_log_log_fit(R_true; k_min=1, k_max=nothing, min_n_points=10)
        -> NamedTuple{(:slope, :r2, :n_points, :k_min, :k_max)}

OLS fit of log(R_true[k]) vs log(k) over a fixed range of component indices.

Fixes applied:
- **SVCA-3:** the fit uses the **true component indices** `k` (`findall(R_true .> 0)`), not a
  re-ranking `1:n` of the positive entries. A negative entry mid-spectrum no longer shifts every
  later point's x-coordinate.
- **SVCA-4:** the fit is restricted to a **fixed index range** `[k_min, k_max]` so that every M
  is fitted over the same range of k. In a sweep, pass a common `k_max` not exceeding the
  smallest half-size (e.g. for M_min = 250, `k_max = 125`); otherwise the range grows with M and
  the slope drifts even when PR is flat. The actual range used is returned.

# Arguments
- `R_true`: the SVCA spectrum (from `compute_svca_spectrum`).
- `k_min`, `k_max`: inclusive index range; `k_max=nothing` uses all positive entries (set it
  explicitly for cross-M comparisons).
- `min_n_points`: minimum positive points in range required to attempt a fit.

# Returns
`(slope, r2, n_points, k_min, k_max)`. `slope`/`r2` are `NaN` if fewer than `min_n_points`
positive points fall in the range.
"""
function svca_log_log_fit(R_true::AbstractVector{Float64};
                          k_min::Int=1, k_max::Union{Int,Nothing}=nothing,
                          min_n_points::Int=10)
    kmax = k_max === nothing ? length(R_true) : min(k_max, length(R_true))
    ks   = [i for i in max(k_min, 1):kmax if R_true[i] > 0]   # SVCA-3: true indices, SVCA-4: fixed range
    n    = length(ks)
    n < min_n_points && return (slope=NaN, r2=NaN, n_points=n, k_min=k_min, k_max=kmax)

    log_k     = log.(ks)
    log_R     = log.(R_true[ks])
    slope     = cov(log_k, log_R) / var(log_k)
    intercept = mean(log_R) - slope * mean(log_k)
    SS_res    = sum((log_R .- (intercept .+ slope .* log_k)) .^ 2)
    SS_tot    = sum((log_R .- mean(log_R)) .^ 2)
    r2        = SS_tot < 1e-12 ? NaN : 1.0 - SS_res / SS_tot
    return (slope=slope, r2=r2, n_points=n, k_min=k_min, k_max=kmax)
end
