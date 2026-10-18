# svca.jl — SVCA spectrum extraction and derived metrics
#
# compute_svca_spectrum  : returns the full R_true vector (one cross-validated covariance per SVC)
# svca_explained_var     : #SVCs needed to account for x% of total positive R_true
# svca_log_log_fit       : slope + R² of log(R_true) vs log(SVC index) OLS fit
#
# The original compute_svca_reliable_dimensionality (analysis.jl) is kept untouched.

using LinearAlgebra, Statistics, Random

"""
    compute_svca_spectrum(trajectory; train_frac=0.5) -> Vector{Float64}

Run the SVCA cross-validation procedure and return the raw R_true vector.

R_true[k] = Cov(U[:,k]ᵀ X_A_test, V[:,k]ᵀ X_B_test) — the cross-validated covariance
of the k-th Shared Variance Component on held-out time. Positive values indicate that
both neuron groups agree on this dimension; values are ordered by decreasing singular
value of the training cross-covariance (highest signal first).

This is the "SVCA spectrum": the PC-by-explained-variance table from the SVCA procedure.
Use `svca_explained_var` and `svca_log_log_fit` to derive scalar metrics from it.

# Arguments
- `trajectory`: N×T matrix (rows = neurons, cols = time)
- `train_frac`: fraction of timesteps used for training (default: 0.5)

# Returns
Vector of length min(⌊N/2⌋, N - ⌊N/2⌋) — one value per SVC.
"""
function compute_svca_spectrum(trajectory::Matrix{Float64};
                                train_frac::Float64=0.5)::Vector{Float64}
    N, T    = size(trajectory)
    n_a     = div(N, 2)
    t_train = ceil(Int, T * train_frac)

    neuron_idx = randperm(N)
    idx_a = neuron_idx[1:n_a]
    idx_b = neuron_idx[(n_a + 1):end]

    X_A      = @view trajectory[idx_a, 1:t_train]
    X_B      = @view trajectory[idx_b, 1:t_train]
    X_A_test = @view trajectory[idx_a, (t_train + 1):end]
    X_B_test = @view trajectory[idx_b, (t_train + 1):end]

    C_AB    = (X_A * X_B') / (t_train - 1)
    U, _, V = svd(C_AB)

    k      = size(U, 2)
    R_true = Vector{Float64}(undef, k)
    for i in 1:k
        proj_A    = vec(U[:, i]' * X_A_test)
        proj_B    = vec(V[:, i]' * X_B_test)
        R_true[i] = cov(proj_A, proj_B; corrected=false)
    end
    return R_true
end

"""
    svca_explained_var(R_true; threshold=0.90) -> Int

Number of SVCs needed to account for `threshold` fraction of the total positive R_true.

Positive R_true values represent reliable shared variance; negative values are noise.
Only positive values contribute to the cumulative sum.

Returns 1 if total positive R_true ≈ 0 (degenerate / fixed-point network).
"""
function svca_explained_var(R_true::AbstractVector{Float64};
                             threshold::Float64=0.90)::Int
    pos_R   = max.(R_true, 0.0)
    total_R = sum(pos_R)
    total_R < 1e-12 && return 1
    idx = findfirst(x -> x >= threshold * total_R, cumsum(pos_R))
    return idx === nothing ? length(R_true) : idx
end

"""
    svca_log_log_fit(R_true) -> NamedTuple{(:slope, :r2)}

OLS fit of log(R_true[k]) vs log(k) over the positive entries of R_true.

Returns `(slope, r2)` where:
- `slope`: power-law exponent (negative = decaying spectrum; flatter = higher dimensionality)
- `r2`:    coefficient of determination of the fit (1 = perfect power law)

Returns `(slope=NaN, r2=NaN)` if fewer than 2 positive values exist.
"""
function svca_log_log_fit(R_true::AbstractVector{Float64})
    min_n_points = 10

    pos = R_true .> 0
    n   = count(pos)
    n < min_n_points && return (slope=NaN, r2=NaN, n_points=n)

    log_k     = log.(1:n)
    log_R     = log.(R_true[pos])
    slope     = cov(log_k, log_R) / var(log_k)
    intercept = mean(log_R) - slope * mean(log_k)
    SS_res    = sum((log_R .- (intercept .+ slope .* log_k)) .^ 2)
    SS_tot    = sum((log_R .- mean(log_R)) .^ 2)
    r2        = SS_tot < 1e-12 ? NaN : 1.0 - SS_res / SS_tot
    return (slope=slope, r2=r2, n_points=n)
end
