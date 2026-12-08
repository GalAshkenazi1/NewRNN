# script for Scale-Dependent PR + Correlation Dimension

# both return two vectors: r and metric(r)
# convention: X is the trajectory matrix of size NxT
#
# Recanatesi et al., "A scale-dependent measure of system dimensionality", Patterns 3 100555
# (2022) -- notes/scale_dependent_measure.pdf. Eq. (2.2) is sdPR, Note S1 the numerical
# recipe, Note S1.3 the scale limits.
#
# A POINT IS A COLUMN: T points in N dimensions, so a "sample" is a time slice and centers
# are drawn from 1:T. Drawing them from 1:N would make the balls sets of neurons and
# Sigma_i(r) a covariance over time.

using LinearAlgebra, Statistics, Random

const BLOCK = 512            # columns per BLAS block, an implementation detail

# ===== distances =====

# Squared distances from column i to every column: d2_ij = |x_i|^2 + |x_j|^2 - 2 x_i'x_j
# (Note S1.1), one gemv for the whole row. Roundoff can make a near-zero entry negative.
function _sq_dists!(sq_dists::Vector{Float64}, X::Matrix{Float64}, i::Int,
                    sq_norms::Vector{Float64})
    BLAS.gemv!('T', -2.0, X, view(X, :, i), 0.0, sq_dists)
    si = sq_norms[i]
    @inbounds @simd for j in eachindex(sq_dists)
        sq_dists[j] = max(sq_dists[j] + sq_norms[j] + si, 0.0)
    end
    return sq_dists
end

function _collect_point_in_radius(X::AbstractMatrix, i::Int, r::Real)
    # collect all samples in the sphere of radius r centered at X[i]; return the indices
    Xf = convert(Matrix{Float64}, X)
    sq_dists = Vector{Float64}(undef, size(Xf, 2))
    _sq_dists!(sq_dists, Xf, i, vec(sum(abs2, Xf, dims = 1)))
    return findall(<=(Float64(r)^2), sq_dists)
end
# The definition of the ball B_i(r). compute_sdPR does not call it: at a fixed center the
# balls are NESTED, so one sorted distance vector gives every radius as a prefix.

# ===== scale limits =====

"""
    scale_bounds(X, n_centers=100; n_min=0, rng=Random.default_rng()) -> NamedTuple

Where each metric is defined, measured from the data (Note S1.3). Returns
`(r_min_corr, r_min_sdpr, r_max, n_min, centers, collapsed)`.

- `r_min_corr` — the closest pair. The correlation dimension counts every pair, so it
  reaches down to there.
- `r_min_sdpr` — the radius at which **every** center holds `n_min` points. sdPR averages
  over centers, so the loneliest one sets the floor; a center set that changed with `r`
  would put a step in the curve that belongs to the sampling. (`n_min = 2` gives the
  paper's `max_i min_j d_ij`.)
- `n_min` — `0` means `N+1`. **Rank condition**: a covariance from `m` points in `N`
  dimensions has rank `<= m-1`, so PR is capped by `m` and a curve below this floor
  measures the sampling, not the geometry.
- `r_max` — the diameter; past it every ball is the whole cloud.
- `collapsed` — the cloud has no extent (a dead RNN at its fixed point), so there is no
  scale axis and both metrics return NaN curves.
"""
function scale_bounds(X::AbstractMatrix, n_centers::Int = 100; n_min::Int = 0,
                      rng::AbstractRNG = Random.default_rng())
    Xf   = convert(Matrix{Float64}, X)
    N, T = size(Xf)
    n_min   = n_min > 0 ? n_min : N + 1
    n_cent  = min(n_centers, T)
    centers = n_cent == T ? collect(1:T) : sort(randperm(rng, T)[1:n_cent])

    # one gemm for all centers rather than a gemv per center: same flops, 8x the throughput.
    sq_norms = vec(sum(abs2, Xf, dims = 1))
    D = Xf' * Xf[:, centers]                               # T x n_cent
    D .= max.(sq_norms .- 2 .* D .+ sq_norms[centers]', 0.0)

    diam_sq, nn_sq, nmin_sq = 0.0, Inf, 0.0
    rank_k = clamp(n_min, 2, T)
    for ci in 1:n_cent
        col = view(D, :, ci)
        diam_sq = max(diam_sq, maximum(col))
        nearest = partialsort!(col, 1:rank_k)   # [1] is the center itself, at distance 0
        nn_sq   = min(nn_sq, nearest[2])
        n_min <= T && (nmin_sq = max(nmin_sq, nearest[end]))
    end
    return (r_min_corr = sqrt(nn_sq), r_min_sdpr = sqrt(nmin_sq), r_max = sqrt(diam_sq),
            n_min = n_min, centers = centers, collapsed = diam_sq <= 0.0)
end

# `R` is either how many log-spaced radii to use, or the radii themselves.
_radii(R::Integer, lo, hi) = (lo > 0 && hi > lo) ? exp.(range(log(lo), log(hi), length = R)) :
                             Float64[]
_radii(R::AbstractVector, ::Real, ::Real) = sort!(Float64.(collect(R)))

# ===== scale-dependent participation ratio =====

# PR of a ball from its uncentered scatter A = sum z z' and sum s = sum z, z = x - center.
# Sigma = S/m with S = A - s s'/m, and PR = tr(Sigma)^2/tr(Sigma^2) is free of m:
#     tr(S) = tr(A) - |s|^2/m        tr(S^2) = |A|_F^2 - 2 s'As/m + |s|^4/m^2
# No eigendecomposition and no N x N matrix square: tr(Sigma^2) = |Sigma|_F^2 for a
# symmetric matrix, the identity compute_participation_ratio uses. Measuring z from the
# ball's center bounds |z| <= r, so the subtraction never cancels two large numbers.
# A holds only its upper triangle (syrk); both reads below respect that.
function _ball_pr(A::Matrix{Float64}, s::Vector{Float64}, tr_A::Float64, m::Int,
                  As::Vector{Float64})
    s_sq = dot(s, s)
    tr_S = tr_A - s_sq / m
    tr_S <= 0 && return NaN

    tr_S2 = 0.0
    @inbounds for j in axes(A, 2)
        tr_S2 += 2 * sum(abs2, view(A, 1:j, j)) - A[j, j]^2
    end
    BLAS.symv!('U', 1.0, A, s, 0.0, As)
    tr_S2 += -2 * dot(s, As) / m + s_sq^2 / m^2
    return tr_S2 > 0 ? tr_S^2 / tr_S2 : NaN
end

"""
    sdpr_limit(r, d_PR; n_fit = 6) -> (value, drift, r2, r_lo, r_hi, n_points)

ONE number for the scale-dependent PR: `D_PR(r -> 0)`, which is the correlation dimension
by Eq. 2.3 -- and a straight answer about whether that limit exists in this data.

Unlike `C(r)`, `D_PR(r)` is ALREADY a dimension at each radius, so no slope is taken: the
limit is read off the lowest radii directly. What has to be reported with it is whether
those radii agreed. `drift` is the fractional change in `D_PR` ACROSS the fitted window --
`(D_PR(r_hi) - D_PR(r_lo)) / D_PR(r_lo)`. A real limit has `drift` near zero; a `D_PR` still
climbing means the cloud has no scaling region here and `value` is just where the window
happened to stop. It is measured across the window rather than per decade because these
windows span ~0.1 of a decade, and a per-decade figure would extrapolate ten times beyond
the data.

Returns the window's own fitted value at `r_lo`, not the single lowest point, so one noisy
smallest radius cannot set the answer.

`r2` is of the straight-line fit of `D_PR` against `log r` -- here a diagnostic of the
DRIFT, not of the value: a high r2 with large drift means the curve is cleanly sloped, which
is precisely the case where no limit exists.
"""
function sdpr_limit(r::AbstractVector, d_PR::AbstractVector; n_fit::Int = 6)
    nan = (value = NaN, drift = NaN, r2 = NaN, r_lo = NaN, r_hi = NaN, n_points = 0)
    length(r) == length(d_PR) || throw(ArgumentError("r and d_PR differ in length"))
    ok = [isfinite(d_PR[k]) && d_PR[k] > 0 && isfinite(r[k]) && r[k] > 0
          for k in eachindex(d_PR)]
    first_ok = findfirst(ok)
    first_ok === nothing && return nan
    last_ok = first_ok
    while last_ok < length(ok) && ok[last_ok + 1] && last_ok - first_ok + 1 < n_fit
        last_ok += 1
    end
    idx = first_ok:last_ok
    length(idx) >= 3 || return merge(nan, (n_points = length(idx),))

    x = log10.(r[idx]); y = collect(float.(d_PR[idx]))
    mx, my = mean(x), mean(y)
    sxx = sum(abs2, x .- mx)
    sxx > 0 || return merge(nan, (n_points = length(idx),))
    slope = sum((x .- mx) .* (y .- my)) / sxx          # D_PR per decade of r
    value = my + slope * (x[1] - mx)                   # the fit AT the smallest radius
    ss_tot = sum(abs2, y .- my)
    r2 = ss_tot > 0 ? 1 - sum(abs2, y .- (my .+ slope .* (x .- mx))) / ss_tot : NaN
    span = x[end] - x[1]                               # decades actually covered
    return (value = value, drift = value > 0 ? slope * span / value : NaN, r2 = r2,
            r_lo = r[first_ok], r_hi = r[last_ok], n_points = length(idx))
end

"""
    compute_sdPR(X, R=24, n_sampled=100; n_min=0, rng, save_plots="") -> NamedTuple

Scale-dependent participation ratio, Eq. (2.2): `tr(Sigma_i(r))^2 / tr(Sigma_i(r)^2)` with
`Sigma_i(r)` the covariance of the ball of radius `r` around point `i`, averaged over
`n_sampled` centers (paper: 100).

Returns `(r, d_PR, d_PR_sem, n_points, r_min, r_max, n_min, collapsed)`, so
`r, D = compute_sdPR(X)` still gives the two vectors.

- `R`: how many log-spaced radii between the limits `scale_bounds` reports, or the radii.
- `n_min`: minimum points per ball, `0` meaning `N+1` — the rank condition, see
  [`scale_bounds`](@ref). **Subsample neurons before asking for local structure**:
  `compute_sdPR(X[idx, :])` with a few hundred rows is the useful call, since at N = 3000
  the floor is 3001 points and T = 15000 barely clears it.
- `save_plots`: `""` writes nothing; any other string is a directory for `sdpr_vs_r.png`.

Costs O(N^2 T) per center, threaded. The scatter grows in ascending `r` instead of being
rebuilt, so the whole grid costs what one radius costs naively; one N x N scatter per
thread (72 MB at N = 3000).
"""
function compute_sdPR(X::AbstractMatrix, R = 24, n_sampled::Int = 100;
                      n_min::Int = 0, rng::AbstractRNG = Random.default_rng(),
                      save_plots::AbstractString = "")

    Xf     = convert(Matrix{Float64}, X)
    N, T   = size(Xf)
    bounds = scale_bounds(Xf, n_sampled; n_min = n_min, rng = rng)
    radii  = _radii(R, bounds.r_min_sdpr, bounds.r_max)
    n_r    = length(radii)
    dead   = bounds.collapsed || bounds.n_min > T || n_r == 0

    centers  = bounds.centers
    sq_norms = vec(sum(abs2, Xf, dims = 1))
    # one column per center: threads write disjoint columns, so no lock and no accumulators.
    pr        = fill(NaN, n_r, length(centers))
    occupancy = zeros(Int, n_r, length(centers))

    # One center set serves every radius, on purpose: common random numbers. D_PR(r) is
    # unbiased either way, but a shared set makes the error at nearby radii the SAME error,
    # so it cancels out of the differences -- which is what the curve is read for (measured:
    # 1.8x less noise in adjacent-r differences than with fresh centers). It is also what
    # makes the nested balls possible. The loop is center-outer / radius-inner, the reverse
    # of the scaffold, so one sorted distance vector serves every radius.
    dead || Threads.@threads for ci in eachindex(centers)
        center   = centers[ci]
        sq_dists = Vector{Float64}(undef, T)
        A        = zeros(N, N)
        s        = zeros(N)
        As       = Vector{Float64}(undef, N)
        Zbuf     = Matrix{Float64}(undef, N, min(BLOCK, T))

        _sq_dists!(sq_dists, Xf, center, sq_norms)
        order     = sortperm(sq_dists)        # nested balls: each radius is a prefix
        d2_sorted = sq_dists[order]           # squared, so no sqrt is ever taken
        x_center  = view(Xf, :, center)

        m_done, tr_A = 0, 0.0
        for k in 1:n_r
            m = searchsortedlast(d2_sorted, radii[k]^2)
            while m_done < m                  # extend the ball by one block
                hi = min(m_done + BLOCK, m)
                Z  = view(Zbuf, :, 1:(hi - m_done))
                @inbounds for (c, j) in enumerate(view(order, (m_done + 1):hi))
                    @simd for row in 1:N
                        Z[row, c] = Xf[row, j] - x_center[row]
                    end
                end
                BLAS.syrk!('U', 'N', 1.0, Z, 1.0, A)
                s    .+= vec(sum(Z, dims = 2))
                tr_A += sum(abs2, Z)
                m_done = hi
            end
            occupancy[k, ci] = m
            m >= bounds.n_min && (pr[k, ci] = _ball_pr(A, s, tr_A, m, As))
        end
    end

    finite(k) = filter(isfinite, view(pr, k, :))
    d_PR = [(v = finite(k); isempty(v) ? NaN : mean(v)) for k in 1:n_r]
    # spread across CENTERS: how far the curve would move on another draw. It shrinks with
    # n_sampled, not with T, so raise n_sampled if it is large next to what you are reading.
    sem  = [(v = finite(k); length(v) > 1 ? std(v) / sqrt(length(v)) : NaN) for k in 1:n_r]

    isempty(save_plots) || _save_curve(save_plots, "sdpr_vs_r.png", radii, d_PR, "D_PR(r)",
                                       bounds.r_min_sdpr, bounds.r_max)
    lim = sdpr_limit(radii, d_PR)
    return (r = radii, d_PR = d_PR, d_PR_sem = sem,
            limit = lim.value, limit_drift = lim.drift, limit_r2 = lim.r2,
            limit_r_lo = lim.r_lo, limit_r_hi = lim.r_hi, limit_n = lim.n_points,
            n_points = vec(mean(occupancy, dims = 2)),
            r_min = bounds.r_min_sdpr, r_max = bounds.r_max, n_min = bounds.n_min,
            collapsed = dead)
end

# ===== scale-dependent correlation dimension =====

"""
    corr_dim_slope(r, C; n_pairs, n_min_pairs = 300, c_max = 0.1, n_fit = 8)
        -> (slope, r2, r_lo, r_hi, n_points)

ONE number for the correlation dimension: the log-log slope of `C(r)` over the smallest
radii that are still measured rather than guessed.

`D_corr(r)` is a curve, and the correlation dimension proper is its `r -> 0` limit. The
limit cannot be taken numerically -- below some radius the balls hold too few pairs and the
estimate is noise -- so the standard reading is the slope of the lowest scaling region, and
the honest report is that slope TOGETHER WITH the window it was taken over and how straight
the fit was. All three are returned; a slope alone is not interpretable.

The window is the lowest `n_fit` radii satisfying both guards:

- `C(r) * n_pairs >= n_min_pairs` -- enough pairs for the bin to mean anything (Note S1.1).
- `C(r) <= c_max` -- below the saturation knee. As `r` approaches the attractor's diameter
  `C -> 1` and the slope flattens to 0 for reasons that have nothing to do with dimension.

`r2` is the ordinary coefficient of determination of the straight-line fit in log-log. A
value near 1 means the window really was scaling; well below it means these radii have no
common slope and the number should not be read as a dimension.

Returns `NaN` slopes (with `n_points` saying how many radii survived) rather than fitting
through 2 points.
"""
function corr_dim_slope(r::AbstractVector, C::AbstractVector; n_pairs::Real,
                        n_min_pairs::Int = 300, c_max::Real = 0.1, n_fit::Int = 8)
    nan = (slope = NaN, r2 = NaN, r_lo = NaN, r_hi = NaN, n_points = 0)
    length(r) == length(C) || throw(ArgumentError("r and C differ in length"))

    ok = [isfinite(C[k]) && C[k] > 0 && C[k] <= c_max &&
          C[k] * n_pairs >= n_min_pairs && isfinite(r[k]) && r[k] > 0
          for k in eachindex(C)]
    first_ok = findfirst(ok)
    first_ok === nothing && return nan

    # contiguous run from the smallest usable radius: a gap means the guards failed in the
    # middle, and fitting across it would join two unrelated regions.
    last_ok = first_ok
    while last_ok < length(ok) && ok[last_ok + 1] && last_ok - first_ok + 1 < n_fit
        last_ok += 1
    end
    idx = first_ok:last_ok
    length(idx) >= 3 || return merge(nan, (n_points = length(idx),))

    x = log.(r[idx]); y = log.(C[idx])
    mx, my = mean(x), mean(y)
    sxx = sum(abs2, x .- mx)
    sxx > 0 || return merge(nan, (n_points = length(idx),))
    slope = sum((x .- mx) .* (y .- my)) / sxx
    ss_tot = sum(abs2, y .- my)
    r2 = ss_tot > 0 ? 1 - sum(abs2, y .- (my .+ slope .* (x .- mx))) / ss_tot : NaN
    return (slope = slope, r2 = r2, r_lo = r[first_ok], r_hi = r[last_ok],
            n_points = length(idx))
end

"""
    compute_correlation_dim(X, R=50; n_min_pairs=300, theiler=0, rng, save_plots="")
        -> NamedTuple

Log-log derivative of the correlation integral,

    C(r) = 2/(T(T-1)) sum_{i<j} H(r - d_ij),    D_corr(r) = dlog C(r) / dlog r

Returns `(r, D_corr, C, r_min, r_max, collapsed, slope, slope_r2, slope_r_lo, slope_r_hi,
slope_n, n_pairs)`. `D_corr` is a central difference, so its ends are one-sided; `slope` is
the single-number correlation dimension from [`corr_dim_slope`](@ref), reported with the
window it was fitted over and the fit's r^2.

- `R`: how many log-spaced bin edges, or the edges themselves.
- `n_min_pairs`: a bin with fewer pairs than this gets `NaN` (Note S1.1 uses 300).
- `theiler`: drop pairs with `|i - j| <= theiler`. **Not in the paper**, which measures point
  clouds -- but consecutive trajectory samples are close because time is continuous, not
  because the attractor is dense there, which inflates `C(r)` at small `r`. Set it near one
  autocorrelation time (`estimate_T_eff`); `0` reproduces the paper.
- `c_max`, `n_fit`: the slope window, see [`corr_dim_slope`](@ref).
- `save_plots`: as in [`compute_sdPR`](@ref); writes `corr_dim_vs_r.png`.

Costs O(N T^2) in one blocked gemm pass with O(T * BLOCK) memory, so the T x T distance
matrix is never formed (1.8 GB at T = 15000).
"""
function compute_correlation_dim(X::AbstractMatrix, R = 50;
                                 n_min_pairs::Int = 300, theiler::Int = 0,
                                 c_max::Real = 0.1, n_fit::Int = 8,
                                 rng::AbstractRNG = Random.default_rng(),
                                 save_plots::AbstractString = "")

    Xf     = convert(Matrix{Float64}, X)
    T      = size(Xf, 2)
    bounds = scale_bounds(Xf, min(100, T); rng = rng)
    edges  = _radii(R, bounds.r_min_corr, bounds.r_max)
    n_edge = length(edges)
    if bounds.collapsed || n_edge < 2
        return (r = edges, D_corr = fill(NaN, n_edge), C = fill(NaN, n_edge),
                r_min = bounds.r_min_corr, r_max = bounds.r_max, collapsed = true,
                slope = NaN, slope_r2 = NaN, slope_r_lo = NaN, slope_r_hi = NaN,
                slope_n = 0, n_pairs = 0)
    end

    log_r_min = log(edges[1])
    dlog_r    = (log(edges[end]) - log_r_min) / (n_edge - 1)
    sq_norms  = vec(sum(abs2, Xf, dims = 1))
    counts    = zeros(Int, n_edge)       # counts[k]: pairs whose distance falls in bin k
    n_pair    = 0
    Gbuf      = Matrix{Float64}(undef, T, min(BLOCK, T))

    for j0 in 1:BLOCK:T
        j1 = min(j0 + BLOCK - 1, T)
        G  = view(Gbuf, :, 1:(j1 - j0 + 1))
        BLAS.gemm!('T', 'N', -2.0, Xf, view(Xf, :, j0:j1), 0.0, G)
        @inbounds for c in axes(G, 2)
            j = j0 + c - 1
            for i in 1:(j - 1)           # i < j: every pair once, and no i = j couples
                j - i <= theiler && continue
                n_pair += 1
                d2 = G[i, c] + sq_norms[i] + sq_norms[j]
                k  = d2 <= 0 ? 1 :
                     clamp(floor(Int, (0.5 * log(d2) - log_r_min) / dlog_r) + 1, 1, n_edge + 1)
                k <= n_edge && (counts[k] += 1)   # n_edge+1 means past the largest edge
            end
        end
    end

    cum_counts = cumsum(counts)
    C    = cum_counts ./ max(n_pair, 1)
    logr = log.(edges)
    logC = [c > 0 ? log(c) : NaN for c in C]
    D_corr = fill(NaN, n_edge)           # the derivative in log-log space
    for k in 1:n_edge
        cum_counts[k] < n_min_pairs && continue
        k_lo, k_hi = max(k - 1, 1), min(k + 1, n_edge)
        (k_hi > k_lo && isfinite(logC[k_lo]) && isfinite(logC[k_hi])) || continue
        D_corr[k] = (logC[k_hi] - logC[k_lo]) / (logr[k_hi] - logr[k_lo])
    end

    fit = corr_dim_slope(edges, C; n_pairs = n_pair, n_min_pairs = n_min_pairs,
                         c_max = c_max, n_fit = n_fit)

    isempty(save_plots) || _save_curve(save_plots, "corr_dim_vs_r.png", edges, D_corr,
                                       "D_corr(r)", bounds.r_min_corr, bounds.r_max)
    return (r = edges, D_corr = D_corr, C = C,
            r_min = bounds.r_min_corr, r_max = bounds.r_max, collapsed = false,
            slope = fit.slope, slope_r2 = fit.r2, slope_r_lo = fit.r_lo,
            slope_r_hi = fit.r_hi, slope_n = fit.n_points, n_pairs = n_pair)
end

function _save_curve(dir, fname, r, D, ylabel, r_min, r_max)
    isempty(r) && return ""
    mkpath(dir)
    savefig(plot_scale_curve(r, D; ylabel = ylabel, r_min = r_min, r_max = r_max),
            joinpath(dir, fname))
end
