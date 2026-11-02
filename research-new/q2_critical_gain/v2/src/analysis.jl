# analysis.jl — shared analysis layer for the Q2 critical-gain study.
#
# Written against COLUMN NAMES rather than a particular run, so the same functions serve the
# finished v1 dataset and any v2 run.
#
# Three things live here:
#   1. reading saved eigenvalues and deriving the eigen-mass criterion for any fraction p
#   2. robust aggregation — median AND mean side by side, median being the default downstream
#   3. `retrofit_v1`, which brings the completed v1 run onto the new schema WITHOUT re-simulating
#      (v1 saved both eigvals(W0) and the full MLE curve, so everything is recomputable)

include(joinpath(@__DIR__, "q2.jl"))   # bootstrap_ci, _sem, _mn, g_star_eigenmass_of

# `_med_p` lives in v1/src/plots.jl, which would drag in Plots.jl; it is a one-liner, so define it
# here rather than taking that dependency.
_med_p(v) = (f = [x for x in v if x isa Real && isfinite(x)]; isempty(f) ? NaN : median(f))

# =====================================================================================
# Saved eigenvalues
# =====================================================================================

"""
    read_abs_eigs(outdir, alpha, realization) -> Vector{Float64}

`|λ(W₀)|` for one unit, handling both on-disk layouts: v1 wrote `eigs_a<α>_r<r>.npz` with
separate `"re"`/`"im"` arrays, v2 writes `abseigs_a<α>_r<r>.npz` with `"abs_eigs"`.
Returns an empty vector if neither file exists.
"""
function read_abs_eigs(outdir::String, alpha::Real, realization::Integer)
    sd = joinpath(outdir, "spectra")
    f_v2 = joinpath(sd, "abseigs_a$(alpha)_r$(realization).npz")
    isfile(f_v2) && return Float64.(npzread(f_v2)["abs_eigs"])
    f_v1 = joinpath(sd, "eigs_a$(alpha)_r$(realization).npz")
    if isfile(f_v1)
        d = npzread(f_v1)
        return sqrt.(Float64.(d["re"]) .^ 2 .+ Float64.(d["im"]) .^ 2)
    end
    return Float64[]
end

# =====================================================================================
# Crossing structure of the MLE curve
# =====================================================================================

"""
    crossings(gs, mles; noise_tol = 0.0) -> NamedTuple

Crossing structure of a single unit's MLE-vs-gain curve.

A sign change counts only when `|mle|` exceeds `noise_tol` on **both** sides, so near-zero wobble
cannot manufacture a window. With the default `0.0` every sign change is counted.

Returns `(; g_first, g_last, n_up, n_down, not_mono)`. `g_first` is the primary `g*_MLE` (v1's
convention); `g_last` is recorded for reference only.
"""
function crossings(gs::AbstractVector, mles::AbstractVector; noise_tol::Real = 0.0)
    ups, downs = Int[], Int[]
    for i in 1:(length(gs) - 1)
        y1, y2 = mles[i], mles[i + 1]
        (isfinite(y1) && isfinite(y2)) || continue
        (abs(y1) > noise_tol && abs(y2) > noise_tol) || continue
        y1 <= 0 < y2 && push!(ups, i)
        y1 > 0 >= y2 && push!(downs, i)
    end
    interp(i) = gs[i] + (0 - mles[i]) * (gs[i + 1] - gs[i]) / (mles[i + 1] - mles[i])
    return (; g_first = isempty(ups) ? NaN : interp(ups[1]),
            g_last  = isempty(ups) ? NaN : interp(ups[end]),
            n_up = length(ups), n_down = length(downs),
            not_mono = (length(ups) > 1) || !isempty(downs))
end

# =====================================================================================
# Robust aggregation — median AND mean, every time
# =====================================================================================

const GAIN_QUANTITIES = [:g_star_eig, :g_star_eigenmass, :g_star_mle,
                         :delta, :ratio, :delta_mass, :ratio_mass]

"""
    summarize_gains(units; by = :alpha, n_boot = 2000, quantities = GAIN_QUANTITIES) -> DataFrame

Per group, for every available quantity: `<q>_median`, `<q>_ci_lo`, `<q>_ci_hi`, `<q>_mean`,
`<q>_sem`, `<q>_n`.

Both statistics are always stored. The median is the one to plot — these are heavy-tailed
quantities where a single draw dominates the mean (α=1 mean ratio 71.9 vs median 1.04) — but the
mean is kept so published v1 numbers stay comparable.
"""
function summarize_gains(units::DataFrame; by::Symbol = :alpha, n_boot::Int = 2000,
                         quantities = GAIN_QUANTITIES)
    present = [q for q in quantities if hasproperty(units, q)]
    rows = NamedTuple[]
    for grp in groupby(units, by)
        d = Dict{Symbol,Any}(by => first(grp[!, by]), :n => nrow(grp))
        for q in present
            v = collect(skipmissing(grp[!, q]))
            lo, hi = bootstrap_ci(v; n_boot = n_boot)
            d[Symbol(q, :_median)] = _med_p(v)
            d[Symbol(q, :_ci_lo)]  = lo
            d[Symbol(q, :_ci_hi)]  = hi
            d[Symbol(q, :_mean)]   = _mn(v)
            d[Symbol(q, :_sem)]    = _sem(v)
            d[Symbol(q, :_n)]      = count(x -> x isa Real && isfinite(x), v)
        end
        push!(rows, NamedTuple(d))
    end
    return sort(DataFrame(rows), by)
end

# =====================================================================================
# Bringing v1 onto the new schema — no re-simulation
# =====================================================================================

"""
    retrofit_v1(v1_dir; p = 0.01, noise_tol = 0.0) -> DataFrame

Recompute the completed v1 run under the new schema, entirely from data already on disk:

- `g_star_eigenmass` from the saved `eigvals(W₀)` (any `p`),
- `not_mono` / `n_up` / `n_down` and the first-vs-last crossing from the saved MLE curves,
- `delta`/`ratio` against **both** eigenvalue criteria.

`g_star_mle` is recomputed from v1's own curve with the same first-crossing rule, so it reproduces
v1's `transitions.csv` value rather than introducing a second convention.
"""
function retrofit_v1(v1_dir::String; p::Real = 0.01, noise_tol::Real = 0.0)
    counts = CSV.read(joinpath(v1_dir, "counts.csv"), DataFrame)
    rows = NamedTuple[]
    for grp in groupby(counts, [:alpha, :realization])
        s = sort(grp, :g)
        a, r = first(s.alpha), first(s.realization)
        ae = read_abs_eigs(v1_dir, a, r)
        rho = isempty(ae) ? first(s.rho_W0) : maximum(ae)
        gm_eig = 1 / rho
        gm_mass = isempty(ae) ? NaN : g_star_eigenmass_of(ae, p)
        c = crossings(s.g, s.mle; noise_tol = noise_tol)
        push!(rows, (; alpha = a, realization = r, seed = first(s.seed), rho_W0 = rho,
                     g_star_eig = gm_eig, g_star_eigenmass = gm_mass, eigenmass_p = p,
                     g_star_mle = c.g_first, g_star_mle_last = c.g_last,
                     delta = c.g_first - gm_eig,  ratio = c.g_first / gm_eig,
                     delta_mass = c.g_first - gm_mass, ratio_mass = c.g_first / gm_mass,
                     n_up = c.n_up, n_down = c.n_down, not_mono = c.not_mono))
    end
    return sort(DataFrame(rows), [:alpha, :realization])
end

"""
    window_prevalence(units; by = :alpha) -> DataFrame

Fraction of units flagged `not_mono`, per group — the heavy-tail signature (7/8 at α=1,
0/8 at α=2 in v1).
"""
window_prevalence(units::DataFrame; by::Symbol = :alpha) =
    sort(combine(groupby(units, by),
                 :not_mono => count => :n_not_mono,
                 nrow => :n,
                 :not_mono => (v -> count(v) / length(v)) => :fraction), by)
