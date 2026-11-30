# analysis.jl — v3 tables: summaries, exclusion accounting, censor-aware medians.
#
# Deliberately STANDALONE (DataFrames/CSV/Statistics only). It reads `units.csv` and never loads
# the simulation engine, so the figure path cannot drag `q2.jl` -- and therefore a 2000x2000
# eigensolve's worth of compilation -- into a plotting session.
#
# THE ONE RULE THAT MATTERS HERE: summaries are computed on the KEPT units, but `window_prevalence`
# is computed on ALL of them. Non-monotone units are precisely the ones exclusion removes, so a
# prevalence computed after filtering reads 0 by construction -- a tautology that would erase the
# headline result (v2's 230/1350 collapsing to ~7/1350 under the resolved rule, which is the direct
# answer to the PI's double-crossing question).

using DataFrames, CSV, Statistics, Random

# Display order for the stacked exclusion figure. Also the PRIORITY order used when a unit
# satisfies several conditions, so the categories stay disjoint and the bars sum to n.
const EXCLUSION_CATEGORIES = ["no_resolved_negative", "no_resolved_positive",
                              "start_multistable", "non_monotone", "bisect_inconsistent",
                              "hit_maxiter"]

const PRETTY_REASON = Dict(
    "no_resolved_negative" => "no resolved orderly point",
    "no_resolved_positive" => "no resolved chaotic point",
    "start_multistable"    => "two attractors — the sign depends on the start, not the gain",
    "non_monotone"         => "crosses zero more than once",
    "bisect_inconsistent"  => "bisection contradicted itself",
    "hit_maxiter"          => "bisection hit the iteration cap",
)

_fin(v) = [x for x in v if x isa Real && isfinite(x)]
_med(v) = (f = _fin(v); isempty(f) ? NaN : median(f))
_mean(v) = (f = _fin(v); isempty(f) ? NaN : mean(f))
_sem(v) = (f = _fin(v); length(f) < 2 ? NaN : std(f) / sqrt(length(f)))

"""
    boot_ci(v; n_boot, q, rng) -> (lo, hi)

Percentile bootstrap CI of the MEDIAN. Fixed RNG so a re-run of the analysis reproduces the figure.
"""
function boot_ci(v; n_boot::Int = 2000, q = (0.025, 0.975), rng::AbstractRNG = Xoshiro(20261117))
    f = _fin(v)
    length(f) < 2 && return (NaN, NaN)
    n = length(f)
    stats = [median(f[rand(rng, 1:n, n)]) for _ in 1:n_boot]
    return (quantile(stats, q[1]), quantile(stats, q[2]))
end

# g_star_mle is g_plus (chaos onset). g_star_mle_midpoint and g_cross_interp are the other two
# candidates, carried so any of them can be recovered without re-simulating.
const GAIN_QUANTITIES = [:g_star_eig, :g_star_mle, :delta, :g_star_mle_midpoint, :g_cross_interp,
                         :g_minus, :g_plus,
                         :g_star_mle_seboot, :delta_seboot, :band_width, :band_frac_of_gstar]

"""
    summarize_gains(units; by, quantities, n_boot) -> DataFrame

Per group, for every available quantity: `<q>_median`, `<q>_ci_lo`, `<q>_ci_hi`, `<q>_mean`,
`<q>_sem`, `<q>_n`.

Both statistics are always stored. The median is the one to plot -- these are heavy-tailed
quantities where a single draw dominates the mean -- but the mean is kept so the published v2
numbers stay comparable. `n` is the group size; `<q>_n` is how many of those were finite, and the
difference between them is the audit trail.
"""
function summarize_gains(units::DataFrame; by::Symbol = :alpha, n_boot::Int = 2000,
                         quantities = GAIN_QUANTITIES)
    present = [q for q in quantities if hasproperty(units, q)]
    rows = NamedTuple[]
    for grp in groupby(units, by)
        d = Dict{Symbol,Any}(by => first(grp[!, by]), :n => nrow(grp))
        for q in present
            v = collect(skipmissing(grp[!, q]))
            lo, hi = boot_ci(v; n_boot = n_boot)
            d[Symbol(q, :_median)] = _med(v)
            d[Symbol(q, :_ci_lo)]  = lo
            d[Symbol(q, :_ci_hi)]  = hi
            d[Symbol(q, :_mean)]   = _mean(v)
            d[Symbol(q, :_sem)]    = _sem(v)
            d[Symbol(q, :_n)]      = length(_fin(v))
        end
        push!(rows, NamedTuple(d))
    end
    return sort(DataFrame(rows), by)
end

"""
    kept(units; rule = :const) -> DataFrame

The units a figure should be built from. `:const` uses the 1e-3 rule's exclusions, `:seboot` the
`max(3*se_boot, 1e-4)` variant's.
"""
function kept(units::DataFrame; rule::Symbol = :const)
    col = rule === :seboot ? :excluded_seboot : :excluded
    hasproperty(units, col) || return units
    return units[.!coalesce.(units[!, col], false), :]
end

"""
    exclusion_table(units; by, rule) -> DataFrame

Counts per group and reason, plus the kept count. Columns are the `EXCLUSION_CATEGORIES` in order,
so the stacked bars are disjoint and sum to `n`.
"""
function exclusion_table(units::DataFrame; by::Symbol = :alpha, rule::Symbol = :const)
    rcol = rule === :seboot ? :exclusion_reason_seboot : :exclusion_reason
    ecol = rule === :seboot ? :excluded_seboot : :excluded
    rows = NamedTuple[]
    for grp in groupby(units, by)
        reasons = [coalesce(x, "") for x in grp[!, rcol]]
        excl    = [coalesce(x, false) for x in grp[!, ecol]]
        d = Dict{Symbol,Any}(by => first(grp[!, by]), :n => nrow(grp),
                             :n_kept => count(!, excl),
                             :n_excluded => count(identity, excl),
                             :frac_excluded => count(identity, excl) / nrow(grp))
        for c in EXCLUSION_CATEGORIES
            d[Symbol(c)] = count(==(c), reasons)
        end
        push!(rows, NamedTuple(d))
    end
    return sort(DataFrame(rows), by)
end

"""
    window_prevalence(units; by, rule) -> DataFrame

Fraction of units whose MLE(g) crosses zero more than once under the resolved rule.

MUST be given the UNFILTERED frame. See the note at the top of this file.
"""
function window_prevalence(units::DataFrame; by::Symbol = :alpha, rule::Symbol = :const)
    col = rule === :seboot ? :not_mono_seboot : :not_mono
    rows = NamedTuple[]
    for grp in groupby(units, by)
        nm = count(identity, [coalesce(x, false) for x in grp[!, col]])
        push!(rows, (; by => first(grp[!, by]), n_not_mono = nm, n = nrow(grp),
                     fraction = nm / nrow(grp)))
    end
    return sort(DataFrame(rows), by)
end

"""
    censor_aware_median(units, col; by, rule) -> DataFrame

The median of `col`, computed two ways.

Right-censored units -- those with no resolved chaotic point anywhere on the ladder, even after
extensions -- have their onset ABOVE the top probe, not missing. They are also exactly the
outlier-rho, large-ratio units (study 3 found all 12 of them at alpha <= 1.5, where the correction
is largest), so simply dropping them biases the median DOWN.

A median stays identifiable under right-censoring as long as fewer than half the points are
censored: substitute `+Inf` and take the median of the full set. If `median_kept` and
`median_censor_aware` agree, the caveat disappears; where they differ, the kept value is the
conservative one.
"""
function censor_aware_median(units::DataFrame, col::Symbol; by::Symbol = :alpha,
                             rule::Symbol = :const)
    rcol = rule === :seboot ? :exclusion_reason_seboot : :exclusion_reason
    ecol = rule === :seboot ? :excluded_seboot : :excluded
    rows = NamedTuple[]
    for grp in groupby(units, by)
        excl    = [coalesce(x, false) for x in grp[!, ecol]]
        reasons = [coalesce(x, "") for x in grp[!, rcol]]
        vals    = [x === missing ? NaN : Float64(x) for x in grp[!, col]]
        keptv = Float64[]; allv = Float64[]
        for i in eachindex(vals)
            cens = reasons[i] == "no_resolved_positive"
            if !excl[i]
                push!(keptv, vals[i]); push!(allv, vals[i])
            elseif cens
                push!(allv, Inf)                      # onset is above the ladder, not unknown
            end
        end
        ncens = count(isinf, allv)
        push!(rows, (; by => first(grp[!, by]),
                     median_kept = _med(keptv),
                     median_censor_aware = isempty(allv) ? NaN : median(allv),
                     n_kept = length(keptv), n_censored = ncens,
                     censor_frac = isempty(allv) ? NaN : ncens / length(allv),
                     identifiable = isempty(allv) ? false : ncens / length(allv) < 0.5))
    end
    return sort(DataFrame(rows), by)
end

"""
    compare_runs(v3_units, v2_units; by) -> DataFrame

The headline table: v2's published `g*_MLE/g*_eig` beside v3's two rules, per alpha.
"""
function compare_runs(v3::DataFrame, v2::DataFrame; by::Symbol = :alpha)
    k  = kept(v3; rule = :const)
    ks = kept(v3; rule = :seboot)
    g(df, c) = Dict(first(gr[!, by]) => _med(gr[!, c]) for gr in groupby(df, by))
    a2, a3, as = g(v2, :ratio), g(k, :ratio), g(ks, :ratio_seboot)
    rows = NamedTuple[]
    for al in sort(collect(keys(a3)))
        r2 = get(a2, al, NaN); r3 = a3[al]; rs = get(as, al, NaN)
        push!(rows, (; by => al, v2_published = r2, v3_const = r3, v3_seboot = rs,
                     shift_const = r3 - r2, shift_frac = r3 / r2))
    end
    return DataFrame(rows)
end
