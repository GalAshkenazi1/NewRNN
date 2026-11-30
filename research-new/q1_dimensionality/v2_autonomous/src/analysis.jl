# analysis.jl — aggregation for the Q1 D(M) study.
#
# Two things here are easy to get wrong and are handled deliberately.
#
# 1. AGGREGATION IS TWO-STAGE. Repeats within a realization are different subsets of the SAME
#    network, not independent draws of a network. Pooling all 80 (realization, repeat) rows and
#    quoting n = 80 would understate the uncertainty badly. So we average over repeats first --
#    giving each realization its own D(M) -- and only then take the median and CI across the 8
#    realizations.
#
# 2. THE POOLING KEY IS `gain_index`, NOT `u`. The window width g*_MLE - g*_eig varies hugely
#    between draws (the Q2 ratio runs 1.02 to 5.77), so the same rung lands at very different u:
#    measured across this grid, the u-span per realization ranges from 1.7 to 90. `gain_index`
#    and `label` name the same rung for every realization; `u` only describes how wide that
#    particular network's window was.

isdefined(@__MODULE__, :Q1Config) || include(joinpath(@__DIR__, "q1auto.jl"))

# `_med_p` lives in q2 v1's plots.jl, which would pull in Plots.jl; it is a one-liner, so define
# it here rather than take that dependency (q2 v2's analysis.jl does the same).
_med_p(v) = (f = [x for x in v if x isa Real && isfinite(x)]; isempty(f) ? NaN : median(f))

const METRICS = [:pr_cov, :pr_cov_sb, :pr_pear, :pr_pear_sb, :pr_cov_sb_over_m,
                 :svca_ev_n, :svca_slope, :svca_slope_r2]

_finite(v) = [x for x in v if x isa Real && isfinite(x)]
_mean_f(v) = (f = _finite(v); isempty(f) ? NaN : mean(f))

"""
    per_realization(metrics; quantities = METRICS) -> DataFrame

Stage 1: collapse repeats, giving one D(M) value per (alpha, gain_index, M, realization).
"""
function per_realization(metrics::DataFrame; quantities = METRICS)
    present = [q for q in quantities if hasproperty(metrics, q)]
    combine(groupby(metrics, [:alpha, :gain_index, :label, :regime, :M, :realization]),
            [q => (v -> _mean_f(collect(skipmissing(v)))) => q for q in present]...,
            :u => (v -> first(v)) => :u,
            :g => (v -> first(v)) => :g,
            nrow => :n_repeats)
end

"""
    summarize_dm(metrics; n_boot = 2000, quantities = METRICS) -> DataFrame

Stage 2: median, bootstrap CI, mean and SEM **across realizations**, per (alpha, rung, M).

`<q>_n` counts realizations, not rows, so it reflects the real independent sample size.
"""
function summarize_dm(metrics::DataFrame; n_boot::Int = 2000, quantities = METRICS)
    pr = per_realization(metrics; quantities = quantities)
    present = [q for q in quantities if hasproperty(pr, q)]
    rows = NamedTuple[]
    for grp in groupby(pr, [:alpha, :gain_index, :label, :regime, :M])
        d = Dict{Symbol,Any}(:alpha => first(grp.alpha), :gain_index => first(grp.gain_index),
                             :label => first(grp.label), :regime => first(grp.regime),
                             :M => first(grp.M), :n_realizations => nrow(grp),
                             :u_median => _med_p(grp.u), :g_median => _med_p(grp.g))
        for q in present
            v = _finite(grp[!, q])
            lo, hi = isempty(v) ? (NaN, NaN) : bootstrap_ci(v; n_boot = n_boot)
            d[Symbol(q, :_median)] = _med_p(v)
            d[Symbol(q, :_ci_lo)]  = lo
            d[Symbol(q, :_ci_hi)]  = hi
            d[Symbol(q, :_mean)]   = _mn(v)
            d[Symbol(q, :_sem)]    = _sem(v)
            d[Symbol(q, :_n)]      = length(v)
        end
        push!(rows, NamedTuple(d))
    end
    return sort(DataFrame(rows), [:alpha, :gain_index, :M])
end

"""
    variance_inequality(summary) -> DataFrame

`PR(:pear) / PR(:cov)` per (alpha, rung, M) -- a direct read-out of how unequally variance is
spread across neurons, and the cleanest single number for the heavy-tail effect.

Both PRs answer "how many dimensions", but `:cov` weights neurons by their variance while
`:pear` gives each neuron equal weight. When variances are homogeneous the two agree (measured:
1230 vs 1229 at alpha=2, deep ordered). When a handful of neurons carry nearly all the variance
they diverge wildly (measured: 1183 vs 6.7 at alpha=1, a factor of 177). The ratio is therefore
a heavy-tail diagnostic, not a redundancy.
"""
function variance_inequality(summary::DataFrame)
    hasproperty(summary, :pr_pear_median) && hasproperty(summary, :pr_cov_median) ||
        throw(ArgumentError("summary lacks pr_pear_median / pr_cov_median"))
    out = select(summary, [:alpha, :gain_index, :label, :regime, :M])
    out.pr_ratio = summary.pr_pear_median ./ summary.pr_cov_median
    return out
end

"""
    dm_at_rung(summary, label; metric = :pr_cov_sb) -> DataFrame

The D(M) curve at one rung: `M` against the chosen metric, one row per alpha.
"""
dm_at_rung(summary::DataFrame, label::AbstractString; metric::Symbol = :pr_cov_sb) =
    sort(summary[summary.label .== label,
                 [:alpha, :M, Symbol(metric, :_median), Symbol(metric, :_ci_lo),
                  Symbol(metric, :_ci_hi), :n_realizations]], [:alpha, :M])

"""
    dg_at_m(summary, M; metric = :pr_cov_sb) -> DataFrame

The D(g) curve at one subset size: the ladder against the chosen metric. This is where the
dimensionality collapse between g*_eig and g*_MLE shows up.
"""
dg_at_m(summary::DataFrame, M::Int; metric::Symbol = :pr_cov_sb) =
    sort(summary[summary.M .== M,
                 [:alpha, :gain_index, :label, :regime, :u_median, :g_median,
                  Symbol(metric, :_median), Symbol(metric, :_ci_lo), Symbol(metric, :_ci_hi)]],
         [:alpha, :gain_index])

"""
    write_plotpy_csv(summary, path; metric_map = ...) -> String

Emit the flat schema the archived `research-old/subsampling/src/plot.py` expects
(`alpha, g_ratio, seed, M, {metric}_mean, {metric}_std, full_{metric}`), so that plotting code --
which is pure pandas/matplotlib and so survived the Julia API break -- can be reused.

`g_ratio` carries the rung label rather than a numeric g/g*, since our rungs are anchored per
realization; `full_{metric}` is the M = N value for that (alpha, rung).
"""
function write_plotpy_csv(summary::DataFrame, path::String;
                          metric_map = Dict(:pr_cov_sb => "pr", :svca_ev_n => "explained_var",
                                            :svca_slope => "log_log_slope"))
    N = maximum(summary.M)
    rows = NamedTuple[]
    for grp in groupby(summary, [:alpha, :gain_index])
        full = grp[grp.M .== N, :]
        for r in eachrow(grp)
            d = Dict{Symbol,Any}(:alpha => r.alpha, :g_ratio => r.label, :seed => 0, :M => r.M)
            for (q, name) in metric_map
                hasproperty(summary, Symbol(q, :_median)) || continue
                d[Symbol(name, "_mean")] = r[Symbol(q, :_median)]
                d[Symbol(name, "_std")]  = r[Symbol(q, :_sem)]
                d[Symbol("full_", name)] = isempty(full) ? NaN : first(full[!, Symbol(q, :_median)])
            end
            push!(rows, NamedTuple(d))
        end
    end
    CSV.write(path, sort(DataFrame(rows), [:alpha, :g_ratio, :M]))
    return path
end

"""
    analyze_run(run_dir; n_boot = 2000) -> NamedTuple

Read a finished run and write every summary table beside it.
"""
function analyze_run(run_dir::String; n_boot::Int = 2000)
    metrics = CSV.read(joinpath(run_dir, "metrics.csv"), DataFrame)
    summary = summarize_dm(metrics; n_boot = n_boot)
    CSV.write(joinpath(run_dir, "per_realization.csv"), per_realization(metrics))
    CSV.write(joinpath(run_dir, "summary.csv"), summary)
    CSV.write(joinpath(run_dir, "variance_inequality.csv"), variance_inequality(summary))
    write_plotpy_csv(summary, joinpath(run_dir, "summary_plotpy.csv"))
    return (; metrics, summary)
end
