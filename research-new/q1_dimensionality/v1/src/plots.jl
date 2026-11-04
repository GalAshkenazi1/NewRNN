# plots.jl — figures for the Q1 D(M) study.
#
# Three views, because the data has three axes (M, gain, alpha) and no single plot shows all of
# them honestly:
#   plot_dm   -- D against M at one rung          "how much must you observe?"
#   plot_dg   -- D against the gain ladder at one M "what happens at the transition?"
#   plot_pr_ratio -- PR(:pear)/PR(:cov) against M   "how unequal are the variances?"
#
# The M axis is always log-scaled (the grid is log-spaced; the archived plot.py forgot this).

include(joinpath(@__DIR__, "analysis.jl"))
using Plots

const ALPHA_COLORS = Dict(1.0 => :firebrick, 1.25 => :darkorange, 1.5 => :goldenrod,
                          1.75 => :seagreen, 1.8 => :mediumseagreen, 1.85 => :teal,
                          1.9 => :steelblue, 1.95 => :slateblue, 2.0 => :purple)
acolor(a) = get(ALPHA_COLORS, a, :gray)

const METRIC_LABEL = Dict(
    :pr_cov      => "participation ratio  (:cov, naive)",
    :pr_cov_sb   => "participation ratio  (:cov, split-block)",
    :pr_pear     => "participation ratio  (:pear, naive)",
    :pr_pear_sb  => "participation ratio  (:pear, split-block)",
    :svca_ev_n   => "SVCA components for 90% shared variance",
    :svca_slope  => "SVCA log-log slope  (fixed k range)",
)
mlabel(q) = get(METRIC_LABEL, q, String(q))

# The SVCA log-log slope is NEGATIVE (the spectrum decays), so it must stay on a linear axis;
# everything else here is a positive count spanning decades and wants a log axis.
_yscale(q) = q in (:svca_slope, :svca_slope_full) ? :identity : :log10

# Clamp the lower whisker so a CI that reaches 0 cannot send a log axis to -Inf.
function _band(grp, q)
    med = grp[!, Symbol(q, :_median)]
    lo  = max.(med .- grp[!, Symbol(q, :_ci_lo)], 0.0)
    hi  = max.(grp[!, Symbol(q, :_ci_hi)] .- med, 0.0)
    return (min.(lo, 0.999 .* med), hi)
end

"""
    plot_dm(summary, label; metric = :pr_cov_sb, identity_line = true) -> Plot

D(M) at one rung of the gain ladder, one curve per alpha, with bootstrap CI across realizations.

The dashed `D = M` line is the reference that matters: a subset whose every direction is
independent sits on it, so the distance below it is what "dimensionality" is actually measuring.
"""
function plot_dm(summary::DataFrame, label::AbstractString; metric::Symbol = :pr_cov_sb,
                 identity_line::Bool = true)
    sub = summary[summary.label .== label, :]
    isempty(sub) && throw(ArgumentError("no rows with label=$label"))
    # Log y as well as log x: D spans 2 to 1557 across this grid, so on a linear axis the D = M
    # reference line alone fills the plot and every real curve is flattened onto the floor.
    plt = plot(; xscale = :log10, yscale = _yscale(metric), xlabel = "M  (neurons observed)",
               ylabel = mlabel(metric), title = "D(M) at $label", titlefontsize = 11,
               legend = :topleft, left_margin = 5Plots.mm, bottom_margin = 4Plots.mm)
    if identity_line && _yscale(metric) === :log10
        ms = sort(unique(sub.M))
        plot!(plt, ms, float.(ms); ls = :dash, color = :gray, lw = 1, label = "D = M")
    end
    for grp in groupby(sort(sub, :M), :alpha)
        a = first(grp.alpha)
        plot!(plt, grp.M, grp[!, Symbol(metric, :_median)]; yerror = _band(grp, metric),
              marker = :circle, ms = 4, lw = 2, color = acolor(a), label = "α = $a")
    end
    return plt
end

"""
    plot_dg(summary, M; metric = :pr_cov_sb) -> Plot

D against the gain ladder at fixed `M`, one curve per alpha, with the two landmark rungs marked.

Plotted against `gain_index` rather than raw `g` or `u`, because only the rung is shared across
realizations and alphas -- raw gain differs ~4x between alpha=1 and alpha=2, and `u` differs up
to 50x between realizations.
"""
function plot_dg(summary::DataFrame, M::Int; metric::Symbol = :pr_cov_sb)
    sub = summary[summary.M .== M, :]
    isempty(sub) && throw(ArgumentError("no rows with M=$M"))
    ref = sort(unique(select(sub, [:gain_index, :label])), :gain_index)
    # Log y for the same reason as plot_dm: D runs from ~2 inside the window to ~1557 at the
    # ordered end, so a linear axis shows only the two ends and flattens the collapse itself.
    plt = plot(; yscale = _yscale(metric), xlabel = "gain ladder rung", ylabel = mlabel(metric),
               title = "D vs gain at M = $M", titlefontsize = 11, legend = :topright,
               xticks = (ref.gain_index, ref.label), xrotation = 45,
               left_margin = 5Plots.mm, bottom_margin = 14Plots.mm)
    for lab in ("g*_eig", "g*_MLE")
        i = findfirst(==(lab), ref.label)
        i === nothing || vline!(plt, [ref.gain_index[i]]; ls = :dot, color = :black,
                                lw = 1, label = lab)
    end
    for grp in groupby(sort(sub, :gain_index), :alpha)
        a = first(grp.alpha)
        plot!(plt, grp.gain_index, grp[!, Symbol(metric, :_median)]; yerror = _band(grp, metric),
              marker = :circle, ms = 4, lw = 2, color = acolor(a), label = "α = $a")
    end
    return plt
end

"""
    plot_pr_ratio(summary, label) -> Plot

`PR(:pear) / PR(:cov)` against M at one rung: how much of the apparent low dimensionality is a
few high-variance neurons dominating rather than genuinely few directions.

A ratio of 1 means every neuron contributes equally. Large ratios are the heavy-tail signature.
"""
function plot_pr_ratio(summary::DataFrame, label::AbstractString)
    sub = summary[summary.label .== label, :]
    plt = plot(; xscale = :log10, yscale = :log10, xlabel = "M  (neurons observed)",
               ylabel = "PR(:pear) / PR(:cov)",
               title = "Variance inequality at $label", titlefontsize = 11, legend = :topleft,
               left_margin = 5Plots.mm, bottom_margin = 4Plots.mm)
    hline!(plt, [1.0]; ls = :dot, color = :gray, label = "equal variances")
    for grp in groupby(sort(sub, :M), :alpha)
        a = first(grp.alpha)
        plot!(plt, grp.M, grp.pr_pear_median ./ grp.pr_cov_median;
              marker = :circle, ms = 4, lw = 2, color = acolor(a), label = "α = $a")
    end
    return plt
end

"""
    generate_q1_figures(run_dir; outdir = run_dir/figures, all_rungs = false) -> Vector{String}

Figures for a finished run, from `metrics.csv`. Writes the summary tables too.

By default this draws D(M) only at the rungs that carry the argument (the two landmarks, one deep
ordered, one just inside the window, one well into chaos) and D(gain) at a log-spread of M, rather
than the full 14 x 5 + 9 x 5 cross-product -- which is ~118 near-duplicate PNGs nobody reads. Pass
`all_rungs = true` for the exhaustive set.
"""
function generate_q1_figures(run_dir::String; outdir::String = joinpath(run_dir, "figures"),
                             all_rungs::Bool = false)
    mkpath(outdir)
    res = analyze_run(run_dir)
    summary = res.summary
    written = String[]
    save(name, plt) = (f = joinpath(outdir, name); savefig(plt, f); push!(written, f))
    sane(s) = replace(s, " " => "", "*" => "", "=" => "", "." => "p", "x" => "x")

    metrics_present = [q for q in (:pr_cov_sb, :pr_cov, :pr_pear_sb, :svca_ev_n, :svca_slope)
                       if hasproperty(summary, Symbol(q, :_median))]

    key_rungs = all_rungs ? unique(summary.label) :
        intersect(unique(summary.label),
                  ["eig x 0.7", "g*_eig", "u = 0.1", "g*_MLE", "mle x 1.35"])
    key_Ms = all_rungs ? unique(summary.M) :
        intersect(unique(summary.M), [8, 64, 512, maximum(summary.M)])

    for lab in key_rungs, q in metrics_present
        save("dm_$(sane(lab))_$(q).png", plot_dm(summary, lab; metric = q))
    end
    for M in key_Ms, q in metrics_present
        save("dg_M$(M)_$(q).png", plot_dg(summary, M; metric = q))
    end
    # Variance inequality at the landmark rungs.
    for lab in intersect(unique(summary.label), ["g*_eig", "g*_MLE", "eig x 0.7"])
        save("prratio_$(sane(lab)).png", plot_pr_ratio(summary, lab))
    end
    return written
end
